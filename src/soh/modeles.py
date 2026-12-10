"""Modèles de prévision du SoH.

Deux approches :
- « vitesse » : on prédit le log de la vitesse d'usure, puis on l'intègre depuis le dernier check-up
  (SoHForecaster + ElasticNetRate ou GRURate) ;
- « directe ancrée » : on prédit d'un seul coup la perte entre le dernier check-up et la cible,
  puis SoH = SoH du dernier check-up − perte (DirectSGPR, DirectLGBM).
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
try:  # PyTorch ne sert qu'à entraîner le GRU et le Sparse GPR : l'interface s'en passe
    import torch
except ImportError:
    torch = None

from .variables import FEATS as FEATS_DIRECT, make_rows, origin_features

# =========================================================================== approche « vitesse »
WINDOW = 48          # lignes de l'historique utilisées pour décrire les conditions récentes
GRID_STEP = 2.0      # pas d'intégration (EFC)
W_CAL = 0.5          # poids de la calibration sur la pente observée 
N_CU_CAL = 3         # nombre de derniers CU pour estimer la pente observée
MIN_RATE = 0.02      # pts / 100 EFC

COND_COLS = ["v_std", "soc_mean", "t_mean", "rest_fraction", "i_rms"]
FEATS = ["log_efc", "v_std", "soc_mean", "t_mean", "inv_T", "t_sq", "rest_fraction", "i_rms",
         "high_soc_frac", "cold_frac", "log_days_per_efc"]
SEQ_COLS = ["v_std", "soc_mean", "t_mean", "rest_fraction", "i_rms", "soc_std", "duration_hours", "EFC", "soh_last_cu"]
SEQ_LEN = 32


# --------------------------------------------------------------------------- features
def segment_conditions(seg: pd.DataFrame) -> dict:
    """Conditions moyennes d'un segment de lignes consécutives (fenêtre d'historique ou intervalle entre CU)."""
    d = {c: float(seg[c].mean()) for c in COND_COLS}
    a, e = seg["age_days"].to_numpy(float), seg["EFC"].to_numpy(float)
    hours = (a[-1] - a[0]) * 24
    for col, name in [("high_soc_hours_cumulative", "high_soc_frac"), ("cold_hours_cumulative", "cold_frac")]:
        c = seg[col].to_numpy(float)
        d[name] = (c[-1] - c[0]) / hours if hours > 1 else c[-1] / max(a[-1] * 24, 1.0)
    dpe = (a[-1] - a[0]) / (e[-1] - e[0]) if e[-1] - e[0] > 0.5 else a[-1] / max(e[-1], 1.0)
    d["log_days_per_efc"] = float(np.log(max(dpe, 1e-3)))
    d["inv_T"] = 1000.0 / (d["t_mean"] + 273.15)
    d["t_sq"] = (d["t_mean"] - 25.0) ** 2
    return d


def sequence(hist: pd.DataFrame) -> np.ndarray:
    """Séquence (SEQ_LEN, n) des dernières lignes, 1 ligne sur 2, complétée à gauche par répétition."""
    s = hist[SEQ_COLS].to_numpy(np.float32)[::-1][::2][::-1][-SEQ_LEN:].copy()
    s[:, SEQ_COLS.index("EFC")] = np.log1p(s[:, SEQ_COLS.index("EFC")])
    if len(s) < SEQ_LEN:
        s = np.vstack([np.repeat(s[:1], SEQ_LEN - len(s), 0), s])
    return s


def cu_points(hist: pd.DataFrame) -> np.ndarray:
    cu = hist[["EFC_last_cu", "soh_last_cu"]].dropna().drop_duplicates("EFC_last_cu")
    return cu.to_numpy(float)


def build_training_table(df: pd.DataFrame, with_seq=False):
    """Une ligne par intervalle entre deux CU successifs."""
    rows, seqs = [], []
    for cid, c in df.groupby("cell_id", sort=False):
        c = c.sort_values("point_index")
        cu = cu_points(c)
        for (e0, s0), (e1, s1) in zip(cu[:-1], cu[1:]):
            if e1 - e0 < 2:
                continue
            seg = c[(c.EFC > e0) & (c.EFC <= e1)]
            if len(seg) < 2:
                continue
            r = segment_conditions(seg)
            r.update(cell_id=cid, domain_id=c.domain_id.iloc[0], log_efc=np.log1p(0.5 * (e0 + e1)),
                     y=np.log(max((s0 - s1) / (e1 - e0) * 100, MIN_RATE)))
            rows.append(r)
            if with_seq:
                past = c[c.EFC <= e0]
                seqs.append(sequence(past if len(past) else c.iloc[:1]))
    tab = pd.DataFrame(rows)
    return (tab, np.stack(seqs)) if with_seq else tab


# --------------------------------------------------------------------------- prédicteur commun
class SoHForecaster:
    """Enveloppe commune : `rate_model` doit exposer fit(tab, seqs) et predict_log(X_df, seq)."""

    def __init__(self, rate_model, w_cal=W_CAL):
        self.rate_model, self.w_cal = rate_model, w_cal

    def fit(self, df):
        needs_seq = getattr(self.rate_model, "needs_seq", False)
        out = build_training_table(df, with_seq=needs_seq)
        tab, seqs = out if needs_seq else (out, None)
        self.rate_model.fit(tab, seqs)
        return self

    def predict(self, hist: pd.DataFrame, target_efc) -> np.ndarray:
        target = np.asarray(target_efc, float)
        cu = cu_points(hist)
        if len(cu):
            e_a, s_a = cu[-1]
        else:                                   # aucun CU : on part de 100 % à EFC 0
            e_a, s_a = 0.0, 100.0
        cond = segment_conditions(hist.tail(WINDOW))
        seq = sequence(hist) if getattr(self.rate_model, "needs_seq", False) else None

        grid = np.arange(e_a, max(target.max(), e_a) + GRID_STEP, GRID_STEP)
        mids = grid[:-1] + GRID_STEP / 2
        # pente observée sur les derniers CU (calibration cellule)
        cal = cu[-N_CU_CAL:]
        has_cal = len(cal) >= 2 and cal[-1, 0] - cal[0, 0] > 5
        cal_mids = np.linspace(cal[0, 0], cal[-1, 0], 8) if has_cal else np.empty(0)

        X = pd.DataFrame([cond] * (len(mids) + len(cal_mids)))
        X["log_efc"] = np.log1p(np.concatenate([mids, cal_mids]))
        logr = np.asarray(self.rate_model.predict_log(X[FEATS], seq), float)
        log_rate, log_cal = logr[: len(mids)], logr[len(mids):]

        if has_cal and self.w_cal > 0:
            r_obs = max(-np.polyfit(cal[:, 0], cal[:, 1], 1)[0] * 100, MIN_RATE)
            log_rate = log_rate + np.clip(self.w_cal * (np.log(r_obs) - np.log(np.mean(np.exp(log_cal)))), -3, 3)

        loss = np.concatenate([[0.0], np.cumsum(np.exp(log_rate) * GRID_STEP / 100)])
        soh = s_a - np.interp(target, grid, loss)
        return np.clip(soh, 0.0, 105.0)


# --------------------------------------------------------------------------- modèles de taux


class _Scaled:
    def _fit_scaler(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9

    def _z(self, X):
        return (np.asarray(X, float) - self.mu) / self.sd


class ElasticNetRate(_Scaled):
    name = "ElasticNet"

    def fit(self, tab, seqs=None):
        from sklearn.linear_model import ElasticNetCV
        from sklearn.model_selection import GroupKFold
        X = tab[FEATS].to_numpy(float); self._fit_scaler(X)
        cv = list(GroupKFold(5).split(X, groups=tab.cell_id))
        self.m = ElasticNetCV(l1_ratio=[.1, .3, .5, .7, .9, 1.0], alphas=40, cv=cv, max_iter=20000).fit(self._z(X), tab.y)
        return self

    def predict_log(self, X, seq=None):
        return self.m.predict(self._z(X))

    def coefficients(self):
        return pd.Series(self.m.coef_, FEATS)


class GRURate:
    """GRU qui lit les ~64 dernières lignes de la cellule (encodage) + tête MLP sur (encodage, features du point)."""
    name = "GRU"
    needs_seq = True

    def __init__(self, hidden=8, epochs=150):
        self.hidden, self.epochs = hidden, epochs

    def fit(self, tab, seqs):
        import torch, torch.nn as nn
        torch.manual_seed(0); torch.set_num_threads(1)
        X = tab[FEATS].to_numpy(np.float32)
        self.xmu, self.xsd = X.mean(0), X.std(0) + 1e-6
        flat = seqs.reshape(-1, seqs.shape[-1])
        self.smu, self.ssd = flat.mean(0), flat.std(0) + 1e-6
        H = self.hidden

        class Net(nn.Module):
            def __init__(s, ns, nx):
                super().__init__()
                s.gru = nn.GRU(ns, H, batch_first=True)
                s.head = nn.Sequential(nn.Linear(H + nx, 32), nn.ReLU(), nn.Linear(32, 1))

            def encode(s, q):
                return s.gru(q)[1][-1]

            def forward(s, q, x):
                return s.head(torch.cat([s.encode(q), x], 1)).squeeze(1)

        self.net = Net(seqs.shape[-1], X.shape[1])
        q = torch.tensor((seqs - self.smu) / self.ssd); x = torch.tensor((X - self.xmu) / self.xsd)
        y = torch.tensor(tab.y.to_numpy(np.float32))
        opt = torch.optim.Adam(self.net.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(self.epochs):
            perm = torch.randperm(len(y))
            for b in perm.split(256):
                opt.zero_grad(); loss = nn.functional.mse_loss(self.net(q[b], x[b]), y[b]); loss.backward(); opt.step()
        self.net.eval()
        return self

    def predict_log(self, X, seq):
        import torch
        with torch.no_grad():
            q = torch.tensor(((seq - self.smu) / self.ssd)[None].astype(np.float32))
            h = self.net.encode(q).expand(len(X), -1)
            x = torch.tensor(((X.to_numpy(np.float32) - self.xmu) / self.xsd))
            return self.net.head(torch.cat([h, x], 1)).squeeze(1).numpy()


# =========================================================================== approche directe ancrée
MONO = [1 if f in ("log_h_cu", "h_cu", "h_origin") else 0 for f in FEATS_DIRECT]


def build_pairs(df, origins_per_cell=40, targets_per_origin=8, stride=8, seed=0):
    rng = np.random.default_rng(seed)
    Xs, ys, cells = [], [], []
    for cid, c in df.groupby("cell_id", sort=False):
        c = c.sort_values("point_index").reset_index(drop=True)
        grid = np.arange(0, len(c), stride)
        if len(grid) < 2:
            continue
        for o in rng.choice(grid[:-1], size=min(origins_per_cell, len(grid) - 1), replace=False):
            tg = np.arange(o + stride, len(c), stride)
            tg = rng.choice(tg, size=min(targets_per_origin, len(tg)), replace=False)
            of = origin_features(c.iloc[: o + 1])
            Xs.append(make_rows(of, c.EFC.to_numpy()[tg]))
            ys.append(of["soh_cu"] - c.soh_pct.to_numpy()[tg])
            cells += [cid] * len(tg)
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys), np.array(cells)


class DirectLGBM:
    def __init__(self, n_estimators=200, learning_rate=0.09, seed=0):
        self.n_estimators, self.learning_rate, self.seed = n_estimators, learning_rate, seed

    def fit(self, df, cell_weights=None, quantiles=None):
        """cell_weights : dict optionnel {cell_id: poids} (ex. sur-pondérer quelques cellules d'une nouvelle famille).
        quantiles : ex. (0.1, 0.9) pour apprendre aussi une bande d'incertitude (régression quantile)."""
        X, y, cells = build_pairs(df, seed=self.seed)
        w = None if cell_weights is None else np.array([cell_weights.get(c, 1.0) for c in cells])
        # horizon maximal vu à l'entraînement (99e centile) : au-delà, la prévision est hors domaine
        self.h_max = float(np.quantile(X.h_cu, 0.99))
        self.mq = {}
        for q in (quantiles or ()):
            # la contrainte de monotonie n'existe pas en régression quantile : on l'impose à la prédiction
            self.mq[q] = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=self.n_estimators,
                                           learning_rate=self.learning_rate, num_leaves=31, min_child_samples=40,
                                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                           verbose=-1, n_jobs=1, random_state=self.seed).fit(X, y, sample_weight=w)
        self.m = lgb.LGBMRegressor(objective="huber", alpha=2.0, n_estimators=self.n_estimators,
                                   learning_rate=self.learning_rate, num_leaves=31, min_child_samples=40,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, monotone_constraints=MONO,
                                   verbose=-1, n_jobs=1, random_state=self.seed)
        self.m.fit(X, y, sample_weight=w)
        return self

    def predict(self, hist, target_efc):
        of = origin_features(hist)
        loss = np.maximum(self.m.predict(make_rows(of, target_efc)), 0.0)
        return np.clip(of["soh_cu"] - loss, 0.0, 105.0)

    def predict_interval(self, hist, target_efc):
        """Bornes (basse, haute) du SoH à partir des modèles quantiles, rendues monotones et encadrant la prévision."""
        if not getattr(self, "mq", None):
            return None
        of = origin_features(hist); X = make_rows(of, target_efc)
        qs = sorted(self.mq)
        lo_loss = np.maximum.accumulate(np.maximum(self.mq[qs[0]].predict(X), 0.0))
        hi_loss = np.maximum.accumulate(np.maximum(self.mq[qs[-1]].predict(X), 0.0))
        mid = of["soh_cu"] - np.maximum(self.m.predict(X), 0.0)
        upper = np.maximum(of["soh_cu"] - lo_loss, mid)
        lower = np.minimum(of["soh_cu"] - hi_loss, mid)
        return np.clip(lower, 0, 105), np.clip(upper, 0, 105)

    def explain(self, hist, target_efc):
        """Contributions SHAP (TreeSHAP natif de LightGBM) de chaque variable à la PERTE prédite,
        pour chaque cible. Renvoie (contributions DataFrame, valeur de base)."""
        X = make_rows(origin_features(hist), np.atleast_1d(target_efc))
        c = self.m.predict(X, pred_contrib=True)
        return pd.DataFrame(c[:, :-1], columns=X.columns), c[:, -1]

    def out_of_domain(self, hist, target_efc):
        """Vrai pour les cibles dont l'horizon depuis le dernier CU dépasse ce que le modèle a vu à l'entraînement."""
        of = origin_features(hist)
        return (np.asarray(target_efc, float) - of["e_cu"]) > getattr(self, "h_max", np.inf)


class _TitsiasSGPR:
    """Processus gaussien parcimonieux (borne variationnelle de Titsias, 2009), noyau RBF ARD,
    m points d'induction optimisés : coût O(n·m²) au lieu de O(n³) pour un GPR exact."""

    def __init__(self, n_inducing=64, iters=300):
        self.n_inducing, self.iters = n_inducing, iters

    @staticmethod
    def _k(a, b, ls, sf2):
        return sf2 * torch.exp(-0.5 * torch.cdist(a / ls, b / ls) ** 2)

    def fit(self, X, y):
        torch.manual_seed(0)
        self.mu_x, self.sd_x = X.mean(0), X.std(0) + 1e-9
        x = torch.tensor((X - self.mu_x) / self.sd_x, dtype=torch.float64)
        self.ymu = float(y.mean())
        yt = torch.tensor(y - self.ymu, dtype=torch.float64)
        n, d = x.shape
        Z = x[torch.randperm(n)[: self.n_inducing]].clone().requires_grad_(True)
        log_ls = torch.zeros(d, dtype=torch.float64, requires_grad=True)
        log_sf2 = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        log_sn2 = torch.tensor(-1.0, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([Z, log_ls, log_sf2, log_sn2], lr=0.03)
        I = torch.eye(self.n_inducing, dtype=torch.float64)

        def terms():
            ls, sf2, sn2 = log_ls.exp(), log_sf2.exp(), log_sn2.exp() + 1e-6
            L = torch.linalg.cholesky(self._k(Z, Z, ls, sf2) + 1e-6 * sf2 * I)
            A = torch.linalg.solve_triangular(L, self._k(Z, x, ls, sf2), upper=False) / sn2.sqrt()
            LB = torch.linalg.cholesky(I + A @ A.T)
            c = torch.linalg.solve_triangular(LB, A @ yt[:, None], upper=False) / sn2.sqrt()
            return ls, sf2, sn2, L, A, LB, c

        for _ in range(self.iters):
            opt.zero_grad()
            ls, sf2, sn2, L, A, LB, c = terms()
            bound = (-0.5 * n * torch.log(2 * torch.pi * sn2) - torch.log(torch.diag(LB)).sum()
                     - 0.5 * (yt @ yt) / sn2 + 0.5 * (c ** 2).sum() - 0.5 * n * sf2 / sn2 + 0.5 * (A ** 2).sum())
            (-bound / n).backward(); opt.step()
        with torch.no_grad():
            ls, sf2, sn2, L, A, LB, c = terms()
        self.p = dict(Z=Z.detach(), ls=ls, sf2=sf2, sn2=sn2, L=L, LB=LB, c=c)
        return self

    def predict(self, X, return_std=False):
        p = self.p
        with torch.no_grad():
            xs = torch.tensor((np.asarray(X, float) - self.mu_x) / self.sd_x, dtype=torch.float64)
            t1 = torch.linalg.solve_triangular(p["L"], self._k(p["Z"], xs, p["ls"], p["sf2"]), upper=False)
            t2 = torch.linalg.solve_triangular(p["LB"], t1, upper=False)
            mu = (t2.T @ p["c"]).squeeze(1).numpy() + self.ymu
            if not return_std:
                return mu
            var = p["sf2"] - (t1 ** 2).sum(0) + (t2 ** 2).sum(0) + p["sn2"]
            return mu, var.clamp_min(1e-12).sqrt().numpy()


class DirectSGPR:
    """Approche directe ancrée avec un Sparse GPR : prédit la racine de la perte de SoH depuis le dernier
    check-up (stabilise la variance), puis SoH = SoH du dernier CU − perte."""

    def __init__(self, n_train=8000, n_inducing=64, iters=300, seed=0):
        self.n_train, self.n_inducing, self.iters, self.seed = n_train, n_inducing, iters, seed

    def fit(self, df):
        X, y, _ = build_pairs(df, seed=self.seed)
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(y), min(self.n_train, len(y)), replace=False)
        Xn = X.to_numpy(float)
        self.fill = np.nan_to_num(np.nanmedian(Xn, 0))     # le GP n'accepte pas de valeurs manquantes
        self.gp = _TitsiasSGPR(self.n_inducing, self.iters).fit(self._clean(Xn[idx]), np.sqrt(np.maximum(y[idx], 0)))
        return self

    def _clean(self, Xn):
        Xn = np.where(np.isfinite(Xn), Xn, self.fill)
        return Xn

    def predict(self, hist, target_efc):
        of = origin_features(hist)
        r = np.maximum(self.gp.predict(self._clean(make_rows(of, target_efc).to_numpy(float))), 0.0)
        loss = np.maximum.accumulate(r ** 2)          # une batterie ne se répare pas : perte croissante
        return np.clip(of["soh_cu"] - loss, 0.0, 105.0)
