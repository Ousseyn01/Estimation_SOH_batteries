"""Protocole d'évaluation et métriques.

- une origine toutes les 8 lignes, cibles à +8, +16... lignes ; MAE moyenne par cellule ;
- cell_folds : 5 groupes de cellules (cellules jamais vues) ; domain_folds : une famille entière mise de côté ;
- lancer(nom, fabrique) : évalue un modèle sur les deux tests et enregistre ses prédictions.
"""
import glob
import json
import logging
import time
import warnings
from copy import deepcopy
from time import perf_counter

import numpy as np
import pandas as pd

from .donnees import FEATURES, PREDICTIONS, load_train  # noqa: F401

try:
    from codecarbon import OfflineEmissionsTracker
except Exception:
    OfflineEmissionsTracker = None

def evaluate(load_model, predict, df, origin_stride=8, target_stride=8, return_pairs=False):
    """load_model: callable sans argument ; predict(model, history_df, target_efc)."""
    trained = load_model()
    rows_out, per_cell = [], []
    elapsed = 0.0
    for cell_id, g in df.groupby("cell_id", sort=False):
        g = g.sort_values("point_index")
        efc = g["EFC"].to_numpy(float)
        truth = g["soh_pct"].to_numpy(float)
        X = g[FEATURES].reset_index(drop=True)
        model = deepcopy(trained)
        errs = []
        for o in range(0, len(g), origin_stride):
            t = np.arange(o + target_stride, len(g), target_stride)
            t = t[efc[t] > efc[o]]
            if not t.size:
                continue
            s = perf_counter()
            p = np.asarray(predict(model, X.iloc[: o + 1].copy(), efc[t]), float)
            elapsed += perf_counter() - s
            assert p.shape == t.shape and np.isfinite(p).all()
            e = np.abs(p - truth[t])
            errs.append(e)
            if return_pairs:
                rows_out.append(pd.DataFrame({
                    "cell_id": cell_id, "domain_id": g["domain_id"].iloc[0],
                    "origin_efc": efc[o], "target_efc": efc[t], "horizon": efc[t] - efc[o],
                    "truth": truth[t], "pred": p, "abs_err": e,
                }))
        if errs:
            per_cell.append((cell_id, g["domain_id"].iloc[0], float(np.concatenate(errs).mean())))
    pc = pd.DataFrame(per_cell, columns=["cell_id", "domain_id", "mae"])
    out = {
        "mae_macro": float(pc["mae"].mean()),
        "mae_by_domain": pc.groupby("domain_id")["mae"].mean().round(3).to_dict(),
        "inference_s": round(elapsed, 2),
        "per_cell": pc,
    }
    if return_pairs:
        out["pairs"] = pd.concat(rows_out, ignore_index=True)
    return out


def cell_folds(df, n_splits=5, seed=0):
    """GroupKFold stratifié par domaine : chaque fold contient des cellules de chaque domaine."""
    rng = np.random.default_rng(seed)
    cells = df.groupby("cell_id")["domain_id"].first()
    fold_of = {}
    for _, ids in cells.groupby(cells):
        ids = rng.permutation(ids.index.to_numpy())
        for k, c in enumerate(ids):
            fold_of[c] = k % n_splits
    f = df["cell_id"].map(fold_of)
    return [(df[f != k], df[f == k]) for k in range(n_splits)]


def domain_folds(df):
    """Leave-one-domain-out : généralisation à une famille inédite."""
    return [(df[df.domain_id != d], df[df.domain_id == d], d) for d in df.domain_id.unique()]


# --------------------------------------------------------------- métriques
EOL = 80.0          # seuil de fin de vie conventionnel (% de SoH)
OPTIMISTIC_TOL = 2.0  # surestimation jugée dangereuse au-delà de 2 points


def load_preds(name, proto):
    files = sorted(glob.glob(str(PREDICTIONS / f"{name}__{proto}_*.parquet")))
    P = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    P["cell_id"] = P.cell_id.astype(str); P["domain_id"] = P.domain_id.astype(str)
    return P.sort_values(["cell_id", "origin_efc", "target_efc"]).reset_index(drop=True)


def rul_errors(P):
    """Erreur sur l'EFC de passage sous 80 % de SoH, par origine.
    Origines retenues : SoH réel encore ≥ 80 % à la première cible ET passage réel sous 80 % observé.
    Si la prédiction ne passe jamais sous 80 %, on prend le dernier EFC évalué (censure, donc optimiste)."""
    out = []
    for (cid, o), g in P.groupby(["cell_id", "origin_efc"], sort=False):
        t, y, p = g.target_efc.to_numpy(), g.truth.to_numpy(), g.pred.to_numpy()
        if y[0] < EOL or not (y < EOL).any():
            continue
        true_x = t[np.argmax(y < EOL)]
        pred_x = t[np.argmax(p < EOL)] if (p < EOL).any() else t[-1]
        out.append((cid, o, pred_x - true_x))
    return pd.DataFrame(out, columns=["cell_id", "origin_efc", "rul_err"])


def summarize(P, with_rul=True):
    e = P.pred - P.truth
    d = P.assign(err=e, abs=e.abs(), sq=e ** 2, opt=(e > OPTIMISTIC_TOL))
    per = d.groupby("cell_id").agg(dom=("domain_id", "first"), mae=("abs", "mean"), bias=("err", "mean"),
                                   mse=("sq", "mean"), p90=("abs", lambda s: s.quantile(.9)), opt=("opt", "mean"))
    per["rmse"] = np.sqrt(per.mse)
    res = {"MAE": per.mae.mean(), "Biais": per.bias.mean(), "RMSE": per.rmse.mean(),
           "P90 |erreur|": per.p90.mean(), "% surestimation > 2 pts": 100 * per.opt.mean()}
    if with_rul:
        r = rul_errors(P)
        if len(r):
            rc = r.groupby("cell_id").rul_err.agg(lambda s: s.abs().mean()).mean()
            rb = r.groupby("cell_id").rul_err.mean().mean()
            res.update({"Erreur RUL80 (EFC)": rc, "Biais RUL80 (EFC)": rb, "cellules RUL": r.cell_id.nunique()})
    return res, per


def ensemble(names, proto):
    """Moyenne simple des prédictions de plusieurs modèles (mêmes paires origine-cible)."""
    base = None
    for n in names:
        P = load_preds(n, proto)
        if base is None:
            base = P.rename(columns={"pred": n})
        else:
            assert len(P) == len(base) and np.allclose(P.target_efc, base.target_efc)
            base[n] = P.pred.to_numpy()
    base["pred"] = base[list(names)].mean(1)
    return base.drop(columns=list(names))


# --------------------------------------------------------------- lancement d'un modèle
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)




def lancer(nom, fabrique, df=None):
    """fabrique(train) doit renvoyer (modèle entraîné, fonction predict(modèle, historique, efc_cibles))."""
    df = load_train() if df is None else df
    tests = [("cv", k, tr, va) for k, (tr, va) in enumerate(cell_folds(df))]
    tests += [("lodo", d, tr, va) for tr, va, d in domain_folds(df)]
    PREDICTIONS.mkdir(parents=True, exist_ok=True)

    tracker = None
    if OfflineEmissionsTracker:
        tracker = OfflineEmissionsTracker(country_iso_code="FRA", log_level="error", save_to_file=False,
                                          tracking_mode="process", measure_power_secs=5)
        tracker.start()

    fit_s = inf_s = 0.0
    scores = {"cv": [], "lodo": []}
    for test, k, tr, va in tests:
        t = time.perf_counter()
        modele, predict = fabrique(tr)
        fit_s += time.perf_counter() - t
        out = evaluate(lambda: modele, predict, va, return_pairs=True)
        inf_s += out["inference_s"]
        P = out["pairs"][["cell_id", "domain_id", "origin_efc", "target_efc", "truth", "pred"]].copy()
        for c in ["origin_efc", "target_efc", "truth", "pred"]:
            P[c] = P[c].astype("float32")
        P.to_parquet(PREDICTIONS / f"{nom}__{test}_{k}.parquet")
        scores[test].append(out["mae_macro"])
        print(f"{nom:18s} {test:4s} {str(k)[:24]:24s} MAE = {out['mae_macro']:.3f}", flush=True)

    couts = {"entrainement_s": round(fit_s, 1), "prediction_s": round(inf_s, 1)}
    if tracker:
        tracker.stop()
        couts["energie_Wh"] = round(tracker._total_energy.kWh * 1000, 3)
    (PREDICTIONS / f"{nom}__couts.json").write_text(json.dumps(couts, indent=1))
    print(f"\n{nom} : MAE moyenne cellules jamais vues = {np.mean(scores['cv']):.2f}, "
          f"famille jamais vue = {np.mean(scores['lodo']):.2f} | {couts}")
    return scores, couts
