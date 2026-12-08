"""Variables d'entrée, calculées uniquement à partir de l'historique causal (jusqu'à l'origine)."""
import numpy as np
import pandas as pd

WINDOW = 48  # lignes récentes utilisées pour décrire les conditions d'usage
COND = ["v_std", "soc_mean", "t_mean", "rest_fraction", "i_rms", "high_soc_frac", "cold_frac", "log_days_per_efc"]
FEATS = ["log_h_cu", "h_cu", "h_origin", "log_efc_cu", "soh_cu", "since_cu", "slope_recent", "slope_prev",
         "slope_ratio", "slope_global", "n_cu", *COND]


def cu_points(hist: pd.DataFrame) -> np.ndarray:
    """Check-ups connus : tableau (EFC, SoH) sans doublons."""
    cu = hist[["EFC_last_cu", "soh_last_cu"]].dropna().drop_duplicates("EFC_last_cu")
    return cu.to_numpy(float)


def conditions(seg: pd.DataFrame) -> dict:
    """Conditions d'usage moyennes sur un segment de lignes consécutives."""
    d = {c: float(seg[c].mean()) for c in ["v_std", "soc_mean", "t_mean", "rest_fraction", "i_rms"]}
    a, e = seg["age_days"].to_numpy(float), seg["EFC"].to_numpy(float)
    hours = (a[-1] - a[0]) * 24
    for col, name in [("high_soc_hours_cumulative", "high_soc_frac"), ("cold_hours_cumulative", "cold_frac")]:
        c = seg[col].to_numpy(float)
        d[name] = (c[-1] - c[0]) / hours if hours > 1 else c[-1] / max(a[-1] * 24, 1.0)
    dpe = (a[-1] - a[0]) / (e[-1] - e[0]) if e[-1] - e[0] > 0.5 else a[-1] / max(e[-1], 1.0)
    d["log_days_per_efc"] = float(np.log(max(dpe, 1e-3)))
    return d


def _slope(pts):
    """Perte de SoH en points / 100 EFC, par régression sur des check-ups."""
    if len(pts) >= 2 and pts[-1, 0] - pts[0, 0] > 5:
        return max(-np.polyfit(pts[:, 0], pts[:, 1], 1)[0] * 100, 0.0)
    return np.nan


def origin_features(hist: pd.DataFrame) -> dict:
    cu = cu_points(hist)
    e_o = float(hist.EFC.iloc[-1])
    e_cu, s_cu = (cu[-1] if len(cu) else (0.0, 100.0))
    s_rec = _slope(cu[-3:])
    s_prev = _slope(cu[-6:-2]) if len(cu) >= 5 else np.nan
    d = dict(log_efc_cu=np.log1p(e_cu), soh_cu=s_cu, since_cu=e_o - e_cu, slope_recent=s_rec, slope_prev=s_prev,
             slope_ratio=s_rec / s_prev if s_prev and s_prev > 1e-3 else np.nan,
             slope_global=(cu[0, 1] - cu[-1, 1]) / max(cu[-1, 0] - cu[0, 0], 1) * 100 if len(cu) >= 2 else np.nan,
             n_cu=len(cu), e_o=e_o, e_cu=e_cu)
    c = conditions(hist.tail(WINDOW))
    d.update({k: c[k] for k in COND})
    return d


def make_rows(of: dict, targets) -> pd.DataFrame:
    t = np.asarray(targets, float)
    X = pd.DataFrame([of] * len(t))
    X["h_cu"] = t - of["e_cu"]
    X["log_h_cu"] = np.log1p(np.maximum(X.h_cu, 0))
    X["h_origin"] = t - of["e_o"]
    return X[FEATS]
