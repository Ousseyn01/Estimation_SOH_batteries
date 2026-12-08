"""Données : chemins, chargement, familles, intervalles entre check-ups et deux références simples."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("SOH_DATA", ROOT / "data"))
MODELS_DIR = ROOT / "models"
PREDICTIONS = ROOT / "data" / "predictions"   # prédictions de chaque modèle (générées, non versionnées)
IMAGES = ROOT / "images"

# 27 variables d'usage fournies pour chaque ligne (une ligne ≈ un cycle équivalent)
FEATURES = ["EFC", "age_days", "v_mean", "v_std", "i_mean", "i_std", "i_rms", "t_mean", "t_min", "t_max", "t_delta",
            "soc_mean", "soc_std", "soc_delta", "rest_fraction", "charge_Ah", "discharge_Ah", "max_rest_hours",
            "duration_hours", "delta_EFC", "high_soc_hours_cumulative", "hot_hours_cumulative",
            "cold_hours_cumulative", "high_c_rate_hours_cumulative", "has_cu", "soh_last_cu", "EFC_last_cu"]

# trois familles de cellules (identifiants anonymisés dans les données)
FAMILLES = {"domain_b346a28175ee4f3c": "F1", "domain_e3047dfb4ba7ddb3": "F2", "domain_d18bae7879e18ee9": "F3"}


def load_train():
    df = pd.read_parquet(DATA_DIR / "train.parquet")
    return df.sort_values(["cell_id", "point_index"]).reset_index(drop=True)


# --------------------------------------------------------------- intervalles entre deux check-ups
COND=["v_mean","v_std","i_mean","i_std","i_rms","t_mean","t_min","t_max","t_delta","soc_mean","soc_std","soc_delta",
      "rest_fraction","charge_Ah","discharge_Ah","max_rest_hours","duration_hours","delta_EFC"]
CUM=["high_soc_hours_cumulative","hot_hours_cumulative","cold_hours_cumulative","high_c_rate_hours_cumulative"]

def cu_intervals(df):
    """Une ligne par intervalle entre deux CU successifs : taux local de perte de SoH + conditions moyennes."""
    out=[]
    for cid,c in df.groupby("cell_id",sort=False):
        cu=c.drop_duplicates("EFC_last_cu")[["EFC_last_cu","soh_last_cu"]].dropna().to_numpy()
        for (e0,s0),(e1,s1) in zip(cu[:-1],cu[1:]):
            if e1-e0<2: continue
            seg=c[(c.EFC>e0)&(c.EFC<=e1)]
            if len(seg)<2: continue
            r={"cell_id":cid,"domain_id":c.domain_id.iloc[0],"efc0":e0,"soh0":s0,"d_efc":e1-e0,
               "rate":(s0-s1)/(e1-e0)*100,"age0":seg.age_days.iloc[0],
               "days_per_efc":(seg.age_days.iloc[-1]-seg.age_days.iloc[0])/max(e1-e0,1e-6)}
            r.update(seg[COND].mean().to_dict())
            h=(seg.age_days.iloc[-1]-seg.age_days.iloc[0])*24+1e-6
            for k in CUM: r[k.replace("_hours_cumulative","_frac")]=(seg[k].iloc[-1]-seg[k].iloc[0])/h
            out.append(r)
    return pd.DataFrame(out)


# --------------------------------------------------------------- références simples
def fit_mean_rate(train):
    rates=[]
    for _,c in train.groupby("cell_id"):
        dx=np.diff(c.EFC.to_numpy()); dy=np.diff(c.soh_pct.to_numpy()); v=dx>0
        rates.append(np.mean(-dy[v]/dx[v]))
    return float(np.mean(rates))

def predict_mean_rate(rate, h, target):
    o=h.iloc[-1]
    a,e=(o.soh_last_cu,o.EFC_last_cu) if o.has_cu else (100.0,0.0)
    return a-rate*(np.asarray(target)-e)

def predict_cu_slope(rate_default, h, target, k=3):
    """Pente entre les k derniers CU (persistance), repli sur le taux moyen."""
    o=h.iloc[-1]; a,e=o.soh_last_cu,o.EFC_last_cu
    cu=h.drop_duplicates("EFC_last_cu")[["EFC_last_cu","soh_last_cu"]].dropna().tail(k)
    r=rate_default
    if len(cu)>=2 and np.ptp(cu.EFC_last_cu)>5:
        r=max(-np.polyfit(cu.EFC_last_cu,cu.soh_last_cu,1)[0],0.0)
    return np.clip(a-r*(np.asarray(target)-e),0,a)
