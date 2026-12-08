"""Prévisions du replay (une origine toutes les 8 lignes), calculées une fois et lues depuis un fichier.

scripts/precalculer_replay.py écrit models/replay_cache.npz ; app/app.py le charge au démarrage.
Les prévisions sont stockées en centièmes de point (entiers 16 bits) pour garder un fichier léger.
"""
import numpy as np

from .variables import cu_points

STEP = 8
NAMES = ("LightGBM direct", "GRU (baseline)")


def origins(n):
    return range(0, n - STEP, STEP)


def compute_cell(g, models):
    """Toutes les prévisions brutes d'une cellule (g trié par point_index)."""
    efc = g.EFC.to_numpy()
    lg = models["LightGBM direct"]
    out = {n: [] for n in ("lgbm", "gru", "lo", "hi")}
    k, now, now_lo, now_hi = [], [], [], []
    for o in origins(len(g)):
        tg = np.arange(o + STEP, len(g), STEP)
        hist = g.iloc[: o + 1]
        out["lgbm"].append(lg.predict(hist, efc[tg]))
        out["gru"].append(models["GRU (baseline)"].predict(hist, efc[tg]))
        lo, hi = lg.predict_interval(hist, efc[tg])
        out["lo"].append(lo); out["hi"].append(hi)
        k.append(int((~lg.out_of_domain(hist, efc[tg])).sum()))
        now.append(float(lg.predict(hist, [efc[o]])[0]))
        a, b = lg.predict_interval(hist, [efc[o]])
        now_lo.append(float(a[0])); now_hi.append(float(b[0]))
    pack = {n: np.round(np.concatenate(v) * 100).astype(np.int16) for n, v in out.items()}
    pack.update(k=np.array(k, np.int16), now=np.array(now, np.float32),
                now_lo=np.array(now_lo, np.float32), now_hi=np.array(now_hi, np.float32))
    return pack


def unpack(g, pack):
    """Reconstruit la liste des origines au format utilisé par l'interface."""
    efc, y = g.EFC.to_numpy(), g.soh_pct.to_numpy()
    R, pos = [], 0
    for i, o in enumerate(origins(len(g))):
        tg = np.arange(o + STEP, len(g), STEP)
        sl = slice(pos, pos + len(tg)); pos += len(tg)
        r = dict(o=o, efc_o=efc[o], targets=efc[tg], truth=y[tg], cu=cu_points(g.iloc[: o + 1]))
        r["LightGBM direct"] = pack["lgbm"][sl] / 100.0
        r["GRU (baseline)"] = pack["gru"][sl] / 100.0
        r["lo"], r["hi"] = pack["lo"][sl] / 100.0, pack["hi"][sl] / 100.0
        ood = np.ones(len(tg), bool); ood[: int(pack["k"][i])] = False
        r["ood"] = ood
        r["now"], r["now_lo"], r["now_hi"] = float(pack["now"][i]), float(pack["now_lo"][i]), float(pack["now_hi"][i])
        r["now_true"] = float(y[o])
        for n in NAMES:
            r[f"mae_{n}"] = float(np.abs(r[n] - r["truth"]).mean())
            r[f"bias_{n}"] = float((r[n] - r["truth"]).mean())
        R.append(r)
    return R
