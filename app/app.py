"""Interface : prévision de l'état de santé (SoH) de cellules Li-ion.

Lancer depuis la racine du projet :  streamlit run app/app.py
Données : data/train.parquet (ou variable d'environnement SOH_DATA).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import streamlit as st
import streamlit.components.v1 as components
from plotly.offline import get_plotlyjs

from soh.donnees import MODELS_DIR, FAMILLES, load_train
from soh.variables import cu_points
from soh.replay import unpack

st.set_page_config(page_title="SoH batteries Li-ion", layout="wide", page_icon="🔋")

# ---------------------------------------------------------------- palette (lisible sur fond sombre)
BG, PANEL, GRID, TXT, MUTED = "#0B1320", "#111B2A", "#22303F", "#E6EDF3", "#8B98A9"
TRUTH, CU, ORIGIN, EOL = "#F2F4F7", "#FAC775", "#85B7EB", "#F09595"
COLORS = {"LightGBM direct": "#5DCAA5", "GRU (baseline)": "#F0997B"}

st.markdown(f"""<style>
div[data-testid="stMetric"] {{background:{PANEL}; border:1px solid {GRID}; border-radius:10px; padding:10px 14px;}}
div[data-testid="stMetricLabel"] p {{color:{MUTED}; font-size:0.8rem; text-transform:uppercase; letter-spacing:.04em;}}
header[data-testid="stHeader"] {{height:0; min-height:0; background:transparent;}}
div[data-testid="stToolbar"] {{top:.3rem;}}
.block-container {{padding-top:.6rem !important; padding-bottom:0rem;}}
div[data-testid="stSidebarUserContent"] {{padding-top:1rem;}}
h1 {{font-size:1.45rem !important; padding:0 0 .1rem 0 !important; margin-top:0 !important;}}
div[data-testid="stTabs"] button {{padding-top:.2rem; padding-bottom:.2rem;}}
</style>""", unsafe_allow_html=True)


NAMES = {"log_h_cu": "horizon depuis le dernier CU (log)", "h_cu": "horizon depuis le dernier CU",
         "h_origin": "horizon depuis l'origine", "log_efc_cu": "âge au dernier CU (EFC, log)", "soh_cu": "SoH au dernier CU",
         "since_cu": "EFC écoulés depuis le dernier CU", "slope_recent": "pente des 3 derniers CU",
         "slope_prev": "pente des CU précédents", "slope_ratio": "accélération (pente récente / précédente)",
         "slope_global": "pente moyenne depuis le début", "n_cu": "nombre de check-ups",
         "v_std": "profondeur de cycle (v_std)", "soc_mean": "SoC moyen", "t_mean": "température moyenne",
         "rest_fraction": "part de repos", "i_rms": "courant efficace", "high_soc_frac": "temps à SoC élevé",
         "cold_frac": "temps au froid", "log_days_per_efc": "rythme calendaire (jours / EFC, log)"}
BAND = "rgba(93,202,165,0.18)"


def style(fig, height):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PANEL,
                      font=dict(color=TXT, size=12), margin=dict(t=30, l=10, r=10, b=10),
                      legend=dict(orientation="h", y=-0.15, font=dict(color=TXT)))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, color=MUTED)
    return fig


@st.cache_data
def data():
    df = load_train()
    df["famille"] = df.domain_id.map(FAMILLES)
    return df


@st.cache_resource
def fold_models(k):
    lgbm = pickle.load(open(MODELS_DIR / "folds" / f"fold{k}_lgbm.pkl", "rb"))
    return {"LightGBM direct": lgbm}


@st.cache_data
def cell_fold():
    return pd.read_csv(MODELS_DIR / "cell_fold.csv").set_index("cell_id").fold


def crossing(efc, soh, thr):
    below = np.flatnonzero(np.asarray(soh) < thr)
    return float(efc[below[0]]) if len(below) else None


@st.cache_resource(show_spinner="Chargement des prévisions précalculées…")
def replay_cache():
    f = MODELS_DIR / "replay_cache.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return {k: z[k] for k in z.files}        # tout en mémoire une fois pour toutes


@st.cache_data(show_spinner="Calcul des prévisions à chaque origine (toutes les 8 lignes)…", max_entries=200)
def replay_data(cell, fold):
    """Protocole d'évaluation : une origine toutes les 8 lignes, cibles à +8, +16… lignes.
    Lu dans models/replay_cache.npz (python precompute_replay.py) ; sinon calculé en direct."""
    g = df[df.cell_id == cell].sort_values("point_index").reset_index(drop=True)
    cache = replay_cache()
    if cache is not None and f"{cell}__lgbm" in cache:
        pack = {k: cache[f"{cell}__{k}"] for k in ("lgbm", "gru", "lo", "hi", "k", "now", "now_lo", "now_hi")}
    else:
        st.error("models/replay_cache.npz manquant : lancer python scripts/precalculer_replay.py"); st.stop()
    return g, unpack(g, pack)


df = data()
folds = cell_fold()

# ---------------------------------------------------------------- barre latérale
with st.sidebar:
    st.header("Paramètres")
    famille = st.selectbox("Famille de cellules", sorted(df.famille.unique()))
    cells = df[df.famille == famille].groupby("cell_id").EFC.max().sort_values(ascending=False)
    cell = st.selectbox("Cellule", cells.index, format_func=lambda c: f"{c}  ({cells[c]:.0f} EFC)")
    thr = st.slider("Seuil de fin de vie (% SoH)", 50, 95, 80)
    shown = st.multiselect("Modèles", list(COLORS), default=list(COLORS))
    speed = st.select_slider("Vitesse du replay", options=["lente", "normale", "rapide"], value="normale")
    st.caption("Chaque cellule est prédite par des modèles qui ne l'ont **jamais vue** (validation croisée en 5 plis).")
    st.caption("Replay : à chaque origine (toutes les 8 lignes), les modèles ne voient que l'historique jusqu'à l'origine, "
               "exactement comme en conditions réelles.")

st.title("Prévision de l'état de santé de batteries Li-ion")

g, R = replay_data(cell, int(folds[cell]))
tab0, tab1, tab2, tab3 = st.tabs(["▶ Replay (toutes les 8 lignes)", "Prévision à une origine", "Performances", "Conditions d'usage"])

# ---------------------------------------------------------------- REPLAY
def fmt(v, d=0):
    return f"{v:,.{d}f}".replace(",", " ").replace(".", ",")


SHORT = {"LightGBM direct": "LightGBM", "GRU (baseline)": "GRU baseline"}


def kpi_cards(r):
    """Cartes en haut du graphique, recalculées à chaque origine (elles suivent l'animation)."""
    already = g.soh_pct[r["o"]] < thr
    tx = None if already else crossing(r["targets"], r["truth"], thr)
    cards = []
    # 1. SoH estimé aujourd'hui
    if "LightGBM direct" in shown:
        cards.append(("SoH estimé à l'origine", f"{fmt(r['now'], 1)} %",
                      f"réel {fmt(r['now_true'], 1)} %  ·  dernier CU {fmt(r['cu'][-1, 1], 1)} %", COLORS["LightGBM direct"]))
        if r["now_lo"] is not None:
            cards.append(("Incertitude 10–90 %", f"{fmt(r['now_lo'], 1)} – {fmt(r['now_hi'], 1)} %",
                          f"largeur {fmt(r['now_hi'] - r['now_lo'], 1)} pt", COLORS["LightGBM direct"]))
    # 2. fin de vie prédite par modèle
    for n in shown:
        if already:
            cards.append((f"Fin de vie · {SHORT[n]}", "déjà atteinte", f"sous {thr} % à l'origine", COLORS[n])); continue
        cx = crossing(r["targets"], r[n], thr)
        sub = f"dans {fmt(cx - r['efc_o'])} EFC" if cx else "après la fin des données"
        if n == "LightGBM direct" and r["lo"] is not None and cx:
            k = int((~r["ood"]).sum())
            a, b = crossing(r["targets"][:k], r["lo"][:k], thr), crossing(r["targets"][:k], r["hi"][:k], thr)
            if a and b:
                sub += f"  ·  {fmt(a)}–{fmt(b)}"
            elif a:
                sub += f"  ·  ≥ {fmt(a)}"
        cards.append((f"Fin de vie · {SHORT[n]}", f"{fmt(cx)} EFC" if cx else "non atteinte", sub, COLORS[n]))
    # 3. fin de vie réelle
    cards.append(("Fin de vie réelle", "déjà atteinte" if already else (f"{fmt(tx)} EFC" if tx else "non atteinte"),
                  f"seuil {thr} %  ·  origine {fmt(r['efc_o'])} EFC", TRUTH))
    return cards


def annotations(r, n_cards_w=None):
    """Annotations fixes du graphique (les indicateurs sont affichés en cartes HTML au-dessus)."""
    return [dict(x=1.0, y=thr, xref="paper", yref="y", xanchor="right", yanchor="bottom", showarrow=False,
                 text=f"fin de vie {thr} %", font=dict(color=EOL, size=11)),
            dict(x=0, y=0.255, xref="paper", yref="paper", xanchor="left", yanchor="bottom", showarrow=False,
                 text="Erreur moyenne de chaque prévision (MAE, pts)", font=dict(color=MUTED, size=11))]


KPI_CSS = """
<style>
 body{margin:0;background:%(bg)s;font-family:'Source Sans Pro','Segoe UI',Arial,sans-serif}
 #kpis{display:flex;gap:12px;padding:4px 6px 10px 6px}
 .kpi{flex:1;min-width:0;background:%(panel)s;border:1px solid %(grid)s;border-radius:12px;padding:10px 14px 9px 14px;
      position:relative;overflow:hidden;box-shadow:0 1px 3px rgba(0,0,0,.35)}
 .kpi:before{content:'';position:absolute;left:0;top:0;bottom:0;width:4px;background:var(--c)}
 .kpi .lab{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:%(muted)s;white-space:nowrap;
           overflow:hidden;text-overflow:ellipsis}
 .kpi .val{font-size:26px;font-weight:700;color:var(--c);line-height:1.25;margin-top:2px;white-space:nowrap}
 .kpi .sub{font-size:12px;color:%(muted)s;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
</style>"""


def _thin(x, n=90):
    """Garde au plus n points d'une courbe (le premier et le dernier compris) : figure plus légère."""
    x = np.asarray(x)
    if len(x) <= n:
        return np.arange(len(x))
    return np.unique(np.r_[np.linspace(0, len(x) - 1, n).astype(int), len(x) - 1])


def _r2(a):
    return np.round(np.asarray(a, float), 2).tolist()


@st.cache_resource
def plotly_js():
    return get_plotlyjs()


@st.cache_data(show_spinner="Préparation du replay…", max_entries=300)
def replay_figure(cell, fold, thr_, shown_, speed_):
    """Figure animée du replay, construite une fois par réglage puis gardée en mémoire."""
    g_, R_ = replay_data(cell, fold)
    H_FIG, W_FIG, H_KPI = 560, 1180, 96      # hauteurs pensées pour un écran 1080p sans défilement
    ymin = min(g_.soh_pct.min(), min(min(r[n].min() for n in shown_) for r in R_)) - 2
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.76, 0.24], vertical_spacing=0.07)
    r0 = R_[0]
    it = _thin(g_.EFC, 600)
    fig.add_trace(go.Scatter(x=_r2(g_.EFC.to_numpy()[it]), y=_r2(g_.soh_pct.to_numpy()[it]), name="SoH réel (futur, inconnu du modèle)",
                             line=dict(color=TRUTH, width=1, dash="dot"), opacity=0.5), 1, 1)
    fig.add_hline(y=thr_, line=dict(color=EOL, dash="dash", width=1), row=1, col=1)
    for n in shown_:
        fig.add_trace(go.Scatter(x=_r2([r["efc_o"] for r in R_]), y=_r2([r[f"mae_{n}"] for r in R_]), name=f"MAE {n}",
                                 line=dict(color=COLORS[n], width=1.5), showlegend=False), 2, 1)
    n_static = len(fig.data)
    has_band = r0["lo"] is not None

    def dyn(r):
        """Traces qui changent à chaque origine, en dictionnaires simples (bien plus rapide que go.Scatter)."""
        o = r["o"]; ip = _thin(np.arange(o + 1), 120)
        tr = [dict(type="scatter", x=_r2(g_.EFC.to_numpy()[ip]), y=_r2(g_.soh_pct.to_numpy()[ip]), name="SoH réel (passé)",
                   line=dict(color=TRUTH, width=2.5)),
              dict(type="scatter", x=_r2(r["cu"][:, 0]), y=_r2(r["cu"][:, 1]), mode="markers", name="Check-ups connus",
                   marker=dict(color=CU, size=8, line=dict(color=BG, width=1))),
              dict(type="scatter", x=[float(r["efc_o"])] * 2, y=[float(ymin), 101], mode="lines", name="origine",
                   line=dict(color=ORIGIN, width=1.5, dash="dash"), showlegend=False)]
        k = int((~r["ood"]).sum()); t = r["targets"]; ik = _thin(t[:k])
        if has_band:
            tr.append(dict(type="scatter", x=_r2(np.r_[t[:k][ik], t[:k][ik][::-1]]), y=_r2(np.r_[r["hi"][:k][ik], r["lo"][:k][ik][::-1]]),
                           fill="toself", fillcolor=BAND, line=dict(width=0), name="Incertitude 10–90 %", hoverinfo="skip"))
        for n in shown_:
            x, y = (t[:k], r[n][:k]) if n == "LightGBM direct" else (t, r[n])
            ii = _thin(x)
            tr.append(dict(type="scatter", x=_r2(x[ii]), y=_r2(y[ii]), name=f"Prévision {n}", line=dict(color=COLORS[n], width=3)))
        j = max(k - 1, 0); ij = _thin(t[j:])
        tr.append(dict(type="scatter", x=_r2(t[j:][ij]), y=_r2(r["LightGBM direct"][j:][ij]), name="LightGBM hors domaine",
                       line=dict(color=COLORS["LightGBM direct"], width=2, dash="dot"), opacity=0.45,
                       visible=True if "LightGBM direct" in shown_ else "legendonly"))
        for n in shown_:
            tr.append(dict(type="scatter", x=[float(r["efc_o"])], y=[round(r[f"mae_{n}"], 3)], mode="markers", showlegend=False,
                           marker=dict(color=COLORS[n], size=11, line=dict(color=TXT, width=1.5))))
        return tr

    rows_ = [1, 1, 1] + [1] * has_band + [1] * len(shown_) + [1] + [2] * len(shown_)
    for t, row in zip(dyn(r0), rows_):
        fig.add_trace(go.Scatter(t), row, 1)
    idx = list(range(n_static, len(fig.data)))
    dur = {"lente": 450, "normale": 180, "rapide": 60}[speed_]
    fig.update_layout(
        annotations=annotations(r0, W_FIG),
        updatemenus=[dict(type="buttons", direction="left", x=0, y=-0.075, xanchor="left", yanchor="top", bgcolor="#1E2B3C",
                          showactive=False, bordercolor=GRID, font=dict(color=TXT), pad=dict(t=0, r=6),
                          buttons=[dict(label="▶ Lecture", method="animate",
                                        args=[None, dict(frame=dict(duration=dur, redraw=True), fromcurrent=True,
                                                         transition=dict(duration=0))]),
                                   dict(label="⏸ Pause", method="animate",
                                        args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))])])],
        sliders=[dict(active=0, x=0.16, y=-0.03, len=0.84, yanchor="top", pad=dict(t=0, b=0),
                      currentvalue=dict(prefix="origine : ", suffix=" EFC", font=dict(color=MUTED, size=11), offset=6),
                      font=dict(color=MUTED, size=9), bgcolor=GRID, activebgcolor=COLORS["LightGBM direct"],
                      steps=[dict(method="animate", label=f"{r['efc_o']:.0f}",
                                  args=[[str(i)], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
                             for i, r in enumerate(R_)])])
    style(fig, H_FIG)
    fig.update_layout(margin=dict(t=14, b=78, l=62, r=205),
                      font=dict(family="'Source Sans Pro', 'Segoe UI', Arial, sans-serif", color=TXT, size=12),
                      legend=dict(orientation="v", x=1.01, y=1.0, xanchor="left", yanchor="top",
                                  bgcolor="rgba(17,27,42,0.85)", bordercolor=GRID, borderwidth=1, font=dict(size=11)))
    fig.update_yaxes(title_text="SoH (%)", range=[ymin, 101], row=1, col=1)
    fig.update_yaxes(title_text="MAE", row=2, col=1, rangemode="tozero")
    fig.update_xaxes(title_text="EFC (cycles équivalents)", title_standoff=4, row=2, col=1)
    fd = fig.to_dict()
    # frames ajoutées en dictionnaires : pas de validation Plotly, beaucoup plus rapide
    fd["frames"] = [dict(name=str(i), data=dyn(r), traces=idx) for i, r in enumerate(R_)]
    cards = [[list(c) for c in kpi_cards(r)] for r in R_]
    # Affichage direct par plotly.js (embarqué, fonctionne hors ligne) : on évite la re-validation Plotly
    # de centaines d'images côté Python, qui prenait plusieurs secondes à chaque changement de cellule.
    payload = json.dumps(fd, separators=(",", ":"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    css = KPI_CSS % dict(bg=BG, panel=PANEL, grid=GRID, muted=MUTED)
    js = """
var K=%s;
function esc(t){return String(t).replace(/[&<>]/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;'}[c];});}
function render(i){var h='';K[i].forEach(function(c){h+='<div class="kpi" style="--c:'+c[3]+'"><div class="lab">'+esc(c[0])+
 '</div><div class="val">'+esc(c[1])+'</div><div class="sub">'+esc(c[2])+'</div></div>';});
 document.getElementById('kpis').innerHTML=h;}
render(0);
Plotly.newPlot('p',fd.data,fd.layout,{displayModeBar:false,responsive:true}).then(function(gd){
 Plotly.addFrames('p',fd.frames);
 gd.on('plotly_animatingframe',function(e){render(+e.name);});
 gd.on('plotly_sliderchange',function(e){var n=e.step&&e.step.args&&e.step.args[0]&&e.step.args[0][0];if(n!==undefined)render(+n);});
});""" % json.dumps(cards)
    html = (f"<html><head>{css}</head><body><div id='kpis'></div><div id='p' style='height:{H_FIG}px'></div>"
            f"<script>{plotly_js()}</script><script>var fd={payload};{js}</script></body></html>")
    return html, H_FIG + H_KPI


with tab0:
    if not shown:
        st.info("Choisissez au moins un modèle dans la barre latérale.")
    else:
        if R[0]["lo"] is not None:
            ins = np.concatenate([(r["truth"] >= r["lo"]) & (r["truth"] <= r["hi"]) & ~r["ood"] for r in R])
            tot = np.concatenate([~r["ood"] for r in R]).sum()
            st.sidebar.caption(f"Bande d'incertitude LightGBM (10–90 %) : le SoH réel tombe dedans dans "
                               f"**{100 * ins.sum() / max(tot, 1):.0f} %** des cas pour cette cellule (idéal ≈ 80 %).")
        html, h = replay_figure(cell, int(folds[cell]), thr, tuple(shown), speed)
        components.html(html, height=h + 6)

# ---------------------------------------------------------------- une origine
with tab1:
    o_i = st.select_slider("Origine de la prévision (EFC)", options=list(range(len(R))), value=len(R) // 4,
                           format_func=lambda i: f"{R[i]['efc_o']:.0f}")
    r = R[o_i]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Dernier check-up ({r['cu'][-1, 0]:.0f} EFC)", f"{r['cu'][-1, 1]:.1f} %")
    c2.metric("EFC depuis le dernier CU", f"{r['efc_o'] - r['cu'][-1, 0]:.0f}")
    already = g.soh_pct[r["o"]] < thr
    tx = None if already else crossing(r["targets"], r["truth"], thr)
    c3.metric(f"Passage réel sous {thr} %", "déjà atteint" if already else (f"{tx:.0f} EFC" if tx else "non atteint"))
    if "LightGBM direct" in shown and not already:
        px_ = crossing(r["targets"], r["LightGBM direct"], thr)
        c4.metric(f"Passage prédit sous {thr} %", f"{px_:.0f} EFC" if px_ else "non atteint",
                  f"{px_ - tx:+.0f} EFC" if (px_ and tx) else None, delta_color="inverse")
    past = g.iloc[: r["o"] + 1]
    f1 = go.Figure()
    f1.add_trace(go.Scatter(x=past.EFC, y=past.soh_pct, name="SoH réel (passé)", line=dict(color=TRUTH, width=2.5)))
    f1.add_trace(go.Scatter(x=g.EFC[r["o"]:], y=g.soh_pct[r["o"]:], name="SoH réel (futur, inconnu du modèle)",
                            line=dict(color=TRUTH, width=1, dash="dot"), opacity=0.5))
    f1.add_trace(go.Scatter(x=r["cu"][:, 0], y=r["cu"][:, 1], mode="markers", name="Check-ups connus",
                            marker=dict(color=CU, size=8, line=dict(color=BG, width=1))))
    if r["lo"] is not None and "LightGBM direct" in shown:
        k = int((~r["ood"]).sum())
        f1.add_trace(go.Scatter(x=np.r_[r["targets"][:k], r["targets"][:k][::-1]], y=np.r_[r["hi"][:k], r["lo"][:k][::-1]],
                                fill="toself", fillcolor=BAND, line=dict(width=0), name="Bande 10–90 % (LightGBM)"))
    for n in shown:
        f1.add_trace(go.Scatter(x=r["targets"], y=r[n], name=f"Prévision {n}", line=dict(color=COLORS[n], width=3)))
    if r["ood"].any():
        f1.add_vrect(x0=r["targets"][r["ood"]][0], x1=r["targets"][-1], fillcolor="#8B98A9", opacity=0.12, line_width=0,
                     annotation_text="hors domaine d'apprentissage", annotation_position="top left",
                     annotation_font_color=MUTED)
    f1.add_vline(x=r["efc_o"], line=dict(color=ORIGIN, dash="dash"), annotation_text="origine", annotation_font_color=ORIGIN)
    f1.add_hline(y=thr, line=dict(color=EOL, dash="dash"), annotation_text=f"fin de vie {thr} %", annotation_font_color=EOL)
    style(f1, 520).update_layout(xaxis_title="EFC (cycles équivalents)", yaxis_title="SoH (%)",
                                 legend=dict(orientation="h", y=-0.28), margin=dict(b=110))
    st.plotly_chart(f1, width="stretch")
    err = pd.DataFrame({n: {"MAE (pts)": r[f"mae_{n}"], "Biais (prédit − réel)": r[f"bias_{n}"],
                            "Erreur max (pts)": float(np.abs(r[n] - r["truth"]).max())} for n in shown}).T
    st.dataframe(err.round(2), width="stretch")
    st.caption("Biais positif = santé surestimée (côté dangereux). Le SoH « réel » futur est interpolé (PCHIP) entre check-ups. "
               "Zone grisée : horizon plus long que ceux vus à l'entraînement, la prévision LightGBM n'y est plus fiable (elle devient plate).")

    st.subheader("Pourquoi le LightGBM prédit-il cette valeur ?")
    lgm = fold_models(int(folds[cell]))["LightGBM direct"]
    ok_t = r["targets"][~r["ood"]]
    if len(ok_t):
        tsel = st.select_slider("Cible à expliquer (EFC)", options=list(ok_t), value=ok_t[min(len(ok_t) - 1, 12)],
                                format_func=lambda v: f"{v:.0f}  (+{v - r['efc_o']:.0f} EFC)")
        contrib, base = lgm.explain(g.iloc[: r["o"] + 1], [tsel])
        ex = contrib.iloc[0].rename(index=NAMES)
        ex = -ex                                   # effet sur le SoH = − effet sur la perte
        top = ex.reindex(ex.abs().sort_values(ascending=False).index)[:8][::-1]
        f4 = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h",
                              marker_color=[COLORS["LightGBM direct"] if v > 0 else EOL for v in top.values],
                              text=[f"{v:+.2f}" for v in top.values], textposition="outside"))
        style(f4, 360).update_layout(xaxis_title="effet sur le SoH prédit (points)", showlegend=False)
        st.plotly_chart(f4, width="stretch")
        soh_cu = r["cu"][-1, 1]
        st.caption(f"Lecture : partant du dernier check-up ({soh_cu:.1f} %), le modèle part d'une perte moyenne de "
                   f"{base[0]:.2f} pt ; chaque barre ajoute ou retire des points de SoH. Vert = la variable fait prédire "
                   f"une meilleure santé, rouge = une santé plus faible. Valeurs SHAP calculées par LightGBM (TreeSHAP).")

# ---------------------------------------------------------------- performances
with tab2:
    st.subheader("Comparaison des modèles (même protocole pour tous)")
    mf = Path(__file__).with_name("metriques_modeles.csv")
    if mf.exists():
        m = pd.read_csv(mf)
        COUL4 = {"GRU (baseline)": "#F0997B", "ElasticNet": "#AFA9EC", "Sparse GPR": "#85B7EB", "LightGBM": "#5DCAA5"}
        ordre = list(COUL4)
        f2 = go.Figure()
        for test, op in [("cellules jamais vues", 1.0), ("famille jamais vue", 0.45)]:
            d = m[m.test == test].set_index("modèle").reindex(ordre)
            f2.add_bar(x=[f"{n}<br><sub>{a}</sub>" for n, a in zip(ordre, d.approche)], y=d.MAE, name=test,
                       marker_color=[COUL4[n] for n in ordre], opacity=op,
                       text=[f"{v:.2f}" for v in d.MAE], textposition="outside")
        style(f2, 380).update_layout(barmode="group", yaxis_title="MAE (points de SoH)",
                                     legend=dict(orientation="h", y=1.08, x=0))
        st.plotly_chart(f2, width="stretch")
        st.caption("Barres pleines : cellules jamais vues · barres claires : famille jamais vue. "
                   "Le LightGBM (approche directe ancrée) est le meilleur sur les deux tests : c'est le modèle utilisé ici.")
        cols_ = ["approche", "MAE", "Biais", "RMSE", "% surestimation > 2 pts", "Erreur RUL80 (EFC)"]
        st.dataframe(m.set_index(["test", "modèle"])[cols_].round(2), width="stretch")
        st.caption("Cellules jamais vues : validation croisée en 5 plis. Famille jamais vue : une famille entière retirée "
                   "de l'entraînement (moyenne des 3 familles). Biais > 0 = santé surestimée. RUL80 = erreur (EFC) sur le "
                   "passage sous 80 % de SoH. Détails : notebooks/03_modelisation.ipynb.")

# ---------------------------------------------------------------- conditions d'usage
with tab3:
    st.subheader(f"Conditions d'usage de la cellule {cell}")
    var = st.multiselect("Variables", ["t_mean", "soc_mean", "v_std", "i_rms", "rest_fraction"], default=["t_mean", "soc_mean"])
    for v in var:
        f3 = go.Figure(go.Scatter(x=g.EFC, y=g[v], line=dict(color=ORIGIN, width=1.5)))
        style(f3, 220).update_layout(xaxis_title="EFC", yaxis_title=v, showlegend=False)
        st.plotly_chart(f3, width="stretch")
