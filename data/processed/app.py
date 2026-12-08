"""
Dashboard Streamlit - Detection d'anomalies contextuelles par series temporelles
Projet Store Sales (Kaggle, Corporacion Favorita)

Utilisation :
    1. Copie ce fichier (et requirements.txt) a la racine de ton projet Quarto,
       a cote du dossier data/processed/ (qui contient les .rds produits par
       01_eda.qmd, 02_baseline_univarie.qmd, 03_passage_a_echelle.qmd et
       04_anomalies.qmd).
    2. pip install -r requirements.txt
    3. streamlit run app.py

Si un fichier .rds est absent, l'onglet correspondant retombe sur les
resultats de reference obtenus lors du run original (clairement annotes),
pour que le dashboard reste demontrable meme sans les donnees completes.
"""

from pathlib import Path

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

try:
    import pyreadr
    HAS_PYREADR = True
except ImportError:
    HAS_PYREADR = False

# ---------------------------------------------------------------------------
# Palette (coherente avec le reste du projet : bleu = bien modelisee / propre,
# orange = problematique / mal modelisee)
# ---------------------------------------------------------------------------
BLUE = "#3B82F6"
ORANGE = "#F97316"
GRAY = "#94A3B8"
GREEN = "#22C55E"

DATA_DIR = Path("data/processed")

st.set_page_config(
    page_title="Detection d'anomalies - Store Sales",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    [data-testid="stMetricValue"] { font-size: 1.8rem; }
    .block-container { padding-top: 2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_rds(name: str):
    if not HAS_PYREADR:
        return None
    path = DATA_DIR / name
    if not path.exists():
        return None
    try:
        return pyreadr.read_r(str(path))[None]
    except Exception:
        return None


monthly = load_rds("monthly.rds")
top_series = load_rds("top_series.rds")
baseline_tableau = load_rds("baseline_tableau.rds")
resultats_echelle = load_rds("resultats_echelle.rds")
resultats_protocole = load_rds("resultats_protocole.rds")
comparaison_groupes = load_rds("comparaison_groupes.rds")

SCENARIO_ORDER = ["controle", "absence", "pic_x1.5", "pic_x2", "pic_x3", "pic_x5"]
SCENARIO_LABELS = {
    "controle": "Controle", "absence": "Absence totale",
    "pic_x1.5": "Pic +50%", "pic_x2": "Pic +100%",
    "pic_x3": "Pic +200%", "pic_x5": "Pic +400%",
}

# Donnees de reference reelles (run original, data/processed/*.rds non fournis
# ici) - utilisees uniquement en fallback, jamais inventees.
REF_TOP10 = pd.DataFrame({
    "store_nbr": [44, 45, 47, 46, 44, 3, 48, 45, 3, 49],
    "family": ["GROCERY I", "GROCERY I", "GROCERY I", "GROCERY I", "BEVERAGES",
               "GROCERY I", "GROCERY I", "BEVERAGES", "BEVERAGES", "GROCERY I"],
    "total": [16243003, 16185070, 15362355, 14201831, 13281406,
              12855278, 12703174, 11239451, 11233412, 10972850],
    "n_nonzero": [55] * 10,
})
REF_BASELINE = pd.DataFrame({
    "serie": ["44_GROCERY I", "44_BEVERAGES", "3_BEVERAGES", "44_DAIRY"],
    "modele": ["SARIMA(0,0,0)(1,1,0)[12]", "ARIMA(5,1,0)", "ARIMA(5,1,0)",
               "SARIMA(0,1,0)(1,0,0)[12]"],
    "p_value_ljung_box": [0.215, 0.341, 0.372, 0.435],
    "AIC": [1004, 1321, 1302, 1100],
    "BIC": [1009, 1332, 1314, 1104],
})
REF_FAMILIES = pd.DataFrame({
    "family": ["CELEBRATION", "PRODUCE", "LINGERIE", "LADIESWEAR", "BEAUTY",
               "BEVERAGES", "HOME CARE", "PET SUPPLIES",
               "PLAYERS AND ELECTRONICS", "GROCERY I"],
    "n": [11, 5, 4, 1, 1, 1, 1, 1, 1, 1],
})
REF_N_TOTAL, REF_TAUX_BLANCS, REF_TAUX_SAISON = 100, 0.73, 0.36
REF_COMPARAISON = pd.DataFrame({
    "scenario": SCENARIO_ORDER * 2,
    "groupe_label": ["Bien modelisees"] * 6 + ["Mal modelisees"] * 6,
    "taux_detection": [0.021, 1.0, 0.958, 1.0, 1.0, 1.0,
                        0.042, 1.0, 0.271, 0.896, 1.0, 1.0],
})


def order_scenarios(df: pd.DataFrame, col: str = "scenario") -> pd.DataFrame:
    df = df.copy()
    present = [s for s in SCENARIO_ORDER if s in df[col].unique()]
    sort_key = pd.Categorical(df[col], categories=present, ordered=True)
    df = df.assign(_sort_key=sort_key).sort_values("_sort_key").drop(columns="_sort_key")
    df[col] = df[col].map(SCENARIO_LABELS).fillna(df[col])
    return df


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("A propos")
    st.markdown(
        "Projet exploratoire de detection d'anomalies contextuelles par "
        "modelisation SARIMA, sur le dataset Kaggle *Store Sales* "
        "(Corporacion Favorita)."
    )
    st.markdown("**Stack**: R, Quarto, `forecast`, `urca`, `tseries`")
    st.divider()
    st.caption("Statut des donnees")
    status = {
        "monthly.rds": monthly is not None,
        "top_series.rds": top_series is not None,
        "baseline_tableau.rds": baseline_tableau is not None,
        "resultats_echelle.rds": resultats_echelle is not None,
        "comparaison_groupes.rds": comparaison_groupes is not None,
    }
    for name, ok in status.items():
        st.markdown(f"{'🟢' if ok else '⚪'} `{name}`")
    if not any(status.values()):
        st.caption(
            "Aucun fichier trouve dans `data/processed/` : le dashboard "
            "affiche les resultats de reference du run original."
        )

# ---------------------------------------------------------------------------
# En-tete + resume executif
# ---------------------------------------------------------------------------
st.title("Detection d'anomalies contextuelles par series temporelles")
st.caption(
    "Store Sales - Time Series Forecasting (Kaggle, Corporacion Favorita) "
    "- modelisation SARIMA par serie + intervalle de prevision a 95%"
)

if comparaison_groupes is not None:
    _comp_kpi = (
        comparaison_groupes.groupby(["groupe", "scenario"])["detecte"].mean().reset_index()
    )
    _pic50 = _comp_kpi[_comp_kpi.scenario == "pic_x1.5"]
    _bien = _pic50[_pic50.groupe == "series_propres"]["detecte"]
    _mal = _pic50[_pic50.groupe == "series_problematiques"]["detecte"]
    kpi_bien = float(_bien.iloc[0]) if len(_bien) else 0.958
    kpi_mal = float(_mal.iloc[0]) if len(_mal) else 0.271
else:
    kpi_bien, kpi_mal = 0.958, 0.271

n_total_kpi = len(resultats_echelle) if resultats_echelle is not None else REF_N_TOTAL
taux_blancs_kpi = (
    resultats_echelle["residus_blancs"].mean() if resultats_echelle is not None else REF_TAUX_BLANCS
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Series testees (Phase 3)", n_total_kpi)
k2.metric("Residus blancs", f"{taux_blancs_kpi:.0%}")
k3.metric("Detection pic +50% (bien mod.)", f"{kpi_bien:.0%}")
k4.metric(
    "Detection pic +50% (mal mod.)", f"{kpi_mal:.0%}",
    delta=f"{(kpi_mal - kpi_bien):+.0%}", delta_color="inverse",
)
st.info(
    f"**Resultat cle** : sur une anomalie moderee (pic +50%), le taux de detection "
    f"chute de **{kpi_bien:.1%} a {kpi_mal:.1%}** entre une serie bien et mal modelisee. "
    "La fiabilite de la detection depend directement de la qualite de la modelisation "
    "univariee sous-jacente -> voir l'onglet **4. Detection d'anomalies**."
)

tab1, tab2, tab3, tab4 = st.tabs(
    ["1. EDA", "2. Baseline", "3. Passage a l'echelle", "4. Detection d'anomalies"]
)

# ---------------------------------------------------------------------------
# Onglet 1 - EDA
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Exploration des series mensuelles")

    if monthly is not None:
        n_series = monthly.groupby(["store_nbr", "family"]).ngroups
        st.metric("Series disponibles (magasin x famille)", n_series)

        c1, c2 = st.columns(2)
        stores = sorted(monthly["store_nbr"].unique())
        families = sorted(monthly["family"].unique())
        store_sel = c1.selectbox("Magasin", stores)
        family_sel = c2.selectbox("Famille de produits", families)

        serie = (
            monthly[(monthly.store_nbr == store_sel) & (monthly.family == family_sel)]
            .sort_values("month")
        )
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=serie["month"], y=serie["sales"],
                mode="lines", line=dict(width=2, color=BLUE),
                hovertemplate="%{x|%b %Y}: %{y:,.0f}<extra></extra>",
            )
        )
        fig.update_layout(
            title=f"Ventes mensuelles - Magasin {store_sel} / {family_sel}",
            height=350, margin=dict(l=10, r=10, t=40, b=10),
            showlegend=False, hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)
        top10 = top_series.head(10) if top_series is not None else REF_TOP10
        data_source_note = None
    else:
        st.warning(
            "`data/processed/monthly.rds` introuvable - chronogramme non disponible. "
            "Le top 10 ci-dessous reste le vrai resultat du run original."
        )
        top10 = REF_TOP10
        data_source_note = "donnees de reference (run original)"

    st.subheader("Top 10 des series par volume total (2013-2017)")
    top10 = top10.copy()
    top10["serie"] = top10["store_nbr"].astype(str) + " - " + top10["family"]
    top10 = top10.sort_values("total", ascending=True)
    is_grocery = top10["family"].str.contains("GROCERY")
    fig_top10 = go.Figure()
    fig_top10.add_trace(go.Bar(
        x=top10["total"], y=top10["serie"], orientation="h",
        marker_color=np.where(is_grocery, BLUE, ORANGE),
        text=[f"{v/1e6:.1f}M" for v in top10["total"]], textposition="outside",
        hovertemplate="%{y}: %{x:,.0f} unites<extra></extra>",
    ))
    n_grocery = int(is_grocery.sum())
    fig_top10.update_layout(
        title=f"{n_grocery}/10 series appartiennent a GROCERY I"
        + (f" ({data_source_note})" if data_source_note else ""),
        height=380, margin=dict(l=10, r=40, t=40, b=10),
        xaxis_title="Ventes totales (unites)", yaxis_title=None,
    )
    st.plotly_chart(fig_top10, use_container_width=True)

# ---------------------------------------------------------------------------
# Onglet 2 - Baseline
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Modeles baseline valides (4 series de reference)")
    st.markdown(
        "Identification ACF/PACF, test de racine unitaire (ADF), ajustement "
        "`auto.arima` en recherche exhaustive, validation des residus par test "
        "de Ljung-Box (p-value > 0.05 = residus blancs)."
    )
    if baseline_tableau is not None:
        st.dataframe(baseline_tableau, use_container_width=True, hide_index=True)
        all_white = baseline_tableau.get(
            "residus_blancs", pd.Series([True])
        ).all()
    else:
        st.caption("`data/processed/baseline_tableau.rds` introuvable - resultats de reference ci-dessous.")
        st.dataframe(
            REF_BASELINE.style.format({
                "p_value_ljung_box": "{:.3f}", "AIC": "{:.0f}", "BIC": "{:.0f}",
            }),
            use_container_width=True, hide_index=True,
        )
        all_white = True
    if all_white:
        st.success(
            "Les 4 series retiennent des residus blancs (p-value du test de "
            "Ljung-Box largement superieure a 0,05)."
        )

# ---------------------------------------------------------------------------
# Onglet 3 - Passage a l'echelle
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Passage a l'echelle (echantillon de 100 series)")

    if resultats_echelle is not None:
        n_total = len(resultats_echelle)
        taux_blancs = resultats_echelle["residus_blancs"].mean()
        n_elements = resultats_echelle["modele"].str.count(",") + 1
        taux_saison = (n_elements == 7).mean()
        problematiques = (
            resultats_echelle[~resultats_echelle["residus_blancs"]]["family"]
            .value_counts().reset_index()
        )
        problematiques.columns = ["family", "n"]
        source_note = ""
    else:
        st.caption("`data/processed/resultats_echelle.rds` introuvable - resultats de reference ci-dessous.")
        n_total, taux_blancs, taux_saison = REF_N_TOTAL, REF_TAUX_BLANCS, REF_TAUX_SAISON
        problematiques = REF_FAMILIES
        source_note = " (reference)"

    c1, c2, c3 = st.columns(3)
    c1.metric("Series testees", n_total)
    c2.metric("Residus blancs", f"{taux_blancs:.0%}")
    c3.metric("Composante saisonniere", f"{taux_saison:.0%}")

    n_problematiques = int(problematiques["n"].sum())
    top_family = problematiques.sort_values("n", ascending=False).iloc[0]
    st.markdown(
        f"**Familles les plus difficiles a modeliser**{source_note} -- "
        f"{top_family['family']} concentre {int(top_family['n'])} des "
        f"{n_problematiques} series a residus non blancs "
        f"({top_family['n'] / n_problematiques:.0%})."
    )

    problematiques_sorted = problematiques.sort_values("n", ascending=True)
    is_top = problematiques_sorted["family"] == top_family["family"]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=problematiques_sorted["n"], y=problematiques_sorted["family"], orientation="h",
        marker_color=np.where(is_top, ORANGE, GRAY),
        text=problematiques_sorted["n"], textposition="outside",
        hovertemplate="%{y}: %{x} serie(s)<extra></extra>",
    ))
    fig.update_layout(
        height=380, margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Nombre de series avec residus non blancs", yaxis_title=None,
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Ces familles partagent un profil irregulier et episodique (promotions, "
        "evenements ponctuels) plutot qu'un veritable defaut de specification du modele."
    )

# ---------------------------------------------------------------------------
# Onglet 4 - Protocole de detection d'anomalies
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Protocole d'evaluation : injection d'anomalies synthetiques")
    st.markdown(
        "Pour chacun des 12 derniers mois de chaque serie, un modele est reentraine "
        "sur l'historique precedent, puis la vraie valeur (controle), une valeur "
        "amplifiee (pic x1.5 a x5) ou nulle (absence) est testee contre l'intervalle "
        "de prevision a 95%. Un `detecte` = la valeur tombe hors de l'intervalle."
    )

    if comparaison_groupes is not None:
        comp = (
            comparaison_groupes.groupby(["groupe", "scenario"])["detecte"]
            .mean().reset_index().rename(columns={"detecte": "taux_detection"})
        )
        label_map = {"series_propres": "Bien modelisees", "series_problematiques": "Mal modelisees"}
        comp["groupe_label"] = comp["groupe"].map(label_map).fillna(comp["groupe"])
        comp = order_scenarios(comp)
        source_note = ""
    else:
        st.caption("`data/processed/comparaison_groupes.rds` introuvable - resultats de reference ci-dessous.")
        comp = order_scenarios(REF_COMPARAISON)
        source_note = " (reference)"

    fig = px.bar(
        comp, x="scenario", y="taux_detection", color="groupe_label",
        barmode="group",
        color_discrete_map={"Bien modelisees": BLUE, "Mal modelisees": ORANGE},
        text=comp["taux_detection"].map(lambda v: f"{v:.0%}"),
    )
    fig.update_traces(textposition="outside", hovertemplate="%{x}: %{y:.1%}<extra>%{fullData.name}</extra>")
    fig.update_layout(
        title=dict(text=f"Taux de detection par scenario{source_note}", y=0.98, yanchor="top"),
        height=460, margin=dict(l=10, r=10, t=90, b=10),
        yaxis_title="Taux de detection", xaxis_title=None,
        yaxis_tickformat=".0%", yaxis_range=[0, 1.12], legend_title_text=None,
        legend=dict(orientation="h", yanchor="top", y=0.9, xanchor="left", x=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        f"**Lecture** : sur un pic de +50% (anomalie moderee), le taux de detection "
        f"chute de **{kpi_bien:.1%} a {kpi_mal:.1%}** entre une serie bien modelisee et "
        "une serie mal specifiee - la fiabilite de la detection depend directement de "
        "la qualite de la modelisation univariee sous-jacente. Les anomalies plus "
        "marquees (+100% et au-dela, absence totale) restent detectees quasi "
        "systematiquement dans les deux groupes."
    )

    with st.expander("Table detaillee"):
        st.dataframe(
            comp[["groupe_label", "scenario", "taux_detection"]]
            .rename(columns={"groupe_label": "groupe"})
            .style.format({"taux_detection": "{:.1%}"}),
            use_container_width=True, hide_index=True,
        )

st.divider()
st.caption(
    "Projet realise en R/Quarto (forecast, urca, tseries) - dashboard de "
    "restitution en Streamlit/Plotly."
)