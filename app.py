"""
Application Dash du projet de score de crédit.

Lancement (depuis le dossier du projet, environnement conda « scoring ») :
    python app.py
puis ouvrir http://127.0.0.1:8050 dans le navigateur.

Onglet 1 : simuler une demande de prêt et voir le score, la probabilité de défaut
           et les points obtenus pour chaque caractéristique.
Onglet 2 : performance du score sur 2015 et suivi de la population (PSI).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
from dash import Dash, Input, Output, dash_table, dcc, html

from scoring import appliquer_classes, calculer_score, charger_grille, preparer_variables, psi

grille = charger_grille()

# Noms lisibles des variables de la grille
LIBELLES = {
    "fico_range_low": "Score FICO",
    "annual_inc": "Revenu annuel ($)",
    "dti": "Taux d'endettement, hors prêt (%)",
    "ratio_pret_revenu": "Montant demandé / revenu",
    "inq_last_6mths": "Demandes de crédit (6 derniers mois)",
    "purpose": "Motif du prêt",
    "home_ownership": "Logement",
    "mort_acc": "Nombre de crédits immobiliers",
    "revol_util": "Utilisation du crédit renouvelable (%)",
}

# ---------------------------------------------------------------------------
# Données pour l'onglet 2 (calculées une fois au lancement)
# ---------------------------------------------------------------------------
prets = preparer_variables(pd.read_parquet("data/prets_modelisation.parquet"))
prets = prets.join(calculer_score(prets, grille)[["score", "pd"]])

test = prets[prets["annee"] == 2015].copy()
test["tranche"] = pd.qcut(test["score"], 10, labels=[f"T{i}" for i in range(1, 11)])
par_tranche = (test.groupby("tranche", observed=True)
               .agg(defaut_observe=("defaut", "mean"), pd_predite=("pd", "mean")).reset_index())
par_tranche[["defaut_observe", "pd_predite"]] *= 100
fig_tranches = px.bar(
    par_tranche.melt(id_vars="tranche", var_name="mesure", value_name="pct"),
    x="tranche", y="pct", color="mesure", barmode="group",
    labels={"tranche": "Tranche de score (T1 = plus risqué)", "pct": "%", "mesure": ""},
    title="Prêts 2015 : taux de défaut observé et PD prédite par tranche de score")

# PSI trimestriel, si le fichier de suivi (notebook 06) existe
fig_psi = None
if Path("data/prets_suivi.parquet").exists():
    suivi = preparer_variables(pd.read_parquet("data/prets_suivi.parquet"))
    tous = pd.concat([prets, suivi.join(calculer_score(suivi, grille)[["score", "pd"]])], ignore_index=True)
    date = pd.to_datetime(tous["issue_d"], format="%b-%Y")
    tous["trimestre"] = date.dt.year.astype(str) + "-T" + date.dt.quarter.astype(str)
    reference = tous[tous["annee"] <= 2014]["score"]
    bornes = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))
    bornes[0], bornes[-1] = -np.inf, np.inf
    rep = lambda s: pd.cut(s, bornes).value_counts(normalize=True, sort=False).values
    trimestres = sorted(tous.loc[tous["annee"] >= 2015, "trimestre"].unique())
    psi_trim = pd.DataFrame({"trimestre": trimestres,
                             "PSI": [psi(rep(reference), rep(tous.loc[tous["trimestre"] == t, "score"]))
                                     for t in trimestres]})
    fig_psi = px.line(psi_trim, x="trimestre", y="PSI", markers=True,
                      title="Stabilité de la population (PSI du score, référence 2012-2014)")
    fig_psi.add_hline(y=0.10, line_dash="dash", line_color="orange", annotation_text="à surveiller")
    fig_psi.add_hline(y=0.25, line_dash="dash", line_color="red", annotation_text="à revoir")

# ---------------------------------------------------------------------------
# Mise en page
# ---------------------------------------------------------------------------
def champ(libelle, composant):
    return html.Div([html.Label(libelle, style={"fontWeight": "bold"}), composant],
                    style={"marginBottom": "12px"})

motifs = sorted(set(grille["regles"]["purpose"].keys()))
formulaire = html.Div([
    champ("Score FICO", dcc.Slider(id="fico", min=660, max=850, step=5, value=700,
                                   marks={v: str(v) for v in range(660, 851, 30)})),
    champ("Revenu annuel ($)", dcc.Input(id="revenu", type="number", value=60000, step=1000)),
    champ("Montant demandé ($)", dcc.Input(id="montant", type="number", value=12000, step=500)),
    champ("Taux d'endettement hors prêt (dti, %)", dcc.Input(id="dti", type="number", value=18, step=0.5)),
    champ("Demandes de crédit sur les 6 derniers mois", dcc.Input(id="inq", type="number", value=0, min=0, step=1)),
    champ("Nombre de crédits immobiliers", dcc.Input(id="mort", type="number", value=1, min=0, step=1)),
    champ("Utilisation du crédit renouvelable (%)", dcc.Input(id="revol", type="number", value=50, min=0, step=1)),
    champ("Motif du prêt", dcc.Dropdown(id="motif", options=motifs, value="debt_consolidation", clearable=False)),
    champ("Logement", dcc.Dropdown(id="logement", options=["MORTGAGE", "OWN", "RENT"], value="RENT", clearable=False)),
], style={"width": "38%", "display": "inline-block", "verticalAlign": "top", "padding": "10px"})

resultat = html.Div([
    html.H2(id="score"),
    html.H4(id="pd"),
    dcc.Graph(id="graphe_points"),
    dash_table.DataTable(id="table_points", style_cell={"textAlign": "left"}),
], style={"width": "58%", "display": "inline-block", "padding": "10px"})

app = Dash(__name__)
app.title = "Score de crédit – Lending Club"
app.layout = html.Div([
    html.H1("Score de crédit – Lending Club"),
    dcc.Tabs([
        dcc.Tab(label="Simuler une demande", children=[formulaire, resultat]),
        dcc.Tab(label="Performance et suivi", children=[
            html.P(f"Gini de la grille sur 2015 : {grille['performances_test_2015']['gini']:.3f} "
                   f"(KS : {grille['performances_test_2015']['ks']:.3f})"),
            dcc.Graph(figure=fig_tranches),
            dcc.Graph(figure=fig_psi) if fig_psi is not None
            else html.P("Lancer le notebook 06 pour créer data/prets_suivi.parquet et afficher le PSI."),
        ]),
    ]),
], style={"fontFamily": "sans-serif", "margin": "20px"})


@app.callback(
    Output("score", "children"), Output("pd", "children"),
    Output("graphe_points", "figure"), Output("table_points", "data"),
    Input("fico", "value"), Input("revenu", "value"), Input("montant", "value"),
    Input("dti", "value"), Input("inq", "value"), Input("mort", "value"),
    Input("revol", "value"), Input("motif", "value"), Input("logement", "value"),
)
def scorer(fico, revenu, montant, dti, inq, mort, revol, motif, logement):
    # Une ligne de données au même format que les données d'origine
    demande = pd.DataFrame([{
        "fico_range_low": fico, "annual_inc": revenu, "loan_amnt": montant, "dti": dti,
        "inq_last_6mths": inq, "mort_acc": mort, "revol_util": revol,
        "purpose": motif, "home_ownership": logement,
    }])
    revenu_valide = demande["annual_inc"].where(demande["annual_inc"] > 0)
    demande["ratio_pret_revenu"] = demande["loan_amnt"] / revenu_valide

    res = calculer_score(demande, grille).iloc[0]

    # Détail des points par caractéristique
    lignes = []
    for v in grille["variables"]:
        classe = appliquer_classes(demande[v], grille["regles"][v]).iloc[0]
        lignes.append({"Caractéristique": LIBELLES.get(v, v), "Classe": classe, "Points": int(res["pts_" + v])})
    detail = pd.DataFrame(lignes).sort_values("Points")

    fig = px.bar(detail, x="Points", y="Caractéristique", orientation="h",
                 color=detail["Points"] >= 0, color_discrete_map={True: "#2a9d8f", False: "#e76f51"},
                 title=f"Points par caractéristique (base : {grille['points_base']} points)")
    fig.update_layout(showlegend=False, height=380)

    return (f"Score : {res['score']:.0f} points",
            f"Probabilité de défaut sur la durée du prêt : {100 * res['pd']:.1f} % "
            f"(moyenne du portefeuille : {100 * prets['defaut'].mean():.1f} %)",
            fig, detail.to_dict("records"))


if __name__ == "__main__":
    app.run(debug=False)
