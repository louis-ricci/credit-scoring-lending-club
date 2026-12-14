"""
Fonctions communes aux notebooks du projet de score de crédit.

On les regroupe ici pour appliquer EXACTEMENT les mêmes transformations
aux données d'apprentissage (2012-2015) et aux données de suivi (2016-2018).
"""
import numpy as np
import pandas as pd

# Variables connues le jour de la demande, candidates pour le modèle
VARIABLES_NUMERIQUES = [
    "loan_amnt", "annual_inc", "dti", "delinq_2yrs", "fico_range_low",
    "inq_last_6mths", "open_acc", "pub_rec", "revol_bal", "revol_util",
    "total_acc", "mort_acc", "pub_rec_bankruptcies",
    "anciennete_emploi", "historique_credit_ans", "ratio_pret_revenu",
]
VARIABLES_CATEGORIELLES = ["purpose", "home_ownership", "verification_status", "addr_state"]


def preparer_variables(df):
    """Crée les variables dérivées utilisées par le modèle (copie du tableau)."""
    df = df.copy()

    # Ancienneté dans l'emploi : "< 1 year" -> 0, "10+ years" -> 10, manquant conservé
    df["anciennete_emploi"] = (
        df["emp_length"].replace("< 1 year", "0")
        .str.extract(r"(\d+)")[0]
        .astype(float)
    )

    # Ancienneté de l'historique de crédit (en années) au moment de la demande
    date_demande = pd.to_datetime(df["issue_d"], format="%b-%Y")
    date_premier_credit = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y")
    df["historique_credit_ans"] = ((date_demande - date_premier_credit).dt.days / 365.25).round(1)

    # Statut de logement : catégories très rares regroupées dans OTHER
    df["home_ownership"] = df["home_ownership"].replace({"ANY": "OTHER", "NONE": "OTHER"})

    # Montant demandé rapporté au revenu annuel (poids du prêt dans le budget)
    revenu = df["annual_inc"].where(df["annual_inc"] > 0)   # évite la division par 0
    df["ratio_pret_revenu"] = df["loan_amnt"] / revenu

    return df


# ---------------------------------------------------------------------------
# Découpage en classes (« binning ») et Weight of Evidence (WoE)
# ---------------------------------------------------------------------------

def table_woe(classes, cible):
    """Pour chaque classe : effectifs, taux de défaut, WoE et contribution à l'IV.

    Convention : WoE = ln(% de bons payeurs / % de mauvais payeurs).
    WoE > 0 : classe moins risquée que la moyenne ; WoE < 0 : plus risquée.
    """
    t = pd.DataFrame({"classe": classes, "defaut": cible})
    t = t.groupby("classe", observed=True)["defaut"].agg(nb="size", nb_defauts="sum")
    t["nb_bons"] = t["nb"] - t["nb_defauts"]
    t["taux_defaut"] = t["nb_defauts"] / t["nb"]
    # + 0.5 : petite correction pour éviter ln(0) si une classe n'a aucun défaut
    pct_bons = (t["nb_bons"] + 0.5) / t["nb_bons"].sum()
    pct_mauvais = (t["nb_defauts"] + 0.5) / t["nb_defauts"].sum()
    t["woe"] = np.log(pct_bons / pct_mauvais)
    t["iv"] = (pct_bons - pct_mauvais) * t["woe"]
    return t


def decouper_numerique(x, y, nb_classes=10, part_min=0.05):
    """Découpe une variable numérique en classes au taux de défaut monotone.

    1. Découpage en déciles (classes de même effectif).
    2. Fusion des classes voisines tant que le taux de défaut n'est pas
       monotone (toujours croissant ou toujours décroissant) ou qu'une
       classe pèse moins de part_min de l'échantillon.
    Les valeurs manquantes restent à part (traitées dans appliquer_classes).
    Renvoie la liste des bornes.
    """
    present = x.notna()
    xs, ys = x[present], y[present]

    # Étape 1 : bornes des déciles (sans doublons si la variable a peu de valeurs)
    bornes = np.unique(np.quantile(xs, np.linspace(0, 1, nb_classes + 1)[1:-1]))
    bornes = [-np.inf] + list(bornes) + [np.inf]

    # Sens de la relation : le risque monte-t-il ou baisse-t-il avec la variable ?
    sens = np.sign(np.corrcoef(xs.rank(), ys)[0, 1]) or 1.0

    while len(bornes) > 2:
        classes = pd.cut(xs, bornes, right=True)
        stats = ys.groupby(classes, observed=False).agg(["mean", "size"])
        taux, poids = stats["mean"].values, stats["size"].values / len(xs)

        # Une classe trop petite ? On la fusionne avec sa voisine la plus proche en taux
        if poids.min() < part_min:
            i = int(np.argmin(poids))
            if i == 0:
                j = 1
            elif i == len(taux) - 1:
                j = i - 1
            else:
                j = i - 1 if abs(taux[i] - taux[i - 1]) <= abs(taux[i] - taux[i + 1]) else i + 1
            del bornes[max(i, j)]
            continue

        # Une inversion de tendance ? On fusionne les deux classes concernées
        ecarts = np.diff(taux) * sens
        if (ecarts < 0).any():
            i = int(np.argmin(ecarts))      # la plus forte inversion
            del bornes[i + 1]
            continue
        break

    return bornes


def decouper_categorielle(x, y, part_min=0.01):
    """Regroupe les modalités rares (moins de part_min des prêts).

    Si l'ensemble des modalités rares pèse assez, elles forment une classe
    « autres » ; sinon, chacune rejoint la modalité fréquente dont le taux de
    défaut est le plus proche (ex. OTHER, 76 prêts, rejoint RENT).
    """
    frequences = x.value_counts(normalize=True)
    taux = y.groupby(x).mean()
    rares = list(frequences[frequences < part_min].index)
    frequentes = [m for m in frequences.index if m not in rares]
    regle = {m: m for m in frequentes}
    if frequences[rares].sum() >= part_min:
        regle.update({m: "autres" for m in rares})
    else:
        for m in rares:
            proche = min(frequentes, key=lambda f: abs(taux[f] - taux[m]))
            regle[m] = proche
    return regle


def appliquer_classes(x, regle):
    """Transforme une variable brute en libellés de classes.

    regle = liste de bornes (variable numérique) ou dictionnaire (catégorielle).
    """
    if isinstance(regle, dict):
        return x.map(regle).fillna("autres").astype(str)
    classes = pd.cut(x, regle, right=True).astype(str)
    return classes.where(x.notna(), "manquant")


def psi(reference, actuel):
    """Population Stability Index entre deux répartitions (en proportions)."""
    ref = np.clip(np.asarray(reference, dtype=float), 1e-6, None)
    act = np.clip(np.asarray(actuel, dtype=float), 1e-6, None)
    return float(np.sum((act - ref) * np.log(act / ref)))


# ---------------------------------------------------------------------------
# Utilisation de la grille de score enregistrée (notebooks 05 et 06, application Dash)
# ---------------------------------------------------------------------------
import json


def charger_grille(chemin="modeles/grille_score.json"):
    """Lit la grille de score enregistrée par le notebook 03."""
    with open(chemin, encoding="utf-8") as f:
        grille = json.load(f)
    # Le format JSON ne connaît pas l'infini : on remet -inf / +inf aux extrémités
    for v, regle in grille["regles"].items():
        if isinstance(regle, list):
            grille["regles"][v] = [-np.inf] + regle[1:-1] + [np.inf]
    return grille


def calculer_score(df, grille):
    """Renvoie un tableau avec les points par variable, le score total et la PD.

    df doit déjà être passé par preparer_variables.
    """
    resultat = pd.DataFrame(index=df.index)
    for v in grille["variables"]:
        classes = appliquer_classes(df[v], grille["regles"][v])
        # Classe jamais vue à l'apprentissage : 0 point d'ajustement (WoE neutre)
        resultat["pts_" + v] = classes.map(grille["points"][v]).fillna(grille["points_neutres"][v])
    resultat["score"] = resultat.sum(axis=1) + grille["points_base"]
    # Retour du score à la probabilité de défaut : score = A - B x logit(PD)
    logit = (grille["A"] - resultat["score"]) / grille["B"]
    resultat["pd"] = 1 / (1 + np.exp(-logit))
    return resultat
