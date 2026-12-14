# Score de crédit de bout en bout (Lending Club)

Projet personnel : construire, expliquer et suivre un modèle de risque de crédit sur des données réelles de prêts à la consommation (Lending Club, États-Unis, 2007-2018), avec les méthodes utilisées en banque : grille de score, modèle challenger, provisions IFRS 9 et suivi du modèle.

## Résultats principaux

| Étape | Résultat |
|---|---|
| Échantillon | 590 000 prêts à 3 ans accordés de 2012 à 2015, défaut de 12 à 15 % par an |
| Grille de score (9 variables, WoE / régression logistique) | **Gini 0,30** sur 2015 (*out-of-time*), stable par rapport à l'apprentissage |
| XGBoost + SHAP | **Gini 0,35**, proche de la note de Lending Club (0,36) qui utilisait plus de données |
| IFRS 9 (portefeuille 2015, 3,6 Md$) | ECL stage 1 : 118 M$ (3,3 %) ; durée de vie : 229 M$ (6,3 %) ; LGD de 87 % |
| Backtesting IFRS 9 | Pertes attendues inférieures de 14 % aux pertes réelles, à cause d'une PD sous-estimée en 2015 : recalibration nécessaire |
| Suivi 2016-2018 | Population stable jusqu'en 2016, PSI de 0,10 en 2018 (octroi plus sélectif) |

![Taux de défaut par tranche de score](figures/defaut_par_tranche_score.png)

## Contenu

| Fichier | Rôle |
|---|---|
| `01_exploration_sql.ipynb` | Exploration en SQL (DuckDB), définition du défaut, extraction de l'échantillon |
| `02_analyse_variables.ipynb` | Valeurs manquantes, transformations, lien de chaque variable avec le défaut |
| `03_grille_score.ipynb` | Découpage en classes monotones, WoE / IV, régression logistique, grille de points, Gini / KS |
| `04_xgboost_shap.ipynb` | Modèle challenger XGBoost et explication des décisions avec SHAP |
| `05_ifrs9_ecl.ipynb` | PD 12 mois / durée de vie, LGD, EAD, ECL par stage et backtesting sur les pertes réelles |
| `06_suivi_psi.ipynb` | PSI trimestriel du score et CSI par variable sur 2016-2018 |
| `scoring.py` | Fonctions communes (préparation des variables, découpage, WoE, application de la grille, PSI) |
| `app.py` | Application Dash : simulation d'une demande de prêt et tableau de suivi |
| `modeles/` | Grille de score (JSON) et modèle XGBoost enregistrés |
| `figures/` | Graphiques produits par les notebooks |

## Choix de modélisation
- **Défaut** : prêt passé en perte (*Charged Off*, *Default*) ; prêts en cours exclus.
- **Périmètre** : prêts à 3 ans arrivés à échéance (accordés de 2012 à 2015), pour éviter le biais des prêts récents pas encore terminés.
- **Validation *out-of-time*** : apprentissage sur 2012-2014, test sur 2015. Les années 2016-2018 servent au suivi.
- **Pas de fuite de données** : seules les informations connues le jour de la demande entrent dans les modèles. La note de Lending Club sert uniquement de référence.
- **Équité** : l'État de résidence a été écarté (information faible et risque de discrimination indirecte).

## Explicabilité (SHAP)
![SHAP](figures/shap_beeswarm.png)

## Reproduire
1. Télécharger les données [Lending Club sur Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) et placer `accepted_2007_to_2018Q4.csv` dans `data/archive/` (adapter le nom du fichier dans les notebooks 01 et 06 si besoin).
2. Installer l'environnement : `pip install -r requirements.txt`.
3. Exécuter les notebooks dans l'ordre (01 à 06).
4. Lancer l'application : `python app.py`, puis ouvrir http://127.0.0.1:8050.

## Outils
Python, SQL (DuckDB), pandas, scikit-learn, XGBoost, SHAP, Dash / Plotly, Git
