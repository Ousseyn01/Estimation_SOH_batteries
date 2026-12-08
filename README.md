# Prévision de l'état de santé de batteries Li-ion

Prévoir comment une batterie va vieillir : à partir de l'historique d'usage d'une cellule Li-ion, le projet prédit son **état de santé futur** (SoH, en % de la capacité initiale) et la date à laquelle elle passera sous **80 %** (fin de vie).

![Interface](images/interface.png)

## En bref
- **Données** : 131 cellules Li-ion vieillies en laboratoire, 3 familles, environ 148 000 lignes (une ligne ≈ un cycle complet).
- **Démarche** : analyse exploratoire → tests statistiques → comparaison de 4 modèles → interface Streamlit.
- **Résultat** : le modèle retenu (LightGBM, approche « directe ancrée ») se trompe en moyenne de **3,3 points de SoH** sur des cellules qu'il n'a jamais vues, soit **2 fois moins** que la baseline GRU.

## Les quatre modèles
Deux façons de prédire :
- **Approche « vitesse »** : on apprend la vitesse d'usure, puis on l'intègre pas à pas depuis la dernière mesure. Les erreurs s'accumulent avec l'horizon.
- **Approche « directe ancrée »** : on prédit d'un coup la perte depuis la dernière mesure, puis `SoH futur = SoH mesuré − perte prédite`.

| Modèle | Approche | MAE, cellules jamais vues | MAE, famille jamais vue | Erreur sur la fin de vie |
|---|---|---|---|---|
| GRU (baseline) | vitesse | 6,89 | 9,24 | 126 EFC |
| ElasticNet | vitesse | 5,12 | 8,37 | 123 EFC |
| Sparse GPR | directe ancrée | 3,34 | 7,27 | 114 EFC |
| **LightGBM** ✅ | **directe ancrée** | **3,28** | **5,00** | **103 EFC** |

*MAE en points de SoH, moyenne par cellule. « Cellules jamais vues » : validation croisée en 5 plis groupés par cellule. « Famille jamais vue » : une famille entière retirée de l'entraînement. EFC = cycle équivalent complet.*

![Comparaison des modèles](images/comparaison_modeles.png)

**Pourquoi un Sparse GPR et pas un GPR classique ?** Un processus gaussien exact coûte O(n³) en calcul : impraticable sur des dizaines de milliers d'exemples. Le Sparse GPR (Titsias, 2009) résume les données par 64 points d'induction, ce qui donne un coût O(n·m²). Il est implémenté en PyTorch.

**Pourquoi LightGBM ?** C'est le meilleur modèle sur les deux tests, il généralise le mieux à une famille inconnue, il s'entraîne en quelques minutes sur CPU et chaque prévision s'explique avec SHAP.

## Structure
```
data/          description des données (le fichier train.parquet n'est pas versionné)
notebooks/
  01_analyse_exploratoire.ipynb   visualiser le vieillissement, les familles, les conditions d'usage
  02_tests_statistiques.ipynb     ce qui influence vraiment l'usure (Kruskal-Wallis, Dunn, corrélations)
  03_modelisation.ipynb           les 4 modèles, comparaison, choix du meilleur, SHAP
src/soh/       code réutilisable : données, variables, modèles, évaluation
app/           interface Streamlit
models/        modèle LightGBM entraîné + prévisions précalculées pour l'interface
images/        figures du README
```

## L'interface
- **Replay** : on rejoue la vie d'une cellule ; à chaque instant, le modèle ne voit que le passé et prévoit la suite. On voit l'écart avec la réalité.
- **Prévision à une origine** : on choisit un instant, on obtient la courbe prévue, la bande d'incertitude et la fin de vie estimée.
- **Explication** : contributions SHAP des variables pour une prévision.
- **Performances** : comparaison des quatre modèles.

Chaque cellule affichée est prédite par un modèle qui ne l'a **jamais vue** pendant l'entraînement.

## Lancer le projet
```bash
pip install -r requirements.txt
# placer train.parquet dans data/ (ou : export SOH_DATA=/chemin/vers/le/dossier)
streamlit run app/app.py
```
Les notebooks s'exécutent dans l'ordre. Le notebook 03 recalcule les prédictions des modèles si elles ne sont pas déjà dans `data/predictions/` (environ 25 minutes sur CPU).

## Limites et pistes
- Le « coude » (effondrement final d'une cellule) reste difficile à anticiper.
- L'erreur augmente sur une famille de cellules jamais vue.
- La bande d'incertitude 10–90 % couvre environ 67 % des cas au lieu de 80 % : à calibrer (prédiction conforme).

## Stack
Python · pandas · scikit-learn · LightGBM · PyTorch · SciPy / statsmodels · Plotly · Streamlit

## Auteur
**Ousseynou Ndiaye**, M1 Mathématiques appliquées - Parcours Big Data, Université de Pau et des Pays de l'Adour.
Projet mené initialement en équipe avec Mouhamadou Amadou Sidy Maiga et Parfait Kiemde.
