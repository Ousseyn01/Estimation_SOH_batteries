# Données

Placer ici `train.parquet` (non versionné), ou indiquer son dossier avec la variable d'environnement `SOH_DATA`.

## Contenu
- **131 cellules** Li-ion vieillies en laboratoire, réparties en **3 familles** (F1 : 115 cellules, F2 : 10, F3 : 6), identifiants anonymisés ;
- **148 218 lignes** : une ligne résume environ un cycle équivalent complet (EFC) ;
- `cell_id`, `domain_id` (famille), `point_index` (ordre chronologique) ;
- **27 variables d'usage** : tension, courant, température, état de charge (SoC), repos, compteurs cumulés (heures à chaud, au froid, à SoC élevé…), et les mesures de check-up (`soh_last_cu`, `EFC_last_cu`, `has_cu`) ;
- **cible** : `soh_pct`, l'état de santé (% de capacité). Il n'est mesuré qu'aux check-ups et interpolé (PCHIP) entre deux : on ne l'utilise jamais comme entrée.

Source des données : voir la section « Données » du README principal.
