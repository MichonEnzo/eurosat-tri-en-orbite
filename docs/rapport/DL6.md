# DL6 – Jusqu'où transférer : 13 bandes (BONUS)

*2ᵉ partie – Deep learning · hors créneau*

## Objectif
Comparer `rgb_ms`, `fausses_coul`, adaptateur 1×1 (13→3) et `zero`.

## Commandes
```bash
python dl6_multispectral.py --mode rgb_ms --par-classe 300
python dl6_multispectral.py --mode fausses_coul --par-classe 300
python dl6_multispectral.py --mode adaptateur --par-classe 300
python dl6_multispectral.py --mode zero --par-classe 300
# puis --par-classe 50
```

## Résultats
- `rapports/dl6_multispectral.json` : [À COMPLÉTER]
- ⚠ `dl6_multispectral.py` n'a pas pu être exécuté dans l'environnement de préparation (rasterio absent) ; il est vérifié par compilation seulement : à tester sur vos données.

## Réponses aux questions

**Pourquoi calculer les statistiques de normalisation sur l'entraînement seul ?**

Pour qu'aucune information de validation ou de test ne fuite dans le prétraitement : les moyennes/écarts-types (et les percentiles de `rgb_ms`/`fausses_coul`) sont des « paramètres appris » à partir de l'entraînement, appliqués ensuite tels quels aux autres jeux (et à bord).

**Que demande-t-on d'apprendre aux 42 poids de l'adaptateur ?**

42 = 13 × 3 + 3 (une convolution 1×1 de 13 bandes vers 3 canaux, avec biais). Elle apprend **3 combinaisons linéaires des 13 bandes** qui produisent des pseudo-canaux que la base gelée sait exploiter : on lui apprend à « traduire » le spectre en une image pseudo-RVB, sans toucher à la base. Total appris : 12 810 + 42 = 12 852.

**Avec `--par-classe 50`, le classement change-t-il ?**

**[À COMPLÉTER]**

## Conclusion de l'étape
[À COMPLÉTER par le groupe]
