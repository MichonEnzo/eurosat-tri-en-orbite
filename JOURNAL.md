# JOURNAL DE BORD

Une entrée par étape : **rôles tenus**, commandes, chiffres, figures, conclusions, hypothèses confirmées ou non (exigé par le sujet).
Les cases `[ ]` sont à remplir par le groupe pendant les séances. Les rapports détaillés sont dans `docs/rapport/`.

## Rôles (rotation à chaque étape)
Pilote · Copilote · Analyste données · Scribe · Gardien du test (le 6ᵉ étudiant seconde le pilote).

## Hypothèses de D3 (à confirmer ou réfuter en DL1 / DL3)
- H1 : le réseau confondra AnnualCrop et PermanentCrop → [confirmée / infirmée : preuve]
- H2 : HerbaceousVegetation et Pasture seront les moins bien reconnues → [ ]
- H3 : Highway sera confondue avec Industrial / Residential → [ ]

## D1 – Ingestion vérifiée  (S1 0 h 30)
- **Rôles** : pilote [ ] · copilote [ ] · analyste [ ] · scribe [ ] · gardien du test [ ]
- **Commandes** : voir `docs/rapport/D1.md` ; référence = dossiers EuroSAT_RGB / EuroSAT_MS fournis (pas de téléchargement Zenodo)
- **Chiffres** : Kaggle `apollo2506/eurosat-dataset` (CC0-1.0, 2,04 Go) : 54 597 fichiers (27 000 .jpg, 27 597 .tif). Référence : 54 000 (27 000 + 27 000). Manquants 0, contenu différent 0, **en trop 597** (`SeaLake/Bombay_….tif`), doublons 0.
- **Figures** : aucune
- **Conclusion / hypothèses** : copie Kaggle non conforme (597 GeoTIFF étrangers à EuroSAT, sans version RGB, qui gonfleraient SeaLake de 20 %) → on garde la référence fournie.
- **Commit** : [ ]

## D2 – Catalogue et contrat  (S1 0 h 50)
- **Rôles** : pilote [ ] · copilote [ ] · analyste [ ] · scribe [ ] · gardien du test [ ]
- **Commandes** : voir `docs/rapport/D2.md`
- **Chiffres** : [ ]
- **Figures** : [ ]
- **Conclusion / hypothèses** : [ ]
- **Commit** : [ ]

## D3 – Exploration  (S1 1 h 15)
- **Rôles** : pilote [ ] · copilote [ ] · analyste [ ] · scribe [ ] · gardien du test [ ]
- **Commandes** : voir `docs/rapport/D3.md`
- **Chiffres** : [ ]
- **Figures** : [ ]
- **Conclusion / hypothèses** : [ ]
- **Commit** : [ ]

## D4 – Découpage spatial  (S1 2 h 00)
- **Rôles** : pilote [ ] · copilote [ ] · analyste [ ] · scribe [ ] · gardien du test [ ]
- **Commandes** : voir `docs/rapport/D4.md`
- **Chiffres** : [ ]
- **Figures** : [ ]
- **Conclusion / hypothèses** : [ ]
- **Commit** : [ ]

## DL1 – Base gelée, nouvelle tête  (S1 2 h 30)
- **Rôles** : pilote [ ] · copilote [ ] · analyste [ ] · scribe [ ] · gardien du test [ ]
- **Commandes** : voir `docs/rapport/DL1.md`
- **Chiffres** : [ ]
- **Figures** : [ ]
- **Conclusion / hypothèses** : [ ]
- **Commit** : [ ]

## M1 – Pipeline DVC + MLflow  (S1 3 h 30)
- **Rôles** : pilote [ ] · copilote [ ] · analyste [ ] · scribe [ ] · gardien du test [ ]
- **Commandes** : voir `docs/rapport/M1.md`
- **Chiffres** : [ ]
- **Figures** : [ ]
- **Conclusion / hypothèses** : [ ]
- **Commit** : [ ]

## DL2 – Quelle base, coupée où  (S2 4 h 00)
- **Rôles** : pilote [ ] · copilote [ ] · analyste [ ] · scribe [ ] · gardien du test [ ]
- **Commandes** : voir `docs/rapport/DL2.md`
- **Chiffres** : [ ]
- **Figures** : [ ]
- **Conclusion / hypothèses** : [ ]
- **Commit** : [ ]

## DL3 – Projection, Grad-CAM, erreurs  (S2 4 h 45)
- **Rôles** : pilote [ ] · copilote [ ] · analyste [ ] · scribe [ ] · gardien du test [ ]
- **Commandes** : voir `docs/rapport/DL3.md`
- **Chiffres** : [ ]
- **Figures** : [ ]
- **Conclusion / hypothèses** : [ ]
- **Commit** : [ ]

## DL4 – Transfert contre zéro  (S2 5 h 30)
- **Rôles** : pilote [ ] · copilote [ ] · analyste [ ] · scribe [ ] · gardien du test [ ]
- **Commandes** : voir `docs/rapport/DL4.md`
- **Chiffres** : [ ]
- **Figures** : [ ]
- **Conclusion / hypothèses** : [ ]
- **Commit** : [ ]

## DL5 – Fine-tuning partiel  (S2 6 h 15)
- **Rôles** : pilote [ ] · copilote [ ] · analyste [ ] · scribe [ ] · gardien du test [ ]
- **Commandes** : voir `docs/rapport/DL5.md`
- **Chiffres** : [ ]
- **Figures** : [ ]
- **Conclusion / hypothèses** : [ ]
- **Commit** : [ ]

## M2 – Quantification int8  (S2 6 h 50)
- **Rôles** : pilote [ ] · copilote [ ] · analyste [ ] · scribe [ ] · gardien du test [ ]
- **Commandes** : voir `docs/rapport/M2.md`
- **Chiffres** : [ ]
- **Figures** : [ ]
- **Conclusion / hypothèses** : [ ]
- **Commit** : [ ]

## M3 – Contrôles et mise à jour tête seule  (S2 7 h 05)
- **Rôles** : pilote [ ] · copilote [ ] · analyste [ ] · scribe [ ] · gardien du test [ ]
- **Commandes** : voir `docs/rapport/M3.md`
- **Chiffres** : [ ]
- **Figures** : [ ]
- **Conclusion / hypothèses** : [ ]
- **Commit** : [ ]

## J2 – Décision et mesure unique sur le test  (S2 7 h 20)
- **Rôles** : pilote [ ] · copilote [ ] · analyste [ ] · scribe [ ] · gardien du test [ ]
- **Commandes** : `python j2_mesure_test.py --confirmer` ; fiche `docs/fiche_decision_J2.md`
- **Chiffres** : [ ]
- **Conclusion** : [ ]
- **Commit** : [ ]

## DL6 – (bonus) 13 bandes  (hors créneau)
- **Rôles** : [ ]
- **Commandes** : voir `docs/rapport/DL6.md`
- **Chiffres** : [ ]
- **Conclusion** : [ ]

## M4 – (bonus) dérive  (hors créneau)
- **Rôles** : [ ]
- **Commandes** : voir `docs/rapport/M4.md`
- **Chiffres** : [ ]
- **Conclusion** : [ ]

## Cas douteux de DL3 (à NE PAS corriger : seulement compter)
| Image | Vrai | Prédit | Confiance | Erreur réseau / ambiguë / étiquette douteuse |
|---|---|---|---|---|
| | | | | |
