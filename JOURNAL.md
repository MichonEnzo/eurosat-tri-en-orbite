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
- **Chiffres** : Kaggle `apollo2506/eurosat-dataset` (CC0-1.0, 2,04 Go) : 54 597 fichiers (27 000 .jpg, 27 597 .tif). Référence : 54 000 (27 000 + 27 000). Manquants 0, contenu différent 0, **en trop 597** (SeaLake : 512 `Jakarta_….tif` + 85 `Bombay_….tif`), doublons 0.
- **Figures** : aucune
- **Conclusion / hypothèses** : copie Kaggle non conforme (597 GeoTIFF de Jakarta et Bombay, étrangers à EuroSAT, sans version RGB, qui gonfleraient SeaLake de 20 %) → on garde la référence fournie.
- **Commit** : [ ]

## D2 – Catalogue et contrat  (S1 0 h 50)
- **Rôles** : pilote [ ] · copilote [ ] · analyste [ ] · scribe [ ] · gardien du test [ ]
- **Commandes** : voir `docs/rapport/D2.md`
- **Chiffres** : 27 000 GeoTIFF lus (64 × 64, 13 bandes), 10 CRS (UTM 27 à 36 N). Contrat violé : 45 images (lat ≈ 28° N, Gran Canaria) -> borne de latitude élargie à 27°. Découverte : la 13ᵉ couche des fichiers est B8A (ordre réel B01…B08, B09, B10, B11, B12, B8A) ; règle ajoutée sur le cirrus B10 (0–500) qui détecte cette erreur (24 046 rejets avec l'ancien ordre, 0 avec le bon).
- **Figures** : `d2_carte.png` (amas, densité maximale en Europe de l'Ouest, sites isolés : Islande, Canaries, Chypre)
- **Conclusion / hypothèses** : contrat respecté après correction de la règle de latitude et de l'ordre des bandes ; voir `docs/rapport/D2.md`.
- **Commit** : [ ]

## D3 – Exploration  (S1 1 h 15)
- **Rôles** : pilote [ ] · copilote [ ] · analyste [ ] · scribe [ ] · gardien du test [ ]
- **Commandes** : voir `docs/rapport/D3.md`
- **Chiffres** : effectifs 2 000 (Pasture) à 3 000, rapport 1,5. NDVI médian : SeaLake −0,27 < Industrial 0,16 < AnnualCrop 0,26 < PermanentCrop 0,33 < Residential 0,34 < HerbVeg 0,38 < River 0,42 < Highway 0,50 < Pasture 0,69 < Forest 0,73. Paires les plus corrélées : B08–B8A, B07–B08, B07–B8A (≈ 0,998).
- **Figures** : `d3_effectifs.png`, `d3_signatures.png`, `d3_ndvi.png`, `d3_correlations.png`, `d3_exemples.png`
- **Conclusion / hypothèses** : H1 mosaïques agricoles confondues ; H2 classes linéaires (Highway, River) confondues avec leur contexte ; H3 SeaLake, Forest, Industrial les mieux reconnues, Pasture parmi les moins bien (surtout visible en proche IR).
- **Commit** : [ ]

## D4 – Découpage spatial  (S1 2 h 00)
- **Rôles** : pilote [ ] · copilote [ ] · analyste [ ] · scribe [ ] · gardien du test [ ]
- **Commandes** : voir `docs/rapport/D4.md`
- **Chiffres** : 950 blocs de 0,5° ; 18 855 / 3 978 / 4 167 images (69,8 / 14,7 / 15,4 %). Part en validation par classe : 4,7 % (Pasture, 94 images) à 26,6 % (AnnualCrop). Empreinte du test : e153031b…d4df3d8.
- **Figures** : `d4_carte_jeux.png`
- **Conclusion / hypothèses** : proportions globales tenues, mais classes très inégalement réparties entre validation et test -> lire la précision par classe et le F1 macro. Écart hasard / spatial : [à mesurer avec d4_ecart.py].
- **Commit** : [ ]

## DL1 – Base gelée, nouvelle tête  (S1 2 h 30)
- **Rôles** : pilote [ ] · copilote [ ] · analyste [ ] · scribe [ ] · gardien du test [ ]
- **Commandes** : voir `docs/rapport/DL1.md`
- **Chiffres** : cache MobileNetV2 (96 px) : 27 000 images en 52,3 s (1,9 ms/image) ; 2e passage : 0 à calculer. Tête : [ ]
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
