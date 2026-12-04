# Tri en orbite : classer des images Sentinel-2 à bord d'un nanosatellite

Projet du **chapitre 6 – Apprentissage par transfert** (*IA pour systèmes embarqués*, 2026-2027).
Un nanosatellite produit plus d'images qu'il ne peut en transmettre : on classe chaque image **à bord**
(EuroSAT, 10 classes, Sentinel-2) avec un réseau **pré-entraîné ImageNet** réutilisé par transfert,
puis on met le modèle à jour avec un **paquet de quelques Kio** (la tête seule).

> Groupe de 5 à 6 étudiants · 8 h encadrées (2 × 4 h) · TensorFlow/Keras, LiteRT, rasterio, Pandera, DVC, MLflow.

## Architecture du dépôt

```
.
├── README.md                  ← ce fichier
├── JOURNAL.md                 ← journal de bord (une entrée par étape, rôles tenus) – exigé par le sujet
├── HISTORIQUE.txt             ← historique chronologique du travail
├── .github/workflows/ci.yml   ← intégration continue (tests + pipeline sur échantillon + contrôles)
├── docs/
│   ├── rapport/               ← un fichier de rapport par étape (D1…M4) + plan du rapport final
│   └── fiche_decision_J2.md   ← fiche de décision (1 page) du jalon J2
└── code/                      ← tout se lance depuis ce dossier
    ├── params.yaml            ← TOUS les réglages (seuils M3 inclus)
    ├── dvc.yaml               ← pipeline reproductible (M1)
    ├── requirements.txt
    ├── common.py  contrat.py  suivi.py
    ├── diagnostic.py                             installation, données, avancement, prochaine commande
    ├── d1_ingerer.py d1_comparer.py d1_ranger.py D1  ingestion vérifiée (SHA-256) ; d1_ranger.py sert à la CI
    ├── d2_catalogue.py d2_valider.py             D2  catalogue + contrat Pandera
    ├── d3_explorer.py                            D3  exploration
    ├── d4_decouper.py d4_ecart.py                D4  découpage spatial + écart mesuré
    ├── dl1_embeddings.py dl1_tete.py             DL1 base gelée, cache, tête
    ├── dl2_comparer_bases.py                     DL2 quelle base, coupée où
    ├── dl3_visualiser.py                         DL3 PCA/t-SNE, Grad-CAM, erreurs
    ├── dl4_courbe.py                             DL4 transfert contre zéro
    ├── dl5_finetuning.py                         DL5 fine-tuning partiel
    ├── dl6_multispectral.py                      DL6 (bonus) 13 bandes
    ├── m2_exporter.py m2_tete_int8.py            M2  quantification int8 ; tête apprise sur la base int8
    ├── m3_paquet_maj.py m3_controles.py          M3  paquet « tête seule » + contrôles bloquants
    ├── j2_mesure_test.py                         J2  UNE seule mesure sur le test (verrou)
    ├── m4_derive.py                              M4  (bonus) dérive, PSI
    ├── bord/ moteur.py inference_bord.py         logiciel de bord (int8 + tête NumPy, ombre, retour arrière)
    ├── tests/                                    tests de données (D2) et de la chaîne de bord (M3)
    └── data/ rapports/ modeles/ paquets/ production/   sorties (données brutes non versionnées)
```

## Installation

Une commande par ligne : à taper (ou coller) l'une après l'autre. Python 3.11 ou 3.12.

**Windows (PowerShell)**

```powershell
git clone https://github.com/MichonEnzo/eurosat-tri-en-orbite.git
cd eurosat-tri-en-orbite
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r code/requirements.txt
cd code
dvc init --subdir
```

Si `Activate.ps1` est refusé (« l'exécution de scripts est désactivée »), lancez une fois
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, puis recommencez. Avec l'invite de commandes classique (cmd),
l'activation est `.venv\Scripts\activate.bat`.

**Linux / macOS**

```bash
git clone https://github.com/MichonEnzo/eurosat-tri-en-orbite.git
cd eurosat-tri-en-orbite
python3 -m venv .venv
source .venv/bin/activate
pip install -r code/requirements.txt
cd code
dvc init --subdir
```

`dvc init --subdir` ne se fait qu'une fois (M1) : le dépôt git est à la racine, DVC vit dans `code/`.
À chaque nouvelle session : réactiver l'environnement, puis `cd code`. Toutes les commandes ci-dessous se lancent depuis `code/`.

## Données EuroSAT : où les mettre (et pourquoi pas sur GitHub)

Les images **ne sont pas versionnées dans git** : la version multispectrale pèse environ 2 Go, au-delà de ce que GitHub accepte
(100 Mo maximum par fichier), et `.gitignore` exclut déjà `code/data/brut/`. Chaque membre du groupe les place sur sa machine :

```
code/data/brut/
├── kaggle/        ← copie Kaggle téléchargée par d1_ingerer.py --kaggle (étape D1)
├── EuroSAT_RGB/   ← référence fournie : 10 sous-dossiers (un par classe) de fichiers .jpg
└── EuroSAT_MS/    ← référence fournie : 10 sous-dossiers (un par classe) de fichiers .tif à 13 bandes
```

`EuroSAT_RGB/` et `EuroSAT_MS/` sont les dossiers fournis au groupe : ils servent de **référence** pour vérifier la copie Kaggle (D1),
et c'est eux que lit tout le pipeline (`params.yaml`, section `donnees`). Leurs sous-dossiers doivent être directement les classes :
`EuroSAT_RGB/Forest/Forest_1.jpg`, `EuroSAT_MS/Forest/Forest_1.tif`, etc. Si un dossier intermédiaire s'est glissé entre les deux,
remontez les 10 dossiers de classes d'un niveau. Pour partager les données sans les recopier à la main, le groupe peut utiliser un
stockage distant DVC (`dvc add data/brut/EuroSAT_RGB data/brut/EuroSAT_MS`, puis `dvc remote add` et `dvc push`).

### Sources utilisées

| Source | Identifiant | Contenu |
|---|---|---|
| Kaggle (copie non officielle, à vérifier en D1) | [`apollo2506/eurosat-dataset`](https://www.kaggle.com/datasets/apollo2506/eurosat-dataset), licence CC0-1.0 | images RGB et images à 13 bandes |
| Référence fournie au groupe | `data/brut/EuroSAT_RGB` et `data/brut/EuroSAT_MS` | 27 000 `.jpg` et 27 000 `.tif` attendus |

### Étape D1 pas à pas (Windows PowerShell, depuis `code/`)

**1. Clé Kaggle (une fois).** Sur kaggle.com : photo de profil → *Settings* → *API* → *Create New Token*. Le fichier `kaggle.json`
téléchargé va dans `C:\Users\<vous>\.kaggle\kaggle.json` (sous Linux/macOS : `~/.kaggle/kaggle.json`). Ne le mettez jamais dans le dépôt.

**2. Copie Kaggle : téléchargement et inventaire.**

```powershell
python d1_ingerer.py --kaggle apollo2506/eurosat-dataset --dest data/brut/kaggle --sortie data/manifeste_kaggle.parquet
```

Sans clé API, on peut aussi télécharger l'archive depuis la page Kaggle (*Download*), la décompresser dans `data/brut/kaggle`,
puis lancer `python d1_ingerer.py --dossier data/brut/kaggle --sortie data/manifeste_kaggle.parquet`.

**3. Référence : inventaire des deux dossiers fournis.**

```powershell
python d1_ingerer.py --dossier data/brut/EuroSAT_RGB data/brut/EuroSAT_MS --sortie data/manifeste_reference.parquet
```

On attend 54 000 fichiers : 27 000 `.jpg` et 27 000 `.tif`.

**4. Comparaison.**

```powershell
python d1_comparer.py data/manifeste_kaggle.parquet data/manifeste_reference.parquet
```

Le script indique les fichiers manquants, en trop ou au contenu différent dans la copie Kaggle, ainsi que ses doublons et les fichiers
rangés hors des 10 classes. Une fois la comparaison faite, `data/brut/kaggle` peut être supprimé pour gagner de la place.

**Intégration continue avec les vraies données (facultatif).** Pour activer le 2ᵉ job de `.github/workflows/ci.yml`, dans GitHub :
*Settings* → *Secrets and variables* → *Actions*. Onglet *Variables* : `KAGGLE_EUROSAT` = `apollo2506/eurosat-dataset`.
Onglet *Secrets* : `KAGGLE_USERNAME` et `KAGGLE_KEY` (les deux valeurs de votre `kaggle.json`).

## En cas de problème : `python diagnostic.py`

Depuis `code/`, `python diagnostic.py` vérifie en une fois l'installation (version de Python, bibliothèques, commande `dvc`),
les données (dossiers trouvés, nombre d'images par version, correspondance RGB / 13 bandes), les étapes déjà faites, et affiche
**la prochaine commande à lancer**. Chaque script vérifie aussi ses entrées avant de démarrer : s'il lui manque le résultat d'une
étape précédente, il s'arrête en indiquant quelle commande lancer d'abord. Les dossiers d'images sont trouvés même s'il y a un dossier
intermédiaire (par exemple `EuroSAT_MS/EuroSAT_MS/Forest/…`). En cas d'erreur inattendue, envoyez la sortie de `python diagnostic.py`
avec le message d'erreur.

## Exécution pas à pas (depuis `code/`)

| Étape | Commandes | Sorties principales |
|---|---|---|
| D1 | voir « Étape D1 pas à pas » ci-dessus (copie Kaggle `apollo2506/eurosat-dataset` contre la référence fournie) | `data/manifeste_*.parquet`, `rapports/d1_comparaison.json` |
| D2 | `python d2_catalogue.py` · `python d2_valider.py` · `pytest -q tests/test_donnees.py` | `data/catalogue.parquet`, `rapports/d2_carte.png` |
| D3 | `python d3_explorer.py` | `rapports/d3_*.png`, `d3_exploration.json` |
| D4 | `python d4_decouper.py` (+ `d4_ecart.py` après DL1) | `data/decoupage.parquet`, `data/empreinte_test.txt` |
| DL1 | `python dl1_embeddings.py` (×2) · `python dl1_tete.py` | `modeles/tete.npz`, `rapports/metriques.json`, `confusion.png` |
| DL2 | `python dl2_comparer_bases.py [--par-classe 300]` | `rapports/dl2_comparaison.json`, `dl2_compromis.png` |
| DL3 | `python dl3_visualiser.py` | `dl3_projection.png`, `dl3_gradcam.png`, `dl3_erreurs.png`, `dl3.json` |
| DL4 | `python dl4_courbe.py --n 5 10 25 50 100 250 --repetitions 2` | `dl4_courbe.png/json` |
| DL5 | `python dl5_finetuning.py --k 20 --par-classe 300 --augmentation` | `rapports/dl5_finetuning.json` |
| DL6 (bonus) | `python dl6_multispectral.py --mode rgb_ms --par-classe 300`, puis la même commande avec `--mode fausses_coul`, `--mode adaptateur`, `--mode zero` | `dl6_multispectral.json` |
| M1 | `dvc dag` · `dvc repro` · `mlflow ui` | `dvc.lock`, essais MLflow |
| M2 | `python m2_exporter.py` | `modeles/base_int8.tflite`, `rapports/export.json` |
| M2 (correction) | `python m2_tete_int8.py` : tête apprise sur les caractéristiques de la base int8 | `modeles/tete_int8.npz`, `rapports/m2_tete_int8.json` |
| J2 | `python j2_mesure_test.py --confirmer` (**une seule fois**) | `rapports/j2_test.json` |
| M3 | `python m3_paquet_maj.py --version 1` · `python m3_controles.py --promouvoir` · `cd bord` puis `python inference_bord.py --installer ../paquets/tete_v1.npz` … | `paquets/`, `production/` |
| M4 (bonus) | renseigner `decoupage.region_exclue`, `dvc repro`, `python m4_derive.py` | `rapports/m4_derive.json` |

Tests rapides, sans télécharger de poids ImageNet (depuis `code/`) :

```powershell
# Windows (PowerShell)
$env:POIDS_BASE = "none"
$env:MLFLOW_DESACTIVE = "1"
pytest -q tests/
```

```bash
# Linux / macOS
POIDS_BASE=none MLFLOW_DESACTIVE=1 pytest -q tests/
```

Dans PowerShell, une variable posée avec `$env:` reste active jusqu'à la fermeture du terminal : pour revenir aux poids ImageNet,
lancez `Remove-Item Env:POIDS_BASE` ou ouvrez un nouveau terminal.

## Règles du projet (rappel du sujet)

- **Une seule chose change** entre deux expériences ; toutes les comparaisons deep learning se font sur la **validation**.
- Le **jeu de test n'est mesuré qu'une fois** (jalon J2) : `j2_mesure_test.py` pose un verrou `data/.verrou_test` et refuse une 2ᵉ mesure.
- Tout chiffre du rapport est reproductible par `dvc repro` ou un script du dépôt, à partir d'un commit identifié.
- `JOURNAL.md` : une entrée par étape (rôles tenus, commandes, chiffres, figures, conclusions, hypothèses).
- Ne jamais corriger des étiquettes à la main : on **note** les cas douteux (DL3).

## Choix de conception

- **Cache indexé par image** (`data/embeddings/<clé_config>.npz`) : la base étant gelée, changer de découpage ou d'hyper-paramètres de tête ne recalcule rien.
- **Clé logique `classe/fichier`** pour relier JPEG, GeoTIFF et manifestes, indépendante des chemins.
- **`charger_rgb` unique** (`bord/moteur.py`) pour l'entraînement et le vol : pas de décalage de prétraitement.
- **Paquet de mise à jour** = tête int8 (~13 Kio) + manifeste contenant l'empreinte du paquet **et de la base** : un paquet
  corrompu, ou entraîné pour une autre base, est refusé à l'installation. Nouvelle tête en **ombre** puis promotion, avec **retour arrière**.
- La CI s'exécute depuis `code/` (`working-directory`) ; le workflow vit à la racine, comme l'exige GitHub.

## Statut

Voir `HISTORIQUE.txt`. Le code a été **validé de bout en bout sur des données synthétiques** (poids aléatoires) ; les chiffres réels
(EuroSAT) sont à produire par le groupe en exécutant le pipeline : les rapports de `docs/rapport/` contiennent les réponses théoriques
et des champs `[À COMPLÉTER]` pour les mesures.

Références : EuroSAT (Helber et al., 2019), MobileNetV2 (Sandler et al., 2018), Grad-CAM (Selvaraju et al., 2017),
Yosinski et al. (2014) – voir le sujet pour la bibliographie complète.
