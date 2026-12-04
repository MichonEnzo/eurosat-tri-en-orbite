"""Utilitaires communs à tous les scripts (paramètres, empreintes, E/S, verrou du test, garde-fous)."""
import hashlib
import json
import pathlib
import sys
import traceback

import pandas as pd
import yaml

CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
           "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]
# Ordre des 13 couches DANS LES FICHIERS GeoTIFF d'EuroSAT_MS (vérifié sur les données, D2/D3) : B8A est la DERNIÈRE couche.
# Preuves : la couche 10 vaut ~11 en médiane (cirrus B10, quasi nul) ; la couche 13 est corrélée à 0,998 avec B08
# (proche infrarouge étroit B8A). Le tableau du sujet (B8A en 9e position) ne correspond pas à l'ordre des fichiers.
BANDES = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B09", "B10", "B11", "B12", "B08A"]
# Ordre des longueurs d'onde, pour les figures
ORDRE_SPECTRAL = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B08A", "B09", "B10", "B11", "B12"]
IDX_B04, IDX_B08 = 3, 7
RAPPORTS = pathlib.Path("rapports")
DATA = pathlib.Path("data")
VERROU_TEST = DATA / ".verrou_test"

# ---------------------------------------------------------------------------------------------------------------
# Garde-fous : chaque script vérifie ses entrées avant de démarrer et dit quelle commande lancer s'il en manque une.
# ---------------------------------------------------------------------------------------------------------------
PRODUIT_PAR = {
    "data/manifeste_kaggle.parquet": "python d1_ingerer.py --kaggle apollo2506/eurosat-dataset --dest data/brut/kaggle --sortie data/manifeste_kaggle.parquet",
    "data/manifeste_reference.parquet": "python d1_ingerer.py --dossier data/brut/EuroSAT_RGB data/brut/EuroSAT_MS --sortie data/manifeste_reference.parquet",
    "data/catalogue.parquet": "python d2_catalogue.py",
    "rapports/d2_validation.json": "python d2_valider.py",
    "data/decoupage.parquet": "python d4_decouper.py",
    "data/empreinte_test.txt": "python d4_decouper.py",
    "rapports/metriques.json": "python dl1_embeddings.py, puis python dl1_tete.py",
    "modeles/tete.npz": "python dl1_embeddings.py, puis python dl1_tete.py",
    "modeles/base_int8.tflite": "python m2_exporter.py",
    "rapports/export.json": "python m2_exporter.py",
}


def _hors_code():
    if not pathlib.Path("params.yaml").exists():
        sys.exit("Lancez les scripts depuis le dossier code/ du dépôt (params.yaml introuvable ici : "
                 f"{pathlib.Path.cwd()}).\nCommande : cd code")


def exiger(*chemins):
    """Arrête le script avec un message clair si un fichier d'entrée manque."""
    _hors_code()
    manquants = [pathlib.Path(c).as_posix() for c in chemins if not pathlib.Path(c).exists()]
    if manquants:
        lignes = ["Il manque des fichiers produits par une étape précédente :"]
        for c in manquants:
            lignes.append(f"  - {c}  ->  lancez d'abord : {PRODUIT_PAR.get(c, '(voir README)')}")
        lignes.append("Astuce : `python diagnostic.py` indique où vous en êtes et la prochaine commande.")
        sys.exit("\n".join(lignes))


def _note_exception(type_, valeur, tb):
    traceback.print_exception(type_, valeur, tb)
    if not issubclass(type_, KeyboardInterrupt):
        print("\n-> Erreur inattendue. Lancez `python diagnostic.py` (installation, données, étapes déjà faites) "
              "et envoyez sa sortie avec ce message.", file=sys.stderr)


sys.excepthook = _note_exception


def charger_params(chemin="params.yaml"):
    _hors_code()
    with open(chemin, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------------------------------------------
# Emplacement des images : on tolère un dossier intermédiaire (ex. EuroSAT_MS/EuroSAT_MS/Forest/...).
# ---------------------------------------------------------------------------------------------------------------
_RACINES = {}


def _a_des_fichiers(dossier, exts):
    try:
        return any(f.suffix.lower() in exts for f in dossier.iterdir())
    except OSError:
        return False


def trouver_racine(base, exts, profondeur=3):
    """Dossier (base ou l'un de ses sous-dossiers) dont au moins 8 des 10 sous-dossiers de classes contiennent ces fichiers."""
    niveau = [pathlib.Path(base)]
    for _ in range(profondeur + 1):
        suivant = []
        for d in niveau:
            if sum(1 for c in CLASSES if (d / c).is_dir() and _a_des_fichiers(d / c, exts)) >= 8:
                return d
            try:
                suivant += sorted(x for x in d.iterdir() if x.is_dir() and x.name not in CLASSES)
            except OSError:
                pass
        niveau = suivant
    return None


def _racine(p, cle_param, exts, nom, quitter=True):
    if cle_param in _RACINES:
        return _RACINES[cle_param]
    base = pathlib.Path(p["donnees"][cle_param])
    if not base.is_dir():
        msg = (f"Dossier des images {nom} introuvable : {base}\n"
               f"Il doit contenir les 10 dossiers de classes ({', '.join(CLASSES[:3])}, ...) remplis de fichiers "
               f"{'/'.join(sorted(exts))}. Voir la section « Données EuroSAT » du README.")
        if quitter:
            sys.exit(msg)
        return None
    r = trouver_racine(base, exts)
    if r is None:
        contenu = sorted(x.name for x in base.iterdir())[:12]
        msg = (f"Aucun dossier de classes contenant des {'/'.join(sorted(exts))} sous {base}.\n"
               f"Contenu actuel de {base} : {contenu}\n"
               f"Attendu : {base}/Forest/Forest_1{sorted(exts)[0]}, etc. Voir la section « Données EuroSAT » du README.")
        if quitter:
            sys.exit(msg)
        return None
    if r != base:
        print(f"Note : images {nom} trouvées dans le sous-dossier {r} (dossier intermédiaire sous {base}).")
    _RACINES[cle_param] = r
    return r


def racine_rgb(p, quitter=True):
    return _racine(p, "racine_rgb", {".jpg", ".jpeg"}, "RGB (.jpg)", quitter)


def racine_ms(p, quitter=True):
    return _racine(p, "racine_ms", {".tif", ".tiff"}, "13 bandes (.tif)", quitter)


def chemin_rgb(p, cle):
    return racine_rgb(p) / (cle + ".jpg")


def chemin_ms(p, cle):
    return racine_ms(p) / (cle + ".tif")


def verifier_images(p, cles, version="rgb", max_exemples=5):
    """Arrête le script si des images référencées par le découpage n'existent pas sur le disque."""
    f = chemin_rgb if version == "rgb" else chemin_ms
    absentes = [c for c in cles if not f(p, c).exists()]
    if absentes:
        sys.exit(f"{len(absentes)} images {version.upper()} du découpage sont introuvables sur le disque, "
                 f"ex. {[str(f(p, c)) for c in absentes[:max_exemples]]}.\n"
                 "Les dossiers EuroSAT_RGB et EuroSAT_MS doivent contenir les mêmes images (mêmes noms).")


# ---------------------------------------------------------------------------------------------------------------
def sha256_fichier(chemin, bloc=1 << 20):
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        while chunk := f.read(bloc):
            h.update(chunk)
    return h.hexdigest()


def sha256_texte(lignes):
    return hashlib.sha256("\n".join(lignes).encode("utf-8")).hexdigest()


def ecrire_json(chemin, obj):
    chemin = pathlib.Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)


def lire_json(chemin):
    exiger(chemin)
    with open(chemin, encoding="utf-8") as f:
        return json.load(f)


def cle_image(classe, fichier):
    """Clé logique « classe/nom_sans_extension » : relie le JPEG RGB et le GeoTIFF MS."""
    return f"{classe}/{pathlib.Path(fichier).stem}"


def lire_catalogue():
    exiger(DATA / "catalogue.parquet")
    df = pd.read_parquet(DATA / "catalogue.parquet")
    if df.empty:
        sys.exit("data/catalogue.parquet est vide : relancez python d2_catalogue.py et lisez son message.")
    return df


def lire_decoupage():
    exiger(DATA / "decoupage.parquet")
    df = pd.read_parquet(DATA / "decoupage.parquet")
    if df.empty:
        sys.exit("data/decoupage.parquet est vide : relancez python d4_decouper.py.")
    return df


def exiger_jeux(df, jeux=("entrainement", "validation")):
    for j in jeux:
        if not (df["jeu"] == j).any():
            sys.exit(f"Le découpage ne contient aucune image dans le jeu « {j} » : vérifiez decoupage.parts et "
                     "decoupage.taille_bloc_deg dans params.yaml, puis relancez python d4_decouper.py.")


def echantillon_par_classe(df, n, graine=0, col="classe"):
    """n images par classe (0 = tout)."""
    if not n:
        return df
    return pd.concat([g.sample(min(n, len(g)), random_state=graine) for _, g in df.groupby(col)])


def verrou_test_consomme():
    return VERROU_TEST.exists()


def consommer_verrou_test(info):
    """Gardien du test : le jeu de test ne sert qu'une fois (jalon J2)."""
    if VERROU_TEST.exists():
        sys.exit("REFUS : le jeu de test a déjà été utilisé ({}). Une seule mesure autorisée."
                 .format(VERROU_TEST.read_text().strip()[:200]))
    VERROU_TEST.parent.mkdir(parents=True, exist_ok=True)
    VERROU_TEST.write_text(json.dumps(info, ensure_ascii=False))


def graphiques():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    RAPPORTS.mkdir(exist_ok=True)
    return plt
