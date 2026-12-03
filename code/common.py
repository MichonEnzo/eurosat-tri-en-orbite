"""Utilitaires communs à tous les scripts (paramètres, empreintes, E/S, verrou du test)."""
import hashlib
import json
import pathlib
import sys

import pandas as pd
import yaml

CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
           "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]
BANDES = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B08A", "B09", "B10", "B11", "B12"]
IDX_B04, IDX_B08 = 3, 7
RAPPORTS = pathlib.Path("rapports")
DATA = pathlib.Path("data")
VERROU_TEST = DATA / ".verrou_test"


def charger_params(chemin="params.yaml"):
    with open(chemin, encoding="utf-8") as f:
        return yaml.safe_load(f)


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
    with open(chemin, encoding="utf-8") as f:
        return json.load(f)


def cle_image(classe, fichier):
    """Clé logique « classe/nom_sans_extension » : relie le JPEG RGB et le GeoTIFF MS."""
    return f"{classe}/{pathlib.Path(fichier).stem}"


def chemin_rgb(p, cle):
    return pathlib.Path(p["donnees"]["racine_rgb"]) / (cle + ".jpg")


def chemin_ms(p, cle):
    return pathlib.Path(p["donnees"]["racine_ms"]) / (cle + ".tif")


def lire_decoupage():
    return pd.read_parquet(DATA / "decoupage.parquet")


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
    return plt
