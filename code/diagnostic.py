"""Diagnostic : installation, données, étapes déjà faites, et prochaine commande à lancer.

    python diagnostic.py            (depuis le dossier code/)
"""
import importlib
import pathlib
import platform
import shutil
import sys

OK, KO, AT = "[ok]  ", "[!!]  ", "[..]  "


def titre(t):
    print(f"\n=== {t} ===")


def paquets():
    titre("Installation")
    v = sys.version_info
    print((OK if (v.major, v.minor) in [(3, 11), (3, 12)] else KO) +
          f"Python {platform.python_version()} ({sys.executable})" +
          ("" if (v.major, v.minor) in [(3, 11), (3, 12)] else "  -> le projet demande Python 3.11 ou 3.12"))
    if sys.prefix == sys.base_prefix:
        print(AT + "aucun environnement virtuel actif (activez .venv : .venv\\Scripts\\Activate.ps1 ou source .venv/bin/activate)")
    manquants = []
    for mod, nom in [("numpy", "numpy"), ("pandas", "pandas"), ("pyarrow", "pyarrow"), ("yaml", "pyyaml"),
                     ("PIL", "pillow"), ("rasterio", "rasterio"), ("pandera", "pandera"), ("sklearn", "scikit-learn"),
                     ("matplotlib", "matplotlib"), ("tensorflow", "tensorflow"), ("mlflow", "mlflow"),
                     ("dvc", "dvc"), ("kaggle", "kaggle"), ("pytest", "pytest")]:
        try:
            m = importlib.import_module(mod)
            print(OK + f"{nom} {getattr(m, '__version__', '')}")
        except Exception as e:                       # ImportError, mais aussi erreurs de DLL sous Windows
            print(KO + f"{nom} : {type(e).__name__} {str(e)[:80]}")
            manquants.append(nom)
    if manquants:
        print(f"      -> pip install -r requirements.txt   (manquants : {', '.join(manquants)})")
    if shutil.which("dvc") is None:
        print(AT + "commande `dvc` introuvable dans le PATH : utilisez `python -m dvc ...`")


def donnees():
    titre("Données")
    from common import CLASSES, charger_params, racine_ms, racine_rgb
    p = charger_params()
    stems = {}
    for nom, f, exts in [("RGB", racine_rgb, {".jpg", ".jpeg"}), ("13 bandes", racine_ms, {".tif", ".tiff"})]:
        r = f(p, quitter=False)
        if r is None:
            print(KO + f"images {nom} introuvables (attendu : {p['donnees']['racine_rgb' if nom == 'RGB' else 'racine_ms']}/<classe>/...)")
            continue
        par_classe = {c: sum(1 for x in (r / c).glob("*") if x.suffix.lower() in exts) if (r / c).is_dir() else 0
                      for c in CLASSES}
        total = sum(par_classe.values())
        print((OK if total == 27000 else AT) + f"{nom} : {total} images dans {r}" +
              ("" if total == 27000 else "  (27 000 attendues pour EuroSAT complet)"))
        vides = [c for c, n in par_classe.items() if n == 0]
        if vides:
            print(KO + f"   classes sans image : {vides}")
        stems[nom] = {f"{c}/{x.stem}" for c in CLASSES if (r / c).is_dir() for x in (r / c).glob("*") if x.suffix.lower() in exts}
    if len(stems) == 2:
        a, b = stems["RGB"], stems["13 bandes"]
        if a == b:
            print(OK + "chaque image RGB a son GeoTIFF (mêmes noms)")
        else:
            print(KO + f"{len(a - b)} images RGB sans GeoTIFF, {len(b - a)} GeoTIFF sans image RGB "
                  f"(ex. {sorted(a ^ b)[:3]})")


ETAPES = [
    ("D1", ["data/manifeste_kaggle.parquet", "data/manifeste_reference.parquet", "rapports/d1_comparaison.json"],
     "voir « Étape D1 pas à pas » dans le README"),
    ("D2", ["data/catalogue.parquet"], "python d2_catalogue.py"),
    ("D2", ["rapports/d2_validation.json"], "python d2_valider.py"),
    ("D3", ["rapports/d3_exploration.json"], "python d3_explorer.py"),
    ("D4", ["data/decoupage.parquet", "data/empreinte_test.txt"], "python d4_decouper.py"),
    ("DL1", ["data/embeddings"], "python dl1_embeddings.py"),
    ("DL1", ["modeles/tete.npz", "rapports/metriques.json"], "python dl1_tete.py"),
    ("D4", ["rapports/d4_ecart.json"], "python d4_ecart.py"),
    ("M1", [".dvc"], "python -m dvc init --subdir   (puis python -m dvc repro)"),
    ("DL2", ["rapports/dl2_comparaison.json"], "python dl2_comparer_bases.py --par-classe 300"),
    ("DL3", ["rapports/dl3.json"], "python dl3_visualiser.py"),
    ("DL4", ["rapports/dl4_courbe.json"], "python dl4_courbe.py --n 5 10 25 50 100 250 --repetitions 2"),
    ("DL5", ["rapports/dl5_finetuning.json"], "python dl5_finetuning.py --k 20 --par-classe 300 --augmentation"),
    ("M2", ["modeles/base_int8.tflite", "rapports/export.json"], "python m2_exporter.py"),
    ("M3", ["paquets/tete_v1.npz"], "python m3_paquet_maj.py --version 1"),
    ("J2", ["rapports/j2_test.json"], "python j2_mesure_test.py --confirmer   (UNE seule fois, après la décision J2)"),
]


def etapes():
    titre("Avancement")
    suivante = None
    for etape, fichiers, cmd in ETAPES:
        fait = all(pathlib.Path(f).exists() for f in fichiers)
        print((OK if fait else "[  ]  ") + f"{etape:4s} {', '.join(fichiers)}")
        if not fait and suivante is None:
            suivante = cmd
    if pathlib.Path("rapports/d2_validation.json").exists():
        import json
        if not json.loads(pathlib.Path("rapports/d2_validation.json").read_text(encoding="utf-8")).get("conforme"):
            print(KO + "le contrat de données est violé (rapports/d2_validation.json) : D4 refusera de tourner")
    titre("Prochaine commande")
    print(suivante or "toutes les étapes principales ont produit leurs fichiers")


def main():
    if not pathlib.Path("params.yaml").exists():
        sys.exit(f"Lancez ce script depuis le dossier code/ du dépôt (ici : {pathlib.Path.cwd()}).")
    paquets()
    try:
        donnees()
    except Exception as e:
        print(KO + f"lecture des données impossible : {type(e).__name__} {e}")
    etapes()


if __name__ == "__main__":
    main()
