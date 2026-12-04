"""D1 -- Range la copie retenue dans data/brut/EuroSAT_RGB et data/brut/EuroSAT_MS (chemins lus par params.yaml).

Les copies d'EuroSAT ne nomment pas leurs dossiers de la même façon (EuroSAT, EuroSAT_RGB, EuroSATallBands, 2750, ...).
Ce script cherche, sous --source, le dossier dont les sous-dossiers de classes contiennent des .jpg (version RGB)
et celui dont ils contiennent des .tif (version 13 bandes), puis les copie à l'endroit attendu.

  python d1_ranger.py --source data/brut/zenodo
  python d1_ranger.py --source data/brut/kaggle --remplacer
"""
import argparse
import pathlib
import shutil
import sys

from common import CLASSES, charger_params


def trouver(source, extensions):
    """Dossier le moins profond dont au moins 8 sous-dossiers de classes contiennent des fichiers de ces extensions."""
    candidats = [source] + sorted((d for d in source.rglob("*") if d.is_dir()), key=lambda d: len(d.parts))
    for d in candidats:
        n = sum(1 for c in CLASSES if (d / c).is_dir()
                and any(f.suffix.lower() in extensions for f in (d / c).iterdir()))
        if n >= 8:
            return d
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="dossier de la copie retenue (ex. data/brut/zenodo)")
    ap.add_argument("--remplacer", action="store_true", help="remplace EuroSAT_RGB / EuroSAT_MS s'ils existent déjà")
    a = ap.parse_args()
    p = charger_params()
    source = pathlib.Path(a.source)
    if not source.is_dir():
        sys.exit(f"Dossier introuvable : {source}")
    ok = True
    for nom, ext, cible in [("RGB", {".jpg", ".jpeg"}, p["donnees"]["racine_rgb"]),
                            ("13 bandes", {".tif", ".tiff"}, p["donnees"]["racine_ms"])]:
        cible = pathlib.Path(cible)
        d = trouver(source, ext)
        if d is None:
            print(f"ECHEC {nom} : aucun dossier de classes contenant des {'/'.join(sorted(ext))} sous {source}")
            ok = False
            continue
        if cible.exists():
            if not a.remplacer:
                print(f"{nom} : {cible} existe déjà, rien n'est copié (ajoutez --remplacer pour l'écraser)")
                continue
            shutil.rmtree(cible)
        cible.mkdir(parents=True)
        for c in CLASSES:
            if (d / c).is_dir():
                shutil.copytree(d / c, cible / c)
        n = {c: sum(1 for f in (cible / c).iterdir() if f.suffix.lower() in ext) for c in CLASSES if (cible / c).is_dir()}
        print(f"{nom} : {d}  ->  {cible}  ({sum(n.values())} fichiers, {len(n)} classes)")
        print("   " + ", ".join(f"{c} {k}" for c, k in n.items()))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
