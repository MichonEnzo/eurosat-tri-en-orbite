"""D1 -- Inventaire des fichiers d'EuroSAT avec leur empreinte SHA-256 (manifeste).

  python d1_ingerer.py --kaggle <proprietaire>/<jeu> --dest data/brut/kaggle --sortie data/manifeste_kaggle.parquet
  python d1_ingerer.py --dossier data/brut/EuroSAT_RGB data/brut/EuroSAT_MS --sortie data/manifeste_reference.parquet
"""
import argparse
import pathlib
import subprocess
import sys

import pandas as pd

from common import sha256_fichier

EXT = {".jpg", ".jpeg", ".tif", ".tiff"}


def inventaire(dossier):
    lignes = []
    fichiers = [f for f in sorted(pathlib.Path(dossier).rglob("*")) if f.is_file() and f.suffix.lower() in EXT]
    for i, f in enumerate(fichiers, 1):
        lignes.append({"cle": f"{f.parent.name}/{f.name}",       # classe/fichier : indépendant du chemin
                       "chemin": str(f), "extension": f.suffix.lower(),
                       "taille": f.stat().st_size, "sha256": sha256_fichier(f)})
        if i % 5000 == 0:
            print(f"  {i}/{len(fichiers)} fichiers")
    return pd.DataFrame(lignes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaggle", help="<proprietaire>/<jeu> (CLI kaggle configurée)")
    ap.add_argument("--dest", default="data/brut/kaggle")
    ap.add_argument("--dossier", nargs="+", help="un ou plusieurs dossiers déjà présents à inventorier")
    ap.add_argument("--sortie", default="data/manifeste.parquet")
    a = ap.parse_args()
    dossiers = a.dossier or []
    if a.kaggle:
        pathlib.Path(a.dest).mkdir(parents=True, exist_ok=True)
        subprocess.run(["kaggle", "datasets", "download", "-d", a.kaggle, "-p", a.dest, "--unzip"], check=True)
        dossiers = [a.dest]
    if not dossiers:
        ap.error("donner --kaggle ou --dossier")
    for d in dossiers:
        if not pathlib.Path(d).is_dir():
            sys.exit(f"Dossier introuvable : {d}")
    df = pd.concat([inventaire(d) for d in dossiers], ignore_index=True)
    if df.empty:
        sys.exit(f"Aucun fichier .jpg ou .tif trouvé sous {', '.join(dossiers)} : les fichiers sont-ils décompressés ?")
    pathlib.Path(a.sortie).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.sortie, index=False)
    print(f"{len(df)} fichiers inventoriés -> {a.sortie}")
    print(df.groupby("extension").size().to_string())


if __name__ == "__main__":
    main()
