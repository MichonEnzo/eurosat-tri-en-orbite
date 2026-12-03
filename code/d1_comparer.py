"""D1 -- Compare deux manifestes (jointure sur « classe/fichier », pas sur le chemin)."""
import sys

import pandas as pd

from common import ecrire_json


def main(chemin_a, chemin_b):
    a, b = pd.read_parquet(chemin_a), pd.read_parquet(chemin_b)
    m = a.merge(b, on="cle", how="outer", suffixes=("_a", "_b"), indicator=True)
    manquants = m[m["_merge"] == "right_only"]          # dans la référence, absents de la copie A
    en_trop = m[m["_merge"] == "left_only"]
    communs = m[m["_merge"] == "both"]
    differents = communs[communs["sha256_a"] != communs["sha256_b"]]
    rapport = {"copie_a": chemin_a, "reference_b": chemin_b, "n_a": len(a), "n_b": len(b),
               "manquants_dans_a": len(manquants), "en_trop_dans_a": len(en_trop),
               "contenu_different": len(differents),
               "exemples_differents": differents["cle"].head(10).tolist(),
               "conforme": bool(len(manquants) == len(en_trop) == len(differents) == 0)}
    ecrire_json("rapports/d1_comparaison.json", rapport)
    for k, v in rapport.items():
        print(f"{k:22s} {v}")
    sys.exit(0 if rapport["conforme"] else 1)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage : python d1_comparer.py manifeste_kaggle.parquet manifeste_zenodo.parquet")
    main(sys.argv[1], sys.argv[2])
