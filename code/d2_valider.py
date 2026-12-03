"""D2 -- Valide le catalogue contre le contrat. Code de sortie 1 si violé (bloque DVC/CI)."""
import sys

import pandas as pd

from common import DATA, ecrire_json
from contrat import SCHEMA

try:
    import pandera.pandas as pa
except ImportError:
    import pandera as pa


def main():
    df = pd.read_parquet(DATA / "catalogue.parquet")
    try:
        SCHEMA.validate(df, lazy=True)
        rapport = {"conforme": True, "n_lignes": len(df), "violations": []}
    except pa.errors.SchemaErrors as e:
        fc = e.failure_cases
        rapport = {"conforme": False, "n_lignes": len(df), "n_violations": len(fc),
                   "violations": fc.astype(str).head(50).to_dict(orient="records")}
    ecrire_json("rapports/d2_validation.json", rapport)
    print("contrat respecté" if rapport["conforme"] else f"CONTRAT VIOLÉ : {rapport['n_violations']} cas")
    sys.exit(0 if rapport["conforme"] else 1)


if __name__ == "__main__":
    main()
