"""D2 -- Valide le catalogue contre le contrat. Code de sortie 1 si violé (bloque DVC/CI)."""
import sys

from common import ecrire_json, lire_catalogue
from contrat import SCHEMA

try:
    import pandera.pandas as pa
except ImportError:
    import pandera as pa


def main():
    df = lire_catalogue()
    try:
        SCHEMA.validate(df, lazy=True)
        rapport = {"conforme": True, "n_lignes": len(df), "violations": []}
    except pa.errors.SchemaErrors as e:
        fc = e.failure_cases
        rapport = {"conforme": False, "n_lignes": len(df), "n_violations": len(fc),
                   "violations": fc.astype(str).head(50).to_dict(orient="records")}
    ecrire_json("rapports/d2_validation.json", rapport)
    if rapport["conforme"]:
        print("contrat respecté ; étape suivante : python d3_explorer.py puis python d4_decouper.py")
    else:
        print(f"CONTRAT VIOLÉ : {rapport['n_violations']} cas (détail dans rapports/d2_validation.json). "
              "Le découpage (D4) refusera de tourner tant que le contrat n'est pas respecté.")
    sys.exit(0 if rapport["conforme"] else 1)


if __name__ == "__main__":
    main()
