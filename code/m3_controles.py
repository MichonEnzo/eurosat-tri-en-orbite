"""M3 -- Contrôles bloquants : refuse toute promotion qui ne respecte pas les contraintes de vol.
Seuils dans params.yaml (section seuils). Code de sortie 1 si un contrôle échoue."""
import argparse
import glob
import json
import pathlib
import shutil
import sys

from common import charger_params, lire_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--promouvoir", action="store_true", help="copie les artefacts vers production/ si tout passe")
    a = ap.parse_args()
    s = charger_params()["seuils"]
    ex = lire_json("rapports/export.json")
    j2 = lire_json("rapports/j2_test.json") if pathlib.Path("rapports/j2_test.json").exists() else None
    paquets = sorted(glob.glob("paquets/tete_v*.npz"), key=lambda f: int(f.split("_v")[1].split(".")[0]))
    if not paquets:
        sys.exit("Aucun paquet de mise à jour : lancez d'abord python m3_paquet_maj.py --version 1")
    taille_maj = pathlib.Path(paquets[-1]).stat().st_size / 1024
    if j2:
        acc, source = j2["precision_test_int8"], "test"
    else:
        acc, source = ex["precision_val_int8"], "validation (test non mesuré)"
    prod = pathlib.Path("production/metriques.json")
    ref = lire_json(prod)["precision"] if prod.exists() else None
    controles = [
        (f"précision {source} >= {s['precision_min']}", acc >= s["precision_min"], f"{acc:.4f}"),
        (f"base int8 <= {s['taille_int8_max_mo']} Mo", ex["taille_mo"] <= s["taille_int8_max_mo"], f"{ex['taille_mo']:.2f} Mo"),
        (f"latence <= {s['latence_max_ms']} ms", ex["latence_mediane_ms"] <= s["latence_max_ms"], f"{ex['latence_mediane_ms']:.1f} ms"),
        (f"paquet MAJ <= {s['taille_maj_max_ko']} Ko", taille_maj <= s["taille_maj_max_ko"], f"{taille_maj:.1f} Ko"),
        (f"régression <= {s['regression_max']}", ref is None or acc >= ref - s["regression_max"], f"vs prod {ref}"),
        # Ajoutez ici vos contrôles (étape M3 Q3), par exemple un rappel minimal par classe à partir de j2["par_classe"].
    ]
    ok = True
    for nom, passe, val in controles:
        print(("OK    " if passe else "ECHEC ") + nom + "  ->  " + val)
        ok &= bool(passe)
    if ok and a.promouvoir:
        pathlib.Path("production").mkdir(exist_ok=True)
        for f in ["modeles/base_int8.tflite", "rapports/export.json", paquets[-1]]:
            shutil.copy(f, "production/")
        prod.write_text(json.dumps({"precision": acc}))
        print("promu vers production/")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
