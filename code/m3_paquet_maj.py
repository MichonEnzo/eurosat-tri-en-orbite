"""M3 -- Paquet de mise à jour « tête seule » : tête quantifiée int8 + manifeste (empreintes)."""
import argparse
import json
import pathlib

import numpy as np

from bord.moteur import quantifier_tete
from common import CLASSES, DATA, charger_params, ecrire_json, exiger, lire_json, sha256_fichier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, required=True)
    ap.add_argument("--tete", default="modeles/tete.npz")
    ap.add_argument("--base", default="modeles/base_int8.tflite")
    a = ap.parse_args()
    exiger(a.tete, a.base)
    p = charger_params()
    d = np.load(a.tete)
    Wq, s, b = quantifier_tete(d["W"], d["b"])
    pathlib.Path("paquets").mkdir(exist_ok=True)
    paquet = pathlib.Path(f"paquets/tete_v{a.version}.npz")
    np.savez(paquet, W_q=Wq, echelle=s, b=b)
    mets = lire_json("rapports/metriques.json") if pathlib.Path("rapports/metriques.json").exists() else {}
    emp = DATA / "empreinte_test.txt"
    manifeste = {"version": a.version, "empreinte_paquet": sha256_fichier(paquet),
                 "empreinte_base": sha256_fichier(a.base), "dimension": int(Wq.shape[0]),
                 "classes": CLASSES, "taille_octets": paquet.stat().st_size, "modele": p["modele"],
                 "precision_val": mets.get("precision_val"),
                 "empreinte_test": emp.read_text().strip() if emp.exists() else None}
    pathlib.Path(f"paquets/tete_v{a.version}.manifeste.json").write_text(json.dumps(manifeste, indent=2, ensure_ascii=False))
    ecrire_json("rapports/m3_paquet.json", {"version": a.version, "taille_octets": paquet.stat().st_size,
                                            "taille_ko": paquet.stat().st_size / 1024,
                                            "passages_a_2kio": int(np.ceil(paquet.stat().st_size / 2048))})
    print(f"{paquet} : {paquet.stat().st_size} octets ; manifeste écrit")


if __name__ == "__main__":
    main()
