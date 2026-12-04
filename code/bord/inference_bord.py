"""Logiciel de bord : installer une tête (vérifiée), la tester en ombre, classer, promouvoir, revenir en arrière.

  python inference_bord.py --installer ../paquets/tete_v1.npz
  python inference_bord.py --installer ../paquets/tete_v2.npz      # -> ombre (calcule, ne décide pas)
  python inference_bord.py --classer images_du_jour/
  python inference_bord.py --promouvoir      # ombre -> active
  python inference_bord.py --retour-arriere  # active -> version précédente
"""
import argparse
import hashlib
import json
import pathlib
import shutil
import sys

ICI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
from moteur import BaseInt8, charger_rgb, charger_tete, tete_numpy  # noqa: E402

BASE = ICI.parent / "modeles" / "base_int8.tflite"
ETAT = ICI / "etat.json"
TETES = ICI / "tetes"
CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
           "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]


def sha256(f):
    return hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()


def etat():
    return json.loads(ETAT.read_text()) if ETAT.exists() else {"active": None, "ombre": None, "precedente": None}


def sauver(e):
    ETAT.write_text(json.dumps(e, indent=2))


def installer(paquet):
    paquet = pathlib.Path(paquet)
    for f in (paquet, paquet.with_suffix(".manifeste.json"), BASE):
        if not f.exists():
            sys.exit(f"Fichier introuvable : {f} (lancez m2_exporter.py puis m3_paquet_maj.py depuis code/).")
    man = json.loads(paquet.with_suffix(".manifeste.json").read_text())
    if sha256(paquet) != man["empreinte_paquet"]:
        sys.exit("REFUS : empreinte du paquet incorrecte (paquet corrompu ou modifié).")
    if sha256(BASE) != man["empreinte_base"]:
        sys.exit("REFUS : ce paquet a été entraîné pour une AUTRE base que celle embarquée.")
    TETES.mkdir(exist_ok=True)
    v = f"v{man['version']}"
    shutil.copy(paquet, TETES / f"tete_{v}.npz")
    e = etat()
    if e["active"] is None:
        e["active"] = v; print(f"{v} installée et ACTIVE")
    else:
        e["ombre"] = v; print(f"{v} installée en OMBRE (active : {e['active']})")
    sauver(e)


def classer(dossier):
    e = etat()
    if not e["active"]:
        sys.exit("Aucune tête active : installez un paquet.")
    if not BASE.exists():
        sys.exit(f"Base int8 introuvable : {BASE} (lancez python m2_exporter.py depuis code/).")
    if not pathlib.Path(dossier).is_dir():
        sys.exit(f"Dossier d'images introuvable : {dossier}")
    base = BaseInt8(BASE)
    Wa, ba = charger_tete(TETES / f"tete_{e['active']}.npz")
    ombre = charger_tete(TETES / f"tete_{e['ombre']}.npz") if e["ombre"] else None
    lignes, desaccords = ["fichier,classe,confiance,classe_ombre,confiance_ombre"], 0
    for f in sorted(pathlib.Path(dossier).glob("*.jpg")):
        x = base.caracteristiques(charger_rgb(f, base.taille))
        pa = tete_numpy(x, Wa, ba); ca = int(pa.argmax())
        so = ","
        if ombre:                                            # l'ombre calcule mais NE DÉCIDE PAS
            po = tete_numpy(x, *ombre); co = int(po.argmax()); desaccords += co != ca
            so = f"{CLASSES[co]},{po.max():.3f}"
        lignes.append(f"{f.name},{CLASSES[ca]},{pa.max():.3f},{so}")
    (ICI / "classement.csv").write_text("\n".join(lignes) + "\n")
    print("\n".join(lignes))
    if ombre:
        print(f"désaccords active/ombre : {desaccords}/{len(lignes) - 1}")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--installer"); g.add_argument("--classer")
    g.add_argument("--promouvoir", action="store_true"); g.add_argument("--retour-arriere", action="store_true")
    a = ap.parse_args()
    if a.installer:
        installer(a.installer)
    elif a.classer:
        classer(a.classer)
    elif a.promouvoir:
        e = etat()
        if not e["ombre"]:
            sys.exit("Rien à promouvoir.")
        e.update(precedente=e["active"], active=e["ombre"], ombre=None); sauver(e); print("promue :", e["active"])
    else:
        e = etat()
        if not e["precedente"]:
            sys.exit("Pas de version précédente.")
        e.update(active=e["precedente"], precedente=None); sauver(e); print("retour arrière :", e["active"])


if __name__ == "__main__":
    main()
