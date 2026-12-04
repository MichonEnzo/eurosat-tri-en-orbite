"""M2 (correction) -- Tête entraînée sur les caractéristiques de la BASE INT8 embarquée.

Constat (rapport, section M2) : la quantification post-entraînement de MobileNetV2 (96 px) déforme fortement les
caractéristiques (similarité cosinus float/int8 ~0,6), si bien qu'une tête apprise sur les caractéristiques float
perd ~26 points une fois à bord. La base est figée et c'est la tête qu'on met à jour : on l'apprend donc directement sur
ce que calcule la base int8 (charger_rgb -> base int8 -> tête), et on mesure sur la VALIDATION (le test n'est pas touché).

    python m2_tete_int8.py            # -> modeles/tete_int8.npz, rapports/m2_tete_int8.json
    python m3_paquet_maj.py --version 2 --tete modeles/tete_int8.npz
"""
import argparse
import time

import numpy as np

from bord.moteur import BaseInt8, charger_rgb
from common import (DATA, charger_params, chemin_rgb, ecrire_json, exiger, exiger_jeux, lire_decoupage, lire_json,
                    sha256_fichier, verifier_images)
from dl1_tete import IDX, entrainer_tete


def caracteristiques_int8(base8, cles, p, cache):
    """Caractéristiques calculées par la base int8, mises en cache par image (le cache dépend du fichier .tflite)."""
    connus = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        connus = dict(zip(z["cles"].tolist(), z["X"]))
    manquants = [c for c in dict.fromkeys(cles) if c not in connus]
    if manquants:
        verifier_images(p, manquants, "rgb")
        t0 = time.time()
        for i, c in enumerate(manquants, 1):
            connus[c] = base8.caracteristiques(charger_rgb(chemin_rgb(p, c), base8.taille))
            if i % 5000 == 0:
                print(f"  {i}/{len(manquants)}")
        print(f"{len(manquants)} caractéristiques int8 calculées en {time.time() - t0:.1f} s")
        tous = list(connus)
        np.savez(cache, cles=np.array(tous), X=np.stack([connus[c] for c in tous]))
    return np.stack([connus[c] for c in cles])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="modeles/base_int8.tflite")
    a = ap.parse_args()
    exiger(a.base, "rapports/metriques.json", "rapports/export.json")
    p = charger_params()
    df = lire_decoupage(); exiger_jeux(df)
    base8 = BaseInt8(a.base)
    (DATA / "embeddings").mkdir(parents=True, exist_ok=True)
    cache = DATA / "embeddings" / f"int8_{sha256_fichier(a.base)[:10]}.npz"
    tr, va = df[df["jeu"] == "entrainement"], df[df["jeu"] == "validation"]
    Xtr = caracteristiques_int8(base8, tr["cle"].tolist(), p, cache)
    Xva = caracteristiques_int8(base8, va["cle"].tolist(), p, cache)
    ytr, yva = tr["classe"].map(IDX).to_numpy(), va["classe"].map(IDX).to_numpy()
    e = p["entrainement"]
    W, b, hist = entrainer_tete(Xtr, ytr, Xva, yva, e["lr"], e["epoques"], e["patience"])
    pred = (Xva @ W + b).argmax(1)
    acc = float((pred == yva).mean())
    np.savez("modeles/tete_int8.npz", W=W, b=b)
    float32 = lire_json("rapports/metriques.json")["precision_val"]
    avant = lire_json("rapports/export.json")["precision_val_int8"]
    res = {"precision_val_float32": float32, "precision_val_int8_tete_float": avant,
           "precision_val_int8_tete_int8": acc, "perte_restante_points": 100 * (float32 - acc),
           "gain_points": 100 * (acc - avant), "n_val": int(len(yva)), "epoques": len(hist["loss"]),
           "precision_val_par_classe": {c: float((pred[yva == i] == i).mean()) for c, i in IDX.items() if (yva == i).any()},
           "empreinte_base": sha256_fichier(a.base)}
    ecrire_json("rapports/m2_tete_int8.json", res)
    print(f"précision de validation à bord : tête float {avant:.4f} -> tête apprise sur int8 {acc:.4f} "
          f"(float32 de référence {float32:.4f})")
    print("étape suivante : python m3_paquet_maj.py --version 2 --tete modeles/tete_int8.npz, puis python m3_controles.py")


if __name__ == "__main__":
    main()
