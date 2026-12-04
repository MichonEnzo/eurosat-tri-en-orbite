"""DL1 -- Bases pré-entraînées gelées + cache des caractéristiques.

La base est gelée : sa sortie ne dépend que de l'image (pas du découpage, pas de la tête).
On la calcule UNE fois par image et par configuration de base ; le cache est indexé par image.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import tensorflow as tf

from bord.moteur import charger_rgb
from common import DATA, charger_params, chemin_rgb, ecrire_json, lire_decoupage, verifier_images

POIDS_BASE = None if os.environ.get("POIDS_BASE", "imagenet") == "none" else "imagenet"
if POIDS_BASE is None and "pytest" not in sys.modules:
    print("\n" + "!" * 78 + "\nATTENTION : POIDS_BASE=none -> base SANS poids ImageNet (réglage réservé aux tests).\n"
          "Les précisions obtenues seront au niveau du hasard. Pour revenir aux vrais poids :\n"
          "  PowerShell : Remove-Item Env:POIDS_BASE      Linux/macOS : unset POIDS_BASE\n" + "!" * 78 + "\n",
          file=sys.stderr)

# Bases pré-entraînées sur ImageNet disponibles, avec LEUR prétraitement.
# Chaque base attend ses images préparées comme à son entraînement :
#   MobileNetV2    : pixels ramenés dans [-1, +1]
#   EfficientNetB0 : mise à l'échelle incluse DANS le modèle (preprocess = identité)
#   ResNet50       : RVB -> BVR et soustraction de la moyenne d'ImageNet
BASES = {
    "mobilenetv2": (lambda f, a: tf.keras.applications.MobileNetV2(
        input_shape=f, alpha=a, include_top=False, weights=POIDS_BASE),
        tf.keras.applications.mobilenet_v2.preprocess_input),
    "efficientnetb0": (lambda f, a: tf.keras.applications.EfficientNetB0(
        input_shape=f, include_top=False, weights=POIDS_BASE),
        tf.keras.applications.efficientnet.preprocess_input),
    "resnet50": (lambda f, a: tf.keras.applications.ResNet50(
        input_shape=f, include_top=False, weights=POIDS_BASE),
        tf.keras.applications.resnet50.preprocess_input),
}


def construire_base(taille, alpha=1.0, nom="mobilenetv2", couche=None, gap=True):
    """Image 0..255 -> prétraitement propre à la base -> base gelée -> GAP (si gap).

    couche : nom d'une couche intermédiaire où « couper » la base (None = sortie finale).
    Couper plus tôt donne des caractéristiques plus génériques (bords, textures),
    couper tard des caractéristiques plus spécifiques à ImageNet.
    """
    fabrique, pretraitement = BASES[nom]
    base = fabrique((taille, taille, 3), alpha)
    if couche:
        base = tf.keras.Model(base.input, base.get_layer(couche).output, name=f"{nom}_jusqua_{couche}")
    base.trainable = False                                   # base gelée
    x_in = tf.keras.Input(shape=(taille, taille, 3))         # pixels 0..255
    x = pretraitement(x_in)
    x = base(x, training=False)                              # BatchNorm figées
    if gap:
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
    return tf.keras.Model(x_in, x, name="base_gap" if gap else "base_carte")


def cfg_depuis_params(p):
    m = p["modele"]
    return {"nom": m["base"], "couche": m["couche"], "taille": m["taille"], "alpha": m["alpha"]}


def cle_cache(cfg):
    s = json.dumps({**cfg, "poids": POIDS_BASE or "aucun"}, sort_keys=True)
    return hashlib.sha1(s.encode()).hexdigest()[:10]


def embeddings(cfg, cles, p, lot=128, verbeux=True):
    """Caractéristiques (len(cles), d) ; calcule seulement les images absentes du cache."""
    DATA.joinpath("embeddings").mkdir(parents=True, exist_ok=True)
    f = DATA / "embeddings" / f"{cle_cache(cfg)}.npz"
    connus = {}
    if f.exists():
        z = np.load(f, allow_pickle=False)
        connus = dict(zip(z["cles"].tolist(), z["X"]))
    manquants = [c for c in dict.fromkeys(cles) if c not in connus]
    if verbeux:
        print(f"à calculer : {len(manquants)}  (cache {f.name}, {len(connus)} déjà présents)")
    if manquants:
        verifier_images(p, manquants, "rgb")
        base = construire_base(cfg["taille"], cfg["alpha"], cfg["nom"], cfg["couche"])
        t0 = time.time()
        for i in range(0, len(manquants), lot):
            ch = manquants[i:i + lot]
            x = np.stack([charger_rgb(chemin_rgb(p, c), cfg["taille"]) for c in ch])
            for c, v in zip(ch, base.predict(x, verbose=0)):
                connus[c] = v.astype(np.float32)
        duree = time.time() - t0
        tous = list(connus)
        np.savez(f, cles=np.array(tous), X=np.stack([connus[c] for c in tous]))
        ecrire_json(DATA / "embeddings" / "meta.json",
                    {"cle_cache": cle_cache(cfg), "config": cfg, "n_calcules": len(manquants),
                     "duree_s": duree, "s_par_image": duree / len(manquants)})
        if verbeux:
            print(f"cache calculé en {duree:.1f} s ({1000 * duree / len(manquants):.1f} ms/image)")
    return np.stack([connus[c] for c in cles])


def main():
    p = charger_params()
    df = lire_decoupage()
    embeddings(cfg_depuis_params(p), df["cle"].tolist(), p)
    print("étape suivante : python dl1_tete.py")


if __name__ == "__main__":
    main()
