"""DL5 -- Fine-tuning partiel : dégeler les k dernières couches de la base, pas d'apprentissage très petit."""
import argparse
import json
import pathlib
import time

import numpy as np
import tensorflow as tf

from bord.moteur import charger_rgb
from common import CLASSES, charger_params, chemin_rgb, echantillon_par_classe, exiger, exiger_jeux, lire_decoupage, verifier_images
from dl1_embeddings import BASES
from dl1_tete import IDX


def construire(cfg, tete_npz, augmentation):
    fabrique, pretraitement = BASES[cfg["nom"]]
    base = fabrique((cfg["taille"],) * 2 + (3,), cfg["alpha"])
    x_in = tf.keras.Input((cfg["taille"], cfg["taille"], 3))
    x = x_in
    if augmentation:      # retournements / rotations : une vue de dessus n'a pas de « haut »
        x = tf.keras.layers.RandomFlip("horizontal_and_vertical")(x)
        x = tf.keras.layers.RandomRotation(0.5, fill_mode="reflect")(x)
    x = pretraitement(x)
    x = base(x, training=False)                              # BatchNorm toujours en mode inférence
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    dense = tf.keras.layers.Dense(len(CLASSES), activation="softmax", name="tete")
    out = dense(x)
    d = np.load(tete_npz)
    dense.set_weights([d["W"], d["b"]])                      # on repart de la tête de la phase 1
    return tf.keras.Model(x_in, out), base


def degeler(base, k):
    base.trainable = True
    for couche in base.layers[:-k] if k > 0 else base.layers:
        couche.trainable = False
    for couche in base.layers:
        if isinstance(couche, tf.keras.layers.BatchNormalization):
            couche.trainable = False
    return sum(int(np.prod(w.shape)) for w in base.trainable_weights)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--par-classe", type=int, default=300)
    ap.add_argument("--n-val", type=int, default=200, help="images de validation par classe")
    ap.add_argument("--epoques", type=int, default=8)
    ap.add_argument("--augmentation", action="store_true")
    a = ap.parse_args()
    p = charger_params(); m = p["modele"]
    cfg = {"nom": m["base"], "taille": m["taille"], "alpha": m["alpha"]}
    exiger("modeles/tete.npz")
    df = lire_decoupage(); exiger_jeux(df)
    tr = echantillon_par_classe(df[df["jeu"] == "entrainement"], a.par_classe, 0)
    va = echantillon_par_classe(df[df["jeu"] == "validation"], a.n_val, 0)
    charger = lambda d: np.stack([charger_rgb(chemin_rgb(p, c), cfg["taille"]) for c in d["cle"]])
    verifier_images(p, tr["cle"].tolist() + va["cle"].tolist(), "rgb")
    Xtr, Xva = charger(tr), charger(va)
    ytr, yva = tr["classe"].map(IDX).to_numpy(), va["classe"].map(IDX).to_numpy()

    tf.keras.utils.set_random_seed(0)
    modele, base = construire(cfg, "modeles/tete.npz", a.augmentation)
    modele.compile(tf.keras.optimizers.Adam(a.lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    avant = float(modele.evaluate(Xva, yva, verbose=0)[1])
    n_tete = int(np.prod(modele.get_layer("tete").kernel.shape)) + len(CLASSES)
    n_base = degeler(base, a.k)
    modele.compile(tf.keras.optimizers.Adam(a.lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    modele.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=a.epoques, batch_size=32, verbose=2)
    duree = time.time() - t0
    apres = float(modele.evaluate(Xva, yva, verbose=0)[1])
    ligne = {"k": a.k, "lr": a.lr, "augmentation": a.augmentation, "par_classe": a.par_classe,
             "precision_val_avant": avant, "precision_val_apres": apres, "gain_points": 100 * (apres - avant),
             "poids_base_reentraines": n_base, "poids_tete": n_tete,
             "taille_maj_int8_ko": (n_base + n_tete) / 1024, "duree_s": duree}
    f = pathlib.Path("rapports/dl5_finetuning.json")
    runs = json.loads(f.read_text()) if f.exists() else []
    f.write_text(json.dumps(runs + [ligne], indent=2, ensure_ascii=False))
    print(json.dumps(ligne, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
