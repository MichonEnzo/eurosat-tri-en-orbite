"""DL6 (bonus) -- 13 bandes pour une base à 3 canaux : rgb_ms | fausses_coul | adaptateur | zero."""
import argparse
import json
import pathlib
import time

import numpy as np
import rasterio
import tensorflow as tf

from common import charger_params, chemin_ms, echantillon_par_classe, exiger_jeux, lire_decoupage, verifier_images
from dl1_embeddings import BASES, construire_base
from dl1_tete import IDX, entrainer_tete

BANDES_MODE = {"rgb_ms": [3, 2, 1], "fausses_coul": [7, 3, 2]}      # B04,B03,B02 ; B08,B04,B03


def lire_ms(p, cles):
    out = []
    for c in cles:
        with rasterio.open(chemin_ms(p, c)) as s:
            out.append(np.transpose(s.read().astype("float32"), (1, 2, 0)))
    return np.stack(out)                                      # (N, 64, 64, 13)


def vers_255(x, lo, hi):
    return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1) * 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["rgb_ms", "fausses_coul", "adaptateur", "zero"])
    ap.add_argument("--par-classe", type=int, default=300)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--epoques", type=int, default=20)
    a = ap.parse_args()
    p = charger_params(); m = p["modele"]; taille = m["taille"]
    df = lire_decoupage(); exiger_jeux(df)
    tr = echantillon_par_classe(df[df["jeu"] == "entrainement"], a.par_classe, 0)
    va = echantillon_par_classe(df[df["jeu"] == "validation"], a.n_val, 0)
    verifier_images(p, tr["cle"].tolist() + va["cle"].tolist(), "ms")
    Xtr, Xva = lire_ms(p, tr["cle"]), lire_ms(p, va["cle"])
    ytr, yva = tr["classe"].map(IDX).to_numpy(), va["classe"].map(IDX).to_numpy()
    # Normalisation : statistiques calculées sur l'ENTRAÎNEMENT seul (aucune information de val/test)
    mu, sd = Xtr.mean((0, 1, 2)), Xtr.std((0, 1, 2)) + 1e-6
    t0 = time.time(); tf.keras.utils.set_random_seed(0)

    if a.mode in BANDES_MODE:
        idx = BANDES_MODE[a.mode]
        lo, hi = np.percentile(Xtr[..., idx], [2, 98])           # bornes calculées sur l'entraînement
        base = construire_base(taille, m["alpha"], m["base"], m["couche"])
        f = lambda X: base.predict(tf.image.resize(vers_255(X[..., idx], lo, hi), (taille, taille)).numpy(), verbose=0)
        Ftr, Fva = f(Xtr), f(Xva)
        W, b, _ = entrainer_tete(Ftr, ytr, Fva, yva, p["entrainement"]["lr"], 60, 6)
        acc, n_poids = float(((Fva @ W + b).argmax(1) == yva).mean()), int(W.size + b.size)
    else:
        if a.mode == "adaptateur":
            fabrique, _ = BASES[m["base"]]
            base = fabrique((taille, taille, 3), m["alpha"]); base.trainable = False
            x_in = tf.keras.Input((64, 64, 13))
            x = tf.keras.layers.Resizing(taille, taille)(x_in)
            x = tf.keras.layers.Conv2D(3, 1, name="adaptateur")(x)          # 13 x 3 + 3 = 42 poids
            x = base(x, training=False)
            x = tf.keras.layers.GlobalAveragePooling2D()(x)
            out = tf.keras.layers.Dense(10, activation="softmax")(x)
            modele = tf.keras.Model(x_in, out)
        else:                                                    # zero : petit CNN sans transfert
            modele = tf.keras.Sequential([
                tf.keras.layers.Input((64, 64, 13)),
                tf.keras.layers.Conv2D(32, 3, activation="relu"), tf.keras.layers.MaxPool2D(),
                tf.keras.layers.Conv2D(64, 3, activation="relu"), tf.keras.layers.MaxPool2D(),
                tf.keras.layers.Conv2D(128, 3, activation="relu"), tf.keras.layers.GlobalAveragePooling2D(),
                tf.keras.layers.Dense(10, activation="softmax")])
        modele.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
        modele.fit((Xtr - mu) / sd, ytr, validation_data=((Xva - mu) / sd, yva), epochs=a.epoques, batch_size=32, verbose=0,
                   callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
        acc = float(modele.evaluate((Xva - mu) / sd, yva, verbose=0)[1])
        n_poids = int(sum(np.prod(w.shape) for w in modele.trainable_weights))
    ligne = {"mode": a.mode, "par_classe": a.par_classe, "precision_val": acc, "poids_appris": n_poids,
             "duree_s": time.time() - t0}
    f = pathlib.Path("rapports/dl6_multispectral.json")
    runs = json.loads(f.read_text()) if f.exists() else []
    f.write_text(json.dumps(runs + [ligne], indent=2, ensure_ascii=False)); print(ligne)


if __name__ == "__main__":
    main()
