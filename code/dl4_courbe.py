"""DL4 -- Courbe d'apprentissage : transfert (base gelée + tête) contre réseau entraîné de zéro."""
import argparse
import time

import numpy as np
import tensorflow as tf

from bord.moteur import charger_rgb
from common import charger_params, chemin_rgb, ecrire_json, echantillon_par_classe, exiger_jeux, graphiques, lire_decoupage, verifier_images
from dl1_embeddings import cfg_depuis_params, embeddings
from dl1_tete import IDX, entrainer_tete


def petit_cnn(n_classes=10):
    return tf.keras.Sequential([
        tf.keras.layers.Input((64, 64, 3)), tf.keras.layers.Rescaling(1 / 255.),
        tf.keras.layers.Conv2D(16, 3, activation="relu"), tf.keras.layers.MaxPool2D(),
        tf.keras.layers.Conv2D(32, 3, activation="relu"), tf.keras.layers.MaxPool2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu"), tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(n_classes, activation="softmax")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[5, 10, 25, 50, 100, 250])
    ap.add_argument("--repetitions", type=int, default=2)
    ap.add_argument("--n-val", type=int, default=100, help="images de validation par classe")
    ap.add_argument("--epoques-zero", type=int, default=40)
    a = ap.parse_args()
    p = charger_params(); cfg = cfg_depuis_params(p); df = lire_decoupage(); exiger_jeux(df)
    va = echantillon_par_classe(df[df["jeu"] == "validation"], a.n_val, 0)
    yva = va["classe"].map(IDX).to_numpy()
    Xva_f = embeddings(cfg, va["cle"].tolist(), p, verbeux=False)
    verifier_images(p, va["cle"].tolist(), "rgb")
    Xva_i = np.stack([charger_rgb(chemin_rgb(p, c), 64) for c in va["cle"]])
    e, res = p["entrainement"], []
    for n in a.n:
        for r in range(a.repetitions):
            tr = echantillon_par_classe(df[df["jeu"] == "entrainement"], n, r)
            ytr = tr["classe"].map(IDX).to_numpy()
            t0 = time.time()
            Xtr = embeddings(cfg, tr["cle"].tolist(), p, verbeux=False)
            W, b, _ = entrainer_tete(Xtr, ytr, Xva_f, yva, e["lr"], e["epoques"], e["patience"], graine=r)
            res.append({"N": n, "rep": r, "approche": "transfert",
                        "precision_val": float(((Xva_f @ W + b).argmax(1) == yva).mean()),
                        "duree_s": time.time() - t0, "poids_appris": int(W.size + b.size)})
            t0 = time.time()
            tf.keras.utils.set_random_seed(r)
            m = petit_cnn()
            m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
            Xtr_i = np.stack([charger_rgb(chemin_rgb(p, c), 64) for c in tr["cle"]])
            m.fit(Xtr_i, ytr, validation_data=(Xva_i, yva), epochs=a.epoques_zero, batch_size=64, verbose=0,
                  callbacks=[tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)])
            res.append({"N": n, "rep": r, "approche": "de_zero",
                        "precision_val": float(m.evaluate(Xva_i, yva, verbose=0)[1]),
                        "duree_s": time.time() - t0, "poids_appris": int(m.count_params())})
            print(res[-2], res[-1], sep="\n")
    ecrire_json("rapports/dl4_courbe.json", res)
    plt = graphiques(); fig, ax = plt.subplots(figsize=(7, 5))
    for approche, coul in [("transfert", "tab:blue"), ("de_zero", "tab:red")]:
        xs = sorted({r["N"] for r in res})
        ys = [np.mean([r["precision_val"] for r in res if r["N"] == x and r["approche"] == approche]) for x in xs]
        ax.semilogx(xs, ys, "o-", c=coul, label=approche)
    ax.set_xlabel("images par classe N (échelle log)"); ax.set_ylabel("précision de validation")
    ax.legend(); ax.set_title("DL4 : transfert contre apprentissage de zéro")
    fig.tight_layout(); fig.savefig("rapports/dl4_courbe.png", dpi=120)


if __name__ == "__main__":
    main()
