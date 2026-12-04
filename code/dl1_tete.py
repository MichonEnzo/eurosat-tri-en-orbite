"""DL1 -- Entraîne la tête GAP + Dense(10) sur les caractéristiques en cache (base gelée)."""
import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score

from common import CLASSES, DATA, charger_params, ecrire_json, exiger_jeux, graphiques, lire_decoupage
from dl1_embeddings import cfg_depuis_params, cle_cache, embeddings
from suivi import tracer

IDX = {c: i for i, c in enumerate(CLASSES)}


def charger_xy(df, jeu, cfg, p):
    d = df[df["jeu"] == jeu]
    return embeddings(cfg, d["cle"].tolist(), p, verbeux=False), d["classe"].map(IDX).to_numpy(), d


def entrainer_tete(Xtr, ytr, Xva, yva, lr, epoques, patience, graine=0):
    tf.keras.utils.set_random_seed(graine)
    m = tf.keras.Sequential([tf.keras.layers.Input((Xtr.shape[1],)),
                             tf.keras.layers.Dense(len(CLASSES), activation="softmax", name="tete")])
    m.compile(tf.keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    h = m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epoques, batch_size=128, verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True)])
    W, b = m.get_layer("tete").get_weights()                 # W : (d, 10)
    return W, b, h.history


def main():
    p = charger_params()
    cfg = cfg_depuis_params(p)
    df = lire_decoupage(); exiger_jeux(df)
    Xtr, ytr, _ = charger_xy(df, "entrainement", cfg, p)
    Xva, yva, _ = charger_xy(df, "validation", cfg, p)
    e = p["entrainement"]
    t0 = time.time()
    W, b, hist = entrainer_tete(Xtr, ytr, Xva, yva, e["lr"], e["epoques"], e["patience"])
    duree = time.time() - t0
    pred = np.argmax(Xva @ W + b, axis=1)
    acc = float((pred == yva).mean())
    par_classe = {c: float((pred[yva == i] == i).mean()) for c, i in IDX.items() if (yva == i).any()}
    np.savez("modeles/tete.npz", W=W, b=b)
    mets = {"precision_val": acc, "f1_macro_val": float(f1_score(yva, pred, average="macro")),
            "precision_val_par_classe": par_classe, "duree_entrainement_tete_s": duree,
            "epoques_effectuees": len(hist["loss"]), "n_poids_tete": int(W.size + b.size),
            "mode_decoupage": p["decoupage"]["mode"], "base": cfg["nom"], "couche": cfg["couche"]}
    ecrire_json("rapports/metriques.json", mets)
    print(f"précision validation : {acc:.4f}   F1 macro : {mets['f1_macro_val']:.4f}   "
          f"poids de la tête : {mets['n_poids_tete']}   durée : {duree:.1f} s")

    plt = graphiques()
    cm = confusion_matrix(yva, pred, labels=range(10), normalize="true")
    fig, ax = plt.subplots(figsize=(8, 7)); im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10)); ax.set_xticklabels(CLASSES, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(10)); ax.set_yticklabels(CLASSES, fontsize=7)
    for i in range(10):
        for j in range(10):
            if cm[i, j] > 0.05:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6)
    ax.set_xlabel("prédit"); ax.set_ylabel("réel"); fig.colorbar(im)
    ax.set_title("Matrice de confusion (validation)"); fig.tight_layout()
    fig.savefig("rapports/confusion.png", dpi=120)
    emp = DATA / "empreinte_test.txt"
    tracer("tete", {**cfg, **e, "decoupage": p["decoupage"]["mode"], "taille_bloc": p["decoupage"]["taille_bloc_deg"]},
           {"precision_val": acc}, ["rapports/metriques.json", str(emp), "modeles/tete.npz"],
           {"empreinte_test": emp.read_text().strip() if emp.exists() else "", "cle_cache": cle_cache(cfg)})


if __name__ == "__main__":
    main()
