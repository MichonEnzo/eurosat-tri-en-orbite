"""DL3 -- Projection PCA/t-SNE, silhouette, Grad-CAM, erreurs les plus « sûres d'elles »."""
import numpy as np
import tensorflow as tf
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from bord.moteur import charger_rgb
from common import CLASSES, charger_params, chemin_rgb, ecrire_json, exiger, exiger_jeux, graphiques, lire_decoupage
from dl1_embeddings import cfg_depuis_params, construire_base, embeddings
from dl1_tete import IDX


def gradcam(base_carte, W, b, x, classe):
    """L = ReLU( sum_k alpha_k A^k ),  alpha_k = moyenne spatiale de d y^c / d A^k."""
    x = tf.convert_to_tensor(x[None])
    with tf.GradientTape() as tape:
        A = base_carte(x)                                    # (1, h, w, d) : dernière carte
        tape.watch(A)
        logits = tf.reduce_mean(A, axis=[1, 2]) @ W + b      # GAP puis tête linéaire
        score = logits[0, classe]
    g = tape.gradient(score, A)
    alpha = tf.reduce_mean(g, axis=[1, 2], keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(alpha * A, axis=-1, keepdims=True))
    cam = tf.image.resize(cam, x.shape[1:3])[0, :, :, 0].numpy()
    return cam / (cam.max() + 1e-9), tuple(A.shape[1:3])


def main():
    p = charger_params()
    cfg = cfg_depuis_params(p)
    exiger("modeles/tete.npz")
    df = lire_decoupage(); exiger_jeux(df, ("validation",))
    va = df.query("jeu == 'validation'").reset_index(drop=True)
    X = embeddings(cfg, va["cle"].tolist(), p, verbeux=False)
    y = va["classe"].map(IDX).to_numpy()
    d = np.load("modeles/tete.npz"); W, b = d["W"], d["b"]
    Z = X @ W + b
    P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    pred, conf = P.argmax(1), P.max(1)
    plt = graphiques()

    rng = np.random.default_rng(0)
    sel = rng.choice(len(X), size=min(2000, len(X)), replace=False)
    sil = float(silhouette_score(X[sel], y[sel]))
    pca = PCA(2).fit_transform(X[sel])
    tsne = TSNE(2, init="pca", perplexity=min(30, len(sel) - 1), random_state=0).fit_transform(X[sel])
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, Zp, t in zip(axes, [pca, tsne], ["PCA", "t-SNE"]):
        for i, c in enumerate(CLASSES):
            m = y[sel] == i; ax.scatter(Zp[m, 0], Zp[m, 1], s=6, label=c)
        ax.set_title(f"{t} des caractéristiques (silhouette = {sil:.3f})")
    axes[1].legend(markerscale=2, fontsize=7); fig.tight_layout(); fig.savefig("rapports/dl3_projection.png", dpi=120)

    base_carte = construire_base(cfg["taille"], cfg["alpha"], cfg["nom"], cfg["couche"], gap=False)
    exemples = [int(np.where(y == i)[0][0]) for i in range(10) if (y == i).any()]
    fig, axes = plt.subplots(2, len(exemples), figsize=(2 * len(exemples), 4.4))
    for k, i in enumerate(exemples):
        img = charger_rgb(chemin_rgb(p, va["cle"][i]), cfg["taille"])
        cam, forme = gradcam(base_carte, W, b, img, int(pred[i]))
        axes[0, k].imshow(img.astype("uint8")); axes[0, k].axis("off")
        axes[0, k].set_title(CLASSES[y[i]][:10], fontsize=7)
        axes[1, k].imshow(img.astype("uint8")); axes[1, k].imshow(cam, cmap="jet", alpha=0.45); axes[1, k].axis("off")
        axes[1, k].set_title(f"pred {CLASSES[pred[i]][:8]}", fontsize=7)
    fig.suptitle(f"Grad-CAM (carte de sortie {forme[0]}x{forme[1]}, agrandie)"); fig.tight_layout()
    fig.savefig("rapports/dl3_gradcam.png", dpi=120)

    err = np.where(pred != y)[0]
    err = err[np.argsort(-conf[err])][:16]
    fig, axes = plt.subplots(4, 4, figsize=(9, 9.5))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), err):
        ax.imshow(charger_rgb(chemin_rgb(p, va["cle"][i]), 64).astype("uint8"))
        ax.set_title(f"vrai {CLASSES[y[i]][:9]}\nprédit {CLASSES[pred[i]][:9]} ({conf[i]:.2f})", fontsize=7)
    fig.tight_layout(); fig.savefig("rapports/dl3_erreurs.png", dpi=120)

    ecrire_json("rapports/dl3.json", {
        "silhouette": sil, "precision_val": float((pred == y).mean()),
        "precision_val_par_classe": {c: float((pred[y == i] == i).mean()) for c, i in IDX.items() if (y == i).any()},
        "forme_carte_gradcam": list(forme),
        "erreurs_les_plus_confiantes": [{"cle": va["cle"][i], "vrai": CLASSES[y[i]], "predit": CLASSES[pred[i]],
                                         "confiance": float(conf[i])} for i in err],
        "cas_a_classer_dans_le_journal": "erreur réseau / image ambiguë / étiquette douteuse"})
    print(f"silhouette = {sil:.3f}")


if __name__ == "__main__":
    main()
