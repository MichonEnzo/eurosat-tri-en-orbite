"""D3 -- Explorer avant de modéliser : effectifs, signatures spectrales, NDVI, corrélations, exemples."""
import itertools

from PIL import Image

from common import CLASSES, ORDRE_SPECTRAL as BANDES, charger_params, chemin_rgb, ecrire_json, graphiques, lire_catalogue, verifier_images


def main():
    p = charger_params()
    df = lire_catalogue()
    plt = graphiques()
    cols = [f"moy_{b}" for b in BANDES]

    eff = df["classe"].value_counts().reindex(CLASSES)
    fig, ax = plt.subplots(figsize=(8, 4)); eff.plot.bar(ax=ax)
    ax.set_title("Effectifs par classe"); fig.tight_layout(); fig.savefig("rapports/d3_effectifs.png", dpi=120)

    sig = df.groupby("classe")[cols].mean().reindex(CLASSES)
    fig, ax = plt.subplots(figsize=(9, 5))
    for c in CLASSES:
        ax.plot(BANDES, sig.loc[c].values, marker="o", label=c)
    ax.set_xlabel("bande Sentinel-2"); ax.set_ylabel("réflectance moyenne")
    ax.set_title("Signatures spectrales"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig("rapports/d3_signatures.png", dpi=120)

    ordre = df.groupby("classe")["ndvi_med"].median().sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot([df[df["classe"] == c]["ndvi_med"].dropna() for c in ordre.index])
    ax.set_xticks(range(1, len(ordre) + 1)); ax.set_xticklabels(list(ordre.index))
    ax.tick_params(axis="x", rotation=60); ax.set_ylabel("NDVI médian par image")
    ax.set_title("NDVI par classe"); fig.tight_layout(); fig.savefig("rapports/d3_ndvi.png", dpi=120)

    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(7, 6)); im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(13)); ax.set_xticklabels(BANDES, rotation=90)
    ax.set_yticks(range(13)); ax.set_yticklabels(BANDES); fig.colorbar(im)
    ax.set_title("Corrélation entre bandes"); fig.tight_layout(); fig.savefig("rapports/d3_correlations.png", dpi=120)

    exemples = {c: df[df["classe"] == c].sample(min(4, (df["classe"] == c).sum()), random_state=0)["cle"].tolist()
                for c in CLASSES}
    verifier_images(p, [k for v in exemples.values() for k in v], "rgb")
    fig, axes = plt.subplots(len(CLASSES), 4, figsize=(8, 20))
    for ax in axes.ravel():
        ax.axis("off")
    for i, c in enumerate(CLASSES):
        for j, cle in enumerate(exemples[c]):
            axes[i, j].imshow(Image.open(chemin_rgb(p, cle))); axes[i, j].axis("off")
        axes[i, 0].set_title(c, fontsize=8, loc="left")
    fig.tight_layout(); fig.savefig("rapports/d3_exemples.png", dpi=100)

    paires = sorted(((corr.iloc[i, j], cols[i], cols[j]) for i, j in itertools.combinations(range(13), 2)),
                    reverse=True)[:3]
    ecrire_json("rapports/d3_exploration.json", {
        "effectifs": eff.to_dict(), "rapport_max_min": float(eff.max() / eff.min()),
        "ndvi_median_par_classe": ordre.to_dict(),
        "moy_B08_par_classe": sig["moy_B08"].to_dict(),
        "paires_bandes_les_plus_correlees": [{"paire": [a, b], "corr": float(r)} for r, a, b in paires]})
    print("rapport max/min des effectifs :", round(eff.max() / eff.min(), 2))
    print("NDVI médian croissant :", ", ".join(f"{k} ({v:.2f})" for k, v in ordre.items()))
    print("-> rapports/d3_*.png, rapports/d3_exploration.json ; étape suivante : python d4_decouper.py")


if __name__ == "__main__":
    main()
