"""DL2 -- Compare bases et points de coupure : précision de validation / taille int8 / temps par image."""
import argparse
import time

from bord.moteur import BaseInt8, charger_rgb
from common import charger_params, chemin_rgb, ecrire_json, echantillon_par_classe, exiger_jeux, graphiques, lire_decoupage
from dl1_embeddings import embeddings
from dl1_tete import IDX, entrainer_tete
from m2_exporter import exporter_int8

CONFIGS = [
    ("MobileNetV2 finale", {"nom": "mobilenetv2", "couche": None, "alpha": 1.0}),
    ("MobileNetV2 bloc 13", {"nom": "mobilenetv2", "couche": "block_13_expand_relu", "alpha": 1.0}),
    ("MobileNetV2 bloc 6", {"nom": "mobilenetv2", "couche": "block_6_expand_relu", "alpha": 1.0}),
    ("MobileNetV2 a=0.35", {"nom": "mobilenetv2", "couche": None, "alpha": 0.35}),
    ("EfficientNetB0", {"nom": "efficientnetb0", "couche": None, "alpha": 1.0}),
    ("ResNet50", {"nom": "resnet50", "couche": None, "alpha": 1.0}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--par-classe", type=int, default=0, help="0 = tout le découpage ; N = N images/classe")
    a = ap.parse_args()
    p = charger_params()
    df = lire_decoupage(); exiger_jeux(df)
    tr = echantillon_par_classe(df[df["jeu"] == "entrainement"], a.par_classe, 0)
    va = echantillon_par_classe(df[df["jeu"] == "validation"], a.par_classe, 0)
    ytr, yva = tr["classe"].map(IDX).to_numpy(), va["classe"].map(IDX).to_numpy()
    e, res = p["entrainement"], []
    for nom, c in CONFIGS:
        cfg = {**c, "taille": p["modele"]["taille"]}
        t0 = time.time()
        Xtr = embeddings(cfg, tr["cle"].tolist(), p, verbeux=False)
        Xva = embeddings(cfg, va["cle"].tolist(), p, verbeux=False)
        W, b, _ = entrainer_tete(Xtr, ytr, Xva, yva, e["lr"], e["epoques"], e["patience"])
        acc = float(((Xva @ W + b).argmax(1) == yva).mean())
        chemin = f"modeles/dl2_{nom.replace(' ', '_').replace('=', '')}.tflite"
        info = exporter_int8(cfg, tr["cle"].tolist()[:100], chemin, p)
        lat = BaseInt8(chemin).latence_ms(charger_rgb(chemin_rgb(p, va["cle"].iloc[0]), cfg["taille"]))
        res.append({"config": nom, "dimension": int(Xtr.shape[1]), "poids_tete": int(W.size + b.size),
                    "precision_val": acc, "taille_int8_mo": info["taille_mo"], "latence_ms": lat,
                    "duree_totale_s": time.time() - t0})
        print(res[-1])
    ecrire_json("rapports/dl2_comparaison.json", res)
    plt = graphiques()
    fig, ax = plt.subplots(figsize=(8, 5))
    for r in res:
        ax.scatter(r["taille_int8_mo"], r["precision_val"], s=40 + 4 * r["latence_ms"])
        ax.annotate(r["config"], (r["taille_int8_mo"], r["precision_val"]), fontsize=7)
    ax.set_xlabel("taille de la base int8 (Mo)"); ax.set_ylabel("précision de validation")
    ax.set_title("DL2 : compromis précision / taille (taille du point = latence)")
    fig.tight_layout(); fig.savefig("rapports/dl2_compromis.png", dpi=120)


if __name__ == "__main__":
    main()
