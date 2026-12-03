"""D4/DL1 -- Écart de précision de validation : découpage au hasard contre découpage spatial.
À lancer APRÈS dl1_embeddings.py (le cache est indépendant du découpage : rien à recalculer)."""
import pandas as pd

from common import DATA, charger_params, ecrire_json
from d4_decouper import decouper
from dl1_embeddings import cfg_depuis_params
from dl1_tete import charger_xy, entrainer_tete


def main():
    p = charger_params()
    cfg = cfg_depuis_params(p)
    cat = pd.read_parquet(DATA / "catalogue.parquet")
    e, res = p["entrainement"], {}
    for mode in ["aleatoire", "spatial"]:
        df = decouper(cat, p, mode)
        Xtr, ytr, _ = charger_xy(df, "entrainement", cfg, p)
        Xva, yva, _ = charger_xy(df, "validation", cfg, p)
        W, b, _ = entrainer_tete(Xtr, ytr, Xva, yva, e["lr"], e["epoques"], e["patience"])
        res[mode] = float((((Xva @ W + b).argmax(1)) == yva).mean())
        print(f"{mode:10s} précision validation = {res[mode]:.4f}")
    res["ecart_points"] = 100 * (res["aleatoire"] - res["spatial"])
    ecrire_json("rapports/d4_ecart.json", res)
    print(f"surestimation du découpage au hasard : {res['ecart_points']:.2f} points")


if __name__ == "__main__":
    main()
