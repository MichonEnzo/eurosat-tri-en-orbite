"""J2 -- UNE SEULE mesure sur le jeu de test, pour le modèle retenu. Le verrou empêche une 2e mesure."""
import argparse

from bord.moteur import BaseInt8, charger_tete
from common import DATA, charger_params, consommer_verrou_test, ecrire_json, exiger, exiger_jeux, lire_decoupage
from dl1_embeddings import cfg_depuis_params
from dl1_tete import IDX
from m2_exporter import chaine_bord


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirmer", action="store_true", help="je confirme : modèle figé, décision J2 prise")
    a = ap.parse_args()
    if not a.confirmer:
        raise SystemExit("Ajoutez --confirmer : le test ne peut être mesuré qu'une seule fois.")
    exiger("data/decoupage.parquet", "data/empreinte_test.txt", "modeles/tete.npz", "modeles/base_int8.tflite")
    exiger_jeux(lire_decoupage(), ("test",))
    p = charger_params(); cfg = cfg_depuis_params(p)
    emp = (DATA / "empreinte_test.txt").read_text().strip()
    consommer_verrou_test({"empreinte_test": emp, "base": cfg["nom"], "couche": cfg["couche"]})
    te = lire_decoupage().query("jeu == 'test'")
    W, b = charger_tete("modeles/tete.npz")
    pred = chaine_bord(BaseInt8("modeles/base_int8.tflite"), W, b, te["cle"].tolist(), p, cfg["taille"])
    y = te["classe"].map(IDX).to_numpy()
    res = {"precision_test_int8": float((pred == y).mean()), "n_test": int(len(y)), "empreinte_test": emp,
           "par_classe": {c: float((pred[y == i] == i).mean()) for c, i in IDX.items() if (y == i).any()}}
    ecrire_json("rapports/j2_test.json", res)
    print(res)


if __name__ == "__main__":
    main()
