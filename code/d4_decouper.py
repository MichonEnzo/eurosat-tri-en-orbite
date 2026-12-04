"""D4 -- Découpage entraînement / validation / test, par blocs géographiques (sans fuite spatiale)."""
import numpy as np
import pandas as pd

import sys

from common import CLASSES, DATA, charger_params, ecrire_json, graphiques, lire_catalogue, lire_json, sha256_texte

JEUX = ["entrainement", "validation", "test"]


def decouper(df, p, mode=None):
    """Renvoie df avec colonnes bloc et jeu. mode : 'spatial' | 'aleatoire'."""
    d = p["decoupage"]
    mode = mode or d["mode"]
    rng = np.random.default_rng(d["graine"])
    df = df.copy()
    t = d["taille_bloc_deg"]
    df["bloc"] = (np.floor(df["lon"] / t).astype(int).astype(str) + "_" +
                  np.floor(df["lat"] / t).astype(int).astype(str))
    df["jeu"] = ""
    reg = d.get("region_exclue")
    if reg:                                                  # bonus M4 : région mise de côté
        lo, hi, la, lb = reg
        masque = df["lon"].between(lo, hi) & df["lat"].between(la, lb)
        df.loc[masque, "jeu"] = "derive"
    libres = df["jeu"] == ""
    parts = np.array(d["parts"], dtype=float) / sum(d["parts"])
    if mode == "aleatoire":
        df.loc[libres, "jeu"] = rng.choice(JEUX, size=int(libres.sum()), p=parts)
    elif mode == "spatial":
        taille = df[libres].groupby("bloc").size()
        blocs = taille.index.to_numpy().copy()
        rng.shuffle(blocs)
        total, cumul, affect = taille.sum(), np.zeros(3), {}
        for b in blocs:                                      # glouton : le jeu le plus en retard sur sa cible
            k = int(np.argmax(parts - cumul / total))
            affect[b] = JEUX[k]
            cumul[k] += taille[b]
        df.loc[libres, "jeu"] = df.loc[libres, "bloc"].map(affect)
    else:
        raise ValueError(f"mode inconnu : {mode}")
    return df


def empreinte_test(df):
    return sha256_texte(sorted(df.loc[df["jeu"] == "test", "cle"]))


def main():
    p = charger_params()
    cat = lire_catalogue()
    if not lire_json("rapports/d2_validation.json")["conforme"]:
        sys.exit("Le contrat de données (D2) est violé : corrigez les données ou le contrat, relancez "
                 "python d2_valider.py, puis ce script. Détail : rapports/d2_validation.json")
    df = decouper(cat, p)
    df[["cle", "classe", "lon", "lat", "bloc", "jeu"]].to_parquet(DATA / "decoupage.parquet", index=False)
    emp = empreinte_test(df)
    (DATA / "empreinte_test.txt").write_text(emp + "\n")
    eff = df.groupby(["jeu", "classe"]).size().unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0)
    blocs_par_classe = df.groupby("classe")["bloc"].nunique().to_dict()
    ecrire_json("rapports/d4_decoupage.json", {
        "mode": p["decoupage"]["mode"], "taille_bloc_deg": p["decoupage"]["taille_bloc_deg"],
        "n_blocs": int(df["bloc"].nunique()), "empreinte_test": emp,
        "effectifs": eff.to_dict(orient="index"), "blocs_par_classe": blocs_par_classe})
    print(eff.to_string()); print("empreinte du test :", emp)
    print("blocs distincts par classe :", blocs_par_classe)
    for j in JEUX:
        if not (df["jeu"] == j).any():
            print(f"Attention : le jeu « {j} » est vide (taille_bloc_deg trop grande ?)")

    plt = graphiques()
    fig, ax = plt.subplots(figsize=(8, 7))
    for jeu, coul in zip(JEUX, ["tab:blue", "tab:orange", "tab:red"]):
        s = df[df["jeu"] == jeu]; ax.scatter(s["lon"], s["lat"], s=2, c=coul, label=jeu)
    ax.set_title(f"Découpage ({p['decoupage']['mode']})"); ax.legend(markerscale=5)
    fig.tight_layout(); fig.savefig("rapports/d4_carte_jeux.png", dpi=120)


if __name__ == "__main__":
    main()
