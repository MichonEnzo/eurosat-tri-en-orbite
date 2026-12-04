"""D1 -- Compare une copie (A) à la référence (B), manifestes joints sur « classe/fichier » (pas sur le chemin).

Signale aussi ce qui fausserait la jointure : fichiers en double dans une même copie (même « classe/fichier »
à plusieurs endroits, par ex. dans un sous-dossier de découpage train/test) et fichiers rangés hors des 10 classes.
"""
import sys

import pandas as pd

from common import CLASSES, ecrire_json


def charger(chemin):
    df = pd.read_parquet(chemin)
    if df.empty or "cle" not in df.columns:
        sys.exit(f"Manifeste vide : {chemin}. Relancez d1_ingerer.py sur un dossier qui contient les images décompressées.")
    df["classe"] = df["cle"].str.split("/").str[0]
    return df


def doublons(df):
    """Clés présentes plusieurs fois ; « identiques » si toutes leurs copies ont la même empreinte."""
    d = df[df.duplicated("cle", keep=False)]
    n_emp = d.groupby("cle")["sha256"].nunique()
    return {"cles_en_double": int(n_emp.size), "fichiers_en_trop": int(len(d) - n_emp.size),
            "doublons_contenu_different": int((n_emp > 1).sum()),
            "exemples": d.sort_values("cle")[["cle", "chemin"]].head(6).to_dict(orient="records")}


def resume(df):
    return {"fichiers": int(len(df)), "par_extension": df["extension"].value_counts().to_dict(),
            "hors_des_10_classes": int((~df["classe"].isin(CLASSES)).sum()),
            "dossiers_hors_classes": sorted(df.loc[~df["classe"].isin(CLASSES), "classe"].unique().tolist())[:10],
            "doublons": doublons(df)}


def repartition(df):
    """Compte les fichiers par classe, préfixe du nom (avant le dernier « _ ») et extension."""
    if df.empty:
        return {}
    nom = df["cle"].str.split("/").str[1]
    ext = nom.str.extract(r"(\.[^.]+)$")[0].str.lower()
    prefixe = nom.str.replace(r"_[^_]*$", "", regex=True)
    cle = df["cle"].str.split("/").str[0] + " / " + prefixe + " / " + ext
    return {k: int(v) for k, v in cle.value_counts().head(20).items()}


def main(chemin_a, chemin_b):
    a, b = charger(chemin_a), charger(chemin_b)
    ra, rb = resume(a), resume(b)
    # Comparaison sur les fichiers d'images rangés dans les 10 classes, une ligne par clé
    ua = a[a["classe"].isin(CLASSES)].drop_duplicates("cle")
    ub = b[b["classe"].isin(CLASSES)].drop_duplicates("cle")
    m = ua.merge(ub, on="cle", how="outer", suffixes=("_a", "_b"), indicator=True)
    manquants = m[m["_merge"] == "right_only"]          # dans la référence, absents de la copie A
    en_trop = m[m["_merge"] == "left_only"]
    communs = m[m["_merge"] == "both"]
    differents = communs[communs["sha256_a"] != communs["sha256_b"]]
    rapport = {"copie_a": chemin_a, "reference_b": chemin_b, "copie": ra, "reference": rb,
               "cles_uniques_a": int(len(ua)), "cles_uniques_b": int(len(ub)),
               "manquants_dans_a": int(len(manquants)), "en_trop_dans_a": int(len(en_trop)),
               "contenu_different": int(len(differents)),
               "exemples_manquants": manquants["cle"].head(10).tolist(),
               "exemples_en_trop": en_trop["cle"].head(10).tolist(),
               "exemples_differents": differents["cle"].head(10).tolist(),
               "repartition_en_trop": repartition(en_trop), "repartition_manquants": repartition(manquants)}
    rapport["conforme"] = bool(rapport["manquants_dans_a"] == rapport["en_trop_dans_a"] == rapport["contenu_different"] == 0
                               and ra["doublons"]["fichiers_en_trop"] == 0 and ra["hors_des_10_classes"] == 0)
    ecrire_json("rapports/d1_comparaison.json", rapport)

    for nom, r in [("COPIE A", ra), ("REFERENCE B", rb)]:
        d = r["doublons"]
        print(f"{nom:12s} {r['fichiers']} fichiers {r['par_extension']} ; hors des 10 classes : {r['hors_des_10_classes']} "
              f"{r['dossiers_hors_classes'] or ''}; doublons : {d['fichiers_en_trop']} fichiers en trop "
              f"({d['doublons_contenu_different']} au contenu différent)")
        for e in d["exemples"][:4]:
            print(f"             ex. {e['chemin']}")
    print(f"clés uniques : A {len(ua)}, B {len(ub)}")
    print(f"manquants dans A : {len(manquants)}   en trop dans A : {len(en_trop)}   contenu différent : {len(differents)}")
    for titre, cles in [("manquants", rapport["exemples_manquants"]), ("en trop", rapport["exemples_en_trop"]),
                        ("différents", rapport["exemples_differents"])]:
        if cles:
            print(f"  ex. {titre} : {', '.join(cles[:5])}")
    for titre, rep in [("répartition des fichiers en trop", rapport["repartition_en_trop"]),
                       ("répartition des fichiers manquants", rapport["repartition_manquants"])]:
        if rep:
            print(f"  {titre} (classe / préfixe du nom / extension : nombre) :")
            for k, v in rep.items():
                print(f"     {k} : {v}")
    print("CONFORME" if rapport["conforme"] else "NON CONFORME : détails dans rapports/d1_comparaison.json")
    sys.exit(0 if rapport["conforme"] else 1)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage : python d1_comparer.py data/manifeste_kaggle.parquet data/manifeste_reference.parquet")
    main(sys.argv[1], sys.argv[2])
