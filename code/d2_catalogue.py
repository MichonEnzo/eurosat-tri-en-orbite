"""D2 -- Catalogue géographique : une ligne par GeoTIFF (CRS, position WGS84, stats par bande)."""
import sys

import numpy as np
import pandas as pd

from common import (BANDES, CLASSES, DATA, IDX_B04, IDX_B08, charger_params, cle_image, ecrire_json, graphiques,
                    racine_ms)

try:
    import rasterio
    from rasterio.warp import transform
except ImportError:
    sys.exit("rasterio n'est pas installé : pip install rasterio")


def main():
    p = charger_params()
    racine = racine_ms(p)                      # tolère un dossier intermédiaire, sinon message clair
    n = p["donnees"]["echantillon"]
    fichiers = []
    for c in CLASSES:
        fs = sorted(f for f in (racine / c).glob("*") if f.suffix.lower() in {".tif", ".tiff"}) if (racine / c).is_dir() else []
        if not fs:
            print(f"Attention : aucune image .tif dans {racine / c}")
        fichiers += fs[:n] if n else fs
    if not fichiers:
        sys.exit(f"Aucun GeoTIFF trouvé sous {racine}.")
    print(f"{len(fichiers)} GeoTIFF à lire dans {racine}")
    lignes, erreurs = [], []
    for i, f in enumerate(fichiers, 1):
        try:
            with rasterio.open(f) as src:
                a = src.read().astype("float32")                       # (bandes, H, W)
                if src.crs is None:
                    raise ValueError("pas de système de coordonnées (CRS)")
                cx, cy = src.xy(src.height // 2, src.width // 2)       # centre, dans le CRS d'origine
                lon, lat = transform(src.crs, "EPSG:4326", [cx], [cy])  # -> WGS84
                ndvi = (a[IDX_B08] - a[IDX_B04]) / np.maximum(a[IDX_B08] + a[IDX_B04], 1e-6) if a.shape[0] > IDX_B08 else np.full(1, np.nan)
                ligne = {"cle": cle_image(f.parent.name, f.name), "classe": f.parent.name, "fichier": f.name,
                         "crs": str(src.crs), "largeur": src.width, "hauteur": src.height,
                         "nb_bandes": src.count, "lon": float(lon[0]), "lat": float(lat[0]),
                         "ndvi_med": float(np.median(ndvi))}
                for k, b in enumerate(BANDES):
                    ligne[f"moy_{b}"] = float(a[k].mean()) if k < a.shape[0] else np.nan
                lignes.append(ligne)
        except Exception as e:                                         # fichier illisible : noté, pas bloquant ici
            erreurs.append({"fichier": str(f), "erreur": str(e)[:200]})
        if i % 3000 == 0:
            print(f"  {i}/{len(fichiers)}")
    if erreurs:
        ecrire_json("rapports/d2_fichiers_illisibles.json", erreurs)
        print(f"Attention : {len(erreurs)} fichiers illisibles (liste dans rapports/d2_fichiers_illisibles.json), "
              f"ex. {erreurs[0]}")
    if not lignes:
        sys.exit("Aucun GeoTIFF n'a pu être lu : vérifiez que ce sont bien les fichiers .tif à 13 bandes d'EuroSAT_MS.")
    df = pd.DataFrame(lignes)
    DATA.mkdir(exist_ok=True)
    df.to_parquet(DATA / "catalogue.parquet", index=False)
    print(f"{len(df)} images, {df['crs'].nunique()} CRS différents")
    print(df["crs"].value_counts().to_string())

    plt = graphiques()
    fig, ax = plt.subplots(figsize=(8, 7))
    for c in CLASSES:
        d = df[df["classe"] == c]
        ax.scatter(d["lon"], d["lat"], s=2, label=c)
    ax.set_xlabel("longitude (WGS84)"); ax.set_ylabel("latitude (WGS84)")
    ax.set_title("Position des images EuroSAT"); ax.legend(markerscale=5, fontsize=7)
    fig.tight_layout(); fig.savefig("rapports/d2_carte.png", dpi=120)
    print("-> data/catalogue.parquet, rapports/d2_carte.png ; étape suivante : python d2_valider.py")


if __name__ == "__main__":
    main()
