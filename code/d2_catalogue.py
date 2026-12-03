"""D2 -- Catalogue géographique : une ligne par GeoTIFF (CRS, position WGS84, stats par bande)."""
import pathlib

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform

from common import BANDES, CLASSES, DATA, IDX_B04, IDX_B08, cle_image, charger_params, graphiques


def main():
    p = charger_params()
    racine = pathlib.Path(p["donnees"]["racine_ms"])
    n = p["donnees"]["echantillon"]
    fichiers = []
    for c in CLASSES:
        fs = sorted((racine / c).glob("*.tif"))
        fichiers += fs[:n] if n else fs
    lignes = []
    for i, f in enumerate(fichiers, 1):
        with rasterio.open(f) as src:
            a = src.read().astype("float32")                       # (bandes, H, W)
            cx, cy = src.xy(src.height // 2, src.width // 2)       # centre, dans le CRS d'origine
            lon, lat = transform(src.crs, "EPSG:4326", [cx], [cy])  # -> WGS84
            ndvi = (a[IDX_B08] - a[IDX_B04]) / np.maximum(a[IDX_B08] + a[IDX_B04], 1e-6)
            ligne = {"cle": cle_image(f.parent.name, f.name), "classe": f.parent.name, "fichier": f.name,
                     "crs": str(src.crs), "largeur": src.width, "hauteur": src.height,
                     "nb_bandes": src.count, "lon": lon[0], "lat": lat[0],
                     "ndvi_med": float(np.median(ndvi))}
            for k, b in enumerate(BANDES[:a.shape[0]]):
                ligne[f"moy_{b}"] = float(a[k].mean())
            lignes.append(ligne)
        if i % 3000 == 0:
            print(f"  {i}/{len(fichiers)}")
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


if __name__ == "__main__":
    main()
