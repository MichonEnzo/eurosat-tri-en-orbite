"""D2 -- Contrat de données (Pandera) : toute donnée non conforme bloque le pipeline."""
try:
    import pandera.pandas as pa
except ImportError:                      # anciennes versions de pandera
    import pandera as pa

from common import BANDES, CLASSES

COLS_MOY = {f"moy_{b}": pa.Column(float, pa.Check.ge(0), nullable=False) for b in BANDES}

SCHEMA = pa.DataFrameSchema(
    {
        "cle": pa.Column(str, unique=True),                                   # une ligne = une image
        "classe": pa.Column(str, pa.Check.isin(CLASSES)),
        "fichier": pa.Column(str),
        "crs": pa.Column(str, pa.Check.str_matches(r"^EPSG:\d+$")),
        "largeur": pa.Column(int, pa.Check.eq(64)),
        "hauteur": pa.Column(int, pa.Check.eq(64)),
        "nb_bandes": pa.Column(int, pa.Check.eq(13)),
        "lon": pa.Column(float, pa.Check.in_range(-25, 45)),                  # Europe
        "lat": pa.Column(float, pa.Check.in_range(27, 72)),                  # 27 : îles Canaries (Espagne), cf. D2
        # --- règles ajoutées (D2 Q3) : à justifier par vos observations dans le journal ---
        "ndvi_med": pa.Column(float, pa.Check.in_range(-1, 1), nullable=False),   # NDVI défini sur [-1, 1]
        **COLS_MOY,
        # Cirrus (B10) : bande d'absorption, quasi nulle au sol (médiane 11, max 156 sur EuroSAT). Une valeur forte
        # signale un mauvais ordre des bandes (ex. SWIR lu comme B10) ou un fichier corrompu.
        "moy_B10": pa.Column(float, [pa.Check.ge(0), pa.Check.le(500)], nullable=False),
    },
    checks=[pa.Check(lambda df: (df["moy_B08"] > 0).all(),
                     error="image proche IR nulle (fichier corrompu ?)")],
    strict=False,
)
