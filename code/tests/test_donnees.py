"""Tests du contrat de données (D2) : chaque règle doit casser quand on casse une ligne."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import BANDES  # noqa: E402
from contrat import SCHEMA  # noqa: E402

try:
    import pandera.pandas as pa
except ImportError:
    import pandera as pa


def ligne(i, classe="Forest"):
    d = {"cle": f"{classe}/{classe}_{i}", "classe": classe, "fichier": f"{classe}_{i}.tif",
         "crs": "EPSG:32632", "largeur": 64, "hauteur": 64, "nb_bandes": 13,
         "lon": 9.0 + i * 0.01, "lat": 45.0, "ndvi_med": 0.6}
    d.update({f"moy_{b}": 1000.0 for b in BANDES})
    d["moy_B10"] = 15.0                       # cirrus : quasi nul
    return d


@pytest.fixture
def df():
    return pd.DataFrame([ligne(i) for i in range(5)])


def test_donnees_valides(df):
    SCHEMA.validate(df, lazy=True)


@pytest.mark.parametrize("col,valeur", [
    ("classe", "Volcano"), ("crs", "UTM32"), ("largeur", 63), ("nb_bandes", 3),
    ("lon", 120.0), ("lat", -10.0), ("lat", 19.1), ("ndvi_med", 1.7), ("moy_B04", -5.0),
    ("moy_B10", 1800.0),                     # SWIR lu à la place du cirrus : mauvais ordre des bandes
])
def test_une_regle_casse(df, col, valeur):
    df = df.copy(); df.loc[0, col] = valeur
    with pytest.raises(pa.errors.SchemaErrors):
        SCHEMA.validate(df, lazy=True)


def test_canaries_acceptees(df):            # Gran Canaria (~28° N) fait partie d'EuroSAT
    df = df.copy(); df.loc[0, "lat"] = 28.0; df.loc[0, "lon"] = -15.7
    SCHEMA.validate(df, lazy=True)


def test_cle_dupliquee(df):
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(pa.errors.SchemaErrors):
        SCHEMA.validate(df, lazy=True)


def test_image_proche_ir_nulle(df):          # règle ajoutée : moy_B08 > 0
    df = df.copy(); df.loc[2, "moy_B08"] = 0.0
    with pytest.raises(pa.errors.SchemaErrors):
        SCHEMA.validate(df, lazy=True)


def test_decoupage_spatial_sans_fuite():
    from common import charger_params
    from d4_decouper import decouper
    p = charger_params(os.path.join(os.path.dirname(__file__), "..", "params.yaml"))
    df = pd.DataFrame([ligne(i) for i in range(400)])
    df["lon"] = [i * 0.05 for i in range(400)]
    out = decouper(df, p, mode="spatial")
    assert (out.groupby("bloc")["jeu"].nunique() == 1).all(), "un bloc ne doit appartenir qu'à un seul jeu"
