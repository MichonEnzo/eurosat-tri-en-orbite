"""Tests de la chaîne de bord (sans télécharger de poids ImageNet : POIDS_BASE=none)."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bord.moteur import charger_rgb, charger_tete, quantifier_tete, softmax, tete_numpy  # noqa: E402


def test_softmax_somme_un():
    p = softmax(np.random.randn(4, 10))
    assert np.allclose(p.sum(1), 1)


def test_nombre_de_poids_tete():
    assert 10 * (1280 + 1) == 12810
    assert 10 * (2048 + 1) == 20490       # ResNet50
    assert 10 * (576 + 1) == 5770         # coupe au bloc 13
    assert 10 * (192 + 1) == 1930         # coupe au bloc 6


def test_quantification_tete_proche(tmp_path):
    rng = np.random.default_rng(0)
    W, b = rng.normal(size=(1280, 10)).astype(np.float32), rng.normal(size=10).astype(np.float32)
    q, s, bb = quantifier_tete(W, b)
    f = tmp_path / "t.npz"; np.savez(f, W_q=q, echelle=s, b=bb)
    W2, _ = charger_tete(f)
    assert np.abs(W - W2).max() <= float(s) / 2 + 1e-6
    x = rng.normal(size=(50, 1280)).astype(np.float32)
    assert (tete_numpy(x, W, b).argmax(1) == tete_numpy(x, W2, bb).argmax(1)).mean() > 0.95
    assert f.stat().st_size < 16 * 1024   # paquet « environ 13 Kio »


def test_charger_rgb_forme(tmp_path):
    from PIL import Image
    Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)).save(tmp_path / "a.jpg")
    x = charger_rgb(tmp_path / "a.jpg", 96)
    assert x.shape == (96, 96, 3) and x.dtype == np.float32 and x.max() <= 255


def test_manifeste_detecte_une_modification(tmp_path, monkeypatch):
    import bord.inference_bord as ib
    base = tmp_path / "base.tflite"; base.write_bytes(b"base")
    paquet = tmp_path / "tete_v1.npz"
    np.savez(paquet, W_q=np.zeros((4, 10), np.int8), echelle=np.float32(1), b=np.zeros(10, np.float32))
    man = {"version": 1, "empreinte_paquet": ib.sha256(paquet), "empreinte_base": ib.sha256(base)}
    paquet.with_suffix(".manifeste.json").write_text(json.dumps(man))
    monkeypatch.setattr(ib, "BASE", base); monkeypatch.setattr(ib, "ETAT", tmp_path / "etat.json")
    monkeypatch.setattr(ib, "TETES", tmp_path / "tetes")
    ib.installer(paquet)                                      # intact : accepté
    assert ib.etat()["active"] == "v1"
    octets = bytearray(paquet.read_bytes()); octets[-1] ^= 1; paquet.write_bytes(bytes(octets))
    with pytest.raises(SystemExit):
        ib.installer(paquet)                                  # un octet modifié : refusé
    base.write_bytes(b"autre base")
    man["empreinte_paquet"] = ib.sha256(paquet); paquet.with_suffix(".manifeste.json").write_text(json.dumps(man))
    with pytest.raises(SystemExit):
        ib.installer(paquet)                                  # base différente : refusé


def test_base_sans_poids_et_forme():
    pytest.importorskip("tensorflow")
    os.environ["POIDS_BASE"] = "none"
    import importlib
    import dl1_embeddings
    importlib.reload(dl1_embeddings)
    m = dl1_embeddings.construire_base(96, 1.0, "mobilenetv2")
    assert m.output_shape == (None, 1280)
    m2 = dl1_embeddings.construire_base(96, 1.0, "mobilenetv2", "block_13_expand_relu", gap=False)
    assert m2.output_shape == (None, 6, 6, 576)
