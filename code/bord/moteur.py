"""Moteur de bord. Le MÊME code sert à l'entraînement et en vol (charger_rgb, tête NumPy, base int8)."""
import time

import numpy as np
from PIL import Image


def charger_rgb(chemin, taille=96):
    """JPEG 64x64 -> float32 (taille, taille, 3) en valeurs 0..255.
    Utilisé à l'entraînement ET à bord : un redimensionnement différent fausserait silencieusement les caractéristiques."""
    with Image.open(chemin) as im:
        im = im.convert("RGB").resize((taille, taille), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32)


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def tete_numpy(x, W, b):
    """p = softmax(xW + b) ; W : (d, 10) -- 10 x (d + 1) poids appris."""
    return softmax(np.asarray(x, dtype=np.float32) @ W + b)


def quantifier_tete(W, b):
    """Tête int8 symétrique : W ≈ s * q, un seul facteur d'échelle s pour tout le tenseur."""
    s = float(np.abs(W).max() / 127.0) or 1.0
    q = np.clip(np.round(W / s), -127, 127).astype(np.int8)
    return q, np.float32(s), np.asarray(b, dtype=np.float32)


def charger_tete(chemin):
    """Lit une tête float32 (W, b) ou quantifiée (W_q, echelle, b)."""
    d = np.load(chemin)
    if "W_q" in d.files:
        return d["W_q"].astype(np.float32) * float(d["echelle"]), d["b"].astype(np.float32)
    return d["W"].astype(np.float32), d["b"].astype(np.float32)


class BaseInt8:
    """Base MobileNetV2 (ou autre) quantifiée en int8, exécutée avec LiteRT / TFLite."""

    def __init__(self, chemin):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
        self.it = Interpreter(model_path=str(chemin))
        self.it.allocate_tensors()
        self.ei = self.it.get_input_details()[0]
        self.eo = self.it.get_output_details()[0]
        self.taille = int(self.ei["shape"][1])

    def caracteristiques(self, img):
        """img : float32 (H, W, 3) en 0..255 -> vecteur de caractéristiques float32 (déquantifié)."""
        x = img[None].astype(np.float32)
        dt = self.ei["dtype"]
        if dt != np.float32:
            s, z = self.ei["quantization"]
            info = np.iinfo(dt)
            x = np.clip(np.round(x / s + z), info.min, info.max).astype(dt)
        self.it.set_tensor(self.ei["index"], x)
        self.it.invoke()
        y = self.it.get_tensor(self.eo["index"])[0]
        if self.eo["dtype"] != np.float32:
            so, zo = self.eo["quantization"]
            y = (y.astype(np.float32) - zo) * so
        return y.astype(np.float32)

    def latence_ms(self, img, n=30):
        t = []
        for _ in range(n):
            t0 = time.perf_counter()
            self.caracteristiques(img)
            t.append((time.perf_counter() - t0) * 1000)
        return float(np.median(t))
