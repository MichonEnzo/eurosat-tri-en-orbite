"""M2 -- Quantification int8 de la BASE (sans la tête), calibrée sur l'entraînement ; précision mesurée comme à bord :
base int8 (LiteRT) + tête en NumPy. Le test n'est PAS touché ici (voir j2_mesure_test.py)."""
import argparse
import os
import pathlib

import numpy as np
import tensorflow as tf

from bord.moteur import BaseInt8, charger_rgb, charger_tete, tete_numpy
from common import charger_params, chemin_rgb, ecrire_json, exiger, exiger_jeux, lire_decoupage, lire_json
from dl1_embeddings import cfg_depuis_params, construire_base
from suivi import tracer


def exporter_int8(cfg, cles_calibration, sortie, p):
    """Convertit base_gap en .tflite entièrement int8. cles_calibration doit venir de l'ENTRAÎNEMENT."""
    base = construire_base(cfg["taille"], cfg["alpha"], cfg["nom"], cfg["couche"])

    def jeu_representatif():
        for c in cles_calibration:
            yield [charger_rgb(chemin_rgb(p, c), cfg["taille"])[None]]

    conv = tf.lite.TFLiteConverter.from_keras_model(base)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = jeu_representatif
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    pathlib.Path(sortie).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(sortie).write_bytes(conv.convert())
    return {"taille_octets": os.path.getsize(sortie), "taille_mo": os.path.getsize(sortie) / 1e6}


def chaine_bord(base_int8, W, b, cles, p, taille):
    """Prédictions à travers la chaîne embarquée : charger_rgb -> base int8 -> tête NumPy."""
    pred = []
    for c in cles:
        f = base_int8.caracteristiques(charger_rgb(chemin_rgb(p, c), taille))
        pred.append(int(tete_numpy(f, W, b).argmax()))
    return np.array(pred)


def main():
    from dl1_tete import IDX
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-calib", type=int, default=200)
    ap.add_argument("--n-eval", type=int, default=2000, help="images de validation pour mesurer la chaîne int8")
    ap.add_argument("--sortie", default="modeles/base_int8.tflite")
    a = ap.parse_args()
    exiger("modeles/tete.npz", "rapports/metriques.json")
    p = charger_params(); cfg = cfg_depuis_params(p); df = lire_decoupage(); exiger_jeux(df)
    tr = df[df["jeu"] == "entrainement"]
    tr = tr.sample(min(a.n_calib, len(tr)), random_state=0)
    info = exporter_int8(cfg, tr["cle"].tolist(), a.sortie, p)
    base8 = BaseInt8(a.sortie)
    W, b = charger_tete("modeles/tete.npz")
    va = df[df["jeu"] == "validation"]
    va = va.sample(min(a.n_eval, len(va)), random_state=0)
    pred = chaine_bord(base8, W, b, va["cle"].tolist(), p, cfg["taille"])
    y = va["classe"].map(IDX).to_numpy()
    img = charger_rgb(chemin_rgb(p, va["cle"].iloc[0]), cfg["taille"])
    float32 = lire_json("rapports/metriques.json")["precision_val"]
    res = {**info, "precision_val_int8": float((pred == y).mean()), "precision_val_float32_keras": float32,
           "n_eval": int(len(y)), "latence_mediane_ms": base8.latence_ms(img),
           "taille_tete_float32_ko": (W.size + b.size) * 4 / 1024,
           "base": cfg["nom"], "couche": cfg["couche"], "alpha": cfg["alpha"]}
    res["perte_quantification_points"] = 100 * (float32 - res["precision_val_int8"])
    ecrire_json("rapports/export.json", res)
    print(res)
    tracer("export_int8", cfg, {k: v for k, v in res.items() if isinstance(v, (int, float))}, ["rapports/export.json"])


if __name__ == "__main__":
    main()
