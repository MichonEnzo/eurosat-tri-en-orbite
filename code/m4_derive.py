"""M4 (bonus) -- Détection de dérive sans étiquettes : indice PSI (confiance et sorties de la base)."""
import numpy as np

from common import charger_params, ecrire_json, exiger, lire_decoupage
from dl1_embeddings import cfg_depuis_params, embeddings
from dl1_tete import IDX


def psi(ref, nouv, bins=10):
    """PSI = somme (p_nouv - p_ref) * ln(p_nouv / p_ref), sur des classes définies par les quantiles de ref."""
    q = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    q[0], q[-1] = -np.inf, np.inf
    pr = np.clip(np.histogram(ref, q)[0] / len(ref), 1e-4, None)
    pn = np.clip(np.histogram(nouv, q)[0] / len(nouv), 1e-4, None)
    return float(np.sum((pn - pr) * np.log(pn / pr)))


def main():
    exiger("modeles/tete.npz")
    p = charger_params(); cfg = cfg_depuis_params(p); df = lire_decoupage()
    if not (df["jeu"] == "derive").any():
        raise SystemExit("Aucune image 'derive' : définissez decoupage.region_exclue puis relancez dvc repro.")
    d = np.load("modeles/tete.npz"); W, b = d["W"], d["b"]
    X = {j: embeddings(cfg, df[df["jeu"] == j]["cle"].tolist(), p, verbeux=False) for j in ["validation", "derive"]}
    conf, acc = {}, {}
    for j, x in X.items():
        z = x @ W + b; z = np.exp(z - z.max(1, keepdims=True)); conf[j] = (z / z.sum(1, keepdims=True)).max(1)
        acc[j] = float(((x @ W + b).argmax(1) == df[df["jeu"] == j]["classe"].map(IDX).to_numpy()).mean())
    top = np.argsort(-X["validation"].var(0))[:20]
    psi_base = [psi(X["validation"][:, k], X["derive"][:, k]) for k in top]
    res = {"psi_confiance": psi(conf["validation"], conf["derive"]),
           "psi_base_moyen_top20": float(np.mean(psi_base)), "precision_validation": acc["validation"],
           "precision_region_exclue": acc["derive"], "n_derive": int(len(X["derive"])),
           "lecture": "PSI < 0.1 stable ; 0.1-0.25 dérive modérée ; > 0.25 dérive forte (seuils usuels)"}
    ecrire_json("rapports/m4_derive.json", res); print(res)


if __name__ == "__main__":
    main()
