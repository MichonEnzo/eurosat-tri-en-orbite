# Plan du rapport final (10 pages maximum, rendu sous 48 h)

Contraintes du sujet : trois parties ; **deep learning ≥ ½**, **données ≥ ¼** ; sous chaque tableau, la commande et le commit qui le reproduisent.

| Partie | Pages | Contenu | Sources (`docs/rapport/`) |
|---|---|---|---|
| 1. Données | 2,5–3 | Source vérifiée (D1) ; contrat et règles ajoutées (D2) ; exploration et hypothèses (D3) ; découpage spatial, empreinte, écart au hasard (D4) | D1–D4 |
| 2. Deep learning | 5–5,5 | DL1 (tête, cache) ; DL2 (bases/coupes, compromis) ; DL3 (projection, Grad-CAM, erreurs reliées aux données) ; DL4 (courbe, transfert négatif ?) ; DL5 (gain/coût) ; DL6 en bonus | DL1–DL6 |
| 3. MLOps | 1,5–2 | Pipeline DVC + MLflow (M1) ; int8 mesuré comme à bord (M2) ; contrôles bloquants, paquet « tête seule », ombre, retour arrière (M3) | M1–M4 |

Annexes : `dvc dag`, fiche de décision J2 (`docs/fiche_decision_J2.md`).

Figures attendues : d2_carte.png, d3_*.png, d4_carte_jeux.png, confusion.png, dl2_compromis.png, dl3_projection.png, dl3_gradcam.png, dl3_erreurs.png, dl4_courbe.png, tableau issu de dl5_finetuning.json.
