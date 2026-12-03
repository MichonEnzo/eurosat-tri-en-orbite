# DL2 – Quoi transférer : quelle base, coupée où ?

*2ᵉ partie – Deep learning · créneau S2 · 4 h 00 · 45 min*

## Objectif
Comparer plusieurs bases pré-entraînées et plusieurs points de coupure sur le compromis précision / taille / temps.

## Commandes
```bash
python dl2_comparer_bases.py   # 20-40 min sur CPU ; --par-classe 300 pour aller plus vite
```

## Résultats
- `rapports/dl2_comparaison.json` et `dl2_compromis.png` (précision de validation, taille int8, latence)

## Réponses aux questions

**Compléter la dernière colonne (poids de la tête = 10 × (d + 1))**

| Configuration | Carte (entrée 96) | d | Poids de la tête |
|---|---|---|---|
| MobileNetV2, sortie finale | 3×3 | 1 280 | 12 810 |
| block_13_expand_relu | 6×6 | 576 | **5 770** |
| block_6_expand_relu | 12×12 | 192 | **1 930** |
| MobileNetV2 α = 0,35 | 3×3 | 1 280 | **12 810** (la dernière couche reste à 1 280 canaux quand α ≤ 1) |
| EfficientNetB0 | 3×3 | 1 280 | **12 810** |
| ResNet50 | 3×3 | 2 048 | **20 490** |

Dimensions et tailles de cartes **vérifiées en construisant les modèles**. Tailles des bases int8 mesurées sur l'architecture : MobileNetV2 ≈ 2,7 Mo, bloc 13 ≈ 0,8 Mo, bloc 6 ≈ 0,1 Mo, α = 0,35 ≈ 0,6 Mo, EfficientNetB0 ≈ 4,8 Mo, ResNet50 ≈ 24 Mo.

**Prétraitement de chaque base (`BASES` dans `dl1_embeddings.py`)**

MobileNetV2 : pixels ramenés dans [−1, +1]. EfficientNetB0 : mise à l'échelle incluse dans le modèle (préprocesseur = identité). ResNet50 : RVB → BVR et soustraction de la moyenne ImageNet. Passer des images prétraitées pour MobileNetV2 à ResNet50 ne déclenche aucune erreur mais rend les caractéristiques sans signification.

**Configuration candidate pour la carte, justifiée par `dl2_compromis.png`**

**[À COMPLÉTER après exécution]** Argumenter sur : précision de validation, taille int8 (contrainte ≤ 3 Mo dans `params.yaml`, ce qui exclut ResNet50 et EfficientNetB0), latence (≤ 80 ms) et taille de mise à jour. Une coupure précoce réduit à la fois la tête et la base.

## Conclusion de l'étape
[À COMPLÉTER par le groupe]
