# DL3 – Voir ce que la base a appris, analyser les erreurs

*2ᵉ partie – Deep learning · créneau S2 · 4 h 45 · 45 min*

## Objectif
Projeter les caractéristiques (PCA/t-SNE + silhouette), Grad-CAM, puis analyser les erreurs en revenant aux images.

## Commandes
```bash
python dl3_visualiser.py   # -> dl3_projection.png, dl3_gradcam.png, dl3_erreurs.png, dl3.json
```

## Résultats
- Silhouette : [À COMPLÉTER] ; précision par classe : `dl3.json` ; comptage des erreurs : tableau du journal

## Réponses aux questions

**Classes qui se chevauchent dans la projection ; cohérence avec la confusion de DL1**

**[À COMPLÉTER]** Comparer `dl3_projection.png` et `confusion.png`.

**Silhouette avec `couche: block_13_expand_relu`**

**[À COMPLÉTER]** Refaire DL1 + DL3 avec `modele.couche: block_13_expand_relu` (une seule chose change).

**Pourquoi le Grad-CAM est-il si grossier ? Comment l'affiner, à quel coût ?**

La carte est celle de la dernière couche convolutive : **3×3** pour une entrée 96×96 (facteur de réduction 32), agrandie par interpolation. Pour l'affiner : (a) **couper plus tôt** (block_13 → 6×6, block_6 → 12×12), au prix de caractéristiques moins sémantiques ; (b) **agrandir l'entrée** (224 → 7×7), coût en calcul ×(224/96)² ≈ 5,4. Avec une tête GAP + linéaire, αₖ vaut exactement Wₖ,c / Z : le Grad-CAM est ici un simple mélange pondéré des cartes.

**Analyse des erreurs les plus sûres d'elles (`dl3_erreurs.png`)**

Pour chacune des 16 erreurs, classer : erreur du réseau / image ambiguë (deux classes visibles) / étiquette douteuse. **[À COMPLÉTER : décomptes]** Ne **pas** corriger d'étiquettes : noter les cas et leur nombre.

**Précision par classe contre NDVI et signatures de D3**

**[À COMPLÉTER]** Les classes les moins bien reconnues sont-elles celles dont le NDVI et les signatures se chevauchaient (H2) ?

## Conclusion de l'étape
[À COMPLÉTER par le groupe]
