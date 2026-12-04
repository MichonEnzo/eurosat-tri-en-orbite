# DL1 – Extraction de caractéristiques : base gelée, nouvelle tête

*2ᵉ partie – Deep learning · créneau S1 · 2 h 30 · 1 h*

## Objectif
MobileNetV2 pré-entraînée sans sa tête, gelée ; nouvelle tête GAP + Dense(10) ; arrêt anticipé ; cache des caractéristiques.

## Commandes
```bash
python dl1_embeddings.py   # base gelée -> cache
python dl1_embeddings.py   # 2e passage : « à calculer : 0 »
python dl1_tete.py          # -> modeles/tete.npz, rapports/metriques.json, confusion.png
```

## Résultats
- **Cache des caractéristiques** (MobileNetV2 ImageNet, entrée 96 × 96, CPU) : 27 000 images calculées en **52,3 s (1,9 ms/image)** au
  premier passage ; au second passage : « à calculer : 0 » (27 000 déjà présentes, aucun recalcul). Clé du cache : `2871e4112a`.
- Durée d'entraînement de la tête : [À COMPLÉTER depuis `rapports/metriques.json`]
- Précision de validation (spatial) : [À COMPLÉTER] ; (aléatoire, via `d4_ecart.py`) : [À COMPLÉTER]
- Tête : 10 × (1 280 + 1) = 12 810 poids

## Réponses aux questions

**Taille de la dernière carte de MobileNetV2 avec 96×96, puis avec 224×224 ?**

MobileNetV2 réduit la résolution d'un facteur 32 : **96 → 3×3** (×1 280 canaux) et **224 → 7×7**. Vérifié en construisant le modèle (sortie `(None, 3, 3, 1280)` et `(None, 7, 7, 1280)`).

**Pourquoi le cache interdit-il l'augmentation à la volée ? Comment DL5 contourne-t-il ?**

Le cache stocke les caractéristiques d'**une** version fixe de chaque image ; une rotation ou un retournement aléatoire change l'image donc ses caractéristiques, qu'il faudrait recalculer à chaque époque, ce qui supprime l'intérêt du cache. DL5 construit un modèle de bout en bout où `RandomFlip`/`RandomRotation` sont des couches placées avant la base : l'augmentation est appliquée à chaque passage, la base étant (en partie) réentraînée.

**Pourquoi rien à recalculer en changeant de découpage ?**

La base est gelée : la sortie pour une image ne dépend que de l'image et de la configuration de la base (nom, coupure, taille, α, poids), pas du découpage ni de la tête. Le cache est indexé par image et par configuration, donc seuls le découpage et la tête changent.

**charger_rgb sert à l'entraînement et à bord : et si les deux redimensionnaient différemment ?**

Les caractéristiques calculées à bord ne correspondraient pas à celles sur lesquelles la tête a été apprise (décalage de distribution : flou, netteté, bords différents). Aucune erreur ne serait levée, la précision chuterait en silence. D'où une seule fonction, `bord/moteur.charger_rgb`, importée par les deux côtés.

**Matrice de confusion et hypothèses de D3**

[À COMPLÉTER après exécution : classes confondues, lien avec signatures spectrales et NDVI, hypothèses H1–H3 confirmées ou non]

## Conclusion de l'étape
[À COMPLÉTER par le groupe]
