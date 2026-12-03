# DL5 – Fine-tuning partiel : dégeler les derniers blocs

*2ᵉ partie – Deep learning · créneau S2 · 6 h 15 · 35 min*

## Objectif
Dégeler les k dernières couches de la base avec un pas très petit ; mesurer gain de précision et coût (poids modifiés, taille de mise à jour, temps).

## Commandes
```bash
python dl5_finetuning.py --k 20 --par-classe 300 --augmentation
# puis k = 10, 40 ; puis --lr 1e-3 avec k = 20
```

## Résultats
- `rapports/dl5_finetuning.json` (une ligne par essai) : précision avant/après, poids réentraînés, taille MAJ int8, durée : [À COMPLÉTER]

## Réponses aux questions

**Effet de k = 10, 20, 40 et de `--lr 1e-3`**

**[À COMPLÉTER]** Attendu avec lr = 1e-3 : un grand pas efface ce que la base a appris (**oubli catastrophique**), la précision peut baisser sous celle de la tête seule. Un pas de 1e-5 (100× plus petit) ajuste sans détruire.

**Pourquoi 1e-5 et pourquoi garder les BatchNorm gelées ?**

Pas : la base contient des poids déjà bons ; un grand pas les écraserait. BatchNorm : leurs moyennes/variances viennent d'ImageNet ; les réestimer sur de petits lots les rendrait instables. Dans le code : `base(x, training=False)` et `trainable = False` sur chaque `BatchNormalization`.

**Le gain justifie-t-il de passer de ~13 Kio (tête seule) à plusieurs centaines de Kio ?**

Chaque poids réentraîné de la base doit être envoyé : taille de MAJ ≈ (poids de base réentraînés + poids de tête) octets en int8. À 2 Kio par passage, 13 Kio = 7 passages alors que plusieurs centaines de Kio en demandent des centaines. **[À COMPLÉTER : comparer le gain en points de précision au coût]** et préparer l'argument J2. Rappel du seuil : `taille_maj_max_ko = 64`.

## Conclusion de l'étape
[À COMPLÉTER par le groupe]
