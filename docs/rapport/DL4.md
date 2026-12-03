# DL4 – Quand transférer : transfert contre apprentissage de zéro

*2ᵉ partie – Deep learning · créneau S2 · 5 h 30 · 45 min*

## Objectif
Mesurer le bénéfice du transfert selon le nombre d'images étiquetées ; critère du transfert négatif.

## Commandes
```bash
python dl4_courbe.py --n 5 10 25 50 100 250 --repetitions 2
```

## Résultats
- `rapports/dl4_courbe.json` et `dl4_courbe.png` ; tableau N × (précision, durée, poids appris) pour les deux approches : [À COMPLÉTER]

## Réponses aux questions

**À partir de quel N le réseau de zéro rattrape-t-il le transfert ?**

**[À COMPLÉTER]** Attendu : le transfert domine nettement quand N est petit ; l'écart se réduit quand N augmente. Le N à partir duquel le réseau de zéro rattrape (ou dépasse) le transfert se lit directement sur la courbe.

**EuroSAT dans la matrice de la diapo 32 ; transfert négatif ?**

Critère de transfert négatif : le transfert est négatif si, **à N égal**, il donne une précision **inférieure** à celle du réseau appris de zéro. Source : photos d'objets ImageNet ; cible : vues satellite (domaines différents, tâche de même nature : classification d'images). **[À COMPLÉTER : placer dans la matrice de la diapo 32 et conclure d'après la courbe — diapo à confirmer avec le cours]**

## Conclusion de l'étape
[À COMPLÉTER par le groupe]
