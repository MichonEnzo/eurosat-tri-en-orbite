# Fiche de décision – jalon J2 (7 h 20) – 1 page

**Groupe :** [noms] · **Date :** [ ] · **Commit :** [ ]

## Configuration retenue
| Élément | Choix | Justification (chiffres de **validation**) |
|---|---|---|
| Base | [mobilenetv2 / efficientnetb0 / resnet50] | [DL2] |
| Couche de coupure | [finale / block_13_expand_relu / block_6_expand_relu] | [DL2, DL3 silhouette] |
| Fine-tuning | [non / oui : k = …, lr = …] | gain [ ] pts pour [ ] Kio de MAJ (DL5) |

## Chiffres
| Mesure | Valeur | Seuil (`params.yaml`) |
|---|---|---|
| Précision de validation (tête seule) | [ ] | – |
| Précision de validation int8 (chaîne de bord) | [ ] | – |
| Taille de la base int8 | [ ] Mo | ≤ 3,0 Mo |
| Latence médiane | [ ] ms | ≤ 80 ms |
| Taille de la mise à jour | [ ] Kio | ≤ 64 Kio |

## Mesure unique sur le test
Empreinte du test : `[data/empreinte_test.txt]`
Commande : `python j2_mesure_test.py --confirmer` → précision test int8 = **[ ]** (`rapports/j2_test.json`)

## Décision
[Promouvoir / ne pas promouvoir] – résultat de `python m3_controles.py` : [ ]

Signatures du groupe : [ ] [ ] [ ] [ ] [ ] [ ]
