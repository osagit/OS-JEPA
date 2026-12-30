# E13 : baseline LeJEPA (SIGReg) + PPO sur RGB

## Question et statut

Un encodeur RGB pré-entraîné avec un objectif inspiré de LeJEPA, puis gelé devant une politique PPO,
suffit-il au transfert sans réentraînement depuis une pièce vide ? **Campagne exécutée** : graines
0 à 4, 50 épisodes par graine et par monde, neuf environnements MiniGrid. Les sorties brutes sont
conservées dans [artifacts/logs/E13_lejepa_baseline/](../../artifacts/logs/E13_lejepa_baseline/).
Ce lot intègre les mesures existantes, sans relancer l'entraînement.

## Protocole exact

- **Entrée** : grille RGB complète, `RGBImgObsWrapper(tile_size=8)`, `highlight=False`.
  Dynamique, récompenses et `max_steps` natifs inchangés ; chaque action compte.
- **Pré-entraînement local inspiré de LeJEPA** : `RGBPatchEncoder` (7 760 poids), 80 trajectoires
  de 40 actions au maximum dans `MiniGrid-Empty-8x8-v0`, resets `10000 + 1000*s + i` pour la
  graine d'entraînement `s` et l'indice de trajectoire `i`. 1 500 mises à jour AdamW, batch 64,
  taux `1e-3`, weight decay `1e-4`. Un prédicteur résiduel conditionné par l'action prédit le
  latent suivant ; gradients dans les deux branches, sans EMA ni stop-gradient.
- **Objectif** : `0.95 * MSE(pred(z_t, a_t), z_next) + 0.05 * SIGReg(z)`.
  SIGReg est un test de type Epps-Pulley vers une gaussienne standard sur les embeddings de tuiles
  des deux images : 256 directions normalisées aléatoires, 17 points entre -5 et 5, intégration
  trapézoïdale avec fenêtre gaussienne. C'est l'adaptation action-conditionnée du script local,
  pas une reproduction revendiquée du protocole officiel LeJEPA.
- **PPO** : encodeur ensuite gelé, `ActorCritic(in_ch=16)` (192 296 poids), même architecture de
  tête que PPO seul avec entrée 21 canaux remplacée par 16. Trois convolutions, pooling adaptatif
  4×4, sept actions. Entraînement uniquement sur Empty-8x8, récompense de l'environnement.
  Budget demandé : 200 000 interactions ; **199 680 effectivement exécutées**, soit 195 blocs
  de 8 environnements × 128 pas. Quatre passes PPO par bloc, minibatch 256, Adam `2.5e-4`
  décroissant linéairement, `gamma=0.99`, GAE `lambda=0.95`, clip 0,2, entropie 0,01,
  coefficient valeur 0,5, norme gradient plafonnée à 0,5. Resets d'entraînement :
  `5000000 + 1000*s + compteur`, le compteur commence à 1.
- **Test gelé** : graines d'environnement 300 à 349, mêmes épisodes que les autres campagnes
  E13, sans adaptation. `greedy` choisit l'argmax ; `sampled` tire selon la politique, générateur
  de graine `s*7919 + indice_du_monde`. Succès = récompense positive. CPU, deux threads par
  processus par défaut. Versions archivées : Python 3.14.7, PyTorch 2.15.0.

Le script ne sauvegarde pas les poids. Les JSON contiennent la courbe PPO et les résultats de
chaque épisode ; les logs texte contiennent les diagnostics de pré-entraînement. Le temps
`train_time_s` ne couvre que PPO, pas le pré-entraînement. Ni empreinte du script, ni état Git
initial complet, ni métriques prédictives indépendantes contre persistance ne sont archivés dans
cette campagne : ne pas leur substituer les diagnostics de training.

## Reproduction depuis la racine

```bash
# Dossier neuf pour conserver les journaux de la campagne mesurée.
for s in 0 1 2 3 4; do
  .venv/bin/python experiments/E13_lejepa_baseline/eval_lejepa_ppo.py \
    --seeds "$s" --episodes 50 --frames 200000 --threads 2 \
    --out artifacts/logs/E13_lejepa_reproduction &
done
wait
.venv/bin/python experiments/E13_lejepa_baseline/eval_lejepa_ppo.py \
  --seeds 0,1,2,3,4 --episodes 50 --frames 200000 --threads 2 \
  --out artifacts/logs/E13_lejepa_reproduction --summarize-only

# Tableaux du papier depuis les logs existants, sans entraînement.
.venv/bin/python scripts/generate_paper_assets.py --no-gifs
```

## Résultats et comparaison à la bonne référence

Succès moyens en %. Dans les paires, ordre **greedy / sampled**. Les colonnes OS-JEPA sont
`full_acs2_ego_no_prior`, et non l'ancien agent RGB `full`.

| Monde | PPO seul, symbolique | LeJEPA (SIGReg) + PPO, RGB | OS-JEPA RGB, graines 0–4 | OS-JEPA RGB, graines neuves 5–9 |
|---|---|---|---|---|
| Empty-5x5 | 60,0 / 100,0 | 0,0 / 14,0 | 100,0 | 100,0 |
| Empty-8x8 | 100,0 / 100,0 | 20,0 / 100,0 | 100,0 | 100,0 |
| Empty-16x16 | 0,0 / 59,2 | 0,0 / 84,8 | 100,0 | 100,0 |
| DoorKey-5x5 | 0,0 / 0,0 | 0,0 / 0,0 | 90,8 | 100,0 |
| DoorKey-6x6 | 0,0 / 0,0 | 0,0 / 0,0 | 100,0 | 100,0 |
| DoorKey-8x8 | 0,0 / 0,0 | 0,0 / 0,0 | 100,0 | 100,0 |
| Unlock | 0,0 / 0,0 | 0,0 / 0,0 | 100,0 | 100,0 |
| SimpleCrossingS9N1 | 3,2 / 11,2 | 0,4 / 7,6 | 100,0 | 100,0 |
| FourRooms | 2,4 / 4,8 | 2,0 / 4,0 | 66,8 | 66,8 |

Tableau généré, avec écarts-types : [results_tables.md](../../artifacts/logs/E13_lejepa_baseline/results_tables.md).
Sources : le [summary LeJEPA](../../artifacts/logs/E13_lejepa_baseline/summary.json),
[PPO seul](../../artifacts/logs/E13_ppo/summary.json),
[référence RGB développement](../../artifacts/logs/E13_rgb_reference_dev/summary.json) et
[référence RGB prospective](../../artifacts/logs/E13_rgb_prospective/summary.json).
Les épisodes Empty ont une grille fixe ; les entraînements et politiques partagent les mêmes
épisodes de test. Les observations ne doivent donc pas être traitées comme 250 layouts indépendants.

## Lecture et limites

**Vérifié** : les cinq dernières fenêtres d'entraînement PPO atteignent 100 % de succès
(fenêtres de 50 épisodes, journaux de fin ; cela ne signifie pas une politique greedy parfaite).
Le mode sampled atteint 100 % sur Empty-8x8 et 84,8 % sur Empty-16x16 contre 59,2 % pour PPO
seul, mais reste à 0 % sur DoorKey et Unlock. Les gains ne sont pas uniformes : Empty-5x5 baisse
à 14,0 % et les tâches avec objets ne sont pas résolues.

**Interprétation bornée** : dans ce protocole, ajouter cet encodeur pré-entraîné gelé à une
politique PPO monolithique ne suffit pas au transfert observé avec OS-JEPA. Le résultat est
compatible avec l'intérêt de la décomposition LCS égocentrique + graphe S2 + interaction, mais
ne l'isole pas causalement : encodeurs, objectifs, observation de PPO seul, structure et budgets
diffèrent. Ce n'est pas une limite générale de LeJEPA, de PPO ou d'un encodeur affiné conjointement.
Aucun fine-tuning, aucun PPO end-to-end sur pixels bruts et aucune recherche systématique
d'hyperparamètres n'ont été testés.

**Rang effectif** : les logs de fin de pré-entraînement affichent 2,1 à 2,8 sur 16 dimensions,
sur les minibatches de tuiles Empty-8x8 d'entraînement. Le script normalise les **valeurs
singulières** avant de calculer leur entropie, et non les valeurs propres de covariance comme
ailleurs dans E13. Ces diagnostics ne sont donc pas directement comparables aux rangs OS-JEPA,
ni une évaluation indépendante de la représentation.
