# E13 — Benchmark reproductible multi-graines (JEPA + graphe S2 + ACS2 S1 figé)

## Question

Le résultat J14 (E12, 3 graines × 20 épisodes, sur MPS) tient-il sur **5 graines × 50 épisodes**,
avec un calcul déterministe, des **épisodes de test identiques pour toutes les graines**, et un
comptage strict des pas ? Quelle part du résultat vient de chaque module (ablations) ?

## Ce qui change par rapport à E12

Le code est repris tel quel dans le paquet [`osjepa/`](../../osjepa/). Modifications de protocole
seulement :

- **CPU, 2 threads, graines explicites** pour la collecte, l'entraînement et les politiques :
  relancer une graine donne exactement le même résultat (vérifié : deux exécutions de la graine 0,
  épisodes et erreurs de prédiction identiques). Sur MPS, E12 n'était pas déterministe.
- **Chaque action compte comme un pas**, y compris `pickup` / `toggle`. Dans E12, les actions
  d'interaction n'étaient pas comptées dans les pas affichés.
- **Limite de pas = `max_steps` natif de MiniGrid** (aucun paramètre d'environnement modifié).
  Dans E12, une limite plus courte était imposée par monde (ex. 40 pas sur Empty-5x5).
- Données d'entraînement et de test séparées : collecte d'entraînement avec les graines
  `100000·(s+1) + i`, épisodes de test `300…349`, évaluation du modèle du monde sur des
  trajectoires `900000…`.

## Variantes (même modèle du monde, mêmes épisodes)

| Variante | Description |
|---|---|
| `full` | Architecture complète : JEPA + graphe de sous-buts épisodique (S2) + ACS2 figé (S1) + interaction générique |
| `full_no_interact` | Idem, sans l'interaction générique (`pickup` / `toggle` sur un objet saillant qui bloque) |
| `reactive_s1` | Le même S1 figé, qui vise directement l'objet le plus saillant (ni graphe, ni interaction) |
| `s1_adajepa_blocked` | Port de J13 : S1 sur `(d, dx, dy, blocked)`, `blocked` imaginé par le prédicteur adapté en ligne (AdaJEPA, rejeu), entraîné 150 épisodes sur Empty-5x5 |
| `random` | Politique uniforme sur les 7 actions MiniGrid |
| `full_no_prior`, `full_xcsr_no_prior`, `full_acs2_ego` (optionnelles) | Ablations : sans prior d'obstacle à 1 pas du prédicteur ; ACS2 sur le repère égocentrique discrétisé |
| `full_xcsr` (optionnelle) | Comme `full`, mais S1 = `ContinuousXCSR` (J16a) sur l'entrée égocentrique continue `[fwd, side, dist]` lue dans le latent ([osjepa/system1_xcsr.py](../../osjepa/system1_xcsr.py)) |

## Commandes

```bash
# une graine (≈ 6-7 min sur un M1 Pro, 5 graines en parallèle), ou toutes en parallèle puis agrégation
for s in 0 1 2 3 4; do .venv/bin/python experiments/E13_benchmark_reproductible/run_benchmark.py --seeds $s --episodes 50 & done; wait
.venv/bin/python experiments/E13_benchmark_reproductible/run_benchmark.py --seeds 0,1,2,3,4 --episodes 50 --summarize-only
.venv/bin/python experiments/E13_benchmark_reproductible/oracle_shortest_paths.py   # analyse, oracle privilégié
.venv/bin/python scripts/generate_paper_assets.py                                    # figures, tables, GIFs
```

Sorties : `artifacts/logs/E13/` (logs bruts, `seed_*.json` par épisode, `summary.json`,
`results_tables.md`, `oracle_paths.json`) et `artifacts/checkpoints/E13/seed_*.pt`.

## Résultats (vérifiés : 5 graines × 50 épisodes)

Tableaux complets générés automatiquement : [results_tables.md](../../artifacts/logs/E13/results_tables.md).

| Monde | Complet | Sans interaction | S1 seul | S1 + `blocked` | Aléatoire |
|---|---|---|---|---|---|
| Empty 5x5 / 8x8 / 16x16 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 20 ± 44,7 (×3) | 42,0 / 24,0 / 11,2 |
| DoorKey 5x5 / 6x6 / 8x8 | 100 / 100 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 8,4 / 7,2 / 2,8 |
| Unlock | 98,0 ± 4,5 | 0 | 0 | 0 | 5,2 |
| SimpleCrossingS9N1 | 100 | 100 | 6,0 | 2,0 | 6,4 |
| FourRooms | 63,2 ± 9,4 | 63,2 ± 9,4 | 37,2 ± 1,1 | 10,8 ± 10,5 | 3,2 |

Modèle du monde (pred / copie, t+1 → t+5, moyenne sur 5 graines) : Empty-8x8 (entraînement)
0,042 → 0,057 sur toutes les cases et 0,008 → 0,019 sur les cases qui bougent ; Empty-16x16
(zéro-shot) 0,031 → 0,058. Sur DoorKey-8x8 et FourRooms (objets ou murs internes jamais vus),
le modèle bat encore la copie sur les cases qui bougent (≤ 0,22), mais sur toutes les cases
l'erreur remonte vers 0,77 (DoorKey) et 1,07 (FourRooms, donc pire que la copie à t+5, avec
une forte variance entre graines).

Coût : modèle du monde 78,9 ± 0,3 s (CPU), S1 1,13 ± 0,16 s, 113 ± 1,2 règles.

## Lecture critique

- **Vérifié** : sur les 7 mondes sans pièces multiples, l'architecture complète réussit 245 à
  250 épisodes sur 250 en zéro-shot, avec un modèle du monde appris sur Empty-8x8 et un S1 appris
  sur Empty-Random-5x5 puis figé.
- **Attention, Empty** : dans `MiniGrid-Empty-NxN-v0`, départ et but sont fixes ; les 50 épisodes
  de test sont la même grille (`artifacts/logs/E13/distinct_test_layouts.log` : 1 grille distincte
  sur Empty, 27 à 50 ailleurs). Sur Empty, il n'y a donc que 5 essais indépendants (les graines).
- **Ce qui apporte quoi** : sur les grilles vides, S1 seul suffit (le graphe n'ajoute rien).
  Le graphe S2 fait passer SimpleCrossing de 6 % à 100 % et FourRooms de 37 % à 63 %.
  L'interaction générique est indispensable à DoorKey et Unlock (0 % sans elle).
- **Efficacité** : l'oracle de plus court chemin (analyse seulement) donne un ratio pas de
  l'agent / optimal de 1,03 à 1,16 sur Empty, 1,71 sur FourRooms (réussis) et 4,48 sur
  SimpleCrossing : l'agent explore sans carte, il n'est pas optimal.
- **FourRooms — correction de J14** : J14 attribuait les échecs à la limite native de 100 pas.
  L'oracle montre que le plus court chemin moyen des épisodes échoués est de 22,0 pas : la limite
  n'est contraignante que **pour notre stratégie d'exploration**, pas pour la tâche.
- **J13 non reproduit de façon stable** : la variante `blocked` réussit sur une graine sur cinq
  (20 % ± 44,7). La relance du script original `test_adajepa_acs2_blocked.py` (graine 42,
  `artifacts/logs/E12_original/`) donne aussi 0/20 sur les grilles vides après le niveau 1. Le
  gain de détection des murs par AdaJEPA, lui, se reproduit (21,7 % → 100 % des murs détectés).
- Les écarts avec J14 (ex. DoorKey-8x8 : 60,8 pas dans J14, 70,8 ici) viennent du comptage des
  actions d'interaction et du changement de graines ; les taux de réussite concordent.

## Pixels RGB bruts (J15), `--obs rgb`

```bash
for s in 0 1 2 3 4; do .venv/bin/python experiments/E13_benchmark_reproductible/run_benchmark.py --obs rgb --seeds $s --episodes 50 --variants full,full_no_interact,reactive_s1,random & done; wait
.venv/bin/python experiments/E13_benchmark_reproductible/run_benchmark.py --obs rgb --seeds 0,1,2,3,4 --episodes 50 --variants full,full_no_interact,reactive_s1,random --summarize-only
# analyse post hoc : S1 réentraîné (Empty-Random-5x5 seulement) jusqu'à 16/16 au test des états voisins
for s in 0 1 2 3 4; do .venv/bin/python experiments/E13_benchmark_reproductible/run_benchmark.py --obs rgb --s1-sanity-gate --seeds $s --episodes 50 --variants full & done; wait
.venv/bin/python experiments/E13_benchmark_reproductible/run_benchmark.py --obs rgb --s1-sanity-gate --seeds 0,1,2,3,4 --episodes 50 --variants full --summarize-only
```

Observation : `RGBImgObsWrapper(tile_size=8)` sur la grille complète, rendu `highlight=False`
(argument de rendu ; dynamique, récompenses et `max_steps` inchangés). Modèle du monde, S1 et
boucle repris de `E12/test_jepa_subgoal_rgb.py` ([osjepa/world_model_rgb.py](../../osjepa/world_model_rgb.py)).
Tableaux : [artifacts/logs/E13_rgb/results_tables.md](../../artifacts/logs/E13_rgb/results_tables.md).

- **3 graines sur 5 (0, 2, 4)** reproduisent J15 : 100 % sur Empty, DoorKey, Unlock et
  SimpleCrossing ; FourRooms 64 / 52 / 38 %.
- **2 graines sur 5 (1, 3)** échouent : 0 % sur Empty, DoorKey et SimpleCrossing. Moyenne sur
  5 graines : 60,0 % ± 54,8 sur ces mondes, FourRooms 36,8 % ± 21,9.
- **Cause** : le S1 figé de ces deux graines échoue au test des 16 états voisins (15/16) ; une
  seule règle fausse (avancer remplacé par tourner quand l'agent est aligné) fait boucler l'agent.
  « S1 seul » réussit pourtant 100 % sur Empty avec ces mêmes règles : il ne rencontre pas l'état
  fautif sur ces trajets.
- **Analyse post hoc** (`--s1-sanity-gate`, critère choisi après avoir vu l'échec) : S1 réentraîné
  avec d'autres épisodes d'entraînement 5x5 jusqu'à 16/16 (2 tentatives pour la graine 1, 3 pour la
  graine 3 ; graines 0, 2, 4 inchangées, résultats identiques au bit près). Les 5 graines atteignent
  alors 100 % sur Empty, DoorKey 6x6 / 8x8, Unlock, SimpleCrossing ; 90,8 % ± 20,6 sur DoorKey
  5x5 ; 49,2 % ± 16,0 sur FourRooms.
- Modèle du monde RGB : pred / copie 0,026 (t+1) à 0,072 (t+5) sur Empty-8x8 ; sur FourRooms, pire
  que la copie dès t+2 sur toutes les cases (1,08), mais 0,048 à 0,170 sur les cases qui bougent.
  Entraînement 126,2 ± 2,7 s sur CPU.

## S1 continu : ACS2 contre `ContinuousXCSR` (J16a), 24 déc.

```bash
for s in 0 1 2 3 4; do .venv/bin/python experiments/E13_benchmark_reproductible/run_benchmark.py --seeds $s --episodes 50 --variants full,full_xcsr --out artifacts/logs/E13_xcsr & done; wait
.venv/bin/python experiments/E13_benchmark_reproductible/run_benchmark.py --seeds 0,1,2,3,4 --episodes 50 --variants full,full_xcsr --out artifacts/logs/E13_xcsr --summarize-only
# idem avec --obs rgb et --out artifacts/logs/E13_rgb_xcsr
```

Port de `E12/test_jepa_xcsr_proto.py` (J16a) sans changer un hyperparamètre : règles
hyperrectangles dans R³, actions {gauche, droite, avancer}, 600 épisodes sur Empty-Random-5x5,
sous-but = case voisine, puis gel. **Aucun critère de réentraînement.** Le prototype avait été mis
au point sur les graines 42, 123, 7, 99 et 2026 ; les graines 0 à 4 sont donc un test sur graines
neuves. Même modèle du monde, mêmes épisodes : la variante `full` (ACS2) de ces exécutions
redonne au bit près les épisodes d'E13 et d'E13_rgb (vérifié sur les 5 graines).
Tableau : [artifacts/logs/E13_xcsr/results_tables.md](../../artifacts/logs/E13_xcsr/results_tables.md).

- **Grille symbolique** : XCSR = ACS2 en réussite sur les 9 mondes (FourRooms 63,6 % ± 7,9
  contre 63,2 % ± 9,4 ; Unlock 98,0 % pour les deux), avec des trajets plus courts (DoorKey-8x8
  62,9 pas contre 70,8 ; SimpleCrossing 57,1 contre 64,9) et 45 à 60 règles contre 111 à 114.
- **Pixels RGB** : XCSR passe le test des 16 états voisins sur **5 graines sur 5** (ACS2 : 3 sur 5),
  sans critère post hoc. Les 5 graines atteignent 100 % sur Empty 5x5 / 8x8 / 16x16, DoorKey 6x6 /
  8x8, Unlock et SimpleCrossing (ACS2 : 60 % ± 54,8). Restent : DoorKey-5x5 90,8 % ± 20,6 (graine 3 :
  27/50) et FourRooms 49,2 % ± 16,5 (ACS2 : 36,8 % ± 21,9). 39 à 59 règles contre 110 à 118.
- **Lecture** : sur pixels, le S1 continu supprime l'échec « une règle fausse fait boucler
  l'agent » observé avec ACS2. Les chiffres coïncident presque avec l'analyse post hoc
  `--s1-sanity-gate` (même DoorKey-5x5 à la graine 3, FourRooms 49,2 %), mais sans réentraînement
  conditionnel. FourRooms reste le point faible des deux S1.

## Ablations : prior du prédicteur et repère égocentrique (24 déc.)

```bash
for s in 0 1 2 3 4; do .venv/bin/python experiments/E13_benchmark_reproductible/run_benchmark.py --seeds $s --variants full,full_xcsr,full_no_prior,full_xcsr_no_prior,full_acs2_ego --out artifacts/logs/E13_ablations & done; wait
# puis --summarize-only ; RGB : --obs rgb --variants full_xcsr,full_xcsr_no_prior,full_acs2_ego --out artifacts/logs/E13_rgb_ablations
.venv/bin/python experiments/E13_benchmark_reproductible/diag_pred_prior.py   # analyse des marques « bloqué » du prédicteur
```

- `full_no_prior`, `full_xcsr_no_prior` : sans le prior d'obstacle à 1 pas (le prédicteur imagine
  « avancer » ; si « moi » ne bouge pas, la case devant est pénalisée dans le choix des frontières).
- `full_acs2_ego` : ACS2 (règles exactes) sur `(signe avant, signe côté)` de l'entrée égocentrique
  d'XCSR (seuil 0,5), entraîné avec la même recette qu'XCSR.
- Contrôle : dans ces exécutions, `full` et `full_xcsr` redonnent au bit près les épisodes
  d'E13_xcsr et d'E13_rgb_xcsr.

Tableau : [artifacts/logs/E13_ablations/results_tables.md](../../artifacts/logs/E13_ablations/results_tables.md).

- **Sans prior** : réussite égale ou meilleure partout, trajets beaucoup plus courts avec obstacles
  (DoorKey-8x8 70,8 → 25,4 pas avec ACS2, 62,9 → 24,0 avec XCSR ; RGB SimpleCrossing 90,8 → 43,8) ;
  FourRooms 63,2 → 66,8 % (ACS2), 63,6 → 67,6 % (XCSR), RGB 49,2 % ± 16,5 → 67,2 % ± 1,1 (XCSR).
  Diagnostic ([log](../../artifacts/logs/E13_ablations/diag_pred_prior.log)) : faux positifs du
  prior = 26,6 % des marques sur DoorKey-8x8, 7,2 % sur SimpleCrossing, 5,7 % sur FourRooms.
- **ACS2-ego** = XCSR : symbolique, mêmes trajets (DoorKey-8x8 63,5 contre 62,9) ; RGB, 16/16 sur
  5 graines sur 5, mêmes réussites (DoorKey-5x5 90,8 %, FourRooms 51,2 % contre 49,2 %), 29 à 35 règles.
- **Lecture** : sans prior, le prédicteur n'est plus du tout utilisé à l'évaluation ; l'apport du
  modèle du monde au contrôle passe par l'encodeur. La robustesse d'XCSR sur pixels vient du repère
  égocentrique, pas de l'algorithme. Constat post hoc : la configuration principale garde le prior.

## Validation prospective sur graines neuves 5 à 9 (critères fixés avant exécution, 24 déc.)

Les configurations « sans prior » ont été choisies après avoir vu les ablations sur les graines
0 à 4. Elles sont donc testées sur des graines jamais utilisées (**5, 6, 7, 8, 9**), 50 épisodes,
CPU déterministe, symbolique et RGB `highlight=False`, sans rien changer au code ni aux
hyperparamètres. Ces critères sont écrits et committés **avant** le lancement :

- **Configurations testées** : `full_acs2_ego_no_prior` et `full_xcsr_no_prior`. Références avec
  prior sur les mêmes graines : `full_acs2_ego`, `full_xcsr` (et `full` en symbolique).
- **C1 (S1)** : test des 16 états voisins réussi sur 5 graines sur 5, pour chaque configuration testée,
  en symbolique et en RGB.
- **C2 (transfert)** : succès moyen ≥ 95 % sur chacun des 8 mondes hors FourRooms (Empty ×3,
  DoorKey ×3, Unlock, SimpleCrossing), pour chaque configuration testée, en symbolique et en RGB.
- **C3 (apport du retrait du prior)** : pour chaque S1 (ACS2-ego, XCSR) et chaque observation,
  pas moyens (épisodes réussis) sans prior ≤ avec prior sur DoorKey-8x8 et SimpleCrossing, et
  succès FourRooms sans prior ≥ avec prior.
- Chaque critère est rapporté comme atteint ou non, sans reformulation après coup.

```bash
for s in 5 6 7 8 9; do
  .venv/bin/python experiments/E13_benchmark_reproductible/run_benchmark.py --seeds $s --variants full,full_xcsr,full_acs2_ego,full_xcsr_no_prior,full_acs2_ego_no_prior --out artifacts/logs/E13_prospective &
  .venv/bin/python experiments/E13_benchmark_reproductible/run_benchmark.py --obs rgb --seeds $s --variants full_xcsr,full_acs2_ego,full_xcsr_no_prior,full_acs2_ego_no_prior --out artifacts/logs/E13_rgb_prospective &
done; wait
# puis --summarize-only avec --seeds 5,6,7,8,9 pour chaque dossier
```

**Résultat (exécuté après le commit des critères)** — tableau :
[artifacts/logs/E13_prospective/results_tables.md](../../artifacts/logs/E13_prospective/results_tables.md).

- **C1, C2, C3 atteints** pour `full_acs2_ego_no_prior` et `full_xcsr_no_prior`, en symbolique et en RGB.
- Toutes les graines à 100 % sur les 8 mondes hors FourRooms ; S1 à 16/16 partout (ACS2-ego 27 à
  35 règles, XCSR 45 à 57).
- Sans prior : DoorKey-8x8 57,1 → 24,0 pas (ACS2-ego, symbolique), RGB SimpleCrossing 74,5 → 43,2 ;
  FourRooms RGB 49,2 → 66,8 % (ACS2-ego), 49,6 → 66,8 % (XCSR) ; symbolique 59,2 → 64,0 % et 61,6 → 70,0 %.
- **Réserve** : en symbolique sans prior, les 5 graines donnent des épisodes identiques sur les
  9 mondes. Une fois la localisation exacte et S1 à 16/16, le comportement ne dépend plus de la
  graine : l'écart-type nul traduit un entraînement fiable, pas 5 mesures indépendantes ;
  l'incertitude utile porte sur les 50 épisodes de test. En RGB, les épisodes diffèrent encore
  d'une graine à l'autre sur 6 mondes sur 9.

## Baseline RL : PPO zéro-shot (24 déc.)

```bash
for s in 0 1 2 3 4; do .venv/bin/python experiments/E13_benchmark_reproductible/ppo_baseline.py --seeds $s & done; wait
.venv/bin/python experiments/E13_benchmark_reproductible/ppo_baseline.py --seeds 0,1,2,3,4 --summarize-only
```

PPO ([ppo_baseline.py](ppo_baseline.py), implémentation minimale en PyTorch, sans dépendance
ajoutée) : même entrée que le modèle du monde symbolique (grille complète one-hot 21 × H × W),
7 actions, 3 convolutions 3×3 puis `AdaptiveAvgPool2d((4, 4))` pour accepter toutes les tailles
de grille sans redimensionner l'observation, 193 736 poids. Entraîné sur Empty-8x8 avec la
récompense de l'environnement (200 000 interactions, 8 environnements, GAE, clip 0,2), puis évalué
sans réentraînement sur les 50 mêmes épisodes des 9 mondes, en action la plus probable (`argmax`)
et en tirage selon la politique (`sampled`).

| Monde | PPO `sampled` | PPO `argmax` | Architecture (symbolique, ACS2) | Aléatoire |
|---|---|---|---|---|
| Empty 5x5 / 8x8 / 16x16 | 100 / 100 / 59,2 ± 54,1 | 60 ± 54,8 / 100 / 0 | 100 / 100 / 100 | 42,0 / 24,0 / 11,2 |
| DoorKey 5x5 / 6x6 / 8x8 | 0 / 0 / 0 | 0 / 0 / 0 | 100 / 100 / 100 | 8,4 / 7,2 / 2,8 |
| Unlock | 0 | 0 | 98,0 ± 4,5 | 5,2 |
| SimpleCrossingS9N1 | 11,2 ± 6,6 | 3,2 ± 2,7 | 100 | 6,4 |
| FourRooms | 4,8 ± 2,3 | 2,4 ± 0,9 | 63,2 ± 9,4 | 3,2 |

- **Vérifié** : PPO apprend parfaitement son monde d'entraînement (Empty-8x8 : 100 %, 11,0 pas,
  le plus court chemin) mais ne transfère pas : 0 % sur DoorKey et Unlock, au niveau du hasard sur
  SimpleCrossing et FourRooms, et Empty-16x16 réussi par 3 graines sur 5 seulement en mode `sampled`.
- **Portée** : c'est un test de transfert depuis le **même monde d'entraînement unique**, pas une
  affirmation que PPO ne sait pas résoudre ces tâches quand il y est entraîné. Les budgets
  diffèrent : PPO voit 200 000 pas récompensés ; l'architecture voit au plus 4 000 pas sans
  récompense (modèle du monde) et 18 000 pas de récompense intrinsèque de sous-but (S1). Un seul
  réglage d'hyperparamètres, non optimisé pour le transfert.

## Statut

Vérifié (5 graines × 50 épisodes, déterministe) pour la grille symbolique, avec ACS2 comme avec
XCSR. Sur pixels RGB (`highlight=False`) : avec ACS2, 3 graines sur 5 ; avec XCSR, 5 graines sur 5
sur 7 mondes (DoorKey-5x5 90,8 %, FourRooms 49,2 %), sans critère post hoc. Baseline PPO zéro-shot
vérifiée sur 5 graines. L'ancienne variante pixels avec `highlight=True`
(`artifacts/logs/E12_original/subgoal_rgb_seed42.log`) échouait.
