# Stress on the Wrist

Projet du cours *Applied Machine Learning for Real-World Sensor Data* (MSE).

**Question de recherche :** pour détecter le stress sur WESAD, le capteur de poignet (Empatica E4) est-il un **substitut** ou un **complément** au capteur de poitrine (RespiBAN) ?

Comparaisons attendues : poitrine seule, poignet seul, poitrine + poignet, sur les mêmes sujets, les mêmes fenêtres et le même protocole d'évaluation.

## Données (`data/`, ~17 Go, non versionné)

- `data/WESAD/S{2..11,13..17}/` : 15 sujets (S1 et S12 sont absents du dataset original).
  - `Sx.pkl` : **source de référence** (signaux synchronisés et labels, 0 `NaN` sur les 15 sujets). Charger avec `pickle.load(f, encoding="latin1")`. Aucun timestamp ni `fs` dans le fichier : la synchronisation est implicite (`t = 0` à l'indice `0`, même durée entière `T` en secondes pour tous les signaux, alignement ACC vérifié à `0 ± 1 s` sur les 15 sujets).
    - `signal.chest` (700 Hz) : `ACC` (`g`), `ECG` (`mV`), `EMG` (`mV`), `EDA` (`µS`), `Temp` (`°C`), `Resp` (`%`)
    - `signal.wrist` : `ACC` (32 Hz, **en `1/64 g`**, diviser par `64.0`), `BVP` (64 Hz), `EDA` (4 Hz, `µS`), `TEMP` (4 Hz, `°C`)
    - `label` (700 Hz) : 0 = transition/non défini, 1 = baseline, 2 = stress, 3 = amusement, 4 = méditation, 5/6/7 = à ignorer
  - `Sx_E4_Data/` : export brut de l'E4, **non synchronisé**. Préférer le `.pkl`.
  - `Sx_quest.csv` : questionnaires (PANAS, STAI, SAM, SSSQ) et horaires du protocole. **Attention :** ses horaires sont relatifs au RespiBAN brut (décalés par rapport au `t = 0` du `.pkl`) ; découper les conditions avec `d["label"]` du `.pkl`.
  - `Sx_respiban.txt`, `Sx_readme.txt` : données brutes RespiBAN et notes de collecte (incidents documentés : capteur `Temp` poitrine mal fixé sur `S2` et `S17` ; perte de réactivité `EDA` poignet constatée sur `S17`).
- `data/WESAD/wesad_readme.pdf` : documentation officielle du dataset.
- `data/all_features_combined 1.csv` : **non utilisé** (fourni par l'assistant du cours, audité en `01_exploration.ipynb` : 32 features poitrine uniquement — ECG/HRV, EDA, RSP — aucune feature poignet ; on repart donc directement des `Sx.pkl` de WESAD).
- `data/all_protocol_labels 1.csv` : **non utilisé** (fourni par l'assistant du cours ; contient un bug de conversion `MM.SS → secondes`, ex. `2.50` converti en `125 s` au lieu de `170 s`).

## Règles méthodologiques

- **Évaluer en leave-one-subject-out (LOSO)** (15 folds, 1 sujet en test). Ne jamais mélanger les fenêtres d'un même sujet entre train et test.
- **Normalisation sans fuite :** les niveaux bruts varient fortement entre sujets (facteur ~11×–23× sur l'EDA). Ne jamais fitter un scaler global sur train + test ; préciser explicitement la stratégie utilisée (scaler fitté sur les 14 sujets de train uniquement vs calibrage par sujet, ex. relatif à sa baseline, dont l'hypothèse opérationnelle doit être discutée).
- Toujours comparer les modalités à pipeline identique : même fenêtrage (extrait directement des `Sx.pkl`), mêmes labels, mêmes folds, même modèle.
- Tâches de référence (protocole WESAD) :
  - **3 classes** : `baseline` (1) / `stress` (2) / `amusement` (3) (~53 % / ~30 % / ~17 %).
  - **Binaire** : `stress` (2) vs `non-stress` (`baseline + amusement` par défaut, ~30 % vs ~70 % ; expliciter si `meditation` est incluse).
- Métriques : **macro-F1** (prioritaire vu le déséquilibre) et accuracy, avec moyenne ± écart-type sur les 15 sujets. Analyser aussi les erreurs par sujet (ex. `S2`, `S17`).
- Fixer les seeds pour que les résultats soient reproductibles.

## Progression expérimentale & contrainte embarquée

L'objectif pratique étant d'évaluer si une **montre** peut remplacer un capteur thoracique, il faut tenir compte des **capacités computationnelles limitées** d'un objet connecté. L'ajout de complexité suit donc un **ordre de coût computationnel croissant**, en mesurant à chaque palier non seulement le **macro-F1** et l'**accuracy**, mais aussi le **coût** (temps d'inférence par fenêtre, empreinte/taille du modèle, nombre de features et de capteurs) :

1. **Palier 1 — Baseline légère (embarquable montre) :** features brutes + normalisation *train-only* + modèles simples par défaut (`Dummy`, `LogisticRegression`, `RandomForest`).
2. **Palier 2 — Stratégies spécifiques aux capteurs (faible coût) :** calibrage par sujet (relatif à la baseline), lissage temporel des prédictions, *late fusion* poitrine/poignet.
3. **Palier 3 — Modèles tabulaires spécialisés (coût modéré) :** `XGBoost` / `LightGBM` / `CatBoost` / `SVM RBF` tunés en *nested LOSO* (combinés aux meilleures stratégies du Palier 2).
4. **Palier 4 — Modèles de fondation (coût élevé, borne supérieure / cloud-smartphone) :** `TabPFN v2` sur features tabulaires et/ou modèles pré-entraînés sur signaux bruts (`PaPaGei` pour BVP, `NormWear` / `Mantis` en *frozen embeddings + linear probe*).
5. **Palier 5 — Sélection de features & ablations (transverse) :** rejeu des paliers précédents avec sélection dans la boucle LOSO et ablations capteur (`avec/sans ACC`, `sans BVP_HRV`, `top-k` features) afin de réduire encore le coût embarqué sans perte significative de macro-F1.

**Emboîtement des itérations :** toutes les expériences s'appuient sur un socle commun (`src/evaluation.py`) qui encapsule la boucle LOSO 15 folds sans fuite, la mesure de latence/taille et l'export standardisé des métriques dans `outputs/results/`. Chaque itération réutilise ce socle en activant une couche supplémentaire (normalisation, post-traitement, modèle, sélection de features), ce qui permet une comparaison directe et un rejeu automatisé après sélection de features.

## Environnement

- Python 3.12, géré avec `uv` : `uv sync` pour installer, `uv run jupyter lab` pour les notebooks, `uv add <pkg>` pour une dépendance.
- Notebooks dans `notebooks/`, numérotés (`01_exploration.ipynb`, …). Les chemins sont relatifs à `notebooks/`.
- Résultats intermédiaires et caches dans `outputs/` (non versionné).

## Conventions

- Ne jamais committer `data/` ni de fichiers lourds (modèles, outputs).
- Langue : français pour la doc, les notebooks et le rapport ; anglais pour les identifiants de code.
- **Qualité des notebooks :** suivre un raisonnement progressif (question → code/sortie → constat chiffré → suite) ; chaque affirmation doit être étayée par une sortie de code ou une figure exécutée ; exécuter les notebooks de bout en bout sans erreur ni section laissée à compléter.
