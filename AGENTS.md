# Stress on the Wrist

Projet du cours *Applied Machine Learning for Real-World Sensor Data* (MSE).

**Question de recherche :** pour détecter le stress sur WESAD, le capteur de poignet (Empatica E4) est-il un **substitut** ou un **complément** au capteur de poitrine (RespiBAN) ?

Comparaisons attendues : poitrine seule, poignet seul, poitrine + poignet, sur les mêmes sujets, les mêmes fenêtres et le même protocole d'évaluation.

## Données (`data/`, ~17 Go, non versionné)

- `data/WESAD/S{2..11,13..17}/` : 15 sujets (S1 et S12 sont absents du dataset original).
  - `Sx.pkl` : signaux synchronisés et labels. Charger avec `pickle.load(f, encoding="latin1")`.
    - `signal.chest` (700 Hz) : ACC, ECG, EMG, EDA, Temp, Resp
    - `signal.wrist` : ACC (32 Hz), BVP (64 Hz), EDA (4 Hz), TEMP (4 Hz)
    - `label` (700 Hz) : 0 = transition/non défini, 1 = baseline, 2 = stress, 3 = amusement, 4 = méditation, 5/6/7 = à ignorer
  - `Sx_E4_Data/` : export brut de l'E4, **non synchronisé**. Préférer le `.pkl`.
  - `Sx_quest.csv` : questionnaires (PANAS, STAI, SAM, SSSQ) et horaires du protocole.
  - `Sx_respiban.txt`, `Sx_readme.txt` : données brutes RespiBAN et infos sur le sujet.
- `data/WESAD/wesad_readme.pdf` : documentation officielle du dataset.
- `data/all_features_combined 1.csv` : features pré-calculées, fenêtres de 60 s, **poitrine uniquement** (ECG/HRV, EDA, RSP). On ne sait pas comment elles ont été produites : ne pas les utiliser comme référence sans vérification.
- `data/all_protocol_labels 1.csv` : début et fin de chaque condition du protocole, par sujet.

## Règles méthodologiques

- **Évaluer en leave-one-subject-out (LOSO)**, ou au minimum avec une séparation par sujet. Ne jamais mélanger les fenêtres d'un même sujet entre train et test.
- Normaliser par sujet (ex. par rapport à la baseline) dans chaque fold uniquement, sans fuite d'information depuis le sujet de test.
- Toujours comparer les modalités à pipeline identique : même fenêtrage, mêmes labels, mêmes folds, même modèle.
- Tâches de référence : binaire (stress vs non-stress) et 3 classes (baseline / stress / amusement).
- Métriques : macro-F1 et accuracy, avec moyenne ± écart-type sur les sujets. Les classes sont déséquilibrées.
- Fixer les seeds pour que les résultats soient reproductibles.

## Conventions

- Ne jamais committer `data/` ni de fichiers lourds (modèles, outputs).
- Langue : français pour la doc et le rapport, anglais pour les identifiants de code.
