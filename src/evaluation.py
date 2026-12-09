"""Socle d'évaluation LOSO partagé pour le projet *Stress on the Wrist* (WESAD).

Architecture composable en 4 couches (réutilisable des Paliers 1 à 5) :
1. **Chargement & filtrage** (`load_dataset`, `select_feature_columns`, `infer_sensors`) :
   filtrage par tâche (`3class` ou `binary`, avec option `include_meditation`) et par
   modalité (`chest`, `wrist`, `chest+wrist`), avec support des ablations capteurs.
2. **Boucle LOSO 15 folds sans fuite** (`evaluate_loso`) :
   imputation médiane, normalisation (*train-only* ou hook custom par sujet),
   sélection de features optionnelle, entraînement du modèle et post-traitement
   optionnel exécutés strictement à l'intérieur de chaque fold.
3. **Métriques & coût computationnel** (`LOSOResult`) :
   macro-F1 (prioritaire) et accuracy (moyenne ± écart-type sur les 15 sujets),
   détail par sujet (dont S2, S17), matrice de confusion OOF, temps d'inférence
   moyen par fenêtre (ms), taille du modèle sérialisé (Ko), nombre de features
   et de capteurs.
4. **Export standardisé** (`save_results`, `results_to_summary_df`,
   `results_to_per_subject_df`) dans `outputs/results/`.
"""

from __future__ import annotations

import json
import pickle
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

# Ordre canonique des 15 sujets WESAD (S1 et S12 absents du dataset original)
WESAD_SUBJECTS: tuple[str, ...] = (
    "S2", "S3", "S4", "S5", "S6", "S7", "S8",
    "S9", "S10", "S11", "S13", "S14", "S15", "S16", "S17",
)

META_COLUMNS: tuple[str, ...] = ("subject", "t_start", "t_end", "label", "condition")

TASK_3CLASS = "3class"
TASK_4CLASS = "4class"
TASK_BINARY = "binary"
TaskName = Literal["3class", "4class", "binary"]
ModalityName = Literal["chest", "wrist", "chest+wrist"]

CLASS_NAMES_3CLASS: dict[int, str] = {1: "baseline", 2: "stress", 3: "amusement"}
CLASS_NAMES_4CLASS: dict[int, str] = {
    1: "baseline",
    2: "stress",
    3: "amusement",
    4: "meditation",
}
CLASS_NAMES_BINARY: dict[int, str] = {0: "non-stress", 1: "stress"}

DEFAULT_SEED = 42
DEFAULT_FEATURES_PATH = Path("outputs/features_w60_s30.csv")
DEFAULT_RESULTS_DIR = Path("outputs/results")

NormalizerFn = Callable[
    [pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame],
    tuple[np.ndarray, np.ndarray],
]
PostprocessorFn = Callable[
    [np.ndarray, np.ndarray | None, pd.DataFrame],
    np.ndarray,
]


@dataclass
class DatasetSplit:
    """Dataset filtré prêt pour la boucle LOSO."""

    X: pd.DataFrame
    y: np.ndarray
    subjects: np.ndarray
    meta: pd.DataFrame
    feature_cols: list[str]
    sensors: list[str]
    task: TaskName
    include_meditation: bool
    modality: ModalityName
    class_labels: list[int]
    class_names: dict[int, str]


@dataclass
class LOSOResult:
    """Résultat complet d'une évaluation LOSO 15 folds."""

    experiment: str
    tier: str
    model_name: str
    scaler_name: str
    task: TaskName
    include_meditation: bool
    modality: ModalityName
    seed: int
    class_labels: list[int]
    class_names: dict[int, str]
    feature_cols: list[str]
    sensors: list[str]
    n_features_input: int
    n_features_selected_mean: float
    n_sensors: int
    macro_f1_mean: float
    macro_f1_std: float
    accuracy_mean: float
    accuracy_std: float
    pooled_macro_f1: float
    pooled_accuracy: float
    stress_f1_mean: float
    stress_f1_std: float
    inference_ms_per_window_mean: float
    inference_ms_per_window_std: float
    fit_time_s_mean: float
    fit_time_s_std: float
    model_size_kb_mean: float
    model_size_kb_std: float
    per_subject: pd.DataFrame
    oof_predictions: pd.DataFrame
    confusion_matrix: np.ndarray
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        """Convertit le résultat en une ligne de tableau comparatif."""
        return {
            "tier": self.tier,
            "experiment": self.experiment,
            "task": self.task,
            "include_meditation": self.include_meditation,
            "modality": self.modality,
            "model": self.model_name,
            "scaler": self.scaler_name,
            "macro_f1_mean": self.macro_f1_mean,
            "macro_f1_std": self.macro_f1_std,
            "accuracy_mean": self.accuracy_mean,
            "accuracy_std": self.accuracy_std,
            "pooled_macro_f1": self.pooled_macro_f1,
            "pooled_accuracy": self.pooled_accuracy,
            "stress_f1_mean": self.stress_f1_mean,
            "stress_f1_std": self.stress_f1_std,
            "inference_ms_per_window": self.inference_ms_per_window_mean,
            "inference_ms_per_window_std": self.inference_ms_per_window_std,
            "fit_time_s_mean": self.fit_time_s_mean,
            "model_size_kb": self.model_size_kb_mean,
            "model_size_kb_std": self.model_size_kb_std,
            "n_features": self.n_features_selected_mean,
            "n_features_input": self.n_features_input,
            "n_sensors": self.n_sensors,
            "sensors": ",".join(self.sensors),
            "seed": self.seed,
        }


# ---------------------------------------------------------------------------
# Couche 1 : Chargement et filtrage (tâche, modalité, capteurs)
# ---------------------------------------------------------------------------

def infer_sensors(feature_cols: Sequence[str]) -> list[str]:
    """Déduit la liste triée des capteurs (`<device>_<sensor>`) depuis les noms de features."""
    sensors = set()
    for col in feature_cols:
        parts = col.split("_")
        if len(parts) >= 2 and parts[0] in ("chest", "wrist"):
            sensors.add(f"{parts[0]}_{parts[1]}")
    return sorted(sensors)


def select_feature_columns(
    all_columns: Sequence[str],
    modality: ModalityName,
    feature_cols: Sequence[str] | None = None,
    exclude_sensors: Sequence[str] | None = None,
) -> list[str]:
    """Sélectionne les colonnes de features pour une modalité et d'éventuelles ablations.

    Parameters
    ----------
    all_columns : Sequence[str]
        Colonnes disponibles dans le DataFrame.
    modality : {"chest", "wrist", "chest+wrist"}
        Modalité cible.
    feature_cols : Sequence[str] | None
        Liste explicite de features (optionnelle, prioritaire avant filtrage capteurs).
    exclude_sensors : Sequence[str] | None
        Capteurs à exclure (ex. `["acc"]` pour exclure `chest_acc` et `wrist_acc`,
        ou `["wrist_bvp"]` pour cibler un capteur précis).
    """
    if modality == "chest":
        prefixes = ("chest_",)
    elif modality == "wrist":
        prefixes = ("wrist_",)
    elif modality == "chest+wrist":
        prefixes = ("chest_", "wrist_")
    else:
        raise ValueError(
            f"Modalité invalide '{modality}'. Attendu : 'chest', 'wrist' ou 'chest+wrist'."
        )

    if feature_cols is not None:
        missing = [c for c in feature_cols if c not in all_columns]
        if missing:
            raise ValueError(f"Colonnes demandées absentes du DataFrame : {missing}")
        cols = [c for c in feature_cols if c.startswith(prefixes)]
    else:
        cols = [c for c in all_columns if c.startswith(prefixes)]

    if exclude_sensors:
        excl = set(exclude_sensors)
        filtered = []
        for col in cols:
            parts = col.split("_")
            sensor_short = parts[1] if len(parts) >= 2 else ""
            sensor_full = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else ""
            if sensor_short in excl or sensor_full in excl:
                continue
            filtered.append(col)
        cols = filtered

    if not cols:
        raise ValueError(
            f"Aucune feature retenue pour modality='{modality}', "
            f"exclude_sensors={exclude_sensors}."
        )
    return cols


def load_dataset(
    features_path: str | Path = DEFAULT_FEATURES_PATH,
    task: TaskName = TASK_3CLASS,
    modality: ModalityName = "chest+wrist",
    include_meditation: bool = False,
    feature_cols: Sequence[str] | None = None,
    exclude_sensors: Sequence[str] | None = None,
    df: pd.DataFrame | None = None,
) -> DatasetSplit:
    """Charge et filtre le tableau de features par tâche et par modalité.

    Parameters
    ----------
    features_path : str | Path
        Chemin vers `features_w60_s30.csv` (ignoré si `df` est fourni).
    task : {"3class", "4class", "binary"}
        - `"3class"` : baseline (1) / stress (2) / amusement (3).
        - `"4class"` : baseline (1) / stress (2) / amusement (3) / meditation (4).
        - `"binary"` : stress (1) vs non-stress (0, baseline + amusement,
          + meditation si `include_meditation=True`).
    modality : {"chest", "wrist", "chest+wrist"}
        Modalité évaluée.
    include_meditation : bool
        Uniquement utilisé pour `task="binary"`. Par défaut `False`.
    feature_cols : Sequence[str] | None
        Sous-ensemble explicite de features (utile pour le Palier 5).
    exclude_sensors : Sequence[str] | None
        Capteurs à exclure pour les ablations (Palier 5).
    df : pd.DataFrame | None
        DataFrame déjà chargé en mémoire pour éviter les lectures répétées.
    """
    data = pd.read_csv(features_path) if df is None else df.copy()

    if task == TASK_3CLASS:
        if include_meditation:
            raise ValueError("include_meditation=True n'est valide que pour task='binary'.")
        valid_labels = [1, 2, 3]
        subset = data[data["label"].isin(valid_labels)].reset_index(drop=True)
        y = subset["label"].to_numpy(dtype=int)
        class_labels = [1, 2, 3]
        class_names = dict(CLASS_NAMES_3CLASS)
    elif task == TASK_4CLASS:
        if include_meditation:
            raise ValueError(
                "include_meditation=True n'est valide que pour task='binary' "
                "(en 4class, meditation est déjà une classe dédiée)."
            )
        valid_labels = [1, 2, 3, 4]
        subset = data[data["label"].isin(valid_labels)].reset_index(drop=True)
        y = subset["label"].to_numpy(dtype=int)
        class_labels = [1, 2, 3, 4]
        class_names = dict(CLASS_NAMES_4CLASS)
    elif task == TASK_BINARY:
        valid_labels = [1, 2, 3, 4] if include_meditation else [1, 2, 3]
        subset = data[data["label"].isin(valid_labels)].reset_index(drop=True)
        y = (subset["label"].to_numpy(dtype=int) == 2).astype(int)
        class_labels = [0, 1]
        class_names = dict(CLASS_NAMES_BINARY)
    else:
        raise ValueError(
            f"Tâche invalide '{task}'. Attendu : '3class', '4class' ou 'binary'."
        )

    selected_cols = select_feature_columns(
        subset.columns,
        modality=modality,
        feature_cols=feature_cols,
        exclude_sensors=exclude_sensors,
    )
    sensors = infer_sensors(selected_cols)
    meta_cols = [c for c in META_COLUMNS if c in subset.columns]

    return DatasetSplit(
        X=subset[selected_cols].copy(),
        y=y,
        subjects=subset["subject"].to_numpy(dtype=str),
        meta=subset[meta_cols].copy(),
        feature_cols=selected_cols,
        sensors=sensors,
        task=task,
        include_meditation=include_meditation,
        modality=modality,
        class_labels=class_labels,
        class_names=class_names,
    )


# ---------------------------------------------------------------------------
# Couches 2 & 3 : Boucle LOSO 15 folds sans fuite, métriques et coût
# ---------------------------------------------------------------------------

def _resolve_scaler(scaler: str | BaseEstimator | None) -> tuple[BaseEstimator | None, str]:
    """Résout un nom ou un estimateur de scaler en instance sklearn."""
    if scaler is None or scaler == "none":
        return None, "none"
    if isinstance(scaler, str):
        key = scaler.lower()
        if key == "standard":
            return StandardScaler(), "StandardScaler"
        if key == "robust":
            return RobustScaler(), "RobustScaler"
        raise ValueError(
            f"Scaler inconnu '{scaler}'. Utiliser 'standard', 'robust', 'none' ou un BaseEstimator."
        )
    return scaler, scaler.__class__.__name__


def _count_selected_features(fitted_pipeline: Pipeline, n_input: int) -> int:
    """Retourne le nombre effectif de features en entrée du classifieur final."""
    if "selector" in fitted_pipeline.named_steps:
        selector = fitted_pipeline.named_steps["selector"]
        if hasattr(selector, "get_support"):
            return int(np.sum(selector.get_support()))
    clf = fitted_pipeline.named_steps["model"]
    if hasattr(clf, "n_features_in_"):
        return int(clf.n_features_in_)
    return int(n_input)


def _measure_inference_ms_per_window(
    fitted_pipeline: Pipeline,
    X_test: np.ndarray,
    n_repeats: int = 20,
) -> tuple[np.ndarray, float]:
    """Prédit sur `X_test` et mesure la latence moyenne par fenêtre (en ms)."""
    # Warm-up pour éviter les artefacts de premier appel
    y_pred = fitted_pipeline.predict(X_test)
    t0 = time.perf_counter()
    for _ in range(n_repeats):
        y_pred = fitted_pipeline.predict(X_test)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_window = elapsed_ms / (n_repeats * len(X_test))
    return y_pred, ms_per_window


def evaluate_loso(
    dataset: DatasetSplit,
    estimator: BaseEstimator,
    *,
    model_name: str | None = None,
    scaler: str | BaseEstimator | None = "standard",
    imputer: BaseEstimator | None = None,
    feature_selector: BaseEstimator | None = None,
    normalizer: NormalizerFn | None = None,
    postprocessor: PostprocessorFn | None = None,
    tier: str = "palier_1",
    experiment: str = "baseline_loso",
    seed: int = DEFAULT_SEED,
    n_timing_repeats: int = 20,
    extra_metadata: dict[str, Any] | None = None,
) -> LOSOResult:
    """Évalue un modèle en Leave-One-Subject-Out (15 folds) sans fuite de données.

    À chaque fold (1 sujet en test, 14 sujets en train) :
    - L'imputation (médiane par défaut), la normalisation et la sélection de features
      sont fittées strictement sur les 14 sujets d'entraînement.
    - Si `normalizer` est fourni (ex. calibrage relatif à la baseline au Palier 2),
      il est appelé avant le pipeline sklearn sur `(X_train, meta_train, X_test, meta_test)`.
    - Le temps d'inférence par fenêtre et la taille sérialisée du pipeline sont mesurés.
    """
    np.random.seed(seed)

    resolved_scaler, scaler_name = _resolve_scaler(scaler)
    if normalizer is not None:
        scaler_name = f"{normalizer.__name__}+{scaler_name}" if resolved_scaler else normalizer.__name__

    base_imputer = (
        SimpleImputer(strategy="median") if imputer is None else imputer
    )
    resolved_model_name = model_name or estimator.__class__.__name__

    present_subjects = [s for s in WESAD_SUBJECTS if s in set(dataset.subjects)]
    if len(present_subjects) != 15:
        present_subjects = sorted(set(dataset.subjects))

    stress_label = 1 if dataset.task == TASK_BINARY else 2

    per_subject_rows: list[dict[str, Any]] = []
    oof_chunks: list[pd.DataFrame] = []
    n_features_selected_list: list[int] = []
    inference_ms_list: list[float] = []
    fit_time_s_list: list[float] = []
    model_size_kb_list: list[float] = []

    for subject in present_subjects:
        test_mask = dataset.subjects == subject
        train_mask = ~test_mask

        X_train_df = dataset.X.loc[train_mask]
        X_test_df = dataset.X.loc[test_mask]
        y_train = dataset.y[train_mask]
        y_test = dataset.y[test_mask]
        meta_train = dataset.meta.loc[train_mask].reset_index(drop=True)
        meta_test = dataset.meta.loc[test_mask].reset_index(drop=True)

        if normalizer is not None:
            X_train_arr, X_test_arr = normalizer(X_train_df, meta_train, X_test_df, meta_test)
        else:
            X_train_arr = X_train_df.to_numpy(dtype=np.float64)
            X_test_arr = X_test_df.to_numpy(dtype=np.float64)

        steps: list[tuple[str, Any]] = [("imputer", clone(base_imputer))]
        if resolved_scaler is not None:
            steps.append(("scaler", clone(resolved_scaler)))
        if feature_selector is not None:
            steps.append(("selector", clone(feature_selector)))
        steps.append(("model", clone(estimator)))

        pipe = Pipeline(steps)

        t_fit0 = time.perf_counter()
        pipe.fit(X_train_arr, y_train)
        fit_time_s = time.perf_counter() - t_fit0

        y_pred, ms_per_window = _measure_inference_ms_per_window(
            pipe, X_test_arr, n_repeats=n_timing_repeats
        )

        y_proba: np.ndarray | None = None
        if hasattr(pipe, "predict_proba"):
            try:
                y_proba = pipe.predict_proba(X_test_arr)
            except Exception:
                y_proba = None

        if postprocessor is not None:
            y_pred = postprocessor(y_pred, y_proba, meta_test)

        model_size_kb = len(pickle.dumps(pipe)) / 1024.0
        n_selected = _count_selected_features(pipe, X_train_arr.shape[1])

        subj_macro_f1 = float(
            f1_score(
                y_test,
                y_pred,
                labels=dataset.class_labels,
                average="macro",
                zero_division=0,
            )
        )
        subj_acc = float(accuracy_score(y_test, y_pred))
        subj_stress_f1 = float(
            f1_score(
                (y_test == stress_label).astype(int),
                (y_pred == stress_label).astype(int),
                pos_label=1,
                zero_division=0,
            )
        )

        per_subject_rows.append(
            {
                "tier": tier,
                "experiment": experiment,
                "task": dataset.task,
                "include_meditation": dataset.include_meditation,
                "modality": dataset.modality,
                "model": resolved_model_name,
                "scaler": scaler_name,
                "subject": subject,
                "n_windows": int(len(y_test)),
                "macro_f1": subj_macro_f1,
                "accuracy": subj_acc,
                "stress_f1": subj_stress_f1,
                "inference_ms_per_window": ms_per_window,
                "fit_time_s": fit_time_s,
                "model_size_kb": model_size_kb,
                "n_features_selected": n_selected,
            }
        )

        oof_df = meta_test.copy()
        oof_df["y_true"] = y_test
        oof_df["y_pred"] = y_pred
        if y_proba is not None and y_proba.shape[1] == len(dataset.class_labels):
            for idx, cls_id in enumerate(dataset.class_labels):
                oof_df[f"proba_{dataset.class_names[cls_id]}"] = y_proba[:, idx]
        oof_chunks.append(oof_df)

        n_features_selected_list.append(n_selected)
        inference_ms_list.append(ms_per_window)
        fit_time_s_list.append(fit_time_s)
        model_size_kb_list.append(model_size_kb)

    per_subject_df = pd.DataFrame(per_subject_rows)
    oof_all = pd.concat(oof_chunks, ignore_index=True)

    pooled_macro_f1 = float(
        f1_score(
            oof_all["y_true"],
            oof_all["y_pred"],
            labels=dataset.class_labels,
            average="macro",
            zero_division=0,
        )
    )
    pooled_acc = float(accuracy_score(oof_all["y_true"], oof_all["y_pred"]))
    cm = confusion_matrix(
        oof_all["y_true"], oof_all["y_pred"], labels=dataset.class_labels
    )

    return LOSOResult(
        experiment=experiment,
        tier=tier,
        model_name=resolved_model_name,
        scaler_name=scaler_name,
        task=dataset.task,
        include_meditation=dataset.include_meditation,
        modality=dataset.modality,
        seed=seed,
        class_labels=dataset.class_labels,
        class_names=dataset.class_names,
        feature_cols=dataset.feature_cols,
        sensors=dataset.sensors,
        n_features_input=len(dataset.feature_cols),
        n_features_selected_mean=float(np.mean(n_features_selected_list)),
        n_sensors=len(dataset.sensors),
        macro_f1_mean=float(per_subject_df["macro_f1"].mean()),
        macro_f1_std=float(per_subject_df["macro_f1"].std(ddof=1)),
        accuracy_mean=float(per_subject_df["accuracy"].mean()),
        accuracy_std=float(per_subject_df["accuracy"].std(ddof=1)),
        pooled_macro_f1=pooled_macro_f1,
        pooled_accuracy=pooled_acc,
        stress_f1_mean=float(per_subject_df["stress_f1"].mean()),
        stress_f1_std=float(per_subject_df["stress_f1"].std(ddof=1)),
        inference_ms_per_window_mean=float(np.mean(inference_ms_list)),
        inference_ms_per_window_std=float(np.std(inference_ms_list, ddof=1)),
        fit_time_s_mean=float(np.mean(fit_time_s_list)),
        fit_time_s_std=float(np.std(fit_time_s_list, ddof=1)),
        model_size_kb_mean=float(np.mean(model_size_kb_list)),
        model_size_kb_std=float(np.std(model_size_kb_list, ddof=1)),
        per_subject=per_subject_df,
        oof_predictions=oof_all,
        confusion_matrix=cm,
        extra_metadata=dict(extra_metadata or {}),
    )


def run_benchmark_grid(
    features_path: str | Path = DEFAULT_FEATURES_PATH,
    *,
    models: dict[str, BaseEstimator],
    tasks: Sequence[tuple[TaskName, bool]] = ((TASK_3CLASS, False), (TASK_BINARY, False)),
    modalities: Sequence[ModalityName] = ("chest", "wrist", "chest+wrist"),
    scalers: Sequence[str | BaseEstimator | None] = ("standard",),
    feature_selector: BaseEstimator | None = None,
    normalizer: NormalizerFn | None = None,
    postprocessor: PostprocessorFn | None = None,
    exclude_sensors: Sequence[str] | None = None,
    feature_cols: Sequence[str] | None = None,
    tier: str = "palier_1",
    experiment: str = "baseline_loso",
    seed: int = DEFAULT_SEED,
    n_timing_repeats: int = 20,
) -> list[LOSOResult]:
    """Exécute une grille d'expériences LOSO à pipeline identique sur toutes les modalités."""
    raw_df = pd.read_csv(features_path)
    results: list[LOSOResult] = []

    for task, include_med in tasks:
        for modality in modalities:
            dataset = load_dataset(
                df=raw_df,
                task=task,
                modality=modality,
                include_meditation=include_med,
                feature_cols=feature_cols,
                exclude_sensors=exclude_sensors,
            )
            for scaler in scalers:
                for model_name, estimator in models.items():
                    res = evaluate_loso(
                        dataset,
                        estimator,
                        model_name=model_name,
                        scaler=scaler,
                        feature_selector=feature_selector,
                        normalizer=normalizer,
                        postprocessor=postprocessor,
                        tier=tier,
                        experiment=experiment,
                        seed=seed,
                        n_timing_repeats=n_timing_repeats,
                    )
                    results.append(res)
    return results


# ---------------------------------------------------------------------------
# Couche 4 : Agrégation et export standardisé dans outputs/results/
# ---------------------------------------------------------------------------

def results_to_summary_df(results: Iterable[LOSOResult]) -> pd.DataFrame:
    """Construit le tableau comparatif global à partir d'une liste de `LOSOResult`."""
    return pd.DataFrame([r.to_summary_dict() for r in results])


def results_to_per_subject_df(results: Iterable[LOSOResult]) -> pd.DataFrame:
    """Concatène les métriques par sujet de tous les `LOSOResult`."""
    return pd.concat([r.per_subject for r in results], ignore_index=True)


def save_results(
    results: Sequence[LOSOResult],
    experiment_name: str,
    output_dir: str | Path = DEFAULT_RESULTS_DIR,
    save_oof: bool = True,
) -> dict[str, Path]:
    """Exporte les résultats standardisés dans `outputs/results/`.

    Fichiers produits :
    - `<experiment_name>_summary.csv` : métriques agrégées + coût computationnel.
    - `<experiment_name>_per_subject.csv` : détail sur les 15 sujets.
    - `<experiment_name>_oof.csv` (si `save_oof=True`) : prédictions out-of-fold.
    - `<experiment_name>_metadata.json` : métadonnées de reproductibilité.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_df = results_to_summary_df(results)
    per_subject_df = results_to_per_subject_df(results)

    summary_path = out_dir / f"{experiment_name}_summary.csv"
    per_subject_path = out_dir / f"{experiment_name}_per_subject.csv"
    metadata_path = out_dir / f"{experiment_name}_metadata.json"

    summary_df.to_csv(summary_path, index=False)
    per_subject_df.to_csv(per_subject_path, index=False)

    paths: dict[str, Path] = {
        "summary": summary_path,
        "per_subject": per_subject_path,
        "metadata": metadata_path,
    }

    if save_oof and results:
        oof_frames = []
        for r in results:
            oof = r.oof_predictions.copy()
            oof.insert(0, "scaler", r.scaler_name)
            oof.insert(0, "model", r.model_name)
            oof.insert(0, "modality", r.modality)
            oof.insert(0, "include_meditation", r.include_meditation)
            oof.insert(0, "task", r.task)
            oof.insert(0, "experiment", r.experiment)
            oof.insert(0, "tier", r.tier)
            oof_frames.append(oof)
        oof_path = out_dir / f"{experiment_name}_oof.csv"
        pd.concat(oof_frames, ignore_index=True).to_csv(oof_path, index=False)
        paths["oof"] = oof_path

    metadata = {
        "experiment_name": experiment_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_runs": len(results),
        "tiers": sorted({r.tier for r in results}),
        "tasks": sorted({f"{r.task}(med={r.include_meditation})" for r in results}),
        "modalities": sorted({r.modality for r in results}),
        "models": sorted({r.model_name for r in results}),
        "scalers": sorted({r.scaler_name for r in results}),
        "seeds": sorted({r.seed for r in results}),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    return paths
