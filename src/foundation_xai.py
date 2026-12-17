"""Explicabilité (XAI sans fuite), *nested linear probe* et traçabilité (Palier 4).

Ce module est volontairement indépendant de PyTorch/CUDA afin de pouvoir être
importé, testé et réutilisé dans des environnements CPU légers comme sur GPU.
Il complète `src/foundation_models.py` et s'appuie strictement sur le socle
LOSO 15 folds de `src/evaluation.py` :

1. **Sélection sans fuite du *linear probe* (`NestedGroupLogisticRegression`) :**
   validation croisée interne groupée par sujet (`GroupKFold` sur les 14 sujets
   d'entraînement) avec re-standardisation intra-fold (zéro fuite) et
   enregistrement complet du paramètre `C` retenu sur chaque fold LOSO.
2. **XAI post-hoc sans fuite (`compute_loso_permutation_importance`) :**
   *Permutation Importance* évaluée strictement sur le sujet de test de chaque
   fold LOSO (niveau capteur groupé ou niveau feature), avec prédiction par
   batchs optimisée pour `TabPFN v2` sur GPU et mise en cache disque.
3. **XAI ante-hoc de référence (`compute_loso_lr_ante_hoc_importance`,
   `compute_mantis_channel_probe_norms`) :**
   coefficients standardisés de `LogisticRegression` (15 folds LOSO) pour
   comparer les signaux utilisés par `TabPFN v2` aux modèles embarquables, et
   normes L2 par canal brut des sondes linéaires sur `Mantis-8M`.
4. **Traçabilité & export figures Typst (`save_figure_multiformat`,
   `save_hyperparams_traceability`) :**
   sauvegarde vectorielle PDF + PNG 300 DPI dans `outputs/figures/` et export
   JSON des versions/hyperparamètres dans `outputs/results/`.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.evaluation import (
    DEFAULT_SEED,
    DatasetSplit,
    WESAD_SUBJECTS,
)

# Registre en mémoire pour associer de manière déterministe chaque fold LOSO
# de `evaluate_loso` à ses identifiants de sujets sans modifier `src/evaluation.py`.
_NESTED_PROBE_REGISTRY: dict[str, dict[str, Any]] = {}


def feature_to_sensor(col: str) -> str:
    """Associe un nom de feature (`<device>_<sensor>_...`) à son capteur."""
    parts = col.split("_")
    if len(parts) >= 2 and parts[0] in ("chest", "wrist"):
        return f"{parts[0]}_{parts[1]}"
    return col


def _canonical_subjects(dataset: DatasetSplit) -> list[str]:
    """Retourne l'ordre exact des sujets utilisé par `evaluate_loso`."""
    present = [s for s in WESAD_SUBJECTS if s in set(dataset.subjects)]
    if len(present) != 15:
        present = sorted(set(dataset.subjects))
    return present


def _resolve_scaler_instance(scaler: str | BaseEstimator | None) -> BaseEstimator | None:
    if scaler is None or scaler == "none":
        return None
    if isinstance(scaler, str):
        key = scaler.lower()
        if key == "standard":
            return StandardScaler()
        if key == "robust":
            return RobustScaler()
        raise ValueError(f"Scaler inconnu '{scaler}'.")
    return scaler


# ---------------------------------------------------------------------------
# 1. Linear probe avec sélection de C sans fuite (nested GroupKFold / LOSO)
# ---------------------------------------------------------------------------

class NestedGroupLogisticRegression(BaseEstimator, ClassifierMixin):
    """*Linear probe* L2 avec sélection de `C` sans fuite par sujet dans chaque fold LOSO.

    Conçu pour être passé directement à `evaluate_loso` de `src/evaluation.py`
    sans modifier le socle partagé :
    - Identifie de façon vérifiée (par assertion sur `y_train`) les 14 sujets
      d'entraînement du fold externe courant via un contexte enregistré par `run_id`.
    - Sélectionne `C` par validation croisée interne strictement groupée par sujet
      (`GroupKFold` ou `LeaveOneGroupOut` interne) en maximisant le `macro-F1`
      moyen par sujet.
    - Re-standardise strictement dans chaque fold interne (`StandardScaler`),
      annulant mathématiquement toute standardisation externe préalable (zéro fuite).
    - Conserve uniquement le modèle final `estimator_` sur `self` afin que la taille
      sérialisée (`pickle.dumps`) reflète exactement le coût du *linear probe*.
    """

    def __init__(
        self,
        run_id: str,
        c_grid: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0),
        inner_cv: Literal["group_kfold", "inner_loso"] = "group_kfold",
        n_inner_splits: int = 5,
        max_iter: int = 1000,
        random_state: int = DEFAULT_SEED,
        class_weight: str | dict[int, float] | None = None,
    ):
        self.run_id = run_id
        self.c_grid = c_grid
        self.inner_cv = inner_cv
        self.n_inner_splits = n_inner_splits
        self.max_iter = max_iter
        self.random_state = random_state
        self.class_weight = class_weight

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NestedGroupLogisticRegression":
        if self.run_id not in _NESTED_PROBE_REGISTRY:
            raise RuntimeError(
                f"run_id='{self.run_id}' non enregistré. Utilisez `make_nested_linear_probe(dataset, run_id=...)`."
            )
        ctx = _NESTED_PROBE_REGISTRY[self.run_id]
        cursor = int(ctx["cursor"])
        present_subjects: list[str] = ctx["present_subjects"]
        if cursor >= len(present_subjects):
            raise RuntimeError(
                f"run_id='{self.run_id}' déjà consommé ({cursor} folds). "
                "Réinitialisez-le via `make_nested_linear_probe` avant un nouvel appel."
            )

        test_subject = present_subjects[cursor]
        subjects_all: np.ndarray = ctx["subjects"]
        y_all: np.ndarray = ctx["y"]
        class_labels: list[int] = ctx["class_labels"]

        train_mask = subjects_all != test_subject
        expected_y = y_all[train_mask]
        if len(y) != len(expected_y) or not np.array_equal(y, expected_y):
            raise RuntimeError(
                f"Désalignement détecté sur le fold '{test_subject}' pour run_id='{self.run_id}'."
            )

        groups_train = subjects_all[train_mask]
        unique_groups = np.unique(groups_train)

        if self.inner_cv == "inner_loso":
            splitter = LeaveOneGroupOut()
            splits = list(splitter.split(X, y, groups_train))
        else:
            n_splits = min(self.n_inner_splits, len(unique_groups))
            splitter = GroupKFold(n_splits=n_splits)
            splits = list(splitter.split(X, y, groups_train))

        sorted_c = sorted(float(c) for c in self.c_grid)
        # Pré-standardisation stricte par fold interne (annule toute standardisation externe -> zéro fuite)
        scaled_splits = []
        for in_tr, in_va in splits:
            sc = StandardScaler()
            X_in_tr = sc.fit_transform(X[in_tr])
            X_in_va = sc.transform(X[in_va])
            scaled_splits.append((X_in_tr, y[in_tr], X_in_va, y[in_va], groups_train[in_va]))

        per_c_subj_f1s: dict[float, list[float]] = {c: [] for c in sorted_c}

        try:
            from threadpoolctl import threadpool_limits
            limit_ctx = threadpool_limits(limits=1)
        except Exception:
            from contextlib import nullcontext
            limit_ctx = nullcontext()

        with limit_ctx:
            for X_in_tr, y_in_tr, X_in_va, y_in_va, va_groups in scaled_splits:
                clf_in = LogisticRegression(
                    C=sorted_c[0],
                    max_iter=min(self.max_iter, 500),
                    tol=1e-3,
                    warm_start=True,
                    random_state=self.random_state,
                    class_weight=self.class_weight,
                )
                for c_val in sorted_c:
                    clf_in.set_params(C=c_val)
                    clf_in.fit(X_in_tr, y_in_tr)
                    y_in_pred = clf_in.predict(X_in_va)
                    for g in np.unique(va_groups):
                        g_mask = va_groups == g
                        per_c_subj_f1s[c_val].append(
                            float(
                                f1_score(
                                    y_in_va[g_mask],
                                    y_in_pred[g_mask],
                                    labels=class_labels,
                                    average="macro",
                                    zero_division=0,
                                )
                            )
                        )

        inner_scores: dict[float, float] = {
            c_val: float(np.mean(per_c_subj_f1s[c_val])) for c_val in sorted_c
        }

        # Sélection du meilleur C (en cas d'égalité numérique, privilégier le plus petit C)
        best_c = sorted_c[0]
        best_score = -1.0
        for c_val in sorted_c:
            score = inner_scores[c_val]
            if score > best_score + 1e-12:
                best_score = score
                best_c = c_val

        with limit_ctx:
            final_clf = LogisticRegression(
                C=best_c,
                max_iter=self.max_iter,
                random_state=self.random_state,
                class_weight=self.class_weight,
            )
            final_clf.fit(X, y)

        self.estimator_ = final_clf
        self.best_C_ = best_c
        self.best_inner_macro_f1_ = best_score
        self.inner_scores_ = inner_scores
        self.classes_ = final_clf.classes_
        self.coef_ = final_clf.coef_
        self.intercept_ = final_clf.intercept_
        self.n_features_in_ = final_clf.n_features_in_

        rec: dict[str, Any] = {
            "run_id": self.run_id,
            "model_label": ctx["model_label"],
            "task": ctx["task"],
            "include_meditation": ctx["include_meditation"],
            "modality": ctx["modality"],
            "test_subject": test_subject,
            "inner_cv": f"{self.inner_cv}({len(splits)})",
            "best_C": best_c,
            "best_inner_macro_f1": best_score,
        }
        for c_val in sorted(self.c_grid):
            rec[f"inner_f1_C_{c_val:g}"] = inner_scores[float(c_val)]
        ctx["history"].append(rec)
        ctx["coef_records"].append(
            {
                "test_subject": test_subject,
                "best_C": best_c,
                "classes": final_clf.classes_.copy(),
                "coef": final_clf.coef_.astype(np.float64, copy=True),
            }
        )
        ctx["cursor"] = cursor + 1
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.estimator_.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.estimator_.predict_proba(X)


def make_nested_linear_probe(
    dataset: DatasetSplit,
    *,
    run_id: str,
    model_label: str,
    c_grid: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0),
    inner_cv: Literal["group_kfold", "inner_loso"] = "group_kfold",
    n_inner_splits: int = 5,
    max_iter: int = 1000,
    random_state: int = DEFAULT_SEED,
    class_weight: str | dict[int, float] | None = None,
) -> NestedGroupLogisticRegression:
    """Enregistre un `DatasetSplit` et retourne un `NestedGroupLogisticRegression` prêt pour `evaluate_loso`."""
    _NESTED_PROBE_REGISTRY[run_id] = {
        "model_label": model_label,
        "task": dataset.task,
        "include_meditation": dataset.include_meditation,
        "modality": dataset.modality,
        "subjects": dataset.subjects.copy(),
        "y": dataset.y.copy(),
        "class_labels": list(dataset.class_labels),
        "present_subjects": _canonical_subjects(dataset),
        "cursor": 0,
        "history": [],
        "coef_records": [],
    }
    return NestedGroupLogisticRegression(
        run_id=run_id,
        c_grid=tuple(float(c) for c in c_grid),
        inner_cv=inner_cv,
        n_inner_splits=n_inner_splits,
        max_iter=max_iter,
        random_state=random_state,
        class_weight=class_weight,
    )


def get_nested_probe_history(run_id: str) -> pd.DataFrame:
    """Retourne le tableau de traçabilité des hyperparamètres `C` retenus sur les 15 folds."""
    if run_id not in _NESTED_PROBE_REGISTRY:
        raise KeyError(f"run_id='{run_id}' introuvable dans le registre.")
    return pd.DataFrame(_NESTED_PROBE_REGISTRY[run_id]["history"])


def get_nested_probe_coefs(run_id: str) -> list[dict[str, Any]]:
    """Retourne les coefficients L2 fittés sur chaque fold LOSO pour analyse ante-hoc."""
    if run_id not in _NESTED_PROBE_REGISTRY:
        raise KeyError(f"run_id='{run_id}' introuvable dans le registre.")
    return list(_NESTED_PROBE_REGISTRY[run_id]["coef_records"])


def summarize_nested_probe_stability(history_df: pd.DataFrame) -> pd.DataFrame:
    """Synthétise la stabilité des `C` sélectionnés sur les 15 folds par `(model_label, task, modality)`."""
    rows: list[dict[str, Any]] = []
    group_cols = ["model_label", "task", "include_meditation", "modality"]
    for keys, grp in history_df.groupby(group_cols, sort=False):
        counts = grp["best_C"].value_counts().sort_index()
        mode_c = float(grp["best_C"].mode().iloc[0])
        mode_freq = int((grp["best_C"] == mode_c).sum())
        dist_str = ", ".join(f"{c:g}:{n}" for c, n in counts.items())
        rows.append(
            {
                "model_label": keys[0],
                "task": keys[1],
                "include_meditation": keys[2],
                "modality": keys[3],
                "n_folds": len(grp),
                "mode_C": mode_c,
                "mode_freq": f"{mode_freq}/{len(grp)}",
                "median_C": float(grp["best_C"].median()),
                "inner_f1_mean": float(grp["best_inner_macro_f1"].mean()),
                "distribution_C": dist_str,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. XAI post-hoc sans fuite : Permutation Importance sur fold de test LOSO
# ---------------------------------------------------------------------------

def _batched_predict(
    clf: BaseEstimator,
    X_all: np.ndarray,
    batch_rows: int | None = 512,
) -> np.ndarray:
    """Prédit sur `X_all` par batchs pour accélérer `TabPFN v2` sur GPU (avec repli OOM)."""
    n_rows = len(X_all)
    if batch_rows is None or n_rows <= batch_rows:
        return clf.predict(X_all)

    cur_bs = int(batch_rows)
    while cur_bs >= 1:
        try:
            preds = []
            for start in range(0, n_rows, cur_bs):
                preds.append(clf.predict(X_all[start : start + cur_bs]))
            return np.concatenate(preds, axis=0)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and cur_bs > 32:
                cur_bs = max(32, cur_bs // 2)
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                continue
            raise
    return clf.predict(X_all)


def compute_loso_permutation_importance(
    dataset: DatasetSplit,
    estimator: BaseEstimator,
    *,
    model_name: str,
    scaler: str | BaseEstimator | None = None,
    group_by: Literal["sensor", "feature"] = "sensor",
    n_repeats: int = 5,
    seed: int = DEFAULT_SEED,
    batch_rows: int | None = 512,
    cache_per_subject_path: Path | None = None,
    force_recompute: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calcule la *Permutation Importance* sans fuite sur le sujet de test de chaque fold LOSO.

    Pour chacun des 15 folds LOSO (`WESAD_SUBJECTS`) :
    1. L'imputation médiane, le scaler optionnel et le modèle sont fittés
       strictement sur les 14 sujets d'entraînement.
    2. Le `macro-F1` de référence est mesuré sur le sujet de test `X_test`.
    3. Pour chaque capteur (permutation jointe de toutes ses features afin de
       neutraliser la colinéarité intra-capteur) ou chaque feature individuelle,
       `n_repeats` permutations aléatoires déterministes de `X_test` sont
       évaluées : `importance = macro_f1_baseline - macro_f1_permuted`.
    4. Les scores sont agrégés sur les 15 sujets (`moyenne ± écart-type`).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        `(summary_df, per_subject_df)` prêts pour l'analyse et l'export CSV.
    """
    feature_cols = list(dataset.feature_cols)
    if group_by == "sensor":
        groups: dict[str, list[int]] = {}
        for idx, col in enumerate(feature_cols):
            sensor = feature_to_sensor(col)
            groups.setdefault(sensor, []).append(idx)
        ordered_items = [(s, groups[s]) for s in sorted(groups)]
    elif group_by == "feature":
        ordered_items = [(col, [idx]) for idx, col in enumerate(feature_cols)]
    else:
        raise ValueError(f"group_by invalide '{group_by}'. Attendu : 'sensor' ou 'feature'.")

    if (
        cache_per_subject_path is not None
        and cache_per_subject_path.exists()
        and not force_recompute
    ):
        per_subject_df = pd.read_csv(cache_per_subject_path)
        summary_df = _aggregate_perm_importance(per_subject_df)
        return summary_df, per_subject_df

    t0 = time.perf_counter()
    present_subjects = _canonical_subjects(dataset)
    resolved_scaler = _resolve_scaler_instance(scaler)

    per_subject_rows: list[dict[str, Any]] = []

    for fold_idx, subject in enumerate(present_subjects):
        test_mask = dataset.subjects == subject
        train_mask = ~test_mask

        X_train_raw = dataset.X.loc[train_mask].to_numpy(dtype=np.float64)
        X_test_raw = dataset.X.loc[test_mask].to_numpy(dtype=np.float64)
        y_train = dataset.y[train_mask]
        y_test = dataset.y[test_mask]

        imputer = SimpleImputer(strategy="median")
        X_train = imputer.fit_transform(X_train_raw)
        X_test = imputer.transform(X_test_raw)

        if resolved_scaler is not None:
            sc = clone(resolved_scaler)
            X_train = sc.fit_transform(X_train)
            X_test = sc.transform(X_test)

        clf = clone(estimator)
        clf.fit(X_train, y_train)

        y_pred_base = clf.predict(X_test)
        base_f1 = float(
            f1_score(
                y_test,
                y_pred_base,
                labels=dataset.class_labels,
                average="macro",
                zero_division=0,
            )
        )

        n_test = len(X_test)
        # Empilement de toutes les copies permutées du fold pour maximiser le débit GPU
        perm_copies: list[np.ndarray] = []
        meta_keys: list[tuple[str, list[int], int]] = []
        for g_idx, (item_name, col_idxs) in enumerate(ordered_items):
            for rep in range(n_repeats):
                rng = np.random.default_rng(seed + fold_idx * 10007 + g_idx * 97 + rep)
                perm_idx = rng.permutation(n_test)
                X_perm = X_test.copy()
                X_perm[:, col_idxs] = X_test[perm_idx][:, col_idxs]
                perm_copies.append(X_perm)
                meta_keys.append((item_name, col_idxs, rep))

        X_stacked = np.vstack(perm_copies)
        y_preds_stacked = _batched_predict(clf, X_stacked, batch_rows=batch_rows)

        # Découpage des prédictions par (item, repeat)
        item_drops: dict[str, list[float]] = {name: [] for name, _ in ordered_items}
        for copy_idx, (item_name, _, _) in enumerate(meta_keys):
            sl = slice(copy_idx * n_test, (copy_idx + 1) * n_test)
            perm_f1 = float(
                f1_score(
                    y_test,
                    y_preds_stacked[sl],
                    labels=dataset.class_labels,
                    average="macro",
                    zero_division=0,
                )
            )
            item_drops[item_name].append(base_f1 - perm_f1)

        for item_name, col_idxs in ordered_items:
            drops = np.asarray(item_drops[item_name], dtype=np.float64)
            sensor_name = item_name if group_by == "sensor" else feature_to_sensor(item_name)
            per_subject_rows.append(
                {
                    "model": model_name,
                    "task": dataset.task,
                    "include_meditation": dataset.include_meditation,
                    "modality": dataset.modality,
                    "group_by": group_by,
                    "subject": subject,
                    "item": item_name,
                    "sensor": sensor_name,
                    "n_features_in_group": len(col_idxs),
                    "n_repeats": n_repeats,
                    "baseline_macro_f1": base_f1,
                    "importance_mean": float(drops.mean()),
                    "importance_repeat_std": float(drops.std(ddof=1)) if n_repeats > 1 else 0.0,
                }
            )

    elapsed_s = time.perf_counter() - t0
    per_subject_df = pd.DataFrame(per_subject_rows)
    per_subject_df["elapsed_total_s"] = elapsed_s

    if cache_per_subject_path is not None:
        cache_per_subject_path.parent.mkdir(parents=True, exist_ok=True)
        per_subject_df.to_csv(cache_per_subject_path, index=False)

    summary_df = _aggregate_perm_importance(per_subject_df)
    return summary_df, per_subject_df


def _aggregate_perm_importance(per_subject_df: pd.DataFrame) -> pd.DataFrame:
    """Agrège les importances par permutation sur les 15 sujets LOSO (moyenne ± écart-type)."""
    group_cols = [
        "model",
        "task",
        "include_meditation",
        "modality",
        "group_by",
        "item",
        "sensor",
        "n_features_in_group",
        "n_repeats",
    ]
    rows: list[dict[str, Any]] = []
    for keys, grp in per_subject_df.groupby(group_cols, sort=False):
        vals = grp["importance_mean"].to_numpy(dtype=np.float64)
        base_vals = grp["baseline_macro_f1"].to_numpy(dtype=np.float64)
        rows.append(
            {
                "model": keys[0],
                "task": keys[1],
                "include_meditation": keys[2],
                "modality": keys[3],
                "group_by": keys[4],
                "item": keys[5],
                "sensor": keys[6],
                "n_features_in_group": int(keys[7]),
                "n_repeats": int(keys[8]),
                "n_subjects": len(grp),
                "importance_mean": float(vals.mean()),
                "importance_std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                "importance_median": float(np.median(vals)),
                "n_positive_folds": int(np.sum(vals > 0.0)),
                "baseline_macro_f1_mean": float(base_vals.mean()),
                "baseline_macro_f1_std": float(base_vals.std(ddof=1)) if len(base_vals) > 1 else 0.0,
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values(
        ["task", "modality", "importance_mean"], ascending=[True, True, False]
    ).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. XAI ante-hoc de référence (LogisticRegression & sonde linéaire Mantis-8M)
# ---------------------------------------------------------------------------

def compute_loso_lr_ante_hoc_importance(
    dataset: DatasetSplit,
    *,
    C: float = 1.0,
    max_iter: int = 1000,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calcule l'importance ante-hoc (coefficients standardisés `LogisticRegression`) sur 15 folds LOSO.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        `(sensor_summary_df, feature_summary_df)` agrégés sur les 15 sujets (moyenne ± écart-type).
    """
    present_subjects = _canonical_subjects(dataset)
    feature_cols = list(dataset.feature_cols)
    sensors = [feature_to_sensor(c) for c in feature_cols]
    unique_sensors = sorted(set(sensors))

    feat_fold_rows: list[dict[str, Any]] = []
    sensor_fold_rows: list[dict[str, Any]] = []

    for subject in present_subjects:
        train_mask = dataset.subjects != subject
        X_train_raw = dataset.X.loc[train_mask].to_numpy(dtype=np.float64)
        y_train = dataset.y[train_mask]

        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        X_train = sc.fit_transform(imp.fit_transform(X_train_raw))

        clf = LogisticRegression(C=C, max_iter=max_iter, random_state=seed)
        clf.fit(X_train, y_train)

        # Moyenne de |coef| sur les classes (en binaire shape=(1, d), en 3c shape=(3, d))
        abs_coef = np.mean(np.abs(clf.coef_), axis=0)
        sq_coef = np.mean(clf.coef_ ** 2, axis=0)

        for col, sens, val in zip(feature_cols, sensors, abs_coef):
            feat_fold_rows.append(
                {
                    "task": dataset.task,
                    "include_meditation": dataset.include_meditation,
                    "modality": dataset.modality,
                    "subject": subject,
                    "feature": col,
                    "sensor": sens,
                    "abs_coef": float(val),
                }
            )

        total_sum = float(np.sum(abs_coef)) + 1e-12
        for sens in unique_sensors:
            idxs = [i for i, s in enumerate(sensors) if s == sens]
            sum_abs = float(np.sum(abs_coef[idxs]))
            l2_norm = float(np.sqrt(np.sum(sq_coef[idxs])))
            sensor_fold_rows.append(
                {
                    "task": dataset.task,
                    "include_meditation": dataset.include_meditation,
                    "modality": dataset.modality,
                    "subject": subject,
                    "sensor": sens,
                    "n_features": len(idxs),
                    "sum_abs_coef": sum_abs,
                    "share_abs_coef": sum_abs / total_sum,
                    "l2_coef": l2_norm,
                }
            )

    feat_df = pd.DataFrame(feat_fold_rows)
    sens_df = pd.DataFrame(sensor_fold_rows)

    feature_summary = (
        feat_df.groupby(["task", "include_meditation", "modality", "feature", "sensor"], as_index=False)
        .agg(
            abs_coef_mean=("abs_coef", "mean"),
            abs_coef_std=("abs_coef", "std"),
        )
        .sort_values("abs_coef_mean", ascending=False)
        .reset_index(drop=True)
    )

    sensor_summary = (
        sens_df.groupby(["task", "include_meditation", "modality", "sensor", "n_features"], as_index=False)
        .agg(
            sum_abs_coef_mean=("sum_abs_coef", "mean"),
            sum_abs_coef_std=("sum_abs_coef", "std"),
            share_abs_coef_mean=("share_abs_coef", "mean"),
            share_abs_coef_std=("share_abs_coef", "std"),
            l2_coef_mean=("l2_coef", "mean"),
            l2_coef_std=("l2_coef", "std"),
        )
        .sort_values("sum_abs_coef_mean", ascending=False)
        .reset_index(drop=True)
    )
    return sensor_summary, feature_summary


def compute_mantis_channel_probe_norms(
    coef_records: Sequence[dict[str, Any]],
    feature_cols: Sequence[str],
    *,
    task: str,
    modality: str,
    model_name: str = "Mantis-8M+LinearProbe",
) -> pd.DataFrame:
    """Agrège la norme L2 des poids du *linear probe* Mantis-8M par canal/capteur brut sur 15 folds.

    Permet de situer quels signaux bruts dominent les embeddings figés, tout en
    rappelant que les 256 dimensions latentes par canal ne sont pas interprétables
    en biomarqueurs physiologiques élémentaires.
    """
    # Format des colonnes Mantis : `<device>_<sensor>_mantis_<short_ch>_<dim>`
    col_channels: list[str] = []
    col_sensors: list[str] = []
    for col in feature_cols:
        sensor = feature_to_sensor(col)
        col_sensors.append(sensor)
        if "_mantis_" in col:
            suffix = col.split("_mantis_", 1)[1]
            short_ch = suffix.rsplit("_", 1)[0]
            ch_name = f"{sensor}_{short_ch}" if not sensor.endswith(f"_{short_ch}") else sensor
        else:
            ch_name = sensor
        col_channels.append(ch_name)

    unique_channels = sorted(set(col_channels))
    fold_rows: list[dict[str, Any]] = []
    for rec in coef_records:
        coef = np.asarray(rec["coef"], dtype=np.float64)
        # Énergie quadratique moyenne sur les classes pour chaque dimension d'embedding
        dim_sq = np.mean(coef ** 2, axis=0)
        total_sq = float(np.sum(dim_sq)) + 1e-12
        for ch in unique_channels:
            idxs = [i for i, c in enumerate(col_channels) if c == ch]
            ch_sq = float(np.sum(dim_sq[idxs]))
            fold_rows.append(
                {
                    "model": model_name,
                    "task": task,
                    "modality": modality,
                    "subject": rec["test_subject"],
                    "channel": ch,
                    "sensor": col_sensors[idxs[0]],
                    "n_dims": len(idxs),
                    "l2_weight_norm": float(np.sqrt(ch_sq)),
                    "energy_share": ch_sq / total_sq,
                }
            )

    fold_df = pd.DataFrame(fold_rows)
    return (
        fold_df.groupby(["model", "task", "modality", "channel", "sensor", "n_dims"], as_index=False)
        .agg(
            l2_weight_norm_mean=("l2_weight_norm", "mean"),
            l2_weight_norm_std=("l2_weight_norm", "std"),
            energy_share_mean=("energy_share", "mean"),
            energy_share_std=("energy_share", "std"),
        )
        .sort_values("energy_share_mean", ascending=False)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# 4. Export figures haute résolution (Typst) & traçabilité hyperparamètres
# ---------------------------------------------------------------------------

def save_figure_multiformat(
    fig: Any,
    name: str,
    figures_dir: Path,
    *,
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 300,
) -> list[Path]:
    """Sauvegarde une figure Matplotlib en formats vectoriel/HD dans `outputs/figures/`."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for ext in formats:
        out_path = figures_dir / f"{name}.{ext}"
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        saved.append(out_path)
    return saved


def save_hyperparams_traceability(
    payload: dict[str, Any],
    output_path: Path,
) -> Path:
    """Exporte la fiche complète de traçabilité (versions, paramètres, sélection) en JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    enriched = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        **payload,
    }
    output_path.write_text(
        json.dumps(enriched, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return output_path
