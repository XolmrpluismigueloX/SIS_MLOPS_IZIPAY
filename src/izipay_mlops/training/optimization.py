"""Optimización de hiperparámetros con Optuna y validación temporal expansiva (TimeSeriesSplit)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from izipay_mlops.data.preprocessing import TabularPreprocessor
from izipay_mlops.features.feature_engineering import FeatureEngineer
from izipay_mlops.logging_config import get_logger
from izipay_mlops.settings import SettingsBundle
from izipay_mlops.training.trainer import XGBoostClassifierStrategy

logger = get_logger("training.optimization")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def optimize_xgboost_hyperparameters(
    df_train_val: pd.DataFrame,
    settings: SettingsBundle,
    n_trials: int | None = None,
) -> tuple[dict[str, Any], Path]:
    """Ejecuta Optuna (TPESampler + MedianPruner) sobre folds temporales expansivos.

    En cada fold se ajustan `FeatureEngineer` y `TabularPreprocessor` únicamente con el
    subconjunto de entrenamiento del fold para garantizar cero fuga de datos.
    """
    hp_cfg = settings.hyperparameters["xgboost_classifier"]
    base_params = dict(hp_cfg["base_params"])
    opt_cfg = hp_cfg["optuna"]
    space = opt_cfg["search_space"]

    trials_to_run = int(n_trials if n_trials is not None else opt_cfg.get("n_trials", 30))
    n_splits = int(opt_cfg.get("n_splits", 4))
    metric_name = str(opt_cfg.get("metric", "pr_auc"))
    seed = settings.config.project.random_state
    schema = settings.config.schema_cfg
    feat_cfg = settings.config.features

    ordered = df_train_val.sort_values(by=schema.time_column, ascending=True).reset_index(drop=True)
    tscv = TimeSeriesSplit(n_splits=n_splits)

    # Pre-construir splits de features por fold (sin fuga) para acelerar Optuna
    prepared_folds: list[tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]] = []
    for train_idx, val_idx in tscv.split(ordered):
        fold_train = ordered.iloc[train_idx]
        fold_val = ordered.iloc[val_idx]
        y_tr = fold_train[schema.target_column].astype(int)
        y_va = fold_val[schema.target_column].astype(int)
        if y_tr.nunique() < 2 or y_va.nunique() < 2:
            continue

        fe = FeatureEngineer(
            high_ticket_threshold=feat_cfg.high_ticket_threshold,
            enable_card1_ratio=feat_cfg.enable_card1_ratio,
            enable_amount_hour_interaction=feat_cfg.enable_amount_hour_interaction,
            enable_c_sum_features=feat_cfg.enable_c_sum_features,
        )
        tr_fe = fe.fit_transform(fold_train)
        va_fe = fe.transform(fold_val)

        prep = TabularPreprocessor(excluded_columns=list(schema.excluded_columns))
        X_tr = prep.fit_transform(tr_fe)
        X_va = prep.transform(va_fe)
        prepared_folds.append((X_tr, y_tr, X_va, y_va))

    if not prepared_folds:
        raise RuntimeError("No se pudieron construir folds temporales válidos con ambas clases.")

    def objective(trial: optuna.Trial) -> float:
        params = dict(base_params)
        params.update(
            {
                "max_depth": trial.suggest_int(
                    "max_depth", space["max_depth"]["low"], space["max_depth"]["high"]
                ),
                "learning_rate": trial.suggest_float(
                    "learning_rate",
                    space["learning_rate"]["low"],
                    space["learning_rate"]["high"],
                    log=bool(space["learning_rate"].get("log", True)),
                ),
                "subsample": trial.suggest_float(
                    "subsample", space["subsample"]["low"], space["subsample"]["high"]
                ),
                "colsample_bytree": trial.suggest_float(
                    "colsample_bytree",
                    space["colsample_bytree"]["low"],
                    space["colsample_bytree"]["high"],
                ),
                "min_child_weight": trial.suggest_int(
                    "min_child_weight",
                    space["min_child_weight"]["low"],
                    space["min_child_weight"]["high"],
                ),
                "reg_alpha": trial.suggest_float(
                    "reg_alpha",
                    space["reg_alpha"]["low"],
                    space["reg_alpha"]["high"],
                    log=bool(space["reg_alpha"].get("log", True)),
                ),
                "reg_lambda": trial.suggest_float(
                    "reg_lambda",
                    space["reg_lambda"]["low"],
                    space["reg_lambda"]["high"],
                    log=bool(space["reg_lambda"].get("log", True)),
                ),
                "n_estimators": trial.suggest_int(
                    "n_estimators",
                    space["n_estimators"]["low"],
                    space["n_estimators"]["high"],
                    step=int(space["n_estimators"].get("step", 100)),
                ),
            }
        )

        scores: list[float] = []
        for fold_idx, (X_tr, y_tr, X_va, y_va) in enumerate(prepared_folds):
            strategy = XGBoostClassifierStrategy(params=params)
            strategy.fit(
                X_tr,
                y_tr,
                X_val=X_va,
                y_val=y_va,
                early_stopping_rounds=settings.config.training.early_stopping_rounds,
            )
            probs = strategy.predict_proba(X_va)
            if metric_name == "auc_roc":
                score = float(roc_auc_score(y_va, probs))
            else:
                score = float(average_precision_score(y_va, probs))
            scores.append(score)

            trial.report(float(np.mean(scores)), step=fold_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)

    logger.info(
        "Iniciando optimización Optuna (%d trials, %d folds temporales, métrica=%s)",
        trials_to_run,
        len(prepared_folds),
        metric_name,
    )
    study.optimize(
        objective,
        n_trials=trials_to_run,
        timeout=opt_cfg.get("timeout_seconds"),
        show_progress_bar=False,
    )

    best_params = dict(base_params)
    best_params.update(study.best_params)

    result_payload = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "metric": metric_name,
        "n_trials": trials_to_run,
        "n_folds": len(prepared_folds),
        "best_value": round(float(study.best_value), 6),
        "best_params": best_params,
    }

    out_dir = settings.resolve_path(settings.config.training.optuna_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "best_hyperparameters.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(result_payload, fh, indent=2, ensure_ascii=False)

    logger.info(
        "Optimización Optuna finalizada: mejor %s=%.5f -> %s",
        metric_name,
        study.best_value,
        out_path,
    )
    return best_params, out_path
