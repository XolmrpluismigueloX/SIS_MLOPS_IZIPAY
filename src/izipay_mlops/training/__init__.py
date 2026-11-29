"""Módulo de split temporal, entrenamiento XGBoost, optimización Optuna, evaluación y SHAP."""

from izipay_mlops.training.evaluator import evaluate_model
from izipay_mlops.training.explainability import ShapExplainerService
from izipay_mlops.training.optimization import optimize_xgboost_hyperparameters
from izipay_mlops.training.split import TemporalSplit, temporal_train_val_test_split
from izipay_mlops.training.trainer import (
    ModelFactory,
    ModelStrategy,
    XGBoostClassifierStrategy,
    compute_scale_pos_weight,
)

__all__ = [
    "TemporalSplit",
    "temporal_train_val_test_split",
    "ModelStrategy",
    "XGBoostClassifierStrategy",
    "ModelFactory",
    "compute_scale_pos_weight",
    "optimize_xgboost_hyperparameters",
    "evaluate_model",
    "ShapExplainerService",
]
