"""Entrenamiento supervisado con Strategy Pattern y Factory Pattern (XGBoost Classifier)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from izipay_mlops.exceptions import ModelTrainingError
from izipay_mlops.logging_config import get_logger

logger = get_logger("training.trainer")


def compute_scale_pos_weight(y: pd.Series | np.ndarray) -> float:
    """Calcula dinámicamente `scale_pos_weight = N_neg / N_pos` sobre Train."""
    arr = np.asarray(y)
    n_pos = int(np.sum(arr == 1))
    n_neg = int(np.sum(arr == 0))
    if n_pos == 0:
        raise ModelTrainingError("El conjunto de entrenamiento no contiene casos positivos (fraude).")
    weight = float(n_neg / n_pos)
    logger.info(
        "Desbalanceo en Train: N_neg=%d, N_pos=%d -> scale_pos_weight=%.4f",
        n_neg,
        n_pos,
        weight,
    )
    return weight


class ModelStrategy(ABC):
    """Interfaz Strategy para modelos supervisados de detección de fraude."""

    name: str = "base_strategy"

    @abstractmethod
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
        early_stopping_rounds: int | None = None,
    ) -> ModelStrategy:
        """Entrena el modelo."""

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Retorna la probabilidad de fraude P(y=1 | X)."""

    @abstractmethod
    def save_native(self, path: Path) -> Path:
        """Guarda el modelo en su formato nativo portable (ej. UBJSON `.ubj`)."""

    @abstractmethod
    def get_feature_importances(self, feature_names: list[str]) -> dict[str, float]:
        """Retorna importancia de variables ordenada descendentemente."""

    @property
    @abstractmethod
    def estimator(self) -> Any:
        """Expone el estimador subyacente."""


class XGBoostClassifierStrategy(ModelStrategy):
    """Estrategia supervisada basada en `xgboost.XGBClassifier` con `tree_method=hist`."""

    name = "xgboost_classifier"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        default_params: dict[str, Any] = {
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "tree_method": "hist",
            "learning_rate": 0.05,
            "max_depth": 6,
            "n_estimators": 1000,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 5,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": 42,
            "n_jobs": -1,
        }
        if params:
            default_params.update(params)
        self.params = default_params
        self._model: XGBClassifier | None = None
        self.best_iteration: int | None = None
        self.scale_pos_weight: float | None = None

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
        early_stopping_rounds: int | None = 50,
    ) -> XGBoostClassifierStrategy:
        spw = compute_scale_pos_weight(y_train)
        self.scale_pos_weight = spw

        fit_params = dict(self.params)
        fit_params["scale_pos_weight"] = spw

        use_early_stopping = X_val is not None and y_val is not None and early_stopping_rounds
        if use_early_stopping:
            fit_params["early_stopping_rounds"] = int(early_stopping_rounds)
        else:
            fit_params.pop("early_stopping_rounds", None)

        self._model = XGBClassifier(**fit_params)

        if use_early_stopping:
            self._model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
            self.best_iteration = int(getattr(self._model, "best_iteration", fit_params["n_estimators"] - 1))
            logger.info(
                "XGBClassifier entrenado con early stopping (best_iteration=%d)",
                self.best_iteration,
            )
        else:
            self._model.fit(X_train, y_train, verbose=False)
            self.best_iteration = int(fit_params["n_estimators"]) - 1
            logger.info(
                "XGBClassifier entrenado sin early stopping (n_estimators=%d)",
                fit_params["n_estimators"],
            )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise ModelTrainingError("El modelo XGBClassifier no ha sido entrenado.")
        probs = self._model.predict_proba(X)[:, 1]
        return np.asarray(probs, dtype=np.float64)

    def save_native(self, path: Path) -> Path:
        if self._model is None:
            raise ModelTrainingError("No hay modelo XGBClassifier para serializar en UBJSON.")
        path.parent.mkdir(parents=True, exist_ok=True)
        self._model.save_model(str(path))
        logger.info("Modelo XGBoost guardado en formato nativo UBJSON: %s", path)
        return path

    @classmethod
    def load_native(cls, path: Path) -> XGBoostClassifierStrategy:
        strategy = cls()
        model = XGBClassifier()
        model.load_model(str(path))
        strategy._model = model
        return strategy

    def get_feature_importances(self, feature_names: list[str]) -> dict[str, float]:
        if self._model is None:
            return {}
        importances = self._model.feature_importances_
        pairs = sorted(
            zip(feature_names, [float(x) for x in importances], strict=False),
            key=lambda item: item[1],
            reverse=True,
        )
        return {name: round(score, 6) for name, score in pairs}

    @property
    def estimator(self) -> XGBClassifier:
        if self._model is None:
            raise ModelTrainingError("El estimador XGBClassifier no está inicializado.")
        return self._model


class ModelFactory:
    """Factory extensible para instanciar estrategias de modelado por nombre."""

    _REGISTRY: dict[str, type[ModelStrategy]] = {
        "xgboost_classifier": XGBoostClassifierStrategy,
    }

    @classmethod
    def register(cls, name: str, strategy_cls: type[ModelStrategy]) -> None:
        cls._REGISTRY[name] = strategy_cls

    @classmethod
    def create(cls, name: str, params: dict[str, Any] | None = None) -> ModelStrategy:
        if name not in cls._REGISTRY:
            available = ", ".join(sorted(cls._REGISTRY.keys()))
            raise ModelTrainingError(
                f"Algoritmo `{name}` no soportado. Algoritmos disponibles: {available}"
            )
        return cls._REGISTRY[name](params=params)  # type: ignore[call-arg]
