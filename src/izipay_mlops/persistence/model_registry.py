"""Registro local Champion/Challenger con gobernanza de umbral mínimo AUC-ROC >= 0.85."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from izipay_mlops.exceptions import ModelPersistenceError
from izipay_mlops.logging_config import get_logger

logger = get_logger("persistence.model_registry")


class ModelRegistry:
    """Administra `models/registry/registry.json` y la promoción Champion/Challenger."""

    def __init__(self, registry_path: Path, min_auc_roc: float = 0.85) -> None:
        self.registry_path = registry_path
        self.min_auc_roc = float(min_auc_roc)

    def _load(self) -> dict[str, Any]:
        if not self.registry_path.exists():
            return {"champion": None, "models": []}
        try:
            with self.registry_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                return {"champion": None, "models": []}
            data.setdefault("champion", None)
            data.setdefault("models", [])
            return data
        except Exception as exc:
            raise ModelPersistenceError(f"Error leyendo registry {self.registry_path}: {exc}") from exc

    def _save(self, data: dict[str, Any]) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        with self.registry_path.open("w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)

    def register_model(
        self,
        version: str,
        version_dir: Path,
        metrics: dict[str, Any],
        algorithm: str = "xgboost_classifier",
    ) -> dict[str, Any]:
        """Registra un modelo candidato y lo promueve a `champion` solo si cumple gobernanza."""
        data = self._load()
        auc_roc = float(metrics.get("auc_roc", 0.0))
        pr_auc = float(metrics.get("pr_auc", 0.0))

        current_champ = data.get("champion")
        current_auc = float(current_champ.get("auc_roc", -1.0)) if isinstance(current_champ, dict) else -1.0

        meets_min = auc_roc >= self.min_auc_roc
        beats_champion = (current_champ is None) or (auc_roc >= current_auc)
        promoted = bool(meets_min and beats_champion)

        status = "champion" if promoted else "challenger"
        reason = (
            f"Promovido a champion (AUC-ROC={auc_roc:.4f} >= min {self.min_auc_roc:.2f} "
            f"y >= champion previo {current_auc:.4f})"
            if promoted
            else (
                f"Rechazado para promoción: AUC-ROC={auc_roc:.4f} < umbral mínimo {self.min_auc_roc:.2f}"
                if not meets_min
                else f"Mantenido como challenger: AUC-ROC={auc_roc:.4f} < champion actual {current_auc:.4f}"
            )
        )

        entry: dict[str, Any] = {
            "version": version,
            "algorithm": algorithm,
            "status": status,
            "registered_at_utc": datetime.now(UTC).isoformat(),
            "version_dir": str(version_dir),
            "auc_roc": round(auc_roc, 6),
            "pr_auc": round(pr_auc, 6),
            "metrics": metrics,
            "promotion_reason": reason,
        }

        if promoted:
            for m in data["models"]:
                if m.get("status") == "champion":
                    m["status"] = "archived_champion"
            data["champion"] = entry

        # Evitar duplicados de versión
        data["models"] = [m for m in data["models"] if m.get("version") != version]
        data["models"].append(entry)
        self._save(data)

        logger.info("Registro de modelo `%s`: status=%s | %s", version, status, reason)
        return entry

    def get_champion(self) -> dict[str, Any] | None:
        data = self._load()
        champ = data.get("champion")
        return champ if isinstance(champ, dict) else None

    def get_latest_model(self) -> dict[str, Any] | None:
        data = self._load()
        models = data.get("models", [])
        return models[-1] if models else None
