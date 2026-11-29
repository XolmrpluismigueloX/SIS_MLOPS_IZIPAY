"""Patrón Pipeline + Dependency Injection (`PipelineContext`, `PipelineStep`, `Pipeline`)."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from izipay_mlops.logging_config import get_logger
from izipay_mlops.settings import SettingsBundle


@dataclass
class PipelineContext:
    """Contenedor de dependencias y artefactos compartidos entre etapas del pipeline."""

    settings: SettingsBundle
    logger: logging.Logger = field(default_factory=lambda: get_logger("pipelines"))
    artifacts: dict[str, Any] = field(default_factory=dict)

    def set(self, key: str, value: Any) -> None:
        self.artifacts[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self.artifacts.get(key, default)


class PipelineStep(ABC):
    """Etapa atómica e intercambiable de un pipeline MLOps."""

    name: str = "unnamed_step"

    @abstractmethod
    def run(self, ctx: PipelineContext) -> PipelineContext:
        """Ejecuta la etapa recibiendo y devolviendo el `PipelineContext`."""


class Pipeline:
    """Orquestador secuencial de instancias `PipelineStep`."""

    def __init__(self, steps: list[PipelineStep]) -> None:
        self.steps = steps

    def execute(self, ctx: PipelineContext) -> PipelineContext:
        ctx.logger.info("Iniciando pipeline con %d etapas: %s", len(self.steps), [s.name for s in self.steps])
        for step in self.steps:
            ctx.logger.info("==> Ejecutando etapa: %s", step.name)
            ctx = step.run(ctx)
        ctx.logger.info("Pipeline completado exitosamente.")
        return ctx
