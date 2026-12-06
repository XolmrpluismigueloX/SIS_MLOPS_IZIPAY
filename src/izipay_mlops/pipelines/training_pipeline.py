"""Pipeline completo y etapas independientes de entrenamiento, evaluación y monitoreo."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from izipay_mlops.data.eda import run_eda
from izipay_mlops.data.ingestion import ingest_data
from izipay_mlops.data.minio_client import MinioStorage
from izipay_mlops.data.preprocessing import TabularPreprocessor, preprocess_dataframe
from izipay_mlops.data.validation import validate_dataset
from izipay_mlops.features.feature_engineering import FeatureEngineer
from izipay_mlops.monitoring.model_performance import evaluate_monitoring_status
from izipay_mlops.monitoring.webhook_notifier import N8nWebhookNotifier
from izipay_mlops.persistence.joblib_manager import load_model_bundle, save_model_bundle
from izipay_mlops.persistence.minio_model_store import MinioModelStore
from izipay_mlops.persistence.model_registry import ModelRegistry
from izipay_mlops.pipelines.steps import Pipeline, PipelineContext, PipelineStep
from izipay_mlops.settings import SettingsBundle
from izipay_mlops.training.evaluator import evaluate_model
from izipay_mlops.training.optimization import optimize_xgboost_hyperparameters
from izipay_mlops.training.split import temporal_train_val_test_split
from izipay_mlops.training.trainer import ModelFactory


def _load_or_get_raw_df(ctx: PipelineContext) -> pd.DataFrame:
    df = ctx.get("raw_df")
    if df is not None:
        return df
    raw_path = ctx.settings.resolve_path(ctx.settings.config.data.raw_output_path)
    if not raw_path.exists():
        df, _ = ingest_data(ctx.settings)
        ctx.set("raw_df", df)
        return df
    df = pd.read_parquet(raw_path)
    ctx.set("raw_df", df)
    return df


def _load_or_get_clean_df(ctx: PipelineContext) -> pd.DataFrame:
    df = ctx.get("clean_df")
    if df is not None:
        return df
    interim_path = ctx.settings.resolve_path(ctx.settings.config.data.interim_output_path)
    if interim_path.exists():
        df = pd.read_parquet(interim_path)
        ctx.set("clean_df", df)
        return df
    return run_preprocess_step(ctx).get("clean_df")


def _load_processed_splits(ctx: PipelineContext) -> dict[str, Any]:
    if ctx.get("X_train") is not None:
        return {
            "X_train": ctx.get("X_train"),
            "y_train": ctx.get("y_train"),
            "X_val": ctx.get("X_val"),
            "y_val": ctx.get("y_val"),
            "X_test": ctx.get("X_test"),
            "y_test": ctx.get("y_test"),
            "feature_engineer": ctx.get("feature_engineer"),
            "preprocessor": ctx.get("preprocessor"),
        }
    proc_dir = ctx.settings.resolve_path(ctx.settings.config.data.processed_dir)
    if not (proc_dir / "X_train.parquet").exists():
        run_features_step(ctx)
        return _load_processed_splits(ctx)

    schema = ctx.settings.config.schema_cfg
    X_train = pd.read_parquet(proc_dir / "X_train.parquet")
    y_train = pd.read_parquet(proc_dir / "y_train.parquet")[schema.target_column]
    X_val = pd.read_parquet(proc_dir / "X_val.parquet")
    y_val = pd.read_parquet(proc_dir / "y_val.parquet")[schema.target_column]
    X_test = pd.read_parquet(proc_dir / "X_test.parquet")
    y_test = pd.read_parquet(proc_dir / "y_test.parquet")[schema.target_column]
    fe = joblib.load(proc_dir / "feature_engineer.joblib")
    prep = joblib.load(proc_dir / "preprocessor.joblib")

    for k, v in {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "feature_engineer": fe,
        "preprocessor": prep,
    }.items():
        ctx.set(k, v)
    return _load_processed_splits(ctx)


def run_ingest_step(ctx: PipelineContext) -> PipelineContext:
    df, dest = ingest_data(ctx.settings)
    ctx.set("raw_df", df)
    ctx.set("raw_path", dest)
    return ctx


def run_validate_step(ctx: PipelineContext) -> PipelineContext:
    df = _load_or_get_raw_df(ctx)
    report, report_path = validate_dataset(df, ctx.settings, raise_on_error=True)
    ctx.set("validation_report", report)
    ctx.set("validation_report_path", report_path)
    return ctx


def run_eda_step(ctx: PipelineContext) -> PipelineContext:
    df = _load_or_get_raw_df(ctx)
    summary, json_path = run_eda(df, ctx.settings)
    ctx.set("eda_summary", summary)
    ctx.set("eda_summary_path", json_path)
    return ctx


def run_preprocess_step(ctx: PipelineContext) -> PipelineContext:
    df = _load_or_get_raw_df(ctx)
    clean_df = preprocess_dataframe(df, ctx.settings)
    interim_path = ctx.settings.resolve_path(ctx.settings.config.data.interim_output_path)
    interim_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_parquet(interim_path, index=False)
    ctx.set("clean_df", clean_df)
    ctx.set("interim_path", interim_path)
    return ctx


def run_features_step(ctx: PipelineContext) -> PipelineContext:
    clean_df = _load_or_get_clean_df(ctx)
    schema = ctx.settings.config.schema_cfg
    train_cfg = ctx.settings.config.training
    feat_cfg = ctx.settings.config.features

    split = temporal_train_val_test_split(
        clean_df,
        time_column=schema.time_column,
        train_ratio=train_cfg.train_ratio,
        val_ratio=train_cfg.val_ratio,
        test_ratio=train_cfg.test_ratio,
    )

    fe = FeatureEngineer(
        high_ticket_threshold=feat_cfg.high_ticket_threshold,
        enable_card1_ratio=feat_cfg.enable_card1_ratio,
        enable_amount_hour_interaction=feat_cfg.enable_amount_hour_interaction,
        enable_c_sum_features=feat_cfg.enable_c_sum_features,
    )
    train_fe = fe.fit_transform(split.train)
    val_fe = fe.transform(split.val)
    test_fe = fe.transform(split.test)

    prep = TabularPreprocessor(excluded_columns=list(schema.excluded_columns))
    X_train = prep.fit_transform(train_fe)
    X_val = prep.transform(val_fe)
    X_test = prep.transform(test_fe)

    y_train = split.train[schema.target_column].astype(int)
    y_val = split.val[schema.target_column].astype(int)
    y_test = split.test[schema.target_column].astype(int)

    proc_dir = ctx.settings.resolve_path(ctx.settings.config.data.processed_dir)
    proc_dir.mkdir(parents=True, exist_ok=True)
    X_train.to_parquet(proc_dir / "X_train.parquet", index=False)
    X_val.to_parquet(proc_dir / "X_val.parquet", index=False)
    X_test.to_parquet(proc_dir / "X_test.parquet", index=False)
    y_train.to_frame(name=schema.target_column).to_parquet(proc_dir / "y_train.parquet", index=False)
    y_val.to_frame(name=schema.target_column).to_parquet(proc_dir / "y_val.parquet", index=False)
    y_test.to_frame(name=schema.target_column).to_parquet(proc_dir / "y_test.parquet", index=False)
    split.train.to_parquet(proc_dir / "reference_train.parquet", index=False)
    split.test.to_parquet(proc_dir / "holdout_test.parquet", index=False)
    joblib.dump(fe, proc_dir / "feature_engineer.joblib")
    joblib.dump(prep, proc_dir / "preprocessor.joblib")

    for k, v in {
        "temporal_split": split,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "feature_engineer": fe,
        "preprocessor": prep,
    }.items():
        ctx.set(k, v)
    return ctx


def run_optimize_step(ctx: PipelineContext, n_trials: int | None = None) -> PipelineContext:
    clean_df = _load_or_get_clean_df(ctx)
    schema = ctx.settings.config.schema_cfg
    train_cfg = ctx.settings.config.training
    split = temporal_train_val_test_split(
        clean_df,
        time_column=schema.time_column,
        train_ratio=train_cfg.train_ratio,
        val_ratio=train_cfg.val_ratio,
        test_ratio=train_cfg.test_ratio,
    )
    train_val_df = pd.concat([split.train, split.val], ignore_index=True)
    best_params, out_path = optimize_xgboost_hyperparameters(
        train_val_df,
        settings=ctx.settings,
        n_trials=n_trials,
    )
    ctx.set("best_hyperparameters", best_params)
    ctx.set("optuna_path", out_path)
    return ctx


def run_train_step(ctx: PipelineContext, version: str | None = None) -> PipelineContext:
    splits = _load_processed_splits(ctx)
    train_cfg = ctx.settings.config.training
    rules = ctx.settings.config.business_rules

    algo = train_cfg.algorithm
    hp_cfg = ctx.settings.hyperparameters.get(algo, {})
    params = dict(hp_cfg.get("base_params", {}))

    # Si existe un resultado de Optuna en contexto o en disco, aplicarlo
    best_hp = ctx.get("best_hyperparameters")
    optuna_file = ctx.settings.resolve_path(train_cfg.optuna_dir) / "best_hyperparameters.json"
    if best_hp is None and optuna_file.exists():
        with optuna_file.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
            best_hp = loaded.get("best_params")
    if isinstance(best_hp, dict):
        params.update(best_hp)

    strategy = ModelFactory.create(algo, params=params)
    strategy.fit(
        splits["X_train"],
        splits["y_train"],
        X_val=splits["X_val"],
        y_val=splits["y_val"],
        early_stopping_rounds=train_cfg.early_stopping_rounds,
    )

    model_version = version or f"v{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}"
    thresholds = {
        "fast_track_threshold": rules.fast_track_threshold,
        "soc_reject_threshold": rules.soc_reject_threshold,
        "high_ticket_2fa_amount": rules.high_ticket_2fa_amount,
    }

    models_dir = ctx.settings.resolve_path(ctx.settings.config.governance.models_dir)
    artifacts = save_model_bundle(
        strategy=strategy,
        feature_engineer=splits["feature_engineer"],
        preprocessor=splits["preprocessor"],
        version=model_version,
        models_dir=models_dir,
        thresholds=thresholds,
        hyperparameters=params,
    )

    # Guardar puntero a la última versión entrenada
    latest_pointer = models_dir / "latest_version.txt"
    latest_pointer.write_text(model_version, encoding="utf-8")

    ctx.set("strategy", strategy)
    ctx.set("model_version", model_version)
    ctx.set("version_dir", models_dir / model_version)
    ctx.set("saved_artifacts", artifacts)
    return ctx


def _resolve_latest_version_dir(ctx: PipelineContext) -> tuple[str, Path]:
    version = ctx.get("model_version")
    version_dir = ctx.get("version_dir")
    if version and version_dir:
        return str(version), Path(version_dir)

    models_dir = ctx.settings.resolve_path(ctx.settings.config.governance.models_dir)
    latest_pointer = models_dir / "latest_version.txt"
    if latest_pointer.exists():
        ver = latest_pointer.read_text(encoding="utf-8").strip()
        return ver, models_dir / ver
    raise FileNotFoundError("No existe un modelo entrenado aún. Ejecute `python main.py train` primero.")


def run_evaluate_step(ctx: PipelineContext, generate_shap: bool = True) -> PipelineContext:
    splits = _load_processed_splits(ctx)
    version, version_dir = _resolve_latest_version_dir(ctx)

    strategy = ctx.get("strategy")
    if strategy is None:
        bundle = load_model_bundle(version_dir)
        strategy = ModelFactory.create(bundle.algorithm)
        strategy._model = bundle.estimator  # type: ignore[attr-defined]

    proc_dir = ctx.settings.resolve_path(ctx.settings.config.data.processed_dir)
    holdout_path = proc_dir / "holdout_test.parquet"
    raw_test_df = pd.read_parquet(holdout_path) if holdout_path.exists() else None

    report, report_path = evaluate_model(
        strategy=strategy,
        X_train=splits["X_train"],
        y_train=splits["y_train"],
        X_test=splits["X_test"],
        y_test=splits["y_test"],
        settings=ctx.settings,
        version=version,
        generate_shap=generate_shap,
        raw_test_df=raw_test_df,
    )

    # Actualizar métricas dentro del bundle Joblib y metadata.json de esta versión
    bundle = load_model_bundle(version_dir)
    save_model_bundle(
        strategy=strategy,
        feature_engineer=bundle.feature_engineer,
        preprocessor=bundle.preprocessor,
        version=version,
        models_dir=version_dir.parent,
        thresholds=bundle.thresholds,
        metrics=report["metrics"],
        hyperparameters=bundle.hyperparameters,
    )

    ctx.set("evaluation_report", report)
    ctx.set("evaluation_report_path", report_path)
    return ctx


def run_register_step(ctx: PipelineContext, upload_to_minio: bool | None = None) -> PipelineContext:
    version, version_dir = _resolve_latest_version_dir(ctx)
    eval_report = ctx.get("evaluation_report")
    if eval_report is None:
        eval_path = ctx.settings.resolve_path(ctx.settings.config.training.evaluation_dir) / "evaluation_report.json"
        if eval_path.exists():
            with eval_path.open("r", encoding="utf-8") as fh:
                eval_report = json.load(fh)
        else:
            run_evaluate_step(ctx)
            eval_report = ctx.get("evaluation_report")

    gov_cfg = ctx.settings.config.governance
    registry = ModelRegistry(
        registry_path=ctx.settings.resolve_path(gov_cfg.registry_path),
        min_auc_roc=gov_cfg.min_auc_roc,
    )
    entry = registry.register_model(
        version=version,
        version_dir=version_dir,
        metrics=eval_report["metrics"],
        algorithm=eval_report.get("algorithm", "xgboost_classifier"),
    )
    ctx.set("registry_entry", entry)

    should_upload = gov_cfg.upload_champion_to_minio if upload_to_minio is None else upload_to_minio
    if should_upload and entry["status"] == "champion":
        storage = MinioStorage.from_env(
            env=ctx.settings.env,
            bucket=ctx.settings.config.data.minio.bucket,
        )
        store = MinioModelStore(
            storage=storage,
            models_prefix=ctx.settings.config.data.minio.models_prefix,
        )
        uploaded = store.upload_champion(version_dir)
        ctx.set("minio_champion_artifacts", uploaded)

    return ctx


def run_monitor_step(
    ctx: PipelineContext,
    current_parquet: Path | None = None,
    notify_n8n: bool = False,
    upload_audit_to_minio: bool | None = None,
) -> PipelineContext:
    proc_dir = ctx.settings.resolve_path(ctx.settings.config.data.processed_dir)
    ref_path = proc_dir / "reference_train.parquet"
    cur_path = current_parquet or (proc_dir / "holdout_test.parquet")

    if not ref_path.exists() or not cur_path.exists():
        raise FileNotFoundError(
            "Faltan datasets de referencia/actual para monitoreo. Ejecute `python main.py features` primero."
        )

    ref_df = pd.read_parquet(ref_path)
    cur_df = pd.read_parquet(cur_path)

    gov_cfg = ctx.settings.config.governance
    registry = ModelRegistry(
        registry_path=ctx.settings.resolve_path(gov_cfg.registry_path),
        min_auc_roc=gov_cfg.min_auc_roc,
    )
    champ = registry.get_champion() or registry.get_latest_model()
    if champ is None:
        _, version_dir = _resolve_latest_version_dir(ctx)
    else:
        version_dir = Path(champ["version_dir"])

    bundle = load_model_bundle(version_dir)
    report, report_path = evaluate_monitoring_status(
        reference_df=ref_df,
        current_df=cur_df,
        bundle=bundle,
        settings=ctx.settings,
    )
    ctx.set("monitoring_report", report)
    ctx.set("monitoring_report_path", report_path)

    should_upload = (
        ctx.settings.config.monitoring.upload_audit_to_minio
        if upload_audit_to_minio is None
        else upload_audit_to_minio
    )
    if should_upload:
        storage = MinioStorage.from_env(
            env=ctx.settings.env,
            bucket=ctx.settings.config.data.minio.bucket,
        )
        key = f"{ctx.settings.config.data.minio.audit_prefix.strip('/')}/{report_path.name}"
        uri = storage.upload_json(report, key)
        ctx.set("minio_audit_uri", uri)

    if notify_n8n:
        notifier = N8nWebhookNotifier(
            webhook_url=ctx.settings.env.n8n_webhook_url,
            timeout_seconds=ctx.settings.env.n8n_webhook_timeout_seconds,
        )
        resp = notifier.notify(report["n8n_payload"])
        ctx.set("n8n_response", resp)

    return ctx


class _CallableStep(PipelineStep):
    def __init__(self, name: str, fn: Any) -> None:
        self.name = name
        self._fn = fn

    def run(self, ctx: PipelineContext) -> PipelineContext:
        return self._fn(ctx)


def run_training_pipeline(
    settings: SettingsBundle,
    with_eda: bool = False,
    with_optimize: bool = False,
    n_trials: int | None = None,
    with_monitor: bool = True,
    notify_n8n: bool = False,
    upload_to_minio: bool | None = None,
) -> PipelineContext:
    """Ejecuta el flujo MLOps completo de punta a punta."""
    steps: list[PipelineStep] = [
        _CallableStep("ingest", run_ingest_step),
        _CallableStep("validate", run_validate_step),
    ]
    if with_eda:
        steps.append(_CallableStep("eda", run_eda_step))
    steps.extend(
        [
            _CallableStep("preprocess", run_preprocess_step),
            _CallableStep("features", run_features_step),
        ]
    )
    if with_optimize:
        steps.append(
            _CallableStep("optimize", lambda c: run_optimize_step(c, n_trials=n_trials))
        )
    steps.extend(
        [
            _CallableStep("train", run_train_step),
            _CallableStep("evaluate", run_evaluate_step),
            _CallableStep(
                "register",
                lambda c: run_register_step(c, upload_to_minio=upload_to_minio),
            ),
        ]
    )
    if with_monitor:
        steps.append(
            _CallableStep(
                "monitor",
                lambda c: run_monitor_step(c, notify_n8n=notify_n8n),
            )
        )

    ctx = PipelineContext(settings=settings)
    return Pipeline(steps).execute(ctx)
