"""CLI única con Typer para operar todo el ciclo de vida MLOps de izipay-mlops."""

from __future__ import annotations

from pathlib import Path

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from izipay_mlops.data.synthetic import generate_synthetic_silver_dataset
from izipay_mlops.logging_config import setup_logging
from izipay_mlops.monitoring.benchmark import run_api_and_rag_benchmark
from izipay_mlops.pipelines.inference_pipeline import run_batch_inference
from izipay_mlops.pipelines.steps import PipelineContext
from izipay_mlops.pipelines.training_pipeline import (
    run_eda_step,
    run_evaluate_step,
    run_features_step,
    run_ingest_step,
    run_monitor_step,
    run_optimize_step,
    run_preprocess_step,
    run_register_step,
    run_train_step,
    run_training_pipeline,
    run_validate_step,
)
from izipay_mlops.settings import SettingsBundle, load_settings

app = typer.Typer(
    name="izipay-mlops",
    help="Sistema MLOps de detección de fraude financiero para Izipay (XGBoost Classifier).",
    add_completion=False,
)
console = Console()


def _init_context() -> PipelineContext:
    settings: SettingsBundle = load_settings()
    logger = setup_logging(
        level=settings.config.logging.level,
        log_dir=settings.resolve_path(settings.config.logging.log_dir),
        log_file=settings.config.logging.log_file,
        max_bytes=settings.config.logging.max_bytes,
        backup_count=settings.config.logging.backup_count,
    )
    return PipelineContext(settings=settings, logger=logger)


@app.command()
def seed(
    n_rows: int = typer.Option(10_000, help="Número de transacciones sintéticas a generar."),
    fraud_rate: float = typer.Option(0.035, help="Tasa objetivo de fraude (~3.5%)."),
    output: Path | None = typer.Option(None, help="Ruta de salida Parquet (por defecto datasets/raw/transactions_silver.parquet)."),
) -> None:
    """Genera un Parquet sintético realista con el esquema Silver de Izipay."""
    ctx = _init_context()
    dest = output or ctx.settings.resolve_path(ctx.settings.config.data.local_path)
    df = generate_synthetic_silver_dataset(
        output_path=dest,
        n_rows=n_rows,
        fraud_rate=fraud_rate,
        random_state=ctx.settings.config.project.random_state,
    )
    console.print(
        f"[green]Dataset sintético generado:[/green] {dest} "
        f"({len(df):,} filas, tasa fraude={df['isFraud'].mean():.2%})"
    )


@app.command()
def ingest() -> None:
    """Lee silver/transactions_silver.parquet desde MinIO o local hacia datasets/raw/."""
    ctx = _init_context()
    run_ingest_step(ctx)
    console.print(f"[green]Ingesta completada:[/green] {ctx.get('raw_path')}")


@app.command()
def validate() -> None:
    """Valida calidad, esquema y cobertura temporal generando reporte JSON."""
    ctx = _init_context()
    run_validate_step(ctx)
    report = ctx.get("validation_report")
    console.print(
        f"[green]Validación OK[/green] (filas={report['row_count']:,}, "
        f"fraude={report['fraud_rate']:.2%}) -> {ctx.get('validation_report_path')}"
    )


@app.command()
def eda() -> None:
    """Genera resumen JSON, reporte Markdown y gráficos PNG en reports/eda/."""
    ctx = _init_context()
    run_eda_step(ctx)
    console.print(f"[green]EDA generado:[/green] {ctx.get('eda_summary_path')}")


@app.command()
def preprocess() -> None:
    """Ejecuta limpieza defensiva y tipado hacia datasets/interim/."""
    ctx = _init_context()
    run_preprocess_step(ctx)
    console.print(f"[green]Preprocesamiento guardado:[/green] {ctx.get('interim_path')}")


@app.command()
def features() -> None:
    """Aplica split temporal (70/15/15) e ingeniería de características sin fuga."""
    ctx = _init_context()
    run_features_step(ctx)
    console.print(
        f"[green]Features generadas:[/green] Train={len(ctx.get('X_train')):,}, "
        f"Val={len(ctx.get('X_val')):,}, Test={len(ctx.get('X_test')):,}"
    )


@app.command()
def optimize(
    n_trials: int = typer.Option(30, "--n-trials", help="Número de pruebas Optuna."),
) -> None:
    """Optimiza hiperparámetros de XGBoost con Optuna + TimeSeriesSplit."""
    ctx = _init_context()
    run_optimize_step(ctx, n_trials=n_trials)
    console.print(f"[green]Optimización Optuna guardada:[/green] {ctx.get('optuna_path')}")


@app.command()
def train(
    version: str | None = typer.Option(None, help="Etiqueta opcional de versión del modelo."),
) -> None:
    """Entrena XGBClassifier con scale_pos_weight y serializa UBJSON + Joblib."""
    ctx = _init_context()
    run_train_step(ctx, version=version)
    console.print(
        f"[green]Modelo entrenado:[/green] versión={ctx.get('model_version')} -> {ctx.get('version_dir')}"
    )


@app.command()
def evaluate(
    no_shap: bool = typer.Option(False, "--no-shap", help="Omitir gráfico global SHAP."),
) -> None:
    """Evalúa en Test holdout, baselines, bandas Izipay y genera gráficos PNG + SHAP."""
    ctx = _init_context()
    run_evaluate_step(ctx, generate_shap=not no_shap)
    rep = ctx.get("evaluation_report")
    m = rep["metrics"]
    console.print(
        f"[green]Evaluación completada:[/green] AUC-ROC={m['auc_roc']:.4f}, "
        f"PR-AUC={m['pr_auc']:.4f}, Recall={m['recall']:.4f}, FPR={m['fpr_inclusion_error']:.4f}"
    )


@app.command()
def register(
    upload_minio: bool = typer.Option(False, "--upload-minio", help="Subir champion a MinIO."),
) -> None:
    """Registra el modelo en models/registry/registry.json y aplica promoción champion/challenger."""
    ctx = _init_context()
    run_register_step(ctx, upload_to_minio=upload_minio)
    entry = ctx.get("registry_entry")
    console.print(
        f"[green]Registro completado:[/green] versión={entry['version']}, "
        f"status={entry['status']} ({entry['promotion_reason']})"
    )


@app.command()
def predict(
    input: Path = typer.Option(..., "--input", help="Ruta al archivo Parquet de transacciones."),
    output: Path | None = typer.Option(None, "--output", help="Ruta JSON de salida."),
    no_shap: bool = typer.Option(False, "--no-shap", help="Omitir cálculo de Top-5 motivos SHAP."),
    max_rows: int | None = typer.Option(None, "--max-rows", help="Límite opcional de filas."),
) -> None:
    """Ejecuta scoring batch con bandas operativas (0.35 / 0.72) y motivos SHAP."""
    ctx = _init_context()
    preds, out_path = run_batch_inference(
        input_path=input,
        settings=ctx.settings,
        output_path=output,
        include_shap=not no_shap,
        max_rows=max_rows,
    )
    console.print(f"[green]Scoring batch completado:[/green] {len(preds):,} filas -> {out_path}")


@app.command()
def monitor(
    current: Path | None = typer.Option(None, "--current", help="Parquet actual a monitorear (por defecto holdout_test.parquet)."),
    notify_n8n: bool = typer.Option(False, "--notify-n8n", help="Enviar POST JSON al Webhook WF-1B de n8n."),
    upload_minio: bool = typer.Option(False, "--upload-minio", help="Subir auditoría JSON a MinIO gold/audit_logs/."),
) -> None:
    """Calcula PSI, KS, degradación AUC y notifica opcionalmente a n8n WF-1B."""
    ctx = _init_context()
    run_monitor_step(
        ctx,
        current_parquet=current,
        notify_n8n=notify_n8n,
        upload_audit_to_minio=upload_minio,
    )
    payload = ctx.get("monitoring_report")["n8n_payload"]
    console.print(
        f"[green]Monitoreo completado:[/green] PSI={payload['psi']:.4f}, "
        f"AUC-ROC={payload['auc_roc']:.4f}, tasa_fraude={payload['tasa_fraude']:.4f}, "
        f"alerta_critica={payload['alerta_critica']} -> {ctx.get('monitoring_report_path')}"
    )


@app.command()
def pipeline(
    eda: bool = typer.Option(False, "--eda", help="Incluir etapa de EDA reproducible."),
    optimize: bool = typer.Option(False, "--optimize", help="Incluir optimización Optuna."),
    n_trials: int = typer.Option(15, "--n-trials", help="Número de trials Optuna si --optimize está activo."),
    notify_n8n: bool = typer.Option(False, "--notify-n8n", help="Enviar alerta final a n8n WF-1B."),
    upload_minio: bool = typer.Option(False, "--upload-minio", help="Subir champion a MinIO."),
) -> None:
    """Ejecuta el pipeline completo MLOps de extremo a punta."""
    settings = load_settings()
    setup_logging(
        level=settings.config.logging.level,
        log_dir=settings.resolve_path(settings.config.logging.log_dir),
        log_file=settings.config.logging.log_file,
    )
    ctx = run_training_pipeline(
        settings=settings,
        with_eda=eda,
        with_optimize=optimize,
        n_trials=n_trials,
        with_monitor=True,
        notify_n8n=notify_n8n,
        upload_to_minio=upload_minio,
    )

    rep = ctx.get("evaluation_report")
    entry = ctx.get("registry_entry")
    mon = ctx.get("monitoring_report")["n8n_payload"]

    table = Table(title="Resumen Ejecución Pipeline izipay-mlops")
    table.add_column("Componente", style="cyan")
    table.add_column("Resultado", style="green")
    table.add_row("Versión Modelo", str(ctx.get("model_version")))
    table.add_row("Estado Registro", str(entry["status"]))
    table.add_row("AUC-ROC (Test)", f"{rep['metrics']['auc_roc']:.4f}")
    table.add_row("PR-AUC (Test)", f"{rep['metrics']['pr_auc']:.4f}")
    table.add_row("Recall@0.5 / FPR@0.5", f"{rep['metrics']['recall']:.4f} / {rep['metrics']['fpr_inclusion_error']:.4f}")
    table.add_row("Drift PSI", f"{mon['psi']:.4f}")
    table.add_row("Alerta Crítica", str(mon["alerta_critica"]))
    console.print(table)


@app.command()
def benchmark(
    api_url: str = typer.Option("http://izipay-mlops-api:8010", "--api-url", help="URL base de izipay-mlops-api."),
    n_predict: int = typer.Option(30, "--n-predict", help="Número de peticiones a POST /predict."),
    skip_rag: bool = typer.Option(False, "--skip-rag", help="Omitir las 10 preguntas de evaluación RAG."),
    api_key: str | None = typer.Option(None, "--api-key", help="X-API-Key opcional (por defecto toma API_KEY de .env)."),
) -> None:
    """Ejecuta benchmark de latencia (p50/p95/p99 de /predict) y evaluación de calidad RAG (10 preguntas)."""
    ctx = _init_context()
    effective_key = api_key if api_key is not None else ctx.settings.env.api_key
    out_dir = ctx.settings.resolve_path(ctx.settings.config.training.evaluation_dir)
    report, json_path, md_path = run_api_and_rag_benchmark(
        api_url=api_url,
        output_dir=out_dir,
        n_predict_requests=n_predict,
        run_rag=not skip_rag,
        api_key=effective_key,
    )

    p = report["predict_benchmark"]
    r = report["rag_benchmark"]
    table = Table(title="Resumen Benchmark API & RAG — izipay-mlops")
    table.add_column("Métrica", style="cyan")
    table.add_column("Resultado", style="green")
    table.add_row("/predict Éxito", f"{p['successful_requests']}/{p['total_requests']} ({p['success_rate']:.1%})")
    table.add_row("/predict Latencia p50 / p95 / p99", f"{p['latency']['p50_ms']} ms / {p['latency']['p95_ms']} ms / {p['latency']['p99_ms']} ms")
    table.add_row("/predict Throughput", f"{p['throughput_rps']} req/s")
    if r["enabled"]:
        table.add_row("/rag/query Éxito", f"{r['successful_questions']}/{r['total_questions']}")
        table.add_row("/rag/query Retrieval Hit Rate", f"{r['retrieval_hit_rate']:.1%}")
        table.add_row("/rag/query Similitud Top-1", f"{r['avg_top1_similarity']:.4f}")
        table.add_row("/rag/query Relevancia Keywords", f"{r['avg_keyword_relevance']:.1%}")
        table.add_row("/rag/query Latencia p50 / p95", f"{r['latency']['p50_ms']} ms / {r['latency']['p95_ms']} ms")
    console.print(table)
    console.print(f"[green]Reportes guardados:[/green] {json_path} y {md_path}")


@app.command()
def serve(
    host: str | None = typer.Option(None, help="Host de escucha (por defecto API_HOST)."),
    port: int | None = typer.Option(None, help="Puerto de escucha (por defecto 8010)."),
    reload: bool = typer.Option(False, "--reload", help="Auto-reload para desarrollo."),
) -> None:
    """Levanta el servidor FastAPI de scoring en tiempo real (puerto 8010)."""
    settings = load_settings()
    bind_host = host or settings.env.api_host
    bind_port = port or settings.env.api_port
    console.print(f"[cyan]Iniciando FastAPI izipay-mlops en http://{bind_host}:{bind_port}[/cyan]")
    uvicorn.run("izipay_mlops.api.main:app", host=bind_host, port=bind_port, reload=reload)


@app.command()
def dashboard(
    host: str = typer.Option("0.0.0.0", help="Host de escucha para Streamlit."),
    port: int = typer.Option(8501, help="Puerto del dashboard Streamlit."),
) -> None:
    """Levanta el dashboard interactivo SOC & MLOps con Streamlit."""
    import subprocess
    import sys

    app_file = Path(__file__).resolve().parent / "dashboard" / "app.py"
    console.print(f"[cyan]Iniciando Dashboard Streamlit en http://{host}:{port}[/cyan]")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_file),
            "--server.address",
            host,
            "--server.port",
            str(port),
            "--server.headless",
            "true",
        ],
        check=True,
    )
