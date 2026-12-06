"""Benchmark reproducible de rendimiento (/predict p50/p95/p99) y calidad RAG (10 preguntas)."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from izipay_mlops.logging_config import get_logger

logger = get_logger("monitoring.benchmark")

DEFAULT_RAG_BENCHMARK_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "Q01",
        "question": "¿Cuáles son las 3 bandas operativas de decisión de Izipay y sus umbrales?",
        "expected_keywords": ["0.35", "0.72", "fast", "2fa", "soc"],
    },
    {
        "id": "Q02",
        "question": "¿Qué regla aplica Izipay para transacciones con montos mayores a 200 dólares?",
        "expected_keywords": ["200", "2fa", "otp"],
    },
    {
        "id": "Q03",
        "question": "¿Cuál fue el último PSI, AUC-ROC y estado del reporte diario de Airflow?",
        "expected_keywords": ["psi", "auc", "airflow"],
        "filter_archivo": "reporte_diario_airflow.txt",
    },
    {
        "id": "Q04",
        "question": "¿Qué umbrales disparan una alerta crítica de drift o degradación del modelo?",
        "expected_keywords": ["0.25", "0.85", "psi", "auc"],
    },
    {
        "id": "Q05",
        "question": "¿Qué exige el marco normativo peruano (Ley 31814 y D.S. 115-2025-PCM) para sistemas de IA de riesgo alto?",
        "expected_keywords": ["31814", "115-2025", "riesgo", "supervisión", "explicab"],
    },
    {
        "id": "Q06",
        "question": "¿Cómo cumple el proyecto Izipay con la Ley N° 29733 de protección de datos personales?",
        "expected_keywords": ["29733", "pan", "anonim", "datos"],
    },
    {
        "id": "Q07",
        "question": "¿Qué requiere el Artículo 50 del EU AI Act en el Copiloto de Telegram?",
        "expected_keywords": ["50", "transparencia", "ia", "aviso"],
    },
    {
        "id": "Q08",
        "question": "¿Qué lineamiento técnico cubre el Model Card OFIS-GML-P07 en Izipay?",
        "expected_keywords": ["ofis-gml-p07", "model", "riesgo", "gobernanza"],
    },
    {
        "id": "Q09",
        "question": "¿Cómo se organizan las capas Bronze, Silver y Gold en MinIO?",
        "expected_keywords": ["bronze", "silver", "gold", "minio"],
    },
    {
        "id": "Q10",
        "question": "¿Cómo se calcula la explicabilidad de las alertas de fraude para el equipo SOC?",
        "expected_keywords": ["shap", "soc", "motivos", "xgboost"],
    },
]


def _latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "min_ms": round(float(np.min(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
    }


def _keyword_match_ratio(text: str, keywords: list[str]) -> float:
    if not keywords:
        return 1.0
    lower = text.lower()
    hits = sum(1 for kw in keywords if kw.lower() in lower)
    return round(hits / len(keywords), 4)


def run_api_and_rag_benchmark(
    api_url: str,
    output_dir: Path,
    n_predict_requests: int = 30,
    run_rag: bool = True,
    api_key: str = "",
    timeout_seconds: float = 35.0,
    client: httpx.Client | None = None,
) -> tuple[dict[str, Any], Path, Path]:
    """Ejecuta benchmark de latencia de `/predict` (p50/p95/p99) y calidad de `/rag/query` (10 preguntas)."""
    base_url = api_url.rstrip("/")
    headers = {"X-API-Key": api_key.strip()} if api_key.strip() else {}

    owns_client = client is None
    http = client or httpx.Client(timeout=timeout_seconds)

    predict_latencies: list[float] = []
    predict_success = 0
    predict_errors: list[str] = []

    try:
        # 1. Benchmark /predict usando transacciones legítimas variadas (evita saturar alertas Telegram)
        t_start_batch = time.perf_counter()
        for i in range(n_predict_requests):
            tx_payload = {
                "TransactionID": 980000 + i,
                "TransactionDT": 15_800_000 + i * 10,
                "TransactionAmt": round(25.0 + (i % 10) * 8.5, 2),
                "hora_sin": -0.5,
                "hora_cos": -0.866,
                "ProductCD": "W",
                "card1": 7585,
                "card2": 321,
                "card4": "visa",
                "card6": "debit",
                "addr1": 299,
                "C1": 1.0,
                "C2": 1.0,
                "C5": 1.0,
                "C6": 1.0,
                "C9": 1.0,
                "C11": 1.0,
                "C13": 2.0,
                "C14": 1.0,
                "D1": 180.0,
                "D2": 180.0,
                "D10": 150.0,
                "D15": 210.0,
            }
            t0 = time.perf_counter()
            try:
                resp = http.post(f"{base_url}/predict", json=tx_payload, headers=headers)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 200:
                    predict_success += 1
                    predict_latencies.append(elapsed_ms)
                else:
                    predict_errors.append(f"HTTP {resp.status_code}: {resp.text[:120]}")
            except Exception as exc:
                predict_errors.append(str(exc)[:150])

        total_predict_s = max(time.perf_counter() - t_start_batch, 1e-6)
        predict_summary = {
            "total_requests": n_predict_requests,
            "successful_requests": predict_success,
            "success_rate": round(predict_success / max(n_predict_requests, 1), 4),
            "throughput_rps": round(predict_success / total_predict_s, 2),
            "latency": _latency_stats(predict_latencies),
            "sample_errors": predict_errors[:5],
        }

        # 2. Benchmark /rag/query (10 preguntas de dominio Izipay)
        rag_results: list[dict[str, Any]] = []
        rag_latencies: list[float] = []
        rag_top1_scores: list[float] = []
        rag_kw_scores: list[float] = []
        rag_hits = 0
        rag_transparency_ok = 0

        if run_rag:
            for item in DEFAULT_RAG_BENCHMARK_QUESTIONS:
                req_body: dict[str, Any] = {"question": item["question"], "top_k": 4}
                if item.get("filter_archivo"):
                    req_body["filter_archivo"] = item["filter_archivo"]

                t0 = time.perf_counter()
                try:
                    resp = http.post(f"{base_url}/rag/query", json=req_body, headers=headers)
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    if resp.status_code == 200:
                        body = resp.json()
                        sources = body.get("sources", [])
                        has_sources = len(sources) > 0
                        if has_sources:
                            rag_hits += 1
                            rag_top1_scores.append(float(sources[0].get("score", 0.0)))
                        answer = str(body.get("answer", ""))
                        kw_score = _keyword_match_ratio(answer, item["expected_keywords"])
                        rag_kw_scores.append(kw_score)
                        rag_latencies.append(elapsed_ms)
                        notice_ok = bool(body.get("ai_transparency_notice"))
                        if notice_ok:
                            rag_transparency_ok += 1
                        rag_results.append(
                            {
                                "id": item["id"],
                                "status": 200,
                                "latency_ms": elapsed_ms,
                                "sources_count": len(sources),
                                "top1_source": sources[0].get("archivo") if has_sources else None,
                                "top1_score": sources[0].get("score") if has_sources else 0.0,
                                "keyword_relevance": kw_score,
                                "transparency_notice_ok": notice_ok,
                                "answer_preview": answer[:180],
                            }
                        )
                    else:
                        rag_results.append(
                            {
                                "id": item["id"],
                                "status": resp.status_code,
                                "latency_ms": elapsed_ms,
                                "error": resp.text[:200],
                            }
                        )
                except Exception as exc:
                    rag_results.append(
                        {
                            "id": item["id"],
                            "status": 0,
                            "error": str(exc)[:200],
                        }
                    )

        total_rag = len(DEFAULT_RAG_BENCHMARK_QUESTIONS) if run_rag else 0
        rag_ok = len(rag_latencies)
        rag_summary = {
            "enabled": run_rag,
            "total_questions": total_rag,
            "successful_questions": rag_ok,
            "retrieval_hit_rate": round(rag_hits / max(total_rag, 1), 4) if run_rag else 0.0,
            "avg_top1_similarity": round(float(np.mean(rag_top1_scores)), 4) if rag_top1_scores else 0.0,
            "avg_keyword_relevance": round(float(np.mean(rag_kw_scores)), 4) if rag_kw_scores else 0.0,
            "transparency_compliance_rate": (
                round(rag_transparency_ok / max(rag_ok, 1), 4) if rag_ok > 0 else 0.0
            ),
            "latency": _latency_stats(rag_latencies),
            "details": rag_results,
        }
    finally:
        if owns_client:
            http.close()

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "api_url": base_url,
        "predict_benchmark": predict_summary,
        "rag_benchmark": rag_summary,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "benchmark_report.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    # Generar resumen Markdown listo para anexar al informe/LaTeX
    p_lat = predict_summary["latency"]
    r_lat = rag_summary["latency"]
    md_lines = [
        "# Reporte de Benchmark — Rendimiento API y Calidad RAG (izipay-mlops)",
        "",
        f"- **Fecha UTC**: `{report['timestamp_utc']}`",
        f"- **Endpoint evaluado**: `{base_url}`",
        "",
        "## 1. Rendimiento de `POST /predict` (XGBoost + SHAP)",
        "",
        f"- **Peticiones exitosas**: `{predict_summary['successful_requests']}/{predict_summary['total_requests']}` ({predict_summary['success_rate']:.1%})",
        f"- **Throughput**: `{predict_summary['throughput_rps']} req/s`",
        f"- **Latencia p50**: `{p_lat['p50_ms']} ms` | **p95**: `{p_lat['p95_ms']} ms` | **p99**: `{p_lat['p99_ms']} ms` | **media**: `{p_lat['mean_ms']} ms`",
        "",
        "## 2. Evaluación de `POST /rag/query` (LangChain + Qdrant + Ollama + Gemini)",
        "",
        f"- **Preguntas exitosas**: `{rag_summary['successful_questions']}/{rag_summary['total_questions']}`",
        f"- **Tasa de recuperación (Retrieval Hit Rate)**: `{rag_summary['retrieval_hit_rate']:.1%}`",
        f"- **Similitud coseno promedio Top-1**: `{rag_summary['avg_top1_similarity']:.4f}`",
        f"- **Relevancia semántica por palabras clave**: `{rag_summary['avg_keyword_relevance']:.1%}`",
        f"- **Cumplimiento aviso transparencia Art. 50**: `{rag_summary['transparency_compliance_rate']:.1%}`",
        f"- **Latencia RAG p50**: `{r_lat['p50_ms']} ms` | **p95**: `{r_lat['p95_ms']} ms`",
        "",
    ]
    md_path = output_dir / "benchmark_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    logger.info(
        "Benchmark completado: /predict p50=%.1fms p95=%.1fms | /rag/query hit=%.1f%% rel=%.1f%% -> %s",
        p_lat["p50_ms"],
        p_lat["p95_ms"],
        rag_summary["retrieval_hit_rate"] * 100.0,
        rag_summary["avg_keyword_relevance"] * 100.0,
        json_path,
    )
    return report, json_path, md_path
