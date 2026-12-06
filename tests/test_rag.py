"""Pruebas unitarias para LangChainRagService y el endpoint POST /rag/query."""

from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from izipay_mlops.api.main import create_app
from izipay_mlops.monitoring.benchmark import run_api_and_rag_benchmark
from izipay_mlops.rag.service import AI_TRANSPARENCY_NOTICE, LangChainRagService
from izipay_mlops.settings import SettingsBundle


class _FakeEmbeddings:
    def embed_query(self, text: str) -> list[float]:
        _ = text
        return [0.1, 0.2, 0.3]


class _FakeQdrantClient:
    def query_points(self, **kwargs):
        _ = kwargs
        return SimpleNamespace(
            points=[
                SimpleNamespace(
                    score=0.9123,
                    payload={
                        "content": "Regla Izipay: compras > $200 en banda 0.35-0.72 requieren 2FA/OTP.",
                        "metadata": {"archivo": "model_card_izipay.pdf"},
                    },
                ),
                SimpleNamespace(
                    score=0.8451,
                    payload={
                        "content": "Reporte diario Airflow: PSI = 0.0048, AUC-ROC = 0.8795, alerta_critica = False.",
                        "metadata": {"archivo": "reporte_diario_airflow.txt"},
                    },
                ),
            ]
        )


def test_langchain_rag_service_and_fastapi_endpoint(tmp_settings: SettingsBundle) -> None:
    fake_llm = RunnableLambda(
        lambda prompt_val: "Según model_card_izipay.pdf, la banda intermedia 0.35-0.72 exige 2FA/OTP en montos > $200."
    )
    rag_service = LangChainRagService(
        env=tmp_settings.env,
        embeddings=_FakeEmbeddings(),
        qdrant_client=_FakeQdrantClient(),
        llm=fake_llm,
    )

    api_app = create_app(settings=tmp_settings)
    api_app.state.rag_service = rag_service
    client = TestClient(api_app)

    resp = client.post(
        "/rag/query",
        json={"question": "¿Cuál es la regla de 2FA/OTP de Izipay?", "top_k": 2},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "2FA/OTP" in data["answer"]
    assert data["collection"] == "izipay_conocimiento_rag"
    assert data["embedding_model"] == "nomic-embed-text"
    assert len(data["sources"]) == 2
    assert data["sources"][0]["archivo"] == "model_card_izipay.pdf"
    assert data["ai_transparency_notice"] == AI_TRANSPARENCY_NOTICE
    assert data["latency_ms"] >= 0.0


def test_benchmark_runner_generates_json_and_markdown(tmp_settings: SettingsBundle) -> None:
    fake_llm = RunnableLambda(
        lambda _: (
            "Izipay usa 3 bandas (0.35, 0.72), 2FA OTP > $200, Airflow PSI 0.0048 AUC 0.8795, "
            "Ley 31814 D.S. 115-2025-PCM, Ley 29733 PAN anonimizados, Art. 50 transparencia IA, "
            "OFIS-GML-P07 model gobernanza, MinIO Bronze Silver Gold y SHAP SOC XGBoost."
        )
    )
    rag_service = LangChainRagService(
        env=tmp_settings.env,
        embeddings=_FakeEmbeddings(),
        qdrant_client=_FakeQdrantClient(),
        llm=fake_llm,
    )
    api_app = create_app(settings=tmp_settings)
    api_app.state.rag_service = rag_service

    # TestClient de FastAPI implementa la interfaz httpx.Client
    client = TestClient(api_app)
    out_dir = tmp_settings.resolve_path("reports/evaluation")
    report, json_path, md_path = run_api_and_rag_benchmark(
        api_url="http://testserver",
        output_dir=out_dir,
        n_predict_requests=3,
        run_rag=True,
        client=client,  # type: ignore[arg-type]
    )

    assert json_path.exists()
    assert md_path.exists()
    assert report["rag_benchmark"]["total_questions"] == 10
    assert report["rag_benchmark"]["successful_questions"] == 10
    assert report["rag_benchmark"]["retrieval_hit_rate"] == 1.0
    assert report["rag_benchmark"]["transparency_compliance_rate"] == 1.0
