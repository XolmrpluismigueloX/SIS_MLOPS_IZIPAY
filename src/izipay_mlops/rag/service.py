"""Implementación de RAG en Python usando LangChain, Qdrant y Ollama/Gemini."""

from __future__ import annotations

import time
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from izipay_mlops.exceptions import IzipayMLOpsError
from izipay_mlops.logging_config import get_logger
from izipay_mlops.settings import EnvSettings

logger = get_logger("rag.service")

AI_TRANSPARENCY_NOTICE = (
    "Aviso de Transparencia (Art. 50 EU AI Act / Ley N° 31814): "
    "Respuesta generada por Inteligencia Artificial mediante recuperación semántica RAG "
    "sobre documentación técnica y reportes de monitoreo de Izipay."
)

SYSTEM_PROMPT = (
    "Eres el Copiloto Técnico Antifraude y de Gobernanza de IA de Izipay. "
    "Responde en español técnico, claro y preciso utilizando EXCLUSIVAMENTE el contexto "
    "recuperado de la base documental y reportes diarios. "
    "Si el contexto no contiene información suficiente para responder con certeza, "
    "indícalo expresamente sin inventar datos, métricas ni normativas. "
    "Cita el archivo fuente (metadata.archivo) cuando corresponda."
)


class RagServiceError(IzipayMLOpsError):
    """Error durante la recuperación semántica o generación RAG."""


class LangChainRagService:
    """Servicio RAG desacoplado compatible con la colección `izipay_conocimiento_rag` de n8n/Qdrant."""

    def __init__(
        self,
        env: EnvSettings,
        embeddings: Any | None = None,
        qdrant_client: Any | None = None,
        llm: Any | None = None,
    ) -> None:
        self.env = env
        self._embeddings = embeddings
        self._qdrant_client = qdrant_client
        self._llm = llm
        self._prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                (
                    "human",
                    "Contexto recuperado de Qdrant:\n{context}\n\nPregunta del usuario:\n{question}",
                ),
            ]
        )

    def _get_embeddings(self) -> Any:
        if self._embeddings is None:
            from langchain_ollama import OllamaEmbeddings

            self._embeddings = OllamaEmbeddings(
                model=self.env.ollama_embedding_model,
                base_url=self.env.ollama_base_url,
            )
        return self._embeddings

    def _get_qdrant_client(self) -> Any:
        if self._qdrant_client is None:
            from qdrant_client import QdrantClient

            api_key = self.env.qdrant_api_key.strip() or None
            self._qdrant_client = QdrantClient(url=self.env.qdrant_url, api_key=api_key, timeout=15.0)
        return self._qdrant_client

    def _get_llm(self) -> tuple[Any, str, str]:
        provider = self.env.rag_llm_provider.strip().lower()
        if self._llm is not None:
            model_name = (
                self.env.gemini_model if provider == "gemini" else self.env.ollama_chat_model
            )
            return self._llm, provider, model_name

        if provider == "ollama":
            from langchain_ollama import ChatOllama

            self._llm = ChatOllama(
                model=self.env.ollama_chat_model,
                base_url=self.env.ollama_base_url,
                temperature=0.1,
            )
            return self._llm, "ollama", self.env.ollama_chat_model

        # Proveedor definitivo en producción: Google Gemini API
        api_key = self.env.gemini_api_key.strip()
        if not api_key:
            raise RagServiceError(
                "GEMINI_API_KEY no está configurada en `.env` (o cambie RAG_LLM_PROVIDER=ollama)."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        self._llm = ChatGoogleGenerativeAI(
            model=self.env.gemini_model,
            google_api_key=api_key,
            temperature=0.1,
            timeout=30,
            max_retries=1,
        )
        return self._llm, "gemini", self.env.gemini_model

    def _search_qdrant(
        self,
        query_vector: list[float],
        top_k: int,
        filter_archivo: str | None = None,
    ) -> list[dict[str, Any]]:
        client = self._get_qdrant_client()
        query_filter: Any = None
        if filter_archivo:
            try:
                from qdrant_client.models import FieldCondition, Filter, MatchValue

                query_filter = Filter(
                    must=[
                        FieldCondition(
                            key="metadata.archivo",
                            match=MatchValue(value=filter_archivo),
                        )
                    ]
                )
            except ImportError:
                query_filter = {
                    "must": [{"key": "metadata.archivo", "match": {"value": filter_archivo}}]
                }

        # Compatibilidad con qdrant-client >= 1.12 (query_points) y versiones previas (search)
        if hasattr(client, "query_points"):
            response = client.query_points(
                collection_name=self.env.qdrant_rag_collection,
                query=query_vector,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
            points = list(getattr(response, "points", response))
        else:
            points = list(
                client.search(
                    collection_name=self.env.qdrant_rag_collection,
                    query_vector=query_vector,
                    query_filter=query_filter,
                    limit=top_k,
                    with_payload=True,
                )
            )

        docs: list[dict[str, Any]] = []
        for pt in points:
            payload = getattr(pt, "payload", None) or {}
            score = float(getattr(pt, "score", 0.0) or 0.0)
            # n8n Qdrant Vector Store guarda texto en `content` y metadatos en `metadata`
            text = (
                payload.get("content")
                or payload.get("page_content")
                or payload.get("text")
                or ""
            )
            metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
            archivo = (
                metadata.get("archivo")
                or payload.get("archivo")
                or metadata.get("source")
                or "desconocido"
            )
            docs.append(
                {
                    "archivo": str(archivo),
                    "score": round(score, 6),
                    "content": str(text),
                }
            )
        return docs

    def query(
        self,
        question: str,
        top_k: int = 4,
        filter_archivo: str | None = None,
    ) -> dict[str, Any]:
        """Ejecuta el flujo completo RAG: Embedding Ollama -> Qdrant -> LangChain Prompt -> LLM."""
        t0 = time.perf_counter()
        try:
            embeddings = self._get_embeddings()
            query_vector = embeddings.embed_query(question)
            docs = self._search_qdrant(
                query_vector=query_vector,
                top_k=top_k,
                filter_archivo=filter_archivo,
            )
        except RagServiceError:
            raise
        except Exception as exc:
            raise RagServiceError(
                f"Error en recuperación semántica (Ollama/Qdrant): {exc}"
            ) from exc

        if not docs:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "question": question,
                "answer": (
                    "No se encontraron fragmentos relevantes en la colección Qdrant "
                    f"`{self.env.qdrant_rag_collection}` para responder esta consulta."
                ),
                "llm_provider": self.env.rag_llm_provider,
                "llm_model": (
                    self.env.gemini_model
                    if self.env.rag_llm_provider.lower() == "gemini"
                    else self.env.ollama_chat_model
                ),
                "embedding_model": self.env.ollama_embedding_model,
                "collection": self.env.qdrant_rag_collection,
                "latency_ms": elapsed_ms,
                "sources": [],
                "ai_transparency_notice": AI_TRANSPARENCY_NOTICE,
            }

        context_blocks = [
            f"[Fuente: {d['archivo']} | Score: {d['score']:.4f}]\n{d['content']}"
            for d in docs
        ]
        context_text = "\n\n---\n\n".join(context_blocks)

        try:
            llm, provider, model_name = self._get_llm()
            chain = self._prompt | llm | StrOutputParser()
            answer = str(chain.invoke({"context": context_text, "question": question})).strip()
        except RagServiceError:
            raise
        except Exception as exc:
            raise RagServiceError(f"Error en generación LLM ({self.env.rag_llm_provider}): {exc}") from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        sources = [
            {
                "archivo": d["archivo"],
                "score": d["score"],
                "snippet": d["content"][:320],
            }
            for d in docs
        ]
        logger.info(
            "Consulta RAG completada: provider=%s, model=%s, docs=%d, latency=%.1fms",
            provider,
            model_name,
            len(sources),
            elapsed_ms,
        )
        return {
            "question": question,
            "answer": answer,
            "llm_provider": provider,
            "llm_model": model_name,
            "embedding_model": self.env.ollama_embedding_model,
            "collection": self.env.qdrant_rag_collection,
            "latency_ms": elapsed_ms,
            "sources": sources,
            "ai_transparency_notice": AI_TRANSPARENCY_NOTICE,
        }
