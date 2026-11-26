"""Construcción del índice y perfiles del asistente RAG."""
from __future__ import annotations

from pathlib import Path

from .config import get_config
from .documentos import cargar_documentos
from .embeddings import get_embedder
from .llm import get_llm
from .pipeline import PipelineRAG, RESPUESTA_SIN_CONTEXTO, RespuestaRAG, indexar_fragmentos
from .vector_store import ChromaVectorStore

AREAS = {
    "rrhh": "Talento Humano",
    "ti": "Tecnología",
    "finanzas": "Finanzas",
    "clientes": "Servicio al cliente",
}


def crear_indice(store=None, reindexar: bool = False, *, carpeta: str | Path | None = None):
    """Inicializa el índice de fragmentos o reutiliza el que ya existe."""
    cfg = get_config()
    if store is None:
        store = ChromaVectorStore(get_embedder(), cfg.chroma_dir, cfg.coleccion)
    if not reindexar and store.contar():
        return store

    documentos = cargar_documentos(carpeta if carpeta is not None else cfg.docs_dir)
    if reindexar:
        store.reiniciar()
    indexar_fragmentos(store, documentos, cfg.chunk_size, cfg.chunk_overlap)
    return store


class Asistente:
    def __init__(self, store, llm=None, perfil: str = "interno") -> None:
        if perfil not in {"interno", "clientes", "turismo"}:
            raise ValueError(f"Perfil desconocido: {perfil}")
        cfg = get_config()
        self.perfil = perfil
        self.pipeline = PipelineRAG(
            store,
            llm if llm is not None else get_llm(),
            k=cfg.top_k,
            umbral=cfg.umbral_similitud,
        )

    def responder(self, pregunta: str, area: str | None = None) -> RespuestaRAG:
        if self.perfil == "clientes":
            if area not in (None, "clientes"):
                return RespuestaRAG(pregunta, RESPUESTA_SIN_CONTEXTO)
            area = "clientes"
        filtro = {"area": area} if area else None
        return self.pipeline.responder(pregunta, filtro=filtro)
