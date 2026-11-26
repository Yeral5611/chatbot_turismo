"""Interfaz Streamlit del asistente turístico de Colombia."""
import os
import sys
from pathlib import Path

import requests
import streamlit as st

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))

from rag.asistente import Asistente, crear_indice
from rag.config import get_config
from rag.embeddings import get_embedder
from rag.llm import get_llm
from rag.vector_store import ChromaVectorStore

REGIONES = {
    None: "Todas las regiones",
    "caribe": "Caribe",
    "andina": "Andina",
    "nacional": "Panorama nacional",
}


@st.cache_resource
def cargar_asistente() -> Asistente:
    cfg = get_config()
    store = ChromaVectorStore(get_embedder("hash"), cfg.chroma_dir, "turismo_colombia_fragmentos")
    crear_indice(store, carpeta=RAIZ / "data" / "turismo")
    return Asistente(store, llm=get_llm(os.getenv("LLM_PROVIDER", "ollama")), perfil="turismo")


def mostrar_mensaje(rol: str, texto: str, fuentes: list[dict]) -> None:
    with st.chat_message(rol):
        st.markdown(texto)
        if fuentes:
            with st.expander("Fuentes recuperadas"):
                for fuente in fuentes:
                    titulo = fuente.get("titulo", fuente["fuente"])
                    origen = fuente.get("origen")
                    etiqueta = f"{titulo} ({origen})" if origen else titulo
                    url = fuente.get("url", "")
                    if url.startswith(("https://", "http://")):
                        st.link_button(etiqueta, url)
                    else:
                        st.text(etiqueta)
                    if confiabilidad := fuente.get("confiabilidad"):
                        st.caption(f"Clasificación de la fuente: {confiabilidad.capitalize()}")


st.set_page_config(page_title="Turismo en Colombia", page_icon="🇨🇴")
st.title("Turismo en Colombia")
area = st.selectbox("Región", list(REGIONES), format_func=REGIONES.__getitem__)

if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

for mensaje in st.session_state.mensajes:
    mostrar_mensaje(*mensaje)

if pregunta := st.chat_input("Pregunta por un destino o una actividad"):
    if pregunta := pregunta.strip():
        mensaje = ("user", pregunta, [])
        st.session_state.mensajes.append(mensaje)
        mostrar_mensaje(*mensaje)
        try:
            with st.spinner("Consultando las fichas turísticas…"):
                respuesta = cargar_asistente().responder(pregunta, area)
        except requests.RequestException:
            st.error("No se pudo consultar el modelo. Comprueba que Ollama esté abierto y que el modelo esté instalado.")
        else:
            referencias = {}
            for resultado in respuesta.resultados:
                meta = resultado.metadata
                fuente = meta.get("fuente", resultado.id)
                referencias.setdefault(fuente, {"fuente": fuente, **meta})
            fuentes = [referencias[fuente] for fuente in respuesta.fuentes]
            mensaje = ("assistant", respuesta.texto, fuentes)
            st.session_state.mensajes.append(mensaje)
            mostrar_mensaje(*mensaje)
