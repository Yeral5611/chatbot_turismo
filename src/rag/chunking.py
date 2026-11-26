"""Etapa 4 · Preparación y segmentación de documentos (chunking).

Prueba: pytest tests/test_etapa4_segmentacion.py
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Fragmento:
    id: str
    texto: str
    metadata: dict = field(default_factory=dict)


def limpiar_texto(texto: str) -> str:
    """Unifica los espacios y conserva las separaciones de parrafo."""
    lineas = [" ".join(linea.split()) for linea in texto.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lineas)).strip()


def dividir_por_secciones(texto: str) -> list[tuple[str, str]]:
    """Devuelve los bloques de contenido y sus encabezados Markdown."""
    secciones = []
    encabezado = ""
    lineas = []
    for linea in texto.splitlines():
        titulo = re.match(r"^(#{1,6})[ \t]+(.+)$", linea.strip())
        if titulo:
            if cuerpo := "\n".join(lineas).strip():
                secciones.append((encabezado, cuerpo))
            encabezado = titulo[2] if len(titulo[1]) > 1 else ""
            lineas.clear()
        else:
            lineas.append(linea)
    if cuerpo := "\n".join(lineas).strip():
        secciones.append((encabezado, cuerpo))
    return secciones


def dividir_por_caracteres(texto: str, tamano: int, solapamiento: int) -> list[str]:
    """Crea ventanas y corta en espacios cuando hay uno disponible."""
    if not 0 <= solapamiento < tamano:
        raise ValueError("Se requiere 0 <= solapamiento < tamano")
    texto = texto.strip()
    fragmentos = []
    inicio = 0
    while inicio < len(texto):
        fin = min(inicio + tamano, len(texto))
        if fin < len(texto) and not texto[fin].isspace():
            espacios = list(re.finditer(r"\s+", texto[inicio:fin]))
            if espacios and espacios[-1].start() > solapamiento:
                fin = inicio + espacios[-1].start()
        fragmentos.append(texto[inicio:fin].strip())
        if fin == len(texto):
            break
        siguiente = fin - solapamiento
        if solapamiento and not texto[siguiente - 1].isspace():
            corte = re.search(r"\s+", texto[siguiente:fin])
            if corte:
                siguiente += corte.end()
        while siguiente < len(texto) and texto[siguiente].isspace():
            siguiente += 1
        inicio = siguiente
    return fragmentos


def fragmentar_documento(documento, tamano: int = 600, solapamiento: int = 100) -> list[Fragmento]:
    if not 0 <= solapamiento < tamano:
        raise ValueError("Se requiere 0 <= solapamiento < tamano")
    fragmentos = []
    titulo = documento.metadata.get("titulo", documento.fuente)
    for seccion, cuerpo in dividir_por_secciones(limpiar_texto(documento.texto)):
        encabezado = f"{titulo} > {seccion}" if seccion else titulo
        # Reserva espacio para el contenido y conserva el encabezado completo en los metadatos.
        prefijo = encabezado[:min(tamano // 2, tamano - 1)].rstrip()
        prefijo = f"{prefijo}\n" if prefijo else ""
        espacio = tamano - len(prefijo)
        for trozo in dividir_por_caracteres(cuerpo, espacio, min(solapamiento, espacio // 2)):
            metadata = {**documento.metadata, "fuente": documento.fuente, "seccion": seccion}
            fragmentos.append(Fragmento(f"{documento.fuente}#{len(fragmentos)}", prefijo + trozo, metadata))
    return fragmentos


def fragmentar_documentos(documentos, tamano: int = 600, solapamiento: int = 100) -> list[Fragmento]:
    return [
        fragmento
        for documento in documentos
        for fragmento in fragmentar_documento(documento, tamano, solapamiento)
    ]
