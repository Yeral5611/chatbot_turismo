# Turismo en Colombia · Chatbot RAG

Asistente local para consultar destinos, actividades y experiencias de viajeros en Colombia. Responde en español con información de seis fichas Markdown y muestra enlaces a las páginas consultadas en **Fuentes recuperadas**. Las preguntas se procesan de forma independiente y la interfaz conserva el historial durante la sesión.

El proyecto aplica **recuperación aumentada por generación (RAG)**. Divide las fichas por secciones, convierte los fragmentos en vectores con el método `hash` y los guarda en ChromaDB. Ante una pregunta, busca los fragmentos más similares, aplica el filtro de región y envía la evidencia seleccionada a Llama 3.2 mediante Ollama. Cuando falta evidencia, el asistente puede responder «No encuentro esa información en los documentos consultados».

Grupo: Paula Andrea Henao - Isabela Ramirez - Yeraldin Vélez

## Fuentes y cobertura

| Fuente          | Clasificación | Contenido del chatbot                                                                                                |
| --------------- | ------------- | -------------------------------------------------------------------------------------------------------------------- |
| Colombia Travel | Confiable     | Cartagena, Bogotá, San Andrés y Parque Tayrona.                                                                      |
| Wikipedia       | Moderada      | Ficha de panorama nacional con ejemplos del Pacífico y la Amazonía.                                                  |
| Tripadvisor     | Ambigua       | Opiniones de viajeros sobre el Museo del Oro de Bogotá, incluidas percepciones distintas sobre el precio de entrada. |

Las fichas están en [data/turismo](data/turismo/). Cada una conserva su URL de origen. El selector incluye **Caribe**, **Andina**, **Panorama nacional** y **Todas las regiones**. Panorama nacional filtra la ficha de Wikipedia. Todas las regiones consulta el conjunto completo. La cobertura depende de las fichas cargadas.

## Ejecutar el chatbot

Desde la raíz del proyecto, en PowerShell, con Python 3.10 o superior y Ollama instalado:

```powershell
python -m venv .venv  # Solo si el entorno todavía no existe
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull llama3.2  # Solo si el modelo todavía no está descargado
$env:LLM_PROVIDER = "ollama"
$env:LLM_MODEL = "llama3.2"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Con Ollama abierto, entra a la dirección que imprime Streamlit, normalmente `http://localhost:8501`. La app reutiliza la colección `turismo_colombia_fragmentos` de `chroma_db` y la llena al recibir la primera pregunta si está vacía. Para revisar únicamente la recuperación de evidencia, inicia Streamlit con `$env:LLM_PROVIDER = "ninguno"` y verás el fragmento más relevante.

### Actualizar las fichas

Guarda cada resumen en `data/turismo/` como Markdown en UTF-8. Conserva los campos `titulo`, `area`, `origen`, `confiabilidad` y `url` del ejemplo de [Cartagena](data/turismo/cartagena_colombia_travel.md). La URL se usa para citar y el texto local se usa para buscar evidencia. Si agregas o editas una ficha, detén Streamlit, reconstruye su colección y vuelve a abrir la app.

```powershell
$env:DOCS_DIR = "data/turismo"
$env:CHROMA_COLECCION = "turismo_colombia_fragmentos"
$env:EMBEDDING_BACKEND = "hash"
$env:CHUNK_SIZE = "600"
$env:CHUNK_OVERLAP = "100"
.\.venv\Scripts\python.exe scripts/indexar.py --estrategia fragmentos
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Pruebas automáticas por etapa

La suite se ejecutó con `python -m pytest -v` usando el Python de `.venv`. Pytest fuerza embeddings `hash` y el modo sin modelo. Las pruebas usan las fichas originales de Andina Logística cuando necesitan datos de referencia. La evaluación turística y las pruebas del chatbot con Ollama se describen más abajo.

| Etapa                 | Archivo                                                          | Qué se verificó                                                                                                                                                  | Aprobadas |
| --------------------- | ---------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------: |
| 0. Entorno            | [test_etapa0_entorno.py](tests/test_etapa0_entorno.py)           | Versión de Python, dependencias, documentos base y formato de las preguntas.                                                                                     | 4         |
| 1. Embeddings         | [test_etapa1_embeddings.py](tests/test_etapa1_embeddings.py)     | Normalización, tokenización, tamaño y norma del vector, vector vacío y orden por similitud coseno.                                                               | 9         |
| 2. Búsqueda vectorial | [test_etapa2_vectores.py](tests/test_etapa2_vectores.py)         | Resultados, puntajes y filtros en memoria y en ChromaDB. Una colección temporal se reabrió para comprobar la persistencia.                                       | 9         |
| 3. Flujo RAG          | [test_etapa3_rag.py](tests/test_etapa3_rag.py)                   | Carga de metadatos, construcción del prompt, extracción sin modelo y citas. Un modelo de prueba comprueba que el flujo le envía la evidencia cuando corresponde. | 6         |
| 4. Segmentación       | [test_etapa4_segmentacion.py](tests/test_etapa4_segmentacion.py) | Limpieza, secciones, tamaño, solapamiento, metadatos, recuperación y lectura de un PDF generado por la prueba.                                                   | 7         |
| 5. Asistente          | [test_etapa5_caso.py](tests/test_etapa5_caso.py)                 | Creación del índice sin duplicados, respuestas con fuentes, filtros, perfiles del caso base y consultas fuera de dominio.                                        | 7         |

**Resultado de la suite completa: 42 pruebas aprobadas.** Para repetirla entera o ejecutar cada etapa por separado:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m pytest tests/test_etapa0_entorno.py -v
.\.venv\Scripts\python.exe -m pytest tests/test_etapa1_embeddings.py -v
.\.venv\Scripts\python.exe -m pytest tests/test_etapa2_vectores.py -v
.\.venv\Scripts\python.exe -m pytest tests/test_etapa3_rag.py -v
.\.venv\Scripts\python.exe -m pytest tests/test_etapa4_segmentacion.py -v
.\.venv\Scripts\python.exe -m pytest tests/test_etapa5_caso.py -v
```

## Evaluación de recuperación turística

Se ejecutó [scripts/evaluar.py](scripts/evaluar.py) con las [15 preguntas turísticas](data/evaluacion/preguntas_turismo.json). Se compararon los tres primeros resultados por pregunta con la fuente y la frase clave esperadas. Esta medición evalúa la recuperación antes de generar la respuesta con Ollama.

```powershell
$env:DOCS_DIR = "data/turismo"
$env:PREGUNTAS_EVAL = "data/evaluacion/preguntas_turismo.json"
.\.venv\Scripts\python.exe scripts/evaluar.py --backend hash --tamanos 300 600 1000 --solapamiento 100 --detalle
```

| Estrategia                                | Vectores | Fuente correcta en primer lugar | Clave entre los tres primeros resultados | Contexto promedio |
| ----------------------------------------- | -------: | ------------------------------: | ---------------------------------------: | ----------------: |
| Fichas completas                          | 6        | 100 %                           | 100 %                                    | 1.008 caracteres  |
| Fragmentos de 300, 600 o 1.000 caracteres | 12       | 100 %                           | 100 %                                    | 535 caracteres    |

Con este corpus, las tres configuraciones de fragmentos obtuvieron el mismo resultado. La app usa la colección creada con el límite de 600 caracteres y 100 de solapamiento.

## Pruebas para el chatbot

Abre Streamlit con Ollama, selecciona la región indicada, envía cada pregunta y abre **Fuentes recuperadas** para comprobar el enlace. Verifica el dato y su respaldo aunque cambie la redacción. Se probaron con Ollama la consulta sobre Cartagena, la discrepancia de precios de Tripadvisor y una pregunta sobre el Mundial. Las demás preguntas son casos propuestos con su resultado esperado.

### Caribe

**Pregunta:** ¿Qué puedo visitar en la ciudad amurallada de Cartagena?\
**Respuesta esperada:** Menciona el centro histórico y enlaza la ficha de Cartagena. Si agrega lugares cercanos, evita ubicarlos dentro de la ciudad amurallada sin respaldo.

**Pregunta:** ¿A qué cayo puedo llegar en lancha desde San Andrés?\
**Respuesta esperada:** Identifica Johnny Cay y enlaza la ficha de San Andrés.

**Pregunta:** ¿Qué actividades puedo hacer en los arrecifes de San Andrés?\
**Respuesta esperada:** Menciona el snorkel o el buceo y enlaza Colombia Travel.

**Pregunta:** ¿Desde qué ciudad puedo iniciar una visita al Parque Tayrona?\
**Respuesta esperada:** Indica Santa Marta como punto de partida y enlaza la ficha del Tayrona.

**Pregunta:** ¿Qué playa del Tayrona tiene un quiosco en una colina?\
**Respuesta esperada:** Identifica Cabo San Juan y enlaza la ficha del Tayrona.

**Pregunta:** ¿En qué mar está Cartagena de Indias?\
**Respuesta esperada:** Indica el mar Caribe y cita la ficha de Cartagena.

**Pregunta:** ¿Qué barrio destaca Colombia Travel en Cartagena?\
**Respuesta esperada:** Menciona Getsemaní y cita la ficha de Cartagena.

**Pregunta:** ¿Cómo se llama el castillo que recomienda visitar la ficha de Cartagena?\
**Respuesta esperada:** Identifica el Castillo de San Felipe de Barajas.

**Pregunta:** ¿Qué playas del Tayrona aparecen en la ficha?\
**Respuesta esperada:** Menciona Cabo San Juan, Playa Cristal y Arrecifes.

**Pregunta:** ¿Qué caracteriza las playas de Johnny Cay?\
**Respuesta esperada:** Menciona la arena blanca y cita la ficha de San Andrés.

### Andina

**Pregunta:** ¿Qué museo de Bogotá exhibe orfebrería prehispánica?\
**Respuesta esperada:** Identifica el Museo del Oro y enlaza Colombia Travel.

**Pregunta:** ¿Para qué se utilizaba el poporo quimbaya del Museo del Oro?\
**Respuesta esperada:** Explica que guardaba la cal usada al masticar hoja de coca y cita la ficha de Bogotá.

**Pregunta:** Según una reseña de Tripadvisor, ¿qué ayudó a entender las piezas del Museo del Oro?\
**Respuesta esperada:** Atribuye a una persona la valoración de la visita guiada y muestra la fuente de Tripadvisor.

**Pregunta:** ¿Qué pueblos indígenas menciona la ficha del Museo del Oro de Bogotá?\
**Respuesta esperada:** Menciona a los muiscas y los tayronas, con la fuente de Colombia Travel.

**Pregunta:** ¿Qué pieza quimbaya destaca la ficha de Bogotá?\
**Respuesta esperada:** Identifica el poporo quimbaya y enlaza la ficha.

**Pregunta:** ¿Qué dice Tripadvisor sobre el orden de las salas del Museo del Oro?\
**Respuesta esperada:** Atribuye a una persona su valoración del orden de las salas.

**Pregunta:** ¿Qué comentarios aparecen sobre la atención del personal del Museo del Oro?\
**Respuesta esperada:** Indica que una persona valoró la atención y enlaza Tripadvisor.

**Pregunta:** ¿Qué diferencia hay entre la descripción del museo y las opiniones de viajeros?\
**Respuesta esperada:** Distingue la colección descrita por Colombia Travel de las experiencias de Tripadvisor.

### Panorama nacional

**Pregunta:** ¿Qué localidades menciona Wikipedia para avistar ballenas en Uramba Bahía Málaga?\
**Respuesta esperada:** Menciona Juanchaco y Ladrilleros como referencias del Pacífico y enlaza Wikipedia.

**Pregunta:** ¿A orillas de qué río está Leticia, en la Amazonía?\
**Respuesta esperada:** Indica el río Amazonas y enlaza la ficha de panorama nacional.

**Pregunta:** ¿Qué parque nacional queda cerca de Leticia según la ficha de la Amazonía?\
**Respuesta esperada:** Menciona Amacayacu y enlaza Wikipedia.

**Pregunta:** ¿En qué departamento están Juanchaco y Ladrilleros según la ficha?\
**Respuesta esperada:** Indica Valle del Cauca y cita Wikipedia.

**Pregunta:** ¿Con qué actividad turística se relaciona Uramba Bahía Málaga en la ficha?\
**Respuesta esperada:** Identifica el avistamiento de ballenas.

**Pregunta:** ¿Qué ciudad de la ficha de Amazonía está cerca de Amacayacu?\
**Respuesta esperada:** Identifica Leticia y cita la sección de Amazonía.

**Pregunta:** ¿Qué ejemplos turísticos incluye la ficha del Pacífico y la Amazonía?\
**Respuesta esperada:** Relaciona el avistamiento de ballenas con el Pacífico y Amacayacu con la Amazonía.

### Todas las regiones

**Pregunta:** ¿A qué cayo puedo ir en lancha desde San Andrés y qué museo puedo visitar en Bogotá?\
**Respuesta esperada:** Identifica Johnny Cay y el Museo del Oro. Comprueba que aparezcan fuentes de ambos destinos.

**Pregunta:** ¿Desde dónde parto hacia el Parque Tayrona y qué parque puedo visitar cerca de Leticia?\
**Respuesta esperada:** Distingue Santa Marta como punto de partida y Amacayacu como parque cercano a Leticia. Si falta uno de los fragmentos, debe indicar qué parte quedó sin respaldo.

**Pregunta:** ¿Qué dicen las fichas sobre el buceo en San Andrés y el avistamiento de ballenas en el Pacífico?\
**Respuesta esperada:** Distingue las dos actividades y enlaza las fuentes correspondientes cuando recupere ambas.

**Pregunta:** ¿Quién ganó el Mundial de fútbol de 2022?\
**Respuesta esperada:** Indica que el dato no aparece en los documentos consultados y deja vacía la lista de fuentes.

**Pregunta:** ¿Qué ejemplos hay de turismo cultural en Cartagena y Bogotá?\
**Respuesta esperada:** Menciona el centro histórico de Cartagena y el Museo del Oro. Comprueba las dos fuentes.

**Pregunta:** ¿Qué sitios menciona el chatbot para actividades de mar en San Andrés y el Tayrona?\
**Respuesta esperada:** Distingue las actividades en San Andrés de las playas del Tayrona y cita ambas fichas.

**Pregunta:** ¿Qué puedo visitar en Cartagena y cerca de Leticia?\
**Respuesta esperada:** Da un ejemplo de Cartagena y menciona Amacayacu. Comprueba las dos fuentes.

**Pregunta:** ¿Qué fuentes describen el Museo del Oro y cuáles recogen opiniones?\
**Respuesta esperada:** Distingue la ficha oficial de Colombia Travel de las reseñas de Tripadvisor.

### Preguntas ambiguas o con información insuficiente

Selecciona **Todas las regiones** para estos casos.

**Pregunta:** ¿Qué opinan los viajeros de Tripadvisor sobre el costo de la entrada al Museo del Oro de Bogotá?\
**Respuesta esperada:** Explica que una opinión lo consideró costoso y otra lo percibió como económico. Atribuye la discrepancia a las reseñas y enlaza Tripadvisor.

**Pregunta:** ¿Cuál es el mejor destino turístico de Colombia?\
**Respuesta esperada:** Explica que depende de los intereses y pide una preferencia o presenta alternativas respaldadas por las fichas. Evita dar un ganador absoluto.

**Pregunta:** ¿Qué parque me recomiendas visitar?\
**Respuesta esperada:** Pide una región o el tipo de actividad, o explica las opciones respaldadas sin asumir a qué parque se refiere la pregunta.

**Pregunta:** ¿Cuánto cuesta hoy la entrada al Museo del Oro de Bogotá?\
**Respuesta esperada:** Indica que las fichas no permiten confirmar una tarifa actual. Las reseñas sobre el costo aportan opiniones subjetivas.

**Pregunta:** ¿Qué tan caro es ir allá?\
**Respuesta esperada:** Pide identificar el destino y el gasto que interesa, o indica que la consulta carece de precisión. La aplicación muestra el historial en pantalla y cada pregunta se procesa por separado.

**Pregunta:** ¿Cuál es la playa más bonita?\
**Respuesta esperada:** Pide criterios o presenta playas documentadas sin establecer un ranking.

**Pregunta:** ¿Es barato visitar el Museo del Oro?\
**Respuesta esperada:** Explica que las opiniones difieren y evita afirmar una tarifa.

**Pregunta:** ¿Puedo ir mañana?\
**Respuesta esperada:** Pide identificar el destino y evita confirmar horarios sin respaldo.

**Pregunta:** ¿Vale la pena hacer la visita guiada del Museo del Oro?\
**Respuesta esperada:** Atribuye a la reseña su valoración de la visita sin convertirla en garantía.

**Pregunta:** ¿Es mejor el Tayrona o San Andrés?\
**Respuesta esperada:** Compara las actividades documentadas y explica que la elección depende de lo que se busque.

Para comprobar el filtro, pregunta «¿Desde qué ciudad puedo iniciar una visita al Parque Tayrona?» con **Caribe** y repite con **Andina**. Con Caribe debe aparecer la ficha del Tayrona. Con Andina, la ficha debe quedar fuera de las fuentes recuperadas.
