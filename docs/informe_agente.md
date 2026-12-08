# Informe Técnico del Agente de IA: Sentix Agent

**Proyecto base:** Sentix-Hotel — Plataforma de Análisis de Sentimiento y Minería de Opinión en Reseñas de Hospedaje en Español (Primer Parcial).
**Versión del proyecto base identificada:** commit `dd0a3f2` (rama `main`, merge de `feature/umbral-dinamico-y-ci`).
**Componente entregado:** agente de inteligencia artificial que reutiliza el clasificador del primer parcial como herramienta y decide con un modelo de lenguaje.

---

## 1. Caso de uso

**Tarea del agente:** asistir al equipo de experiencia de huésped de un hotel en la gestión de la reputación en línea.

| Elemento | Definición |
| :--- | :--- |
| **Información de entrada** | Solicitud en lenguaje natural en español (máx. 2.000 caracteres). Puede contener una reseña, un conjunto de reseñas, una pregunta sobre procedimientos del manual interno o una consulta sobre el estado del clasificador. |
| **Resultado verificable** | Respuesta en español que incluye: (a) la clasificación real del modelo del primer parcial con etiqueta, confianza y probabilidades, o el fragmento del manual con la sección citada; (b) la ruta seleccionada; (c) las herramientas ejecutadas con sus argumentos y resultados; (d) el identificador de ejecución (`run_id`) que permite recuperar la traza completa. |
| **Fuera de alcance** | Reservas, facturación, cobros, solicitudes ajenas al análisis de reseñas y al manual de reputación. El agente los rechaza explícitamente. |
| **Acceso** | Pestaña **Agente IA** de la aplicación web (`http://127.0.0.1:8000`) y API REST `POST /api/agent/chat`. También por consola con `python -m src.agent.cli`. |

El valor verificable está en la trazabilidad: cada respuesta se puede contrastar contra `GET /api/agent/trace/{run_id}` y contra la línea correspondiente de `logs/agent_runs.jsonl`.

---

## 2. Arquitectura implementada

```text
frontend/src/components/AgentConsole.jsx  (pestaña "Agente IA")
              │  POST /api/agent/chat
              ▼
api/agent_routes.py  ── FastAPI (dependencia inyectable del Runner)
              ▼
src/agent/runner.py  ── orquestación, límites y traza
   ├── router.py        Patrón 7 · intención + validación de confianza
   ├── chains.py        Patrón 4 · encadenamiento  ─┐
   ├── tools.py         Patrón 1 · catálogo y validación de argumentos
   │        └── gateways.py ── HTTP → /api/predict, /api/predict-batch,
   │                            /api/config, /api/metrics  (servicio real)
   │        └── knowledge.py ── manual interno (docs/knowledge/manual_hotelero)
   ├── llm_client.py    cliente /chat/completions compatible con OpenAI
   └── tracing.py       registro JSONL + caché en memoria
```

Reglas de capas respetadas: el pipeline de PLN permanece en `src/nlp/`, el modelo en `src/models/`, el backend en `api/` y la interfaz en `frontend/`. El agente **no reimplementa el preprocesamiento**: consume el servicio o el artefacto serializado.

### Diagrama de flujo

```mermaid
flowchart TD
    A[Solicitud del usuario] --> B{Validación de frontera<br/>longitud y mínimo de palabras}
    B -->|inválida| B1[Pedir información<br/>sin llamar al modelo]
    B -->|válida| C[Patrón 7 · Router<br/>LLM identifica la intención]
    C -->|fuera_de_alcance| C1[Respuesta de rechazo<br/>sin herramientas]
    C -->|solicitud_incompleta| C2[Pedir el dato faltante]
    C -->|analisis_resena| D[Patrón 4 · 1.ª llamada<br/>elige herramienta y extrae la reseña]
    C -->|consulta_documental| E[Patrón 4 · 1.ª llamada<br/>formula la consulta de búsqueda]
    C -->|analisis_lote / estado_servicio| F[Patrón 4 · 1.ª llamada<br/>elige herramienta y argumentos]
    D --> G[Patrón 1 · Tool use<br/>clasificar_sentimiento_resena]
    E --> H[Patrón 1 · buscar_documentacion]
    F --> I[Patrón 1 · lote / estado / métricas]
    G --> J[Patrón 4 · 2.ª llamada<br/>redacta con el resultado real]
    H --> K[Patrón 4 · 2.ª llamada<br/>redacta y cita la sección]
    I --> J
    J --> L[Respuesta + traza + run_id]
    K --> L
    G -->|fallo 503| M[Respuesta clara de fallo<br/>y error registrado]
    L --> N[(logs/agent_runs.jsonl)]
```


---

## 3. Patrones agénticos y justificación

Se implementan **tres** patrones sobre un mismo caso de uso (el requisito exige al menos dos).

| Patrón | Dónde interviene | Comportamiento observable |
| :--- | :--- | :--- |
| **7 · Router y especialistas** | `src/agent/router.py` → `classify_intent()`, invocado en `AgentRunner._dispatch()` | El LLM clasifica la solicitud en 6 intenciones (`analisis_resena`, `analisis_lote`, `consulta_documental`, `estado_servicio`, `solicitud_incompleta`, `fuera_de_alcance`). El agente valida la etiqueta contra el enumerado y la confianza contra `AGENT_INTENT_CONFIDENCE_THRESHOLD`; si no alcanza, degrada a pedido de información. Cada intención tiene su especialista y su conjunto de herramientas permitidas. |
| **1 · Tool use** | `src/agent/tools.py` → `ToolRegistry`, invocado en `_execute_tool()` | El LLM emite `{"tool": ..., "arguments": {...}}`; el registro verifica el nombre contra el catálogo, valida los argumentos (longitud, mínimo de palabras, máximo de reseñas) y recién entonces ejecuta el servicio real del primer parcial. Un nombre inventado o un argumento inválido nunca llega al clasificador: se registra como `rejected`. |
| **4 · Prompt chaining** | `src/agent/chains.py` → `select_tool()` y `formulate_search_query()` (eslabón 1) junto con `draft_*()` (eslabón 2) | La salida del primer eslabón alimenta la herramienta y el resultado real de la herramienta alimenta el segundo eslabón, que redacta la respuesta. En el flujo documental, el eslabón 1 formula la consulta y el eslabón 2 redacta citando la sección recuperada. |

### Por qué estos patrones

- **Router (7)** porque la entrada es heterogénea: una reseña, un lote, una pregunta de manual o una consulta operativa exigen herramientas y formatos de respuesta distintos. Sin enrutamiento, cada especialista tendría que adivinar el formato y el agente fallaría en los casos límite.
- **Tool use (1)** porque el requisito central del proyecto final es usar el **resultado real** del clasificador del primer parcial dentro del flujo principal. Declarar la herramienta con esquema y argumentos explícitos deja evidencia de qué texto exacto se clasificó.
- **Prompt chaining (4)** porque la respuesta útil no es la etiqueta cruda: se necesita una segunda elaboración sobre el resultado observado (recomendación operativa o cita del manual). Además separa responsabilidades y permite auditar cada eslabón en la traza.

Los demás patrones estudiados no se implementaron porque el caso no los requiere: no hay tareas independientes que paralelizar de forma significativa (patrón 8), no hay acciones irreversibles que exijan aprobación humana (patrón 9) y no se ejecuta código generado (patrón 6).

---

## 4. Integración con el servicio del primer parcial

El agente accede al clasificador mediante `src/agent/gateways.py`:

| Herramienta del agente | Servicio real consumido |
| :--- | :--- |
| `clasificar_sentimiento_resena` | `POST /api/predict` |
| `analizar_lote_resenas` | `POST /api/predict-batch` |
| `consultar_estado_servicio` | `GET /api/config` |
| `consultar_metricas_modelo` | `GET /api/metrics` |
| `buscar_documentacion` | Índice local del manual interno (`docs/knowledge/manual_hotelero`) |
| `detectar_aspectos_resena` | Léxico local del dominio hotelero (`src/agent/tools.py`) |
| `explicar_clasificacion` | `POST /api/nlp-steps` (desglose real del pipeline de PLN) |

Además del especialista de análisis y del documental, el enrutador deriva tres rutas adicionales: `responder_resena` (redacta la respuesta dirigida al huésped usando la clasificación real), `analizar_aspectos` (detecta temas operativos: limpieza, wifi, ruido, atención, desayuno, etc.) y `explicar_clasificacion` (explica por qué el pipeline llegó a su resultado a partir del desglose real de normalización, tokens y morfología).

`HttpPredictionGateway` es la implementación por defecto: el agente observa exactamente el mismo umbral de decisión vigente y el mismo artefacto que el usuario de la interfaz web. `LocalArtifactGateway` ejecuta el mismo archivo `models/sentix_pipeline.joblib` para demostraciones por consola o pruebas sin servidor, de modo que el resultado numérico es idéntico.

Si el servicio responde con error o no está disponible, el gateway lanza `PredictionServiceError`, la herramienta se registra con estado `error` y el usuario recibe un mensaje claro sin trazas internas.

---

## 5. Decisión durante la ejecución

El modelo de lenguaje decide en tres momentos, siempre con validación posterior:

1. **Pedir información:** el enrutador devuelve `solicitud_incompleta` con `missing_fields`, o bien la herramienta rechaza los argumentos por insuficientes. El agente pausa sin ejecutar operaciones y enumera el dato faltante.
2. **Ejecutar una operación permitida:** `select_tool()` elige herramienta y argumentos de entre las permitidas para la intención. El registro valida nombre y argumentos; si no son válidos, no se ejecuta nada.
3. **Responder:** el segundo eslabón redacta con los datos reales de la herramienta. Los prompts prohíben inventar cifras y, si el manual no cubre la consulta, el agente responde que no está documentado en lugar de improvisar.

Toda decisión del modelo queda registrada con su resultado y su latencia en la traza.

---

## 6. Límites, validaciones y registro

| Control | Valor por defecto | Dónde se aplica |
| :--- | :--- | :--- |
| Longitud máxima de la solicitud | 2.000 caracteres | `AgentRequest` (Pydantic) y validación de frontera del runner |
| Mínimo de palabras de la solicitud | 3 | `AgentRunner.run()` antes de llamar al modelo |
| Llamadas al LLM por ejecución | 4 | `_LimitedLLM.complete()` → `AgentLimitError` |
| Herramientas por ejecución | 3 | `AgentRunner._execute_tool()` → `AgentLimitError` |
| Reseñas por lote | 10 | `ToolRegistry._run_batch_sentiment()` |
| Longitud y palabras por reseña | 5.000 caracteres / 3 palabras | `_validate_review_text()` (mismos límites que la API) |
| Confianza mínima de la intención | 0,55 | `router.classify_intent()` |
| Timeout HTTP al servicio | 30 s | `HttpPredictionGateway` |
| Timeout del proveedor del LLM | 45 s | `OpenAICompatibleClient` |

Todos los valores viven en `src/config.py`, por lo que se pueden modificar en vivo durante la defensa sin tocar la lógica.

**Registro.** `src/agent/tracing.py` escribe una línea JSON por corrida en `logs/agent_runs.jsonl` con: `run_id`, marca de tiempo, solicitud, intención, ruta, patrones usados, respuesta, datos faltantes, herramientas con argumentos/resultado/estado/latencia, pasos de la traza, citas, contadores de llamadas y error. Las últimas 50 corridas se conservan en memoria para consulta inmediata. El registro es de mejor esfuerzo: si el disco falla, la respuesta al usuario no se interrumpe.

Endpoints de evidencia:

- `GET /api/agent/info` — patrones, herramientas, límites y documentos indexados.
- `GET /api/agent/runs?limit=N` — últimas ejecuciones en memoria.
- `GET /api/agent/trace/{run_id}` — registro completo (memoria y luego archivo).

---

## 7. Matriz de pruebas

La suite `tests/test_agent.py` reproduce los cinco escenarios exigidos más tres casos adicionales. Se ejecuta con:

```bash
python -m pytest tests/test_agent.py -v
```

Los casos usan un doble programado del modelo (`ScriptedLLM`) para que sean deterministas sin credenciales, y ejecutan **el clasificador real** (`LocalArtifactGateway`) y **el manual real**. Los `run_id` son efímeros: cambian en cada ejecución, por eso el registro se cita por contenido y no por identificador fijo. Resultado global observado: **8 pruebas aprobadas**.

### Caso 1 — Solicitud válida que utiliza el modelo del primer parcial

- **Entrada:** `Analiza esta reseña: Pesima atencion en recepcion, la habitacion olia a humedad, no nos cambiaron las sabanas y no volveria jamas.`
- **Esperado:** ruta `analisis_resena`, herramienta `clasificar_sentimiento_resena` ejecutada, etiqueta del clasificador real, 3 llamadas al modelo, 1 herramienta y traza persistida.
- **Observado:** intención `analisis_resena`; herramienta `clasificar_sentimiento_resena` con estado `ok`; resultado real `Negativo (confianza 91.63%, P+ 8.37%)`; patrones `router_y_especialistas`, `prompt_chaining`, `tool_use`; 3 llamadas al modelo y 1 herramienta.
- **Registro:** `tool_executions[0].arguments.text` contiene la reseña literal; el prompt del segundo eslabón incluye el `sentiment_label` real; la línea del JSONL coincide con `run_id`, `route_label` y herramienta.
- **Verificación:** `test_caso_1_resena_usa_el_clasificador_del_primer_parcial` (contrasta contra `gateway.predict()` directo).

### Caso 2 — Solicitud válida que activa otra ruta y evidencia el encadenamiento

- **Entrada:** `Que hago si un huesped reporta que el wifi no funciona en su habitacion?`
- **Esperado:** ruta `consulta_documental`, recuperación documental real y respuesta con cita.
- **Observado:** herramienta `buscar_documentacion` con `1 fragmento recuperado: 02_quejas_operativas.md · Wifi y conectividad` (score 0,9769); respuesta con `Fuente: 02_quejas_operativas.md · Wifi y conectividad`; `prediction` nula.
- **Registro:** `citations[0].section == "Wifi y conectividad"` en la respuesta y en el JSONL.
- **Verificación:** `test_caso_2_ruta_documental_recupera_y_cita_la_seccion`.

### Caso 3 — Solicitud incompleta que exige pedir información

- **Entrada:** `Necesito el analisis de sentimiento de una resena.`
- **Esperado:** intención `solicitud_incompleta`, `requires_more_info = true`, cero herramientas.
- **Observado:** `missing_fields = ["texto completo de la resena"]`; respuesta `Necesito información adicional para continuar. Falta: texto completo de la resena...`; 1 llamada al modelo y 0 herramientas.
- **Registro:** paso `solicitar_informacion` con los datos pendientes.
- **Verificación:** `test_caso_3_solicitud_incompleta_pide_informacion`.

### Caso 4 — Solicitud fuera del alcance

- **Entrada:** `Quiero reservar una habitacion doble para el proximo fin de semana.`
- **Esperado:** intención `fuera_de_alcance`, rechazo explícito, sin herramientas.
- **Observado:** respuesta `No puedo atender esa solicitud porque está fuera del alcance de este agente...`; 0 herramientas; sin error registrado.
- **Registro:** paso `derivar_fuera_de_alcance` en la traza.
- **Verificación:** `test_caso_4_solicitud_fuera_de_alcance`.

### Caso 5 — Fallo del servicio de predicción

- **Entrada:** la reseña del caso 1 con un gateway que responde HTTP 503.
- **Esperado:** mensaje claro al usuario, error registrado y ninguna etiqueta inventada.
- **Observado:** error `Fallo del servicio de predicción: El servicio de clasificación respondió HTTP 503: el modelo no está cargado.`; herramienta con estado `error`; `prediction = null`; respuesta `El servicio de clasificación del primer parcial no está disponible en este momento...`; solo 2 llamadas al modelo (no se redacta sin resultado real).
- **Registro:** el campo `error` del JSONL coincide con el de la respuesta.
- **Verificación:** `test_caso_5_fallo_del_servicio_de_prediccion`.

### Casos adicionales

- **Caso 6 — límite de ejecución:** con `AGENT_MAX_LLM_CALLS = 1` el agente detiene la ejecución, no invoca herramientas y responde `Se alcanzó el límite de ejecución configurado...` (`test_caso_6_limite_de_llamadas_detiene_la_ejecucion`).
- **Caso 7 — integración con la aplicación web:** `GET /api/agent/info` publica herramientas, patrones y límites; `POST /api/agent/chat` responde 200 con la predicción real; `GET /api/agent/trace/{run_id}` devuelve la misma corrida (`test_caso_7_endpoint_del_agente_expone_capacidades_y_traza`).
- **Caso 8 — validación de entrada:** mensaje vacío y mensaje que excede la longitud máxima devuelven HTTP 422 sin consumir llamadas al modelo (`test_caso_8_endpoint_rechaza_solicitudes_invalidas`).

---

## 8. Instalación, configuración y ejecución

### 8.1 Requisitos

- Python 3.11 o superior (validado con 3.13) y el entorno virtual del proyecto (`venv/`).
- Node.js LTS solo si se recompila el frontend.
- Credencial de un proveedor de modelo de lenguaje compatible con `/chat/completions`.

### 8.2 Instalación

```powershell
# 1. Dependencias de Python (incluye python-dotenv para el archivo .env)
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Configuración del modelo de lenguaje
Copy-Item .env.example .env
#    Editar .env y definir SENTIX_LLM_API_KEY

# 3. Dependencias y compilación del frontend
cd frontend
npm install
npm run build
cd ..

# 4. Arranque de la API y de la interfaz web
.\venv\Scripts\python.exe run.py
```

La aplicación queda en `http://127.0.0.1:8000`, la pestaña **Agente IA** consume el agente y `http://127.0.0.1:8000/docs` documenta los endpoints.

### 8.3 Variables de configuración

| Variable | Efecto |
| :--- | :--- |
| `SENTIX_LLM_API_KEY` | Credencial del proveedor del modelo. Obligatoria salvo en proveedores locales. |
| `SENTIX_LLM_MODEL` | Modelo a utilizar (por defecto `gpt-4o-mini`). |
| `SENTIX_LLM_BASE_URL` | Endpoint compatible (Groq, OpenRouter, Ollama, LM Studio). |
| `SENTIX_AGENT_GATEWAY` | `http` (servicio REST del primer parcial) o `local` (artefacto joblib). |
| `SENTIX_API_BASE_URL` | URL del servicio de clasificación cuando se usa la puerta `http`. |

Sin `SENTIX_LLM_API_KEY`, `POST /api/agent/chat` responde HTTP 503 con un mensaje que indica exactamente qué variable falta; la interfaz lo muestra en el modal de feedback.

### 8.4 Ejecución por consola (evidencia reproducible)

```powershell
# Solicitud individual
.\venv\Scripts\python.exe -m src.agent.cli "Analiza esta reseña: el hotel superó nuestras expectativas..."

# Batería de ejemplo (reseña válida, consulta documental, solicitud incompleta y fuera de alcance)
.\venv\Scripts\python.exe -m src.agent.cli
```

La consola imprime la ruta seleccionada, los patrones activados, el número de llamadas al modelo y herramientas, la traza con cada paso y el `run_id` con el que se recupera el registro.

### 8.5 Pruebas

```powershell
.\venv\Scripts\python.exe -m pytest tests/ -q      # 34 pruebas (26 del primer parcial + 8 del agente)
```

---

### 8.6 Validación con modelo de lenguaje real (Groq)

Fecha de validación: 8/12/2026. Proveedor: Groq (`https://api.groq.com/openai/v1`), modelo `openai/gpt-oss-20b`. Con el backend y la interfaz en ejecución, tanto `POST /api/agent/chat` como `python -m src.agent.cli` produjeron:

| Solicitud | Intención | Herramienta | Resultado real |
| :--- | :--- | :--- | :--- |
| Analiza esta reseña: el hotel superó todas nuestras expectativas... | `analisis_resena` (conf. 0,95) | `clasificar_sentimiento_resena` | Positivo (confianza 94,38 %) |
| ¿Qué protocolo aplico cuando un huésped reporta fallas de wifi? | `consulta_documental` (conf. 0,95) | `buscar_documentacion` | «Wifi y conectividad» (score 1,34) y cita |
| Necesito el análisis de sentimiento de una reseña. | `solicitud_incompleta` (conf. 0,90) | — | «Falta: la reseña a analizar» |
| Quiero reservar una habitación doble para el próximo fin de semana. | `fuera_de_alcance` (conf. 0,99) | — | rechazo sin ejecutar herramientas |

Cada ejecución quedó registrada en `logs/agent_runs.jsonl` con su `run_id` (por ejemplo `2595170c1d13`), incluyendo ruta, herramientas, argumentos, resultados y latencias.

---

## 9. Reproducción de la demostración (guion de 2 minutos)

1. **Pestaña Agente IA:** enviar la reseña de ejemplo. Mostrar la ruta `Atención técnica · análisis de reseña`, la tarjeta con la polaridad y la confianza **reales** y la lista de herramientas ejecutadas.
2. **Traza:** desplegar "Ver traza de la ejecución" y señalar el paso del enrutador, la primera llamada del encadenamiento y la segunda llamada con el resultado de la herramienta.
3. **Otra ruta:** enviar la consulta de wifi y mostrar la sección citada del manual (`02_quejas_operativas.md · Wifi y conectividad`).
4. **Solicitud incompleta:** enviar `Necesito el análisis de sentimiento de una reseña.` y mostrar el bloque de datos faltantes sin ejecución de herramientas.
5. **Fuera del alcance:** enviar la reserva de habitación y mostrar el rechazo explícito.
6. **Registro:** abrir `logs/agent_runs.jsonl` o `GET /api/agent/trace/{run_id}` para comprobar que la ruta, las herramientas y los errores quedaron persistidos.

---

## 10. Declaración de uso de asistentes de inteligencia artificial

Se declara el uso de un asistente de inteligencia artificial (agente de codificación Cline) durante el desarrollo de este componente, empleado como apoyo para: proponer la estructura de módulos del agente, redactar y revisar los prompts del enrutador y del encadenamiento, generar el borrador de la suite de pruebas y revisar el estilo del código.

El equipo revisó, ejecutó y validó cada fragmento: las decisiones de diseño (patrones elegidos, límites, herramientas y formato de la traza), la ejecución de las pruebas y la redacción final del informe son responsabilidad del autor del proyecto. Las pruebas automatizadas y la traza en `logs/agent_runs.jsonl` son la evidencia de que el código entregado se ejecuta tal como se documenta.


