# Sentix-Hotel
### Plataforma Inteligente de Análisis de Sentimiento y Minería de Opinión en Reseñas de Hospedaje en Español

Proyecto Integrador para la materia **Tópicos y Programación Avanzada** (Primer Parcial).

---

## 1. Documentación Oficial para la Presentación y Evaluación

En cumplimiento con los entregables obligatorios establecidos en la Sección 7 de la guía del proyecto:

* **Informe Técnico Oficial:** [`docs/informe_tecnico.md`](docs/informe_tecnico.md) (Problema, dataset, decisiones de PLN, comparativa empírica de modelos y arquitectura).
* **Informe Técnico del Agente de IA:** [`docs/informe_agente.md`](docs/informe_agente.md) (Caso de uso, diagrama de flujo, patrones agénticos, límites, matriz de pruebas y declaración de uso de asistentes de IA).
* **Diapositivas de la Exposición:** [`docs/diapositivas_presentacion.html`](docs/diapositivas_presentacion.html) (Presentación interactiva de 10 minutos con métricas, gráficos y temporizador, ejecutable en cualquier navegador).
* **Registro de Aportes y Commits:** [`CONTRIBUCIONES.md`](CONTRIBUCIONES.md) (Trazabilidad comprobable de tareas y commits por integrante).
* **Notebook de EDA y Experimentos:** [`notebooks/01_eda_exploratorio.ipynb`](notebooks/01_eda_exploratorio.ipynb) (Ejecutado con outputs y distribuciones visuales).

---

## 2. Arquitectura del Sistema (5 Capas Desacopladas)

```text
[ Capa 1: Datos y EDA ]
       │  (data/raw/hotel_reviews_es.csv ──→ notebooks/01_eda_exploratorio.ipynb)
       ▼
[ Capa 2: Pipeline de PLN ]  ──→  Serialización Joblib  ──→  [ models/sentix_pipeline.joblib ]
       │  (Normalizer, Tokenizer, Stopwords, Morphology)             │
       ▼                                                             ▼
[ Capa 3: Modelado ML ]      ──→  Auditoría y Métricas  ──→  [ models/metrics_report.json ]
       │  (LogisticRegression + GridSearchCV)                         │
       ▼                                                             ▼
[ Capa 4: Backend REST ] ◄────────────────────────────────────────┘
       │  (FastAPI: /predict, /predict-batch, /nlp-steps, /metrics, /config, /health)
       ▼
[ Capa 5: Frontend UI ]
          (React 18 + Vite + Tailwind CSS: Clasificador en vivo, PLN paso a paso, Métricas y Batch)
```

1. **Capa 1 (Datos):** Corpus de 4.468 reseñas en español balanceadas 50/50 y split estratificado 80/20 train/test con semilla fija (`random_state=42`).
2. **Capa 2 (PLN):** Normalización (tildes, diéresis), tokenización, stop words con **retención estricta de palabras de negación** (`no`, `nunca`, `jamás`, `sin`, `tampoco`), comparativa de Stemming (NLTK) vs. Lematización (spaCy), y vectorización TF-IDF con unigramas y bigramas.
3. **Capa 3 (Modelado):** Regresión Logística optimizada con validación cruzada ($k=5$, $F_1=96,42\%$) frente a Random Forest ($F_1=94,74\%$), exportada mediante Joblib.
4. **Capa 4 (Backend):** API REST en FastAPI que carga el pipeline serializado sin reimplementar preprocesamiento a mano, valida con Pydantic y sirve la interfaz web.
5. **Capa 5 (Frontend):** Aplicación web interactiva en React 18, Vite y Tailwind CSS bajo la regla 60-30-10, cero emojis y modal unificado de feedback.

---

## 3. Puesta en Marcha y Ejecución

### Opción A: Arranque Rápido en Windows (Recomendado, un solo comando)
El script automatiza la verificación del entorno virtual, dependencias, modelo de spaCy, compilación del frontend y levanta la API sirviendo la interfaz web completa:
```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```
* **Aplicación Web:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
* **Documentación Swagger API:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### Opción B: Arranque Manual con Entorno Virtual
```bash
# 1. Activar entorno virtual
# En Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# En Windows (Git Bash):
source .venv/Scripts/activate

# 2. Iniciar el servidor unificado
python run.py
```

### Opción C: Despliegue en Contenedores Docker (Valor Agregado)
Para levantar la solución completa en cualquier sistema operativo sin dependencias locales:
```bash
docker compose up --build
```

---

## 4. Auditoría, Pruebas y Reproducibilidad

El proyecto cuenta con scripts reproducibles de un solo comando:

```bash
# 1. Ejecutar las 34 pruebas automatizadas de API, PLN, modelos y agente
python -m pytest tests/

# 2. Auditar coherencia entre el artefacto serializado, config y métricas
python -m src.models.verify_artifact

# 3. Reentrenar el pipeline completo desde los datos crudos
python -m src.models.train

# 4. Ejecutar el benchmark comparativo entre modelos y técnicas de PLN
python -m src.models.benchmark
```

---

## 5. Endpoints de la API REST

| Método | Endpoint | Descripción |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Estado del servicio y confirmación de modelo cargado en memoria. |
| `POST` | `/api/predict` | Clasificación individual de polaridad y probabilidades estimadas. |
| `POST` | `/api/predict-batch` | Clasificación masiva por lote para procesamiento de archivos CSV. |
| `POST` | `/api/nlp-steps` | Desglose paso a paso de las 4 fases de PLN aplicadas al texto. |
| `GET` | `/api/metrics` | Reporte completo de métricas ($F_1$, precisión, recall, matriz $2 \times 2$ y análisis de errores). |
| `GET` | `/api/config` | Configuración efectiva del pipeline en tiempo de ejecución (`src/config.py`). |
| `GET` | `/docs` | Documentación interactiva Swagger UI. |

---

## 6. Agente de IA (Proyecto Final)

El agente de reputación hotelera reutiliza el clasificador del primer parcial como herramienta y decide con un modelo de lenguaje la ruta, la operación permitida y la respuesta final.

| Patrón | Dónde interviene |
| :--- | :--- |
| **7 · Router y especialistas** | `src/agent/router.py` clasifica la intención y valida la confianza; `AgentRunner._dispatch()` deriva al especialista. |
| **1 · Tool use** | `src/agent/tools.py` valida nombre y argumentos antes de ejecutar el servicio real (`/api/predict`, `/api/predict-batch`, `/api/config`, `/api/metrics`). |
| **4 · Prompt chaining** | `src/agent/chains.py` encadena la formulación de la consulta con la redacción final a partir del resultado real de la herramienta. |

**Configuración del modelo de lenguaje.** Cualquier proveedor compatible con `/chat/completions` (OpenAI, Groq, OpenRouter, Ollama, LM Studio):

```bash
Copy-Item .env.example .env
# Editar .env y definir SENTIX_LLM_API_KEY (y opcionalmente SENTIX_LLM_MODEL / SENTIX_LLM_BASE_URL)
```

**Ejecución por consola** (imprime ruta, patrones, herramientas, traza y `run_id`):

```bash
python -m src.agent.cli
```

**Endpoints del agente:**

| Método | Endpoint | Descripción |
| :--- | :--- | :--- |
| `GET` | `/api/agent/info` | Patrones, herramientas, límites vigentes y documentos indexados. |
| `POST` | `/api/agent/chat` | Solicitud en lenguaje natural: devuelve respuesta, ruta, herramientas, citas y traza. |
| `GET` | `/api/agent/trace/{run_id}` | Registro completo de una ejecución. |
| `GET` | `/api/agent/runs` | Últimas ejecuciones conservadas en memoria. |

**Límites y registro.** Máximo de 4 llamadas al modelo y 3 herramientas por solicitud, 10 reseñas por lote, validación de longitud y palabras, y traza persistida en `logs/agent_runs.jsonl` (una línea JSON por corrida).

---

## 7. Estructura del Repositorio

```text
proyecto1/
├── api/                     # Backend REST en FastAPI y esquemas Pydantic
│   ├── main.py              # API del primer parcial (/predict, /predict-batch, /nlp-steps...)
│   └── agent_routes.py      # Endpoints del agente (/api/agent/chat, /info, /trace, /runs)
├── data/
│   ├── raw/                 # Dataset crudo (hotel_reviews_es.csv)
│   └── processed/           # Particiones train/test estratificadas
├── docs/                    # Documentación oficial para la presentación
│   ├── informe_tecnico.md   # Informe técnico breve solicitado por el docente
│   ├── informe_agente.md    # Informe técnico del agente de IA (proyecto final)
│   ├── knowledge/           # Base documental; manual_hotelero/ alimenta al agente
│   └── diapositivas_presentacion.html # Diapositivas interactivas (10 min)
├── logs/                    # Registro de ejecuciones del agente (agent_runs.jsonl)
├── models/                  # Artefactos serializados (.joblib y métricas JSON)
├── notebooks/               # Jupyter Notebook de EDA ejecutado con outputs
├── src/
│   ├── config.py            # Configuración centralizada e hiperparámetros
│   ├── nlp/                 # Normalización, tokenización, stopwords y pipeline
│   ├── models/              # Modelado, tuning CV, evaluación y benchmark
│   └── agent/               # Agente de IA: router, herramientas, cadenas y traza
├── tests/                   # 34 pruebas unitarias y de integración (Pytest)
├── frontend/                # Interfaz de usuario en React + Vite + Tailwind CSS
├── Dockerfile               # Contenedorización multi-etapa
├── docker-compose.yml       # Orquestación de contenedores
├── .env.example             # Plantilla de configuración del modelo de lenguaje
├── CONTRIBUCIONES.md        # Trazabilidad de aportes por integrante
├── requirements.txt         # Dependencias principales del proyecto
├── requirements.lock.txt    # Fijación exacta de dependencias transitivas
├── start.ps1                # Script de arranque en un solo paso (Windows)
└── README.md                # Guía general del proyecto
```
