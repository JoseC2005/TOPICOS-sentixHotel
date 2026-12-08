"""
Catálogo de herramientas del agente.

Cada herramienta declara su contrato (nombre, descripción y parámetros) para que el
modelo de lenguaje pueda invocarla con argumentos explícitos. El registro valida esos
argumentos antes de tocar el servicio de predicción, de modo que ninguna herramienta
se ejecuta con entradas inválidas o fuera de los límites configurados.
"""

import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.agent.gateways import PredictionGateway, PredictionServiceError
from src.agent.knowledge import KnowledgeBase
from src.agent.schemas import AgentPattern, ToolExecutionRecord, TraceStatus
from src.nlp.normalizer import normalize_text
from src.nlp.tokenizer import tokenize_text
from src.config import (
    AGENT_KNOWLEDGE_TOP_K,
    AGENT_MAX_BATCH_REVIEWS,
    MAX_TEXT_LENGTH,
    MIN_WORD_COUNT,
)

TOOL_REVIEW_SENTIMENT = "clasificar_sentimiento_resena"
TOOL_BATCH_SENTIMENT = "analizar_lote_resenas"
TOOL_KNOWLEDGE_SEARCH = "buscar_documentacion"
TOOL_SERVICE_STATUS = "consultar_estado_servicio"
TOOL_MODEL_METRICS = "consultar_metricas_modelo"
TOOL_DETECT_ASPECTS = "detectar_aspectos_resena"
TOOL_EXPLAIN = "explicar_clasificacion"


@dataclass(frozen=True)
class ToolDefinition:
    """Contrato público de una herramienta disponible para el agente."""

    name: str
    description: str
    parameters: Dict[str, Any]
    pattern: AgentPattern = AgentPattern.TOOL_USE


class ToolArgumentError(ValueError):
    """Los argumentos propuestos por el modelo no cumplen el contrato de la herramienta."""


def _validate_review_text(text: Any, position_label: str) -> str:
    """Valida una reseña antes de enviarla al servicio de clasificación."""
    if not isinstance(text, str):
        raise ToolArgumentError(f"{position_label} debe ser una cadena de texto.")
    cleaned_text = text.strip()
    if not cleaned_text:
        raise ToolArgumentError(f"{position_label} está vacía.")
    if len(cleaned_text) > MAX_TEXT_LENGTH:
        raise ToolArgumentError(f"{position_label} excede el límite de {MAX_TEXT_LENGTH} caracteres.")
    if len(cleaned_text.split()) < MIN_WORD_COUNT:
        raise ToolArgumentError(
            f"{position_label} tiene menos de {MIN_WORD_COUNT} palabras; "
            "se requiere el texto completo de la reseña."
        )
    return cleaned_text


def detect_aspects(text: str, limit: int = 4) -> List[Dict[str, Any]]:
    """
    Detecta los temas operativos presentes en una reseña por coincidencia léxica.

    Es determinista y no depende del LLM: normaliza, tokeniza y compara contra un
    vocabulario del dominio hotelero que coincide con las secciones del manual interno.
    """
    normalized = normalize_text(text or "")
    tokens = set(tokenize_text(normalized)) if normalized else set()
    matches = []
    for topic_config in _ASPECT_KEYWORDS:
        matched = sorted(token for token in tokens if token in topic_config["keywords"])
        if matched:
            matches.append(
                {
                    "topic": topic_config["topic"],
                    "label": topic_config["label"],
                    "matched": matched,
                }
            )
    return matches[:limit]


_ASPECT_KEYWORDS = [
    {
        "topic": "limpieza_e_higiene",
        "label": "Limpieza e higiene",
        "keywords": {
            "limpieza", "limpio", "limpia", "limpios", "limpias", "sucio", "sucia",
            "sucios", "sucias", "higiene", "humedad", "olor", "olores", "mugre",
            "sabanas", "toallas", "bano", "baño", "insectos", "cucarachas",
        },
    },
    {
        "topic": "wifi_y_conectividad",
        "label": "Wifi y conectividad",
        "keywords": {
            "wifi", "internet", "conexion", "conectividad", "senal", "señal",
            "router", "datos", "red",
        },
    },
    {
        "topic": "ruido_y_descanso",
        "label": "Ruido y descanso",
        "keywords": {
            "ruido", "ruidos", "ruidosa", "ruidoso", "bullicio", "insomnio", "descanso",
        },
    },
    {
        "topic": "atencion_en_recepcion",
        "label": "Atención en recepción",
        "keywords": {
            "recepcion", "recepcionista", "atencion", "atendieron", "personal",
            "amable", "amables", "grosero", "groseros", "lento", "lentos", "demora",
            "demoras", "fila", "colas",
        },
    },
    {
        "topic": "restauracion_y_desayuno",
        "label": "Restauración y desayuno",
        "keywords": {
            "desayuno", "desayunos", "comida", "restaurante", "bufet", "buffet",
            "cena", "almuerzo", "sabor", "platos", "menu", "menú",
        },
    },
    {
        "topic": "instalaciones_y_spa",
        "label": "Instalaciones y spa",
        "keywords": {
            "piscina", "pileta", "spa", "jacuzzi", "sauna", "gym", "gimnasio",
        },
    },
    {
        "topic": "ubicacion",
        "label": "Ubicación",
        "keywords": {
            "ubicacion", "ubicado", "cerca", "lejos", "centro", "playa", "zona", "barrio",
        },
    },
    {
        "topic": "precio_y_valor",
        "label": "Precio y valor",
        "keywords": {
            "precio", "precios", "caro", "cara", "barato", "barata", "valor",
            "cobro", "cobraron", "tarifa",
        },
    },
]


class ToolRegistry:
    """Registro, validación y ejecución acotada de las herramientas del agente."""

    def __init__(self, gateway: PredictionGateway, knowledge_base: KnowledgeBase) -> None:
        self._gateway = gateway
        self._knowledge_base = knowledge_base

    def definitions(self) -> List[ToolDefinition]:
        """Catálogo de herramientas expuesto al modelo y a la interfaz web."""
        return [
            ToolDefinition(
                name=TOOL_REVIEW_SENTIMENT,
                description=(
                    "Clasifica la polaridad de una reseña hotelera en español con el modelo "
                    "del primer parcial y devuelve etiqueta, confianza y probabilidades."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "Texto completo de la reseña a clasificar",
                        }
                    },
                    "required": ["text"],
                },
            ),
            ToolDefinition(
                name=TOOL_BATCH_SENTIMENT,
                description=(
                    "Clasifica varias reseñas y devuelve el conteo y la proporción de reseñas "
                    f"positivas y negativas (máximo {AGENT_MAX_BATCH_REVIEWS} reseñas)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "texts": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Lista de reseñas a clasificar",
                        }
                    },
                    "required": ["texts"],
                },
            ),
            ToolDefinition(
                name=TOOL_KNOWLEDGE_SEARCH,
                description=(
                    "Busca procedimientos y políticas en el manual interno de reputación "
                    "hotelera y devuelve los fragmentos más relevantes con su sección."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Consulta de búsqueda documental",
                        },
                        "top_k": {
                            "type": "integer",
                            "description": f"Cantidad de fragmentos (1 a {AGENT_KNOWLEDGE_TOP_K})",
                        },
                    },
                    "required": ["query"],
                },
            ),
            ToolDefinition(
                name=TOOL_SERVICE_STATUS,
                description=(
                    "Consulta el estado del servicio de clasificación y su configuración "
                    "efectiva: umbral de decisión, n-gramas y morfología activa."
                ),
                parameters={"type": "object", "properties": {}, "required": []},
            ),
            ToolDefinition(
                name=TOOL_MODEL_METRICS,
                description=(
                    "Consulta las métricas del modelo en producción: exactitud, F1 y "
                    "matriz de confusión del reporte del primer parcial."
                ),
                parameters={"type": "object", "properties": {}, "required": []},
            ),
            ToolDefinition(
                name=TOOL_DETECT_ASPECTS,
                description=(
                    "Detecta los temas o aspectos operativos presentes en una reseña "
                    "(limpieza, wifi, ruido, atención, desayuno, instalaciones, etc.)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "Texto de la reseña a diagnosticar",
                        }
                    },
                    "required": ["text"],
                },
            ),
            ToolDefinition(
                name=TOOL_EXPLAIN,
                description=(
                    "Explica por qué el pipeline de PLN clasificó una reseña de cierta "
                    "forma, mostrando el desglose real de normalización, tokens y morfología."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "Texto de la reseña a explicar",
                        }
                    },
                    "required": ["text"],
                },
            ),
        ]

    def catalogue_prompt(self) -> str:
        """Texto del catálogo que se incorpora al prompt de selección de herramienta."""
        lines = []
        for definition in self.definitions():
            parameters = json.dumps(definition.parameters, ensure_ascii=False)
            lines.append(f"- {definition.name}: {definition.description} Parametros: {parameters}")
        return "\n".join(lines)

    def names(self) -> List[str]:
        """Nombres válidos de herramientas; el agente rechaza cualquier otro."""
        return [definition.name for definition in self.definitions()]

    def execute(
        self, tool_name: str, arguments: Dict[str, Any], step: int
    ) -> Tuple[ToolExecutionRecord, Dict[str, Any]]:
        """
        Ejecuta una herramienta validando nombre, argumentos y errores del servicio.

        Retorna el registro auditable y el payload real que se encadena al siguiente
        paso del agente.
        """
        started_at = time.perf_counter()
        safe_arguments = arguments if isinstance(arguments, dict) else {}
        record = ToolExecutionRecord(step=step, tool_name=tool_name, arguments=safe_arguments)

        handler: Optional[Callable[[Dict[str, Any]], Tuple[str, Dict[str, Any]]]] = (
            self._handlers().get(tool_name)
        )
        if handler is None:
            return self._reject(record, started_at, f"Herramienta no permitida: '{tool_name}'.")

        try:
            summary, payload = handler(safe_arguments)
        except ToolArgumentError as exc:
            return self._reject(record, started_at, str(exc))
        except PredictionServiceError as exc:
            record.status = TraceStatus.ERROR
            record.error = f"Fallo del servicio de predicción: {exc}"
            record.result_summary = "sin resultado del clasificador"
            record.latency_ms = _elapsed_ms(started_at)
            return record, {"error": record.error}
        except Exception as exc:  # Una herramienta defectuosa no debe tumbar la ejecución
            record.status = TraceStatus.ERROR
            record.error = f"Error inesperado en la herramienta: {exc}"
            record.result_summary = "error de ejecución"
            record.latency_ms = _elapsed_ms(started_at)
            return record, {"error": record.error}

        record.status = TraceStatus.OK
        record.result_summary = summary
        record.latency_ms = _elapsed_ms(started_at)
        return record, payload

    @staticmethod
    def _reject(
        record: ToolExecutionRecord, started_at: float, reason: str
    ) -> Tuple[ToolExecutionRecord, Dict[str, Any]]:
        record.status = TraceStatus.REJECTED
        record.error = reason
        record.result_summary = "argumentos rechazados"
        record.latency_ms = _elapsed_ms(started_at)
        return record, {"error": reason}

    def _handlers(self) -> Dict[str, Callable[[Dict[str, Any]], Tuple[str, Dict[str, Any]]]]:
        return {
            TOOL_REVIEW_SENTIMENT: self._run_review_sentiment,
            TOOL_BATCH_SENTIMENT: self._run_batch_sentiment,
            TOOL_KNOWLEDGE_SEARCH: self._run_knowledge_search,
            TOOL_SERVICE_STATUS: self._run_service_status,
            TOOL_MODEL_METRICS: self._run_model_metrics,
            TOOL_DETECT_ASPECTS: self._run_detect_aspects,
            TOOL_EXPLAIN: self._run_explain_classification,
        }

    def _run_review_sentiment(self, arguments: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        review_text = _validate_review_text(arguments.get("text"), "La reseña")
        prediction = self._gateway.predict(review_text)
        summary = (
            f"{prediction.get('sentiment_label')} "
            f"(confianza {float(prediction.get('confidence', 0.0)):.2%}, "
            f"P+ {float(prediction.get('probability_positive', 0.0)):.2%})"
        )
        return summary, {"review_text": review_text, "prediction": prediction}

    def _run_batch_sentiment(self, arguments: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        raw_texts = arguments.get("texts")
        if not isinstance(raw_texts, list) or not raw_texts:
            raise ToolArgumentError("El parámetro 'texts' debe ser una lista no vacía de reseñas.")
        if len(raw_texts) > AGENT_MAX_BATCH_REVIEWS:
            raise ToolArgumentError(
                f"El lote excede el máximo de {AGENT_MAX_BATCH_REVIEWS} reseñas por solicitud."
            )

        validated_texts = [
            _validate_review_text(text, f"La reseña #{position}")
            for position, text in enumerate(raw_texts, start=1)
        ]
        batch_result = self._gateway.predict_batch(validated_texts)
        summary = (
            f"{batch_result.get('total_reviews')} reseñas · "
            f"{batch_result.get('positive_count')} positivas / "
            f"{batch_result.get('negative_count')} negativas"
        )
        return summary, {"texts": validated_texts, "batch_result": batch_result}

    def _run_knowledge_search(self, arguments: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        raw_query = arguments.get("query")
        if not isinstance(raw_query, str) or not raw_query.strip():
            raise ToolArgumentError("El parámetro 'query' debe ser una consulta de texto no vacía.")

        try:
            requested_top_k = int(arguments.get("top_k", AGENT_KNOWLEDGE_TOP_K))
        except (TypeError, ValueError):
            requested_top_k = AGENT_KNOWLEDGE_TOP_K
        top_k = max(1, min(requested_top_k, AGENT_KNOWLEDGE_TOP_K))

        citations = self._knowledge_base.search(raw_query.strip(), top_k=top_k)
        if not citations:
            summary = "sin coincidencias en el manual"
        else:
            sections = ", ".join(f"{citation.document} · {citation.section}" for citation in citations)
            summary = f"{len(citations)} fragmento(s) recuperado(s): {sections}"
        return summary, {
            "query": raw_query.strip(),
            "citations": [citation.model_dump() for citation in citations],
        }

    def _run_service_status(self, arguments: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        runtime_config = self._gateway.runtime_config()
        summary = (
            f"umbral {runtime_config.get('decision_threshold')} · "
            f"morfología {runtime_config.get('active_morphology')} · "
            f"n-gramas {runtime_config.get('ngram_range')}"
        )
        return summary, {"runtime_config": runtime_config}

    def _run_model_metrics(self, arguments: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        metrics_report = self._gateway.metrics()
        metrics = metrics_report.get("metrics", {}) if isinstance(metrics_report, dict) else {}
        summary = (
            f"{metrics_report.get('model_name', 'modelo')} · "
            f"exactitud {float(metrics.get('accuracy', 0.0)):.4f} · "
            f"F1 macro {float(metrics.get('f1_macro', 0.0)):.4f}"
        )
        return summary, {
            "model_name": metrics_report.get("model_name"),
            "metrics": metrics,
            "confusion_matrix": metrics_report.get("confusion_matrix"),
        }

    def _run_detect_aspects(self, arguments: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        review_text = _validate_review_text(arguments.get("text"), "La reseña")
        aspects = detect_aspects(review_text)
        if not aspects:
            summary = "sin temas operativos reconocidos"
        else:
            summary = " · ".join(
                f"{aspect['label']} ({', '.join(aspect['matched'][:3])})" for aspect in aspects
            )
        return summary, {"review_text": review_text, "aspects": aspects}

    def _run_explain_classification(self, arguments: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        review_text = _validate_review_text(arguments.get("text"), "La reseña")
        nlp_steps = self._gateway.nlp_steps(review_text)
        tokens = nlp_steps.get("tokens", [])
        final_text = nlp_steps.get("final_processed_text", "")
        summary = (
            f"{len(tokens)} tokens · morfología {nlp_steps.get('active_morphology')} · "
            f"salida '{final_text[:40]}'"
        )
        return summary, {"review_text": review_text, "nlp_steps": nlp_steps}


def _elapsed_ms(started_at: float) -> float:
    """Convierte una marca de tiempo en milisegundos transcurridos."""
    return round((time.perf_counter() - started_at) * 1000, 2)
