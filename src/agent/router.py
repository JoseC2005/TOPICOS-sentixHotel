"""
Patrón 7: enrutamiento de la solicitud hacia un flujo especializado.

El modelo de lenguaje clasifica la intención y el agente valida esa decisión antes de
usarla: una intención desconocida o con confianza insuficiente se degrada a pedido de
información en lugar de ejecutar una operación equivocada.
"""

import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List

from src.agent.llm_client import LLMClient, extract_json_object
from src.agent.prompts import build_router_messages
from src.agent.schemas import AgentIntent
from src.config import AGENT_INTENT_CONFIDENCE_THRESHOLD

# Sinónimos aceptados para tolerar variaciones de redacción del modelo
_INTENT_ALIASES: Dict[str, AgentIntent] = {
    "analisisresena": AgentIntent.REVIEW_ANALYSIS,
    "resena": AgentIntent.REVIEW_ANALYSIS,
    "reviewanalysis": AgentIntent.REVIEW_ANALYSIS,
    "analisisindividual": AgentIntent.REVIEW_ANALYSIS,
    "analisislote": AgentIntent.BATCH_ANALYSIS,
    "lote": AgentIntent.BATCH_ANALYSIS,
    "batch": AgentIntent.BATCH_ANALYSIS,
    "batchanalysis": AgentIntent.BATCH_ANALYSIS,
    "consultadocumental": AgentIntent.DOCUMENTARY,
    "documental": AgentIntent.DOCUMENTARY,
    "documentary": AgentIntent.DOCUMENTARY,
    "preguntageneral": AgentIntent.DOCUMENTARY,
    "estadoservicio": AgentIntent.SERVICE_STATUS,
    "estado": AgentIntent.SERVICE_STATUS,
    "servicestatus": AgentIntent.SERVICE_STATUS,
    "responder": AgentIntent.REPLY,
    "responderresena": AgentIntent.REPLY,
    "redactarrespuesta": AgentIntent.REPLY,
    "respuestaahuesped": AgentIntent.REPLY,
    "detectartemas": AgentIntent.ASPECT_ANALYSIS,
    "analizaraspectos": AgentIntent.ASPECT_ANALYSIS,
    "aspectos": AgentIntent.ASPECT_ANALYSIS,
    "temasdelaresena": AgentIntent.ASPECT_ANALYSIS,
    "explicar": AgentIntent.EXPLAIN,
    "explicarclasificacion": AgentIntent.EXPLAIN,
    "porqueclasifico": AgentIntent.EXPLAIN,
    "porquelaclasifico": AgentIntent.EXPLAIN,
    "solicitudincompleta": AgentIntent.INCOMPLETE,
    "incompleta": AgentIntent.INCOMPLETE,
    "incomplete": AgentIntent.INCOMPLETE,
    "faltan_datos": AgentIntent.INCOMPLETE,
    "fueradealcance": AgentIntent.OUT_OF_SCOPE,
    "outofscope": AgentIntent.OUT_OF_SCOPE,
    "no_relacionado": AgentIntent.OUT_OF_SCOPE,
}

# Datos que el agente pedirá cuando no pueda determinar la intención
DEFAULT_MISSING_FIELDS: List[str] = ["reseña o consulta concreta que deseas procesar"]


@dataclass(frozen=True)
class IntentDecision:
    """Decisión de enrutamiento validada por el agente."""

    intent: AgentIntent
    confidence: float
    reason: str
    missing_fields: List[str] = field(default_factory=list)


def _normalize_key(value: str) -> str:
    """Reduce un texto a una clave comparable sin tildes, espacios ni guiones."""
    decomposed = unicodedata.normalize("NFD", value or "")
    without_accents = "".join(char for char in decomposed if unicodedata.category(char) != "Mn")
    return "".join(char for char in without_accents.lower() if char.isalnum())


def _resolve_intent(raw_intent: Any) -> AgentIntent:
    """Traduce la etiqueta devuelta por el modelo a una intención del dominio."""
    key = _normalize_key(str(raw_intent))
    for intent in AgentIntent:
        if key == _normalize_key(intent.value) or key == _normalize_key(intent.name):
            return intent
    return _INTENT_ALIASES.get(key, AgentIntent.INCOMPLETE)


def _coerce_confidence(raw_confidence: Any) -> float:
    """Normaliza la confianza devuelta por el modelo al rango [0, 1]."""
    try:
        confidence = float(raw_confidence)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, confidence))


def classify_intent(message: str, llm: LLMClient) -> IntentDecision:
    """
    Ejecuta la primera llamada al modelo y valida la intención resultante.

    Args:
        message: Solicitud del usuario ya normalizada.
        llm: Cliente del modelo de lenguaje (puede estar envuelto por los límites).

    Returns:
        Decisión de enrutamiento con intención, confianza y datos faltantes.
    """
    raw_response = llm.complete(build_router_messages(message), json_mode=True, temperature=0.0)
    payload = extract_json_object(raw_response)

    intent = _resolve_intent(payload.get("intent"))
    confidence = _coerce_confidence(payload.get("confidence"))
    reason = str(payload.get("reason", "")).strip()[:280]
    raw_missing = payload.get("missing_fields") or []
    missing_fields = [str(item).strip()[:120] for item in raw_missing if str(item).strip()][:5]

    if confidence < AGENT_INTENT_CONFIDENCE_THRESHOLD and intent not in {
        AgentIntent.OUT_OF_SCOPE,
        AgentIntent.INCOMPLETE,
    }:
        return IntentDecision(
            intent=AgentIntent.INCOMPLETE,
            confidence=confidence,
            reason=(
                f"Confianza insuficiente ({confidence:.2f} < {AGENT_INTENT_CONFIDENCE_THRESHOLD:.2f}). "
                f"Motivo del modelo: {reason or 'no indicado'}"
            ),
            missing_fields=missing_fields or list(DEFAULT_MISSING_FIELDS),
        )

    if intent in {AgentIntent.INCOMPLETE, AgentIntent.OUT_OF_SCOPE}:
        missing_fields = missing_fields or list(DEFAULT_MISSING_FIELDS)

    return IntentDecision(
        intent=intent,
        confidence=confidence,
        reason=reason or "Intención reconocida por el modelo",
        missing_fields=missing_fields,
    )
