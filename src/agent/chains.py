"""
Patrón 4 y patrón 1: encadenamiento de llamadas y selección de herramienta.

La primera llamada del encadenamiento estructura la acción (herramienta y argumentos) o
la consulta de búsqueda; la segunda recibe el resultado real de la herramienta y redacta
la respuesta final del especialista. Cada eslabón queda registrado por separado en la
traza, de modo que la cadena completa es auditable.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from src.agent.llm_client import LLMClient, extract_json_object
from src.agent.prompts import (
    build_aspects_answer_messages,
    build_batch_answer_messages,
    build_documentary_answer_messages,
    build_explanation_answer_messages,
    build_query_formulation_messages,
    build_reply_answer_messages,
    build_review_answer_messages,
    build_status_answer_messages,
    build_tool_selection_messages,
)
from src.agent.schemas import AgentIntent
from src.config import AGENT_KNOWLEDGE_TOP_K, AGENT_LLM_TEMPERATURE


class AgentChainError(RuntimeError):
    """El modelo no entregó una acción o una redacción utilizable dentro de la cadena."""


@dataclass(frozen=True)
class ToolSelection:
    """Herramienta elegida por el modelo junto con sus argumentos explícitos."""

    tool_name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


def select_tool(
    message: str,
    intent: AgentIntent,
    llm: LLMClient,
    catalogue: str,
    allowed_tools: List[str],
) -> ToolSelection:
    """
    Solicita al modelo la herramienta y los argumentos para atender la solicitud.

    El resultado se valida después contra el catálogo del registro de herramientas, por
    lo que un nombre inventado nunca llega a ejecutarse.
    """
    raw_response = llm.complete(
        build_tool_selection_messages(message, intent, catalogue, allowed_tools),
        json_mode=True,
        temperature=0.0,
    )
    payload = extract_json_object(raw_response)

    tool_name = str(payload.get("tool", "")).strip()
    if not tool_name:
        raise AgentChainError("El modelo no indicó ninguna herramienta para ejecutar.")

    raw_arguments = payload.get("arguments")
    arguments = raw_arguments if isinstance(raw_arguments, dict) else {}

    # Garantía de alcance: una ruta solo puede ejecutar sus herramientas permitidas.
    # Si el modelo elige una ajena a la intención, se degrada a la primera permitida
    # conservando los argumentos (especialmente el texto de la reseña).
    if allowed_tools and tool_name not in allowed_tools:
        tool_name = allowed_tools[0]

    return ToolSelection(tool_name=tool_name, arguments=arguments)


def formulate_search_query(message: str, llm: LLMClient) -> Tuple[str, int]:
    """
    Primer eslabón del flujo documental: convierte la pregunta en consulta de búsqueda.

    Returns:
        Tupla con la consulta y la cantidad de fragmentos solicitados.
    """
    raw_response = llm.complete(
        build_query_formulation_messages(message, AGENT_KNOWLEDGE_TOP_K),
        json_mode=True,
        temperature=0.0,
    )
    payload = extract_json_object(raw_response)

    query = str(payload.get("query", "")).strip()
    if not query:
        raise AgentChainError("El modelo no formuló una consulta de búsqueda documental.")

    try:
        requested_top_k = int(payload.get("top_k", AGENT_KNOWLEDGE_TOP_K))
    except (TypeError, ValueError):
        requested_top_k = AGENT_KNOWLEDGE_TOP_K
    top_k = max(1, min(requested_top_k, AGENT_KNOWLEDGE_TOP_K))
    return query, top_k


def draft_review_recommendation(
    message: str, review_text: str, prediction: Dict[str, Any], llm: LLMClient
) -> str:
    """Último eslabón del flujo de reseña: recomendación a partir del resultado real."""
    return _draft(
        llm,
        build_review_answer_messages(message, review_text, prediction),
        "No se pudo redactar la recomendación de la reseña.",
    )


def draft_batch_summary(message: str, batch_result: Dict[str, Any], llm: LLMClient) -> str:
    """Último eslabón del flujo por lote: resumen agregado del clasificador."""
    return _draft(
        llm,
        build_batch_answer_messages(message, batch_result),
        "No se pudo redactar el resumen del lote de reseñas.",
    )


def draft_documentary_answer(
    message: str, citations: List[Dict[str, Any]], llm: LLMClient
) -> str:
    """Último eslabón del flujo documental: respuesta con cita de la sección."""
    return _draft(
        llm,
        build_documentary_answer_messages(message, citations),
        "No se pudo redactar la respuesta documental.",
    )


def draft_status_answer(message: str, tool_payload: Dict[str, Any], llm: LLMClient) -> str:
    """Último eslabón del flujo de estado: explica la configuración del servicio."""
    return _draft(
        llm,
        build_status_answer_messages(message, tool_payload),
        "No se pudo redactar el estado del servicio.",
    )


def draft_guest_reply(
    message: str, review_text: str, prediction: Dict[str, Any], llm: LLMClient
) -> str:
    """Último eslabón del flujo de respuesta: redacta la réplica al huésped."""
    return _draft(
        llm,
        build_reply_answer_messages(message, review_text, prediction),
        "No se pudo redactar la respuesta al huésped.",
    )


def draft_aspects_answer(
    message: str, review_text: str, aspects: List[Dict[str, Any]], llm: LLMClient
) -> str:
    """Último eslabón del flujo de aspectos: diagnostica los temas detectados."""
    return _draft(
        llm,
        build_aspects_answer_messages(message, review_text, aspects),
        "No se pudo redactar el diagnóstico de temas.",
    )


def draft_explanation_answer(
    message: str, review_text: str, nlp_steps: Dict[str, Any], llm: LLMClient
) -> str:
    """Último eslabón del flujo de explicabilidad: explica el pipeline real."""
    return _draft(
        llm,
        build_explanation_answer_messages(message, review_text, nlp_steps),
        "No se pudo redactar la explicación del pipeline.",
    )


def _draft(llm: LLMClient, messages: List[Dict[str, str]], error_message: str) -> str:
    """Ejecuta una llamada de redacción y garantiza una respuesta no vacía."""
    answer = llm.complete(messages, temperature=AGENT_LLM_TEMPERATURE).strip()
    if not answer:
        raise AgentChainError(error_message)
    return answer
