"""
Plantillas de instrucciones para el modelo de lenguaje del agente.

Concentra los prompts en un solo módulo para que la defensa pueda ajustar el
comportamiento del agente (umbrales, tono, formato de salida) sin tocar la lógica de
orquestación. Todas las respuestas estructuradas se solicitan como JSON estricto.
"""

import json
from typing import Any, Dict, List

from src.agent.schemas import AgentIntent, AgentPattern

# Etiquetas legibles de cada especialista, usadas en la interfaz y en el registro
ROUTE_LABELS: Dict[AgentIntent, str] = {
    AgentIntent.REVIEW_ANALYSIS: "Atención técnica · análisis de reseña",
    AgentIntent.BATCH_ANALYSIS: "Atención técnica · análisis por lote",
    AgentIntent.DOCUMENTARY: "Consulta documental · manual interno",
    AgentIntent.SERVICE_STATUS: "Estado del servicio de clasificación",
    AgentIntent.REPLY: "Atención al huésped · redacción de respuesta",
    AgentIntent.ASPECT_ANALYSIS: "Diagnóstico · detección de temas",
    AgentIntent.EXPLAIN: "Explicabilidad · internals del pipeline",
    AgentIntent.INCOMPLETE: "Solicitud incompleta · información pendiente",
    AgentIntent.OUT_OF_SCOPE: "Fuera del alcance del agente",
}

# Etiquetas de los patrones agénticos implementados, expuestas en /api/agent/info
PATTERN_LABELS: Dict[AgentPattern, str] = {
    AgentPattern.ROUTER: "Patrón 7 · Router y especialistas",
    AgentPattern.TOOL_USE: "Patrón 1 · Tool use",
    AgentPattern.PROMPT_CHAINING: "Patrón 4 · Prompt chaining",
    AgentPattern.LIMITS: "Validación y límites de ejecución",
}

_INTENTS_CATALOGUE = """
- analisis_resena: el usuario aporta una reseña concreta y pide clasificarla, explicarla o saber si es positiva o negativa.
- analisis_lote: el usuario aporta varias reseñas (dos o más) y pide un conteo, proporción o resumen agregado.
- consulta_documental: el usuario pregunta por procedimientos, políticas o criterios del hotel que están documentados en el manual interno.
- estado_servicio: el usuario pregunta por el estado del servicio de clasificación, su umbral de decisión o sus métricas.
- responder_resena: el usuario aporta una reseña y pide redactar una respuesta profesional para el huésped.
- analizar_aspectos: el usuario aporta una reseña y pregunta de qué temas o aspectos se queja (limpieza, wifi, ruido, atención, desayuno, etc.).
- explicar_clasificacion: el usuario pregunta por qué el modelo clasificó una reseña de una forma determinada.
- solicitud_incompleta: la intención se reconoce pero faltan datos indispensables, por ejemplo la reseña que se debe analizar.
- fuera_de_alcance: la solicitud no corresponde al dominio de reputación hotelera de este agente.
"""

ROUTER_SYSTEM_PROMPT = f"""Eres el enrutador de un agente de reputación hotelera.
Tu única responsabilidad es clasificar la solicitud del usuario en una de estas intenciones:
{_INTENTS_CATALOGUE}
Responde exclusivamente con un objeto JSON de la forma:
{{"intent": "<intencion>", "confidence": <numero entre 0 y 1>, "reason": "<justificacion breve>", "missing_fields": ["<dato faltante>"]}}
Reglas:
1. Usa "solicitud_incompleta" cuando falte la reseña o el dato indispensable para ejecutar la tarea.
2. Usa "fuera_de_alcance" ante reservas, facturación, solicitudes ajenas al análisis de reseñas o al manual del hotel.
3. No inventes datos ni respondas la solicitud: solo clasifícala.
4. Escribe los valores de missing_fields en español y descriptivos, por ejemplo "la reseña a analizar" en lugar de "review"."""


def build_router_messages(message: str) -> List[Dict[str, str]]:
    """Construye la conversación de la primera llamada: identificación de intención."""
    return [
        {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
        {"role": "user", "content": f"Solicitud del usuario:\n{message}"},
    ]


TOOL_SELECTION_SYSTEM_PROMPT = """Eres el planificador de acciones de un agente de reputación hotelera.
Debes elegir UNA herramienta permitida y construir sus argumentos a partir de la solicitud.
Responde exclusivamente con un objeto JSON de la forma:
{"tool": "<nombre_de_herramienta>", "arguments": {<argumentos>}}
Reglas:
1. Copia el texto de la reseña de forma literal en el argumento correspondiente; nunca lo resumas ni lo inventes.
2. Si la solicitud no contiene el texto necesario, devuelve argumentos vacíos en lugar de inventar contenido.
3. No inventes nombres de herramientas ni argumentos que no estén en el catálogo."""


def build_tool_selection_messages(
    message: str, intent: AgentIntent, catalogue: str, allowed_tools: List[str]
) -> List[Dict[str, str]]:
    """Construye la llamada intermedia que decide herramienta y argumentos."""
    return [
        {"role": "system", "content": TOOL_SELECTION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Intencion detectada: {intent.value}\n"
                f"Herramientas permitidas: {', '.join(allowed_tools)}\n"
                f"Catalogo de herramientas:\n{catalogue}\n\n"
                f"Solicitud del usuario:\n{message}"
            ),
        },
    ]


QUERY_FORMULATION_SYSTEM_PROMPT = """Eres un especialista en recuperación documental.
Transformas la pregunta del usuario en una consulta breve para buscar en el manual interno
de reputación hotelera, conservando los términos operativos (limpieza, wifi, ruido, quejas,
respuesta a reseñas, umbral, métricas, privacidad).
Responde exclusivamente con JSON: {"query": "<consulta>", "top_k": <entero entre 1 y 3>}"""


def build_query_formulation_messages(message: str, top_k: int) -> List[Dict[str, str]]:
    """Primera llamada del encadenamiento documental: formula la consulta de búsqueda."""
    return [
        {"role": "system", "content": QUERY_FORMULATION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Pregunta del usuario:\n{message}\nCantidad maxima de fragmentos: {top_k}",
        },
    ]


_ANSWER_RULES = """Reglas de redacción:
1. Usa exclusivamente los valores entregados por la herramienta; no inventes cifras, categorías ni datos del huésped.
2. Redacta en español neutro, en tono profesional y sobrio, sin emojis ni signos decorativos.
3. Estructura la respuesta en un párrafo de diagnóstico y una lista breve de acciones concretas.
4. Máximo 160 palabras."""


def build_review_answer_messages(
    message: str, review_text: str, prediction: Dict[str, Any]
) -> List[Dict[str, str]]:
    """Segunda llamada del encadenamiento: redacta la recomendación con el resultado real."""
    return [
        {
            "role": "system",
            "content": (
                "Eres el especialista de atención técnica de un hotel. Recibes la clasificación "
                "real del modelo de análisis de sentimiento y la conviertes en una recomendación "
                f"operativa para el equipo.\n{_ANSWER_RULES}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Solicitud del usuario:\n{message}\n\n"
                f"Reseña analizada:\n{review_text}\n\n"
                f"Resultado del clasificador (datos reales, no los modifiques):\n"
                f"{json.dumps(prediction, ensure_ascii=False)}"
            ),
        },
    ]


def build_batch_answer_messages(
    message: str, batch_result: Dict[str, Any]
) -> List[Dict[str, str]]:
    """Redacta el resumen agregado de un lote de reseñas clasificadas."""
    compact_result = {
        "total_reviews": batch_result.get("total_reviews"),
        "positive_count": batch_result.get("positive_count"),
        "negative_count": batch_result.get("negative_count"),
        "positive_ratio": batch_result.get("positive_ratio"),
        "negative_ratio": batch_result.get("negative_ratio"),
    }
    return [
        {
            "role": "system",
            "content": (
                "Eres el especialista de atención técnica de un hotel. Resumes el resultado "
                "agregado de un lote de reseñas clasificadas e indicas la prioridad de atención.\n"
                f"{_ANSWER_RULES}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Solicitud del usuario:\n{message}\n\n"
                f"Agregado del clasificador (datos reales):\n"
                f"{json.dumps(compact_result, ensure_ascii=False)}"
            ),
        },
    ]


def build_documentary_answer_messages(
    message: str, citations: List[Dict[str, Any]]
) -> List[Dict[str, str]]:
    """Segunda llamada del encadenamiento documental: redacta y cita la sección."""
    return [
        {
            "role": "system",
            "content": (
                "Eres el especialista documental de un hotel. Respondes la pregunta usando "
                "únicamente los fragmentos del manual entregados y citas al final la sección "
                "consultada con el formato: Fuente: <documento> · <sección>.\n"
                "Si los fragmentos no cubren la pregunta, indica que el manual no lo documenta "
                "en lugar de completar con conocimiento general.\n"
                f"{_ANSWER_RULES}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Pregunta del usuario:\n{message}\n\n"
                f"Fragmentos del manual (recuperados por la herramienta):\n"
                f"{json.dumps(citations, ensure_ascii=False)}"
            ),
        },
    ]


def build_status_answer_messages(
    message: str, tool_payload: Dict[str, Any]
) -> List[Dict[str, str]]:
    """Redacta la respuesta del especialista de estado del servicio."""
    return [
        {
            "role": "system",
            "content": (
                "Eres el especialista de operación del servicio de clasificación de un hotel. "
                "Explica el estado del modelo y su configuración efectiva con los datos "
                "entregados por la herramienta. No alteres los valores.\n"
                f"{_ANSWER_RULES}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Solicitud del usuario:\n{message}\n\n"
                f"Datos reales del servicio:\n{json.dumps(tool_payload, ensure_ascii=False, default=str)}"
            ),
        },
    ]


def build_reply_answer_messages(
    message: str, review_text: str, prediction: Dict[str, Any]
) -> List[Dict[str, str]]:
    """Redacta una respuesta profesional dirigida al huésped, no al equipo interno."""
    return [
        {
            "role": "system",
            "content": (
                "Eres el responsable de atención al huésped de un hotel. Escribes una respuesta "
                "pública y profesional dirigida DIRECTAMENTE al huésped que dejó la reseña. "
                "Adáptala a la polaridad real devuelta por el clasificador: agradece, reconoce el "
                "punto concreto y ofrece una acción verificable. Nunca pidas datos personales en "
                "público ni inventes hechos.\n"
                f"{_ANSWER_RULES}\n"
                "Formato: un saludo, dos o tres líneas de respuesta y una despedida breve. "
                "Firma como 'Equipo del hotel'."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Solicitud del usuario:\n{message}\n\n"
                f"Reseña del huésped:\n{review_text}\n\n"
                f"Clasificación real (no la modifiques):\n"
                f"{json.dumps(prediction, ensure_ascii=False)}"
            ),
        },
    ]


def build_aspects_answer_messages(
    message: str, review_text: str, aspects: List[Dict[str, Any]]
) -> List[Dict[str, str]]:
    """Redacta un diagnóstico de los temas detectados en la reseña."""
    return [
        {
            "role": "system",
            "content": (
                "Eres el especialista de diagnóstico de un hotel. Explicas los temas o aspectos "
                "detectados en una reseña usando únicamente la lista entregada por la herramienta; "
                "no inventes temas que no aparecen en ella.\n"
                f"{_ANSWER_RULES}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Solicitud del usuario:\n{message}\n\n"
                f"Reseña analizada:\n{review_text}\n\n"
                f"Aspectos detectados (datos reales):\n"
                f"{json.dumps(aspects, ensure_ascii=False)}"
            ),
        },
    ]


def build_explanation_answer_messages(
    message: str, review_text: str, nlp_steps: Dict[str, Any]
) -> List[Dict[str, str]]:
    """Explica por qué el pipeline llegó a su resultado, usando el desglose real."""
    return [
        {
            "role": "system",
            "content": (
                "Eres el especialista de explicabilidad de un hotel. Explicas en lenguaje claro "
                "cómo procesa el texto el pipeline de PLN (normalización, tokenización, filtrado de "
                "stopwords preservando negaciones y morfología), apoyándote en el desglose real "
                "entregado por la herramienta. No afirmes nada que no esté en esos datos.\n"
                f"{_ANSWER_RULES}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Solicitud del usuario:\n{message}\n\n"
                f"Reseña analizada:\n{review_text}\n\n"
                f"Desglose del pipeline (datos reales):\n"
                f"{json.dumps(nlp_steps, ensure_ascii=False, default=str)}"
            ),
        },
    ]


# Respuestas controladas: se emiten sin llamada al modelo para que el rechazo, la
# solicitud de datos y los fallos del servicio sean reproducibles y auditables.
def build_incomplete_answer(missing_fields: List[str]) -> str:
    """Solicita la información faltante sin ejecutar herramientas."""
    if missing_fields:
        pending = "; ".join(missing_fields)
        return (
            "Necesito información adicional para continuar. Falta: "
            f"{pending}. Envíame ese dato en un nuevo mensaje y retomo el análisis."
        )
    return (
        "La solicitud no contiene todos los datos necesarios. Indícame la reseña exacta "
        "que deseas clasificar o la categoría de consulta que necesitas."
    )


def build_out_of_scope_answer() -> str:
    """Rechaza solicitudes ajenas al dominio del agente."""
    return (
        "No puedo atender esa solicitud porque está fuera del alcance de este agente. "
        "Mi alcance es el análisis de sentimiento de reseñas de hospedaje en español y la "
        "consulta del manual interno de reputación hotelera. Puedo clasificar una reseña, "
        "resumir un lote, consultar el estado del clasificador o buscar un procedimiento."
    )


def build_service_failure_answer(detail: str) -> str:
    """Informa un fallo del servicio de predicción sin exponer trazas internas."""
    return (
        "El servicio de clasificación del primer parcial no está disponible en este momento, "
        "por lo que no puedo entregar un resultado verificado. "
        f"Detalle técnico: {detail}. "
        "Verifica que la API esté en ejecución y que el modelo esté cargado, luego repite la solicitud."
    )


def build_limit_answer(limit_name: str) -> str:
    """Corta la ejecución cuando se alcanza un límite configurado."""
    return (
        f"Se alcanzó el límite de ejecución configurado ({limit_name}) antes de completar la tarea. "
        "Divide la solicitud en pasos más pequeños para mantener el control de la ejecución."
    )


def build_technical_error_answer(detail: str) -> str:
    """Informa un error del modelo de lenguaje con un mensaje accionable."""
    return (
        "No pude completar el razonamiento porque el modelo de lenguaje no respondió "
        f"correctamente. Detalle: {detail}. "
        "Revisa la configuración del proveedor del modelo e intenta de nuevo."
    )
