"""
Orquestador del agente de reputación hotelera.

Integra los patrones implementados: enrutamiento con especialistas (patrón 7), uso de
herramientas con argumentos validados (patrón 1) y encadenamiento de llamadas al modelo
(patrón 4). Aplica los límites de ejecución y registra la traza completa de la corrida.
"""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from src.agent.chains import (
    AgentChainError,
    draft_aspects_answer,
    draft_batch_summary,
    draft_documentary_answer,
    draft_explanation_answer,
    draft_guest_reply,
    draft_review_recommendation,
    draft_status_answer,
    formulate_search_query,
    select_tool,
)
from src.agent.gateways import PredictionGateway, PredictionServiceError
from src.agent.knowledge import KnowledgeBase, get_default_knowledge_base
from src.agent.llm_client import LLMClient, LLMError
from src.agent.prompts import (
    ROUTE_LABELS,
    build_incomplete_answer,
    build_limit_answer,
    build_out_of_scope_answer,
    build_service_failure_answer,
    build_technical_error_answer,
)
from src.agent.router import classify_intent
from src.agent.schemas import (
    AgentIntent,
    AgentPattern,
    AgentResponse,
    KnowledgeCitation,
    ToolExecutionRecord,
    TraceStatus,
)
from src.agent.tools import (
    TOOL_BATCH_SENTIMENT,
    TOOL_DETECT_ASPECTS,
    TOOL_EXPLAIN,
    TOOL_KNOWLEDGE_SEARCH,
    TOOL_MODEL_METRICS,
    TOOL_REVIEW_SENTIMENT,
    TOOL_SERVICE_STATUS,
    ToolRegistry,
)
from src.agent.tracing import TraceRecorder
from src.config import AGENT_MAX_LLM_CALLS, AGENT_MAX_TOOL_CALLS, MIN_WORD_COUNT

NO_KNOWLEDGE_ANSWER = (
    "El manual interno de reputación hotelera no documenta esa consulta. "
    "Puedo ayudarte con procedimientos de limpieza, wifi, ruido, respuesta a reseñas, "
    "umbral de decisión, métricas del modelo o privacidad de los datos."
)


class AgentLimitError(RuntimeError):
    """Se alcanzó un límite configurado de llamadas al modelo o de herramientas."""


class _LimitedLLM:
    """Envuelve el cliente real para contar y acotar las llamadas al modelo por ejecución."""

    def __init__(self, llm: LLMClient, counters: Dict[str, int]) -> None:
        self._llm = llm
        self._counters = counters

    @property
    def model_name(self) -> str:
        return self._llm.model_name

    def complete(
        self,
        messages: List[Dict[str, str]],
        json_mode: bool = False,
        temperature: Optional[float] = None,
    ) -> str:
        if self._counters["llm"] >= AGENT_MAX_LLM_CALLS:
            raise AgentLimitError(f"límite de {AGENT_MAX_LLM_CALLS} llamadas al modelo por solicitud")
        self._counters["llm"] += 1
        return self._llm.complete(messages, json_mode=json_mode, temperature=temperature)


@dataclass
class _RunContext:
    """Estado acumulado de la corrida: intención, resultado y datos para la respuesta."""

    intent: AgentIntent = AgentIntent.INCOMPLETE
    prediction: Optional[Dict[str, Any]] = None
    citations: List[KnowledgeCitation] = field(default_factory=list)
    requires_more_info: bool = False
    missing_fields: List[str] = field(default_factory=list)


def _elapsed_ms(started_at: float) -> float:
    """Milisegundos transcurridos desde la marca indicada."""
    return round((time.perf_counter() - started_at) * 1000, 2)


class AgentRunner:
    """Ejecuta el ciclo completo del agente: enrutar, ejecutar herramientas y responder."""

    def __init__(
        self,
        llm: LLMClient,
        gateway: PredictionGateway,
        knowledge_base: Optional[KnowledgeBase] = None,
        trace_path: Optional[Path] = None,
    ) -> None:
        self._llm = llm
        self._knowledge_base = knowledge_base or get_default_knowledge_base()
        self._tools = ToolRegistry(gateway, self._knowledge_base)
        self._trace_path = trace_path

    @property
    def tools(self) -> ToolRegistry:
        return self._tools

    @property
    def knowledge_documents(self) -> List[str]:
        return self._knowledge_base.documents

    def run(self, message: str) -> AgentResponse:
        """
        Atiende una solicitud del usuario y devuelve la respuesta con su traza.

        Args:
            message: Solicitud en lenguaje natural.

        Returns:
            Respuesta verificable junto con la ruta, las herramientas y los errores.
        """
        started_at = time.perf_counter()
        recorder = TraceRecorder(
            run_id=uuid4().hex[:12], message=message or "", trace_path=self._trace_path
        )
        counters: Dict[str, int] = {"llm": 0, "tools": 0}
        limited_llm = _LimitedLLM(self._llm, counters)
        context = _RunContext()
        cleaned_message = (message or "").strip()

        # Frontera del agente: se valida la entrada antes de consumir llamadas al modelo
        if len(cleaned_message.split()) < MIN_WORD_COUNT:
            missing_fields = [f"solicitud de al menos {MIN_WORD_COUNT} palabras"]
            context.requires_more_info = True
            context.missing_fields = missing_fields
            recorder.add_step(
                AgentPattern.LIMITS,
                "validacion_entrada",
                f"La solicitud tiene menos de {MIN_WORD_COUNT} palabras; se detiene antes de llamar al modelo.",
                status=TraceStatus.REJECTED,
            )
            return self._finalize(
                recorder=recorder,
                context=context,
                answer=build_incomplete_answer(missing_fields),
                counters=counters,
                started_at=started_at,
                error="Entrada rechazada por la validación de longitud",
            )

        try:
            answer = self._dispatch(cleaned_message, recorder, limited_llm, counters, context)
        except AgentLimitError as exc:
            recorder.add_step(
                AgentPattern.LIMITS, "limite_alcanzado", str(exc), status=TraceStatus.ERROR
            )
            return self._finalize(
                recorder=recorder,
                context=context,
                answer=build_limit_answer(str(exc)),
                counters=counters,
                started_at=started_at,
                error=str(exc),
            )
        except PredictionServiceError as exc:
            recorder.add_step(
                AgentPattern.TOOL_USE,
                "fallo_servicio_prediccion",
                str(exc),
                status=TraceStatus.ERROR,
            )
            return self._finalize(
                recorder=recorder,
                context=context,
                answer=build_service_failure_answer(str(exc)),
                counters=counters,
                started_at=started_at,
                error=str(exc),
            )
        except (LLMError, AgentChainError) as exc:
            recorder.add_step(
                AgentPattern.PROMPT_CHAINING,
                "fallo_modelo_lenguaje",
                str(exc),
                status=TraceStatus.ERROR,
            )
            return self._finalize(
                recorder=recorder,
                context=context,
                answer=build_technical_error_answer(str(exc)),
                counters=counters,
                started_at=started_at,
                error=str(exc),
            )

        return self._finalize(
            recorder=recorder,
            context=context,
            answer=answer,
            counters=counters,
            started_at=started_at,
        )

    def _finalize(
        self,
        *,
        recorder: TraceRecorder,
        context: _RunContext,
        answer: str,
        counters: Dict[str, int],
        started_at: float,
        error: Optional[str] = None,
    ) -> AgentResponse:
        """Construye la respuesta, la registra en disco y la retorna al usuario."""
        patterns_used: List[AgentPattern] = []
        for step in recorder.steps:
            if step.pattern not in patterns_used:
                patterns_used.append(step.pattern)

        response = AgentResponse(
            run_id=recorder.run_id,
            intent=context.intent,
            route_label=ROUTE_LABELS.get(context.intent, "Ruta no determinada"),
            patterns_used=patterns_used,
            answer=answer,
            requires_more_info=context.requires_more_info,
            missing_fields=context.missing_fields,
            tool_executions=recorder.tool_executions,
            trace=recorder.steps,
            citations=context.citations,
            prediction=context.prediction,
            llm_calls=counters["llm"],
            tool_calls=counters["tools"],
            total_latency_ms=round((time.perf_counter() - started_at) * 1000, 2),
            error=error,
        )
        recorder.persist(response)
        return response

    def _dispatch(
        self,
        message: str,
        recorder: TraceRecorder,
        llm: _LimitedLLM,
        counters: Dict[str, int],
        context: _RunContext,
    ) -> str:
        """Enruta la solicitud al especialista correspondiente (patrón 7)."""
        router_started = time.perf_counter()
        decision = classify_intent(message, llm)
        context.intent = decision.intent
        recorder.add_step(
            AgentPattern.ROUTER,
            "identificar_intencion",
            (
                f"Intención '{decision.intent.value}' con confianza {decision.confidence:.2f}. "
                f"Motivo: {decision.reason}"
            ),
            latency_ms=_elapsed_ms(router_started),
        )

        if decision.intent is AgentIntent.OUT_OF_SCOPE:
            recorder.add_step(
                AgentPattern.ROUTER,
                "derivar_fuera_de_alcance",
                "La solicitud no pertenece al dominio del agente; se responde sin ejecutar herramientas.",
            )
            return build_out_of_scope_answer()

        if decision.intent is AgentIntent.INCOMPLETE:
            context.requires_more_info = True
            context.missing_fields = decision.missing_fields
            recorder.add_step(
                AgentPattern.ROUTER,
                "solicitar_informacion",
                f"Se detiene la ejecución a la espera de: {', '.join(decision.missing_fields)}.",
            )
            return build_incomplete_answer(decision.missing_fields)

        specialists = {
            AgentIntent.REVIEW_ANALYSIS: self._run_review_specialist,
            AgentIntent.BATCH_ANALYSIS: self._run_batch_specialist,
            AgentIntent.DOCUMENTARY: self._run_documentary_specialist,
            AgentIntent.SERVICE_STATUS: self._run_status_specialist,
            AgentIntent.REPLY: self._run_reply_specialist,
            AgentIntent.ASPECT_ANALYSIS: self._run_aspects_specialist,
            AgentIntent.EXPLAIN: self._run_explain_specialist,
        }
        specialist = specialists.get(decision.intent, self._run_documentary_specialist)
        return specialist(message, recorder, llm, counters, context)

    def _execute_tool(
        self,
        recorder: TraceRecorder,
        counters: Dict[str, int],
        tool_name: str,
        arguments: Dict[str, Any],
    ) -> Tuple[ToolExecutionRecord, Dict[str, Any]]:
        """Ejecuta una herramienta respetando el límite de invocaciones por solicitud."""
        if counters["tools"] >= AGENT_MAX_TOOL_CALLS:
            raise AgentLimitError(f"límite de {AGENT_MAX_TOOL_CALLS} herramientas por solicitud")

        counters["tools"] += 1
        tool_started = time.perf_counter()
        record, payload = self._tools.execute(tool_name, arguments, step=counters["tools"])
        recorder.add_tool(record)
        recorder.add_step(
            AgentPattern.TOOL_USE,
            f"ejecutar_{tool_name}",
            f"{record.status.value}: {record.result_summary or record.error or 'sin detalle'}",
            latency_ms=_elapsed_ms(tool_started),
            status=record.status,
        )
        return record, payload

    def _run_review_specialist(
        self,
        message: str,
        recorder: TraceRecorder,
        llm: _LimitedLLM,
        counters: Dict[str, int],
        context: _RunContext,
    ) -> str:
        """Especialista de atención técnica para una reseña individual."""
        selection_started = time.perf_counter()
        selection = select_tool(
            message=message,
            intent=context.intent,
            llm=llm,
            catalogue=self._tools.catalogue_prompt(),
            allowed_tools=[TOOL_REVIEW_SENTIMENT],
        )
        recorder.add_step(
            AgentPattern.PROMPT_CHAINING,
            "seleccionar_herramienta",
            (
                "Primera llamada del encadenamiento: el modelo elige "
                f"'{selection.tool_name}' y construye sus argumentos."
            ),
            latency_ms=_elapsed_ms(selection_started),
        )

        record, payload = self._execute_tool(
            recorder, counters, selection.tool_name, selection.arguments
        )
        if record.status is TraceStatus.REJECTED:
            context.requires_more_info = True
            context.missing_fields = [record.error or "reseña completa a clasificar"]
            return build_incomplete_answer(context.missing_fields)
        if record.status is not TraceStatus.OK:
            raise PredictionServiceError(record.error or "Fallo del servicio de predicción")

        prediction = payload.get("prediction", {})
        context.prediction = prediction

        drafting_started = time.perf_counter()
        answer = draft_review_recommendation(
            message, str(payload.get("review_text", "")), prediction, llm
        )
        recorder.add_step(
            AgentPattern.PROMPT_CHAINING,
            "redactar_recomendacion",
            "Segunda llamada del encadenamiento: redacta la recomendación con el resultado real.",
            latency_ms=_elapsed_ms(drafting_started),
        )
        return answer

    def _run_batch_specialist(
        self,
        message: str,
        recorder: TraceRecorder,
        llm: _LimitedLLM,
        counters: Dict[str, int],
        context: _RunContext,
    ) -> str:
        """Especialista de atención técnica para un lote de reseñas."""
        selection_started = time.perf_counter()
        selection = select_tool(
            message=message,
            intent=context.intent,
            llm=llm,
            catalogue=self._tools.catalogue_prompt(),
            allowed_tools=[TOOL_BATCH_SENTIMENT],
        )
        recorder.add_step(
            AgentPattern.PROMPT_CHAINING,
            "seleccionar_herramienta",
            f"El modelo elige '{selection.tool_name}' para el lote de reseñas.",
            latency_ms=_elapsed_ms(selection_started),
        )

        record, payload = self._execute_tool(
            recorder, counters, selection.tool_name, selection.arguments
        )
        if record.status is TraceStatus.REJECTED:
            context.requires_more_info = True
            context.missing_fields = [record.error or "lista de reseñas a clasificar"]
            return build_incomplete_answer(context.missing_fields)
        if record.status is not TraceStatus.OK:
            raise PredictionServiceError(record.error or "Fallo del servicio de predicción")

        drafting_started = time.perf_counter()
        answer = draft_batch_summary(message, payload.get("batch_result", {}), llm)
        recorder.add_step(
            AgentPattern.PROMPT_CHAINING,
            "redactar_resumen_lote",
            "Segunda llamada del encadenamiento: resume el agregado real del clasificador.",
            latency_ms=_elapsed_ms(drafting_started),
        )
        return answer

    def _run_documentary_specialist(
        self,
        message: str,
        recorder: TraceRecorder,
        llm: _LimitedLLM,
        counters: Dict[str, int],
        context: _RunContext,
    ) -> str:
        """Especialista documental: consulta el manual interno y cita la sección."""
        formulation_started = time.perf_counter()
        query, top_k = formulate_search_query(message, llm)
        recorder.add_step(
            AgentPattern.PROMPT_CHAINING,
            "formular_consulta_busqueda",
            f"Primera llamada del encadenamiento: consulta '{query}' con top_k={top_k}.",
            latency_ms=_elapsed_ms(formulation_started),
        )

        record, payload = self._execute_tool(
            recorder,
            counters,
            TOOL_KNOWLEDGE_SEARCH,
            {"query": query, "top_k": top_k},
        )
        if record.status is not TraceStatus.OK:
            raise AgentChainError(record.error or "Fallo en la recuperación documental")

        citations = [
            KnowledgeCitation(**raw_citation) for raw_citation in payload.get("citations", [])
        ]
        context.citations = citations
        if not citations:
            recorder.add_step(
                AgentPattern.PROMPT_CHAINING,
                "sin_coincidencias_documentales",
                "El manual no cubre la consulta; se responde sin redactar contenido nuevo.",
            )
            return NO_KNOWLEDGE_ANSWER

        drafting_started = time.perf_counter()
        answer = draft_documentary_answer(
            message, [citation.model_dump() for citation in citations], llm
        )
        recorder.add_step(
            AgentPattern.PROMPT_CHAINING,
            "redactar_respuesta_con_cita",
            f"Segunda llamada del encadenamiento: redacta citando {len(citations)} sección(es).",
            latency_ms=_elapsed_ms(drafting_started),
        )
        return answer

    def _run_status_specialist(
        self,
        message: str,
        recorder: TraceRecorder,
        llm: _LimitedLLM,
        counters: Dict[str, int],
        context: _RunContext,
    ) -> str:
        """Especialista de operación: estado y métricas del servicio de clasificación."""
        selection_started = time.perf_counter()
        selection = select_tool(
            message=message,
            intent=context.intent,
            llm=llm,
            catalogue=self._tools.catalogue_prompt(),
            allowed_tools=[TOOL_SERVICE_STATUS, TOOL_MODEL_METRICS],
        )
        recorder.add_step(
            AgentPattern.PROMPT_CHAINING,
            "seleccionar_herramienta",
            f"El modelo elige '{selection.tool_name}' para consultar el servicio.",
            latency_ms=_elapsed_ms(selection_started),
        )

        record, payload = self._execute_tool(
            recorder, counters, selection.tool_name, selection.arguments
        )
        if record.status is not TraceStatus.OK:
            raise PredictionServiceError(
                record.error or "El servicio de clasificación no entregó su estado"
            )

        drafting_started = time.perf_counter()
        answer = draft_status_answer(message, payload, llm)
        recorder.add_step(
            AgentPattern.PROMPT_CHAINING,
            "redactar_estado_servicio",
            "Segunda llamada del encadenamiento: explica los valores reales del servicio.",
            latency_ms=_elapsed_ms(drafting_started),
        )
        return answer

    def _run_reply_specialist(
        self,
        message: str,
        recorder: TraceRecorder,
        llm: _LimitedLLM,
        counters: Dict[str, int],
        context: _RunContext,
    ) -> str:
        """Especialista de atención al huésped: redacta la respuesta a la reseña."""
        selection_started = time.perf_counter()
        selection = select_tool(
            message=message,
            intent=context.intent,
            llm=llm,
            catalogue=self._tools.catalogue_prompt(),
            allowed_tools=[TOOL_REVIEW_SENTIMENT],
        )
        recorder.add_step(
            AgentPattern.PROMPT_CHAINING,
            "seleccionar_herramienta",
            f"El modelo elige '{selection.tool_name}' para clasificar antes de responder.",
            latency_ms=_elapsed_ms(selection_started),
        )

        record, payload = self._execute_tool(
            recorder, counters, selection.tool_name, selection.arguments
        )
        if record.status is TraceStatus.REJECTED:
            context.requires_more_info = True
            context.missing_fields = [record.error or "reseña a responder"]
            return build_incomplete_answer(context.missing_fields)
        if record.status is not TraceStatus.OK:
            raise PredictionServiceError(record.error or "Fallo del servicio de predicción")

        prediction = payload.get("prediction", {})
        context.prediction = prediction

        drafting_started = time.perf_counter()
        answer = draft_guest_reply(
            message, str(payload.get("review_text", "")), prediction, llm
        )
        recorder.add_step(
            AgentPattern.PROMPT_CHAINING,
            "redactar_respuesta_huesped",
            "Segunda llamada del encadenamiento: redacta la réplica usando la polaridad real.",
            latency_ms=_elapsed_ms(drafting_started),
        )
        return answer

    def _run_aspects_specialist(
        self,
        message: str,
        recorder: TraceRecorder,
        llm: _LimitedLLM,
        counters: Dict[str, int],
        context: _RunContext,
    ) -> str:
        """Especialista de diagnóstico: detecta los temas de la reseña."""
        selection_started = time.perf_counter()
        selection = select_tool(
            message=message,
            intent=context.intent,
            llm=llm,
            catalogue=self._tools.catalogue_prompt(),
            allowed_tools=[TOOL_DETECT_ASPECTS],
        )
        recorder.add_step(
            AgentPattern.PROMPT_CHAINING,
            "seleccionar_herramienta",
            f"El modelo elige '{selection.tool_name}' para detectar los temas.",
            latency_ms=_elapsed_ms(selection_started),
        )

        record, payload = self._execute_tool(
            recorder, counters, selection.tool_name, selection.arguments
        )
        if record.status is TraceStatus.REJECTED:
            context.requires_more_info = True
            context.missing_fields = [record.error or "reseña a diagnosticar"]
            return build_incomplete_answer(context.missing_fields)
        if record.status is not TraceStatus.OK:
            raise AgentChainError(record.error or "Fallo en la detección de aspectos")

        aspects = payload.get("aspects", [])
        drafting_started = time.perf_counter()
        answer = draft_aspects_answer(
            message, str(payload.get("review_text", "")), aspects, llm
        )
        recorder.add_step(
            AgentPattern.PROMPT_CHAINING,
            "redactar_diagnostico_temas",
            f"Segunda llamada del encadenamiento: diagnostica {len(aspects)} tema(s) detectado(s).",
            latency_ms=_elapsed_ms(drafting_started),
        )
        return answer

    def _run_explain_specialist(
        self,
        message: str,
        recorder: TraceRecorder,
        llm: _LimitedLLM,
        counters: Dict[str, int],
        context: _RunContext,
    ) -> str:
        """Especialista de explicabilidad: explica el desglose del pipeline."""
        selection_started = time.perf_counter()
        selection = select_tool(
            message=message,
            intent=context.intent,
            llm=llm,
            catalogue=self._tools.catalogue_prompt(),
            allowed_tools=[TOOL_EXPLAIN],
        )
        recorder.add_step(
            AgentPattern.PROMPT_CHAINING,
            "seleccionar_herramienta",
            f"El modelo elige '{selection.tool_name}' para explicar la clasificación.",
            latency_ms=_elapsed_ms(selection_started),
        )

        record, payload = self._execute_tool(
            recorder, counters, selection.tool_name, selection.arguments
        )
        if record.status is TraceStatus.REJECTED:
            context.requires_more_info = True
            context.missing_fields = [record.error or "reseña a explicar"]
            return build_incomplete_answer(context.missing_fields)
        if record.status is not TraceStatus.OK:
            raise PredictionServiceError(record.error or "Fallo al obtener el desglose del pipeline")

        drafting_started = time.perf_counter()
        answer = draft_explanation_answer(
            message,
            str(payload.get("review_text", "")),
            payload.get("nlp_steps", {}),
            llm,
        )
        recorder.add_step(
            AgentPattern.PROMPT_CHAINING,
            "redactar_explicacion",
            "Segunda llamada del encadenamiento: explica el desglose real del pipeline.",
            latency_ms=_elapsed_ms(drafting_started),
        )
        return answer
