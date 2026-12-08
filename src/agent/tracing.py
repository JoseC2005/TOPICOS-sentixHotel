"""
Registro reproducible de ejecuciones del agente.

Cada corrida se escribe como una línea JSON en logs/agent_runs.jsonl y se conserva en
memoria para consultarla de inmediato desde la interfaz web. La traza incluye la ruta
seleccionada, las herramientas ejecutadas con sus argumentos, sus resultados y los
errores, que es exactamente la evidencia exigida para reproducir la demostración.
"""

import json
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from src.agent.schemas import (
    AgentPattern,
    AgentResponse,
    AgentTraceRecord,
    ToolExecutionRecord,
    TraceStatus,
    TraceStep,
)
from src.config import AGENT_TRACE_MAX_RUNS_IN_MEMORY, AGENT_TRACE_PATH

# Caché en memoria de las últimas corridas para respuesta inmediata en la interfaz
_RUN_CACHE: "OrderedDict[str, AgentTraceRecord]" = OrderedDict()


class TraceRecorder:
    """Acumula los pasos de una corrida y la persiste al finalizar."""

    def __init__(
        self, run_id: str, message: str, trace_path: Optional[Path] = None
    ) -> None:
        self.run_id = run_id
        self.message = message
        self._trace_path = Path(trace_path) if trace_path is not None else Path(AGENT_TRACE_PATH)
        self.steps: List[TraceStep] = []
        self.tool_executions: List[ToolExecutionRecord] = []

    def add_step(
        self,
        pattern: AgentPattern,
        name: str,
        detail: str,
        latency_ms: float = 0.0,
        status: TraceStatus = TraceStatus.OK,
    ) -> TraceStep:
        """Registra un paso de decisión, razonamiento o límite aplicado."""
        step = TraceStep(
            step=len(self.steps) + 1,
            pattern=pattern,
            name=name,
            detail=detail,
            status=status,
            latency_ms=round(latency_ms, 2),
        )
        self.steps.append(step)
        return step

    def add_tool(self, record: ToolExecutionRecord) -> None:
        """Registra la ejecución de una herramienta con su resultado o error."""
        self.tool_executions.append(record)

    def persist(self, response: AgentResponse) -> AgentTraceRecord:
        """Construye el registro final, lo cachea y lo anexa al archivo JSONL."""
        record = AgentTraceRecord(
            run_id=response.run_id,
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            message=self.message,
            intent=response.intent,
            route_label=response.route_label,
            patterns_used=response.patterns_used,
            answer=response.answer,
            requires_more_info=response.requires_more_info,
            missing_fields=response.missing_fields,
            tool_executions=response.tool_executions,
            trace=response.trace,
            citations=response.citations,
            llm_calls=response.llm_calls,
            tool_calls=response.tool_calls,
            total_latency_ms=response.total_latency_ms,
            error=response.error,
        )
        _cache_record(record)
        self._append_to_file(record)
        return record

    def _append_to_file(self, record: AgentTraceRecord) -> None:
        """Escribe la corrida en disco sin interrumpir la respuesta si falla."""
        try:
            self._trace_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._trace_path, "a", encoding="utf-8") as trace_file:
                trace_file.write(json.dumps(record.model_dump(mode="json"), ensure_ascii=False) + "\n")
        except OSError:
            # El registro en memoria sigue disponible para la interfaz y la defensa
            return


def _cache_record(record: AgentTraceRecord) -> None:
    """Mantiene en memoria las últimas corridas en orden de llegada."""
    _RUN_CACHE[record.run_id] = record
    while len(_RUN_CACHE) > AGENT_TRACE_MAX_RUNS_IN_MEMORY:
        _RUN_CACHE.popitem(last=False)


def get_run(run_id: str) -> Optional[AgentTraceRecord]:
    """
    Recupera una corrida por identificador.

    Primero consulta la caché en memoria y, si no está, busca en el archivo JSONL para
    permitir reproducir ejecuciones de sesiones anteriores.
    """
    cached = _RUN_CACHE.get(run_id)
    if cached is not None:
        return cached

    trace_path = Path(AGENT_TRACE_PATH)
    if not trace_path.exists():
        return None
    try:
        with open(trace_path, "r", encoding="utf-8") as trace_file:
            for line in trace_file:
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if payload.get("run_id") == run_id:
                    return AgentTraceRecord(**payload)
    except OSError:
        return None
    return None


def list_runs(limit: int = 10) -> List[AgentTraceRecord]:
    """Lista las corridas más recientes registradas en memoria, de la más nueva a la más antigua."""
    records = list(_RUN_CACHE.values())
    records.reverse()
    return records[: max(1, limit)]
