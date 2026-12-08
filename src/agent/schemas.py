"""
Esquemas del agente de reputación hotelera.

Definen el contrato de entrada y salida del agente, además de las estructuras de
trazabilidad que permiten reproducir cada ejecución durante la demostración.
"""

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

from src.config import AGENT_MAX_MESSAGE_LENGTH, MIN_WORD_COUNT


class AgentIntent(str, Enum):
    """Intenciones que el enrutador puede seleccionar para derivar a un especialista."""

    REVIEW_ANALYSIS = "analisis_resena"
    BATCH_ANALYSIS = "analisis_lote"
    DOCUMENTARY = "consulta_documental"
    SERVICE_STATUS = "estado_servicio"
    REPLY = "responder_resena"
    ASPECT_ANALYSIS = "analizar_aspectos"
    EXPLAIN = "explicar_clasificacion"
    INCOMPLETE = "solicitud_incompleta"
    OUT_OF_SCOPE = "fuera_de_alcance"


class AgentPattern(str, Enum):
    """Patrones agénticos implementados; la traza indica cuál intervino en cada paso."""

    ROUTER = "router_y_especialistas"
    TOOL_USE = "tool_use"
    PROMPT_CHAINING = "prompt_chaining"
    LIMITS = "limites_y_validacion"


class TraceStatus(str, Enum):
    """Estado de un paso de la traza."""

    OK = "ok"
    ERROR = "error"
    REJECTED = "rejected"


class AgentRequest(BaseModel):
    """Solicitud del usuario al agente en lenguaje natural."""

    message: str = Field(
        ...,
        description="Solicitud en español dirigida al agente de reputación hotelera",
        min_length=1,
        max_length=AGENT_MAX_MESSAGE_LENGTH,
        examples=[
            "Analiza esta reseña: el hotel fue una maravilla, la comida deliciosa y el personal muy atento.",
            "¿Qué protocolo aplico cuando un huésped reporta ruido nocturno?",
        ],
    )

    @field_validator("message")
    @classmethod
    def validate_non_empty_message(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("La solicitud no puede estar vacía o contener solo espacios en blanco.")
        return stripped


class KnowledgeCitation(BaseModel):
    """Fragmento documental recuperado y citado por el especialista documental."""

    document: str = Field(..., description="Nombre del documento del manual")
    section: str = Field(..., description="Sección citada del documento")
    snippet: str = Field(..., description="Extracto textual recuperado")
    score: float = Field(..., description="Puntaje de relevancia de la recuperación")


class ToolExecutionRecord(BaseModel):
    """Registro de una herramienta ejecutada por el agente."""

    step: int = Field(..., description="Orden de ejecución dentro de la corrida")
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    status: TraceStatus = TraceStatus.OK
    result_summary: str = Field(default="", description="Resumen legible del resultado real")
    error: Optional[str] = Field(default=None, description="Detalle del error o rechazo")
    latency_ms: float = 0.0


class TraceStep(BaseModel):
    """Paso de razonamiento o decisión registrado para reproducir la demostración."""

    step: int
    pattern: AgentPattern
    name: str
    detail: str
    status: TraceStatus = TraceStatus.OK
    latency_ms: float = 0.0


class AgentResponse(BaseModel):
    """Resultado verificable entregado al usuario y evidencia de la ejecución."""

    run_id: str
    intent: AgentIntent
    route_label: str = Field(..., description="Especialista que atendió la solicitud")
    patterns_used: List[AgentPattern] = Field(default_factory=list)
    answer: str
    requires_more_info: bool = Field(
        default=False,
        description="Indica si el agente pausó el flujo para pedir información adicional",
    )
    missing_fields: List[str] = Field(default_factory=list)
    tool_executions: List[ToolExecutionRecord] = Field(default_factory=list)
    trace: List[TraceStep] = Field(default_factory=list)
    citations: List[KnowledgeCitation] = Field(default_factory=list)
    prediction: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Resultado real del clasificador del primer parcial",
    )
    llm_calls: int = 0
    tool_calls: int = 0
    total_latency_ms: float = 0.0
    error: Optional[str] = None


class AgentTraceRecord(BaseModel):
    """Registro completo persistido en logs/agent_runs.jsonl."""

    run_id: str
    timestamp: str
    message: str
    intent: AgentIntent
    route_label: str
    patterns_used: List[AgentPattern] = Field(default_factory=list)
    answer: str
    requires_more_info: bool = False
    missing_fields: List[str] = Field(default_factory=list)
    tool_executions: List[ToolExecutionRecord] = Field(default_factory=list)
    trace: List[TraceStep] = Field(default_factory=list)
    citations: List[KnowledgeCitation] = Field(default_factory=list)
    llm_calls: int = 0
    tool_calls: int = 0
    total_latency_ms: float = 0.0
    error: Optional[str] = None


class AgentToolInfo(BaseModel):
    """Descripción pública de una herramienta disponible para el agente."""

    name: str
    description: str
    parameters: Dict[str, Any] = Field(default_factory=dict)
    pattern: str


class AgentInfoResponse(BaseModel):
    """Capacidades, patrones y límites vigentes del agente."""

    agent_name: str
    agent_version: str
    llm_model: str
    llm_configured: bool
    llm_base_url: str
    patterns: List[str] = Field(default_factory=list)
    tools: List[AgentToolInfo] = Field(default_factory=list)
    limits: Dict[str, Any] = Field(default_factory=dict)
    min_word_count: int = MIN_WORD_COUNT
    knowledge_documents: List[str] = Field(default_factory=list)
