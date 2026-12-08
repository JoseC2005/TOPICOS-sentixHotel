"""
Endpoints REST del agente de reputación hotelera.

Expone el agente a la aplicación web, publica sus capacidades y límites vigentes y
permite recuperar la traza de cualquier ejecución para reproducir la demostración.
"""

from functools import lru_cache
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.agent.gateways import build_default_gateway
from src.agent.knowledge import get_default_knowledge_base
from src.agent.llm_client import LLMConfig, LLMNotConfiguredError, OpenAICompatibleClient
from src.agent.prompts import PATTERN_LABELS
from src.agent.runner import AgentRunner
from src.agent.schemas import (
    AgentInfoResponse,
    AgentRequest,
    AgentResponse,
    AgentToolInfo,
    AgentTraceRecord,
)
from src.agent.tools import ToolRegistry
from src.agent.tracing import get_run as get_trace_record
from src.agent.tracing import list_runs
from src.config import (
    AGENT_INTENT_CONFIDENCE_THRESHOLD,
    AGENT_KNOWLEDGE_TOP_K,
    AGENT_MAX_BATCH_REVIEWS,
    AGENT_MAX_LLM_CALLS,
    AGENT_MAX_MESSAGE_LENGTH,
    AGENT_MAX_TOOL_CALLS,
    AGENT_NAME,
    AGENT_VERSION,
    LLM_API_KEY_ENV_VAR,
    LLM_BASE_URL_ENV_VAR,
    LLM_MODEL_ENV_VAR,
    MAX_TEXT_LENGTH,
    MIN_WORD_COUNT,
)

router = APIRouter(prefix="/api/agent", tags=["Agente IA"])


@lru_cache(maxsize=1)
def build_agent_runner() -> AgentRunner:
    """
    Construye el agente por defecto: modelo del entorno y servicio REST del primer parcial.

    Se cachea para reutilizar el índice documental entre solicitudes. Las pruebas
    reemplazan esta dependencia para no depender de un proveedor externo.
    """
    llm_client = OpenAICompatibleClient()
    return AgentRunner(llm=llm_client, gateway=build_default_gateway())


def get_agent_runner() -> Optional[AgentRunner]:
    """
    Dependencia de FastAPI que entrega el agente configurado.

    Retorna None cuando falta la configuración del modelo en lugar de lanzar la
    excepción, para que la validación del cuerpo de la solicitud se aplique primero.
    """
    try:
        return build_agent_runner()
    except LLMNotConfiguredError:
        return None



@router.get("/info", response_model=AgentInfoResponse)
def get_agent_info() -> AgentInfoResponse:
    """Publica patrones, herramientas, límites y base documental del agente."""
    llm_config = LLMConfig.from_env()
    knowledge_base = get_default_knowledge_base()
    registry = ToolRegistry(gateway=build_default_gateway(), knowledge_base=knowledge_base)

    return AgentInfoResponse(
        agent_name=AGENT_NAME,
        agent_version=AGENT_VERSION,
        llm_model=llm_config.model,
        llm_configured=llm_config.is_configured,
        llm_base_url=llm_config.base_url,
        patterns=[label for label in PATTERN_LABELS.values()],
        tools=[
            AgentToolInfo(
                name=definition.name,
                description=definition.description,
                parameters=definition.parameters,
                pattern=definition.pattern.value,
            )
            for definition in registry.definitions()
        ],
        limits={
            "max_llm_calls": AGENT_MAX_LLM_CALLS,
            "max_tool_calls": AGENT_MAX_TOOL_CALLS,
            "max_batch_reviews": AGENT_MAX_BATCH_REVIEWS,
            "max_message_length": AGENT_MAX_MESSAGE_LENGTH,
            "max_text_length": MAX_TEXT_LENGTH,
            "intent_confidence_threshold": AGENT_INTENT_CONFIDENCE_THRESHOLD,
            "knowledge_top_k": AGENT_KNOWLEDGE_TOP_K,
        },
        min_word_count=MIN_WORD_COUNT,
        knowledge_documents=knowledge_base.documents,
    )


@router.post("/chat", response_model=AgentResponse)
def chat_with_agent(
    request: AgentRequest,
    runner: Optional[AgentRunner] = Depends(get_agent_runner),
) -> AgentResponse:
    """Atiende una solicitud en lenguaje natural y devuelve respuesta más traza."""
    if runner is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "El modelo de lenguaje del agente no está configurado. Defina "
                f"{LLM_API_KEY_ENV_VAR} (y opcionalmente {LLM_MODEL_ENV_VAR} y "
                f"{LLM_BASE_URL_ENV_VAR}) en el archivo .env del proyecto."
            ),
        )
    return runner.run(request.message)



@router.get("/trace/{run_id}", response_model=AgentTraceRecord)
def get_agent_trace(run_id: str) -> AgentTraceRecord:
    """Recupera el registro completo de una ejecución por su identificador."""
    record = get_trace_record(run_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No se encontró la ejecución '{run_id}' en el registro.",
        )
    return record


@router.get("/runs", response_model=List[AgentTraceRecord])
def get_recent_runs(limit: int = Query(default=10, ge=1, le=50)) -> List[AgentTraceRecord]:
    """Lista las ejecuciones más recientes conservadas en memoria."""
    return list_runs(limit)
