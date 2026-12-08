"""
Pruebas del agente de IA: enrutamiento, uso de herramientas, encadenamiento y límites.

El modelo de lenguaje se reemplaza por un doble programado para que los casos sean
deterministas y reproducibles sin credenciales externas. Las herramientas sí se ejecutan
de forma real: el clasificador del primer parcial (artefacto serializado) y el manual
interno de reputación hotelera.
"""

import json
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from api.agent_routes import get_agent_runner
from api.main import app
from src.agent.gateways import LocalArtifactGateway, PredictionServiceError
from src.agent.knowledge import KnowledgeBase, get_default_knowledge_base
from src.agent.llm_client import LLMError
from src.agent.runner import AgentRunner
from src.agent.schemas import AgentIntent, AgentPattern
from src.agent.tools import (
    TOOL_DETECT_ASPECTS,
    TOOL_EXPLAIN,
    TOOL_KNOWLEDGE_SEARCH,
    TOOL_REVIEW_SENTIMENT,
)

REVIEW_TEXT = (
    "Pesima atencion en recepcion, la habitacion olia a humedad, no nos cambiaron "
    "las sabanas y no volveria jamas."
)


class ScriptedLLM:
    """Doble del modelo de lenguaje que devuelve respuestas programadas en orden."""

    def __init__(self, responses: List[Any]) -> None:
        self._responses = list(responses)
        self.calls: List[List[Dict[str, str]]] = []

    @property
    def model_name(self) -> str:
        return "scripted-llm"

    def complete(
        self,
        messages: List[Dict[str, str]],
        json_mode: bool = False,
        temperature: Optional[float] = None,
    ) -> str:
        self.calls.append(messages)
        if not self._responses:
            raise LLMError(
                "Guion del modelo agotado: la ejecución hizo más llamadas de las previstas."
            )
        response = self._responses.pop(0)
        return response if isinstance(response, str) else json.dumps(response)


class FailingGateway:
    """Puerta que simula la caída del servicio de predicción del primer parcial."""

    error_message = "El servicio de clasificación respondió HTTP 503: el modelo no está cargado."

    def predict(self, text: str) -> Dict[str, Any]:
        raise PredictionServiceError(self.error_message)

    def predict_batch(self, texts: List[str]) -> Dict[str, Any]:
        raise PredictionServiceError(self.error_message)

    def runtime_config(self) -> Dict[str, Any]:
        raise PredictionServiceError(self.error_message)

    def metrics(self) -> Dict[str, Any]:
        raise PredictionServiceError(self.error_message)


@pytest.fixture(scope="module")
def gateway() -> LocalArtifactGateway:
    return LocalArtifactGateway()


@pytest.fixture(scope="module")
def knowledge_base() -> KnowledgeBase:
    return get_default_knowledge_base()


@pytest.fixture
def trace_file(tmp_path):
    return tmp_path / "agent_runs.jsonl"


def _router_response(intent: str, confidence: float, missing: List[str] = None) -> Dict[str, Any]:
    return {
        "intent": intent,
        "confidence": confidence,
        "reason": "Decisión del enrutador para la prueba",
        "missing_fields": missing or [],
    }


def _build_runner(llm, gateway, knowledge_base, trace_file) -> AgentRunner:
    return AgentRunner(
        llm=llm,
        gateway=gateway,
        knowledge_base=knowledge_base,
        trace_path=trace_file,
    )


def test_caso_1_resena_usa_el_clasificador_del_primer_parcial(
    gateway, knowledge_base, trace_file
):
    """Solicitud válida que utiliza el modelo del primer parcial en el flujo principal."""
    llm = ScriptedLLM(
        [
            _router_response("analisis_resena", 0.94),
            {"tool": TOOL_REVIEW_SENTIMENT, "arguments": {"text": REVIEW_TEXT}},
            "La resena es negativa; se sugiere responder en 48 horas y revisar la humedad.",
        ]
    )
    runner = _build_runner(llm, gateway, knowledge_base, trace_file)

    response = runner.run(f"Analiza esta resena: {REVIEW_TEXT}")

    expected_prediction = gateway.predict(REVIEW_TEXT)
    assert response.intent is AgentIntent.REVIEW_ANALYSIS
    assert response.prediction is not None
    assert response.prediction["sentiment_label"] == expected_prediction["sentiment_label"]
    assert response.prediction["sentiment_class"] == expected_prediction["sentiment_class"]
    assert response.prediction["confidence"] == expected_prediction["confidence"]

    assert response.tool_calls == 1
    tool_record = response.tool_executions[0]
    assert tool_record.tool_name == TOOL_REVIEW_SENTIMENT
    assert tool_record.status.value == "ok"
    assert tool_record.arguments["text"] == REVIEW_TEXT

    assert response.llm_calls == 3
    assert response.requires_more_info is False
    assert set(response.patterns_used) == {
        AgentPattern.ROUTER,
        AgentPattern.TOOL_USE,
        AgentPattern.PROMPT_CHAINING,
    }

    # El segundo eslabón del encadenamiento recibe el resultado real de la herramienta
    drafting_prompt = llm.calls[-1][-1]["content"]
    assert expected_prediction["sentiment_label"] in drafting_prompt
    assert REVIEW_TEXT in drafting_prompt

    # La ejecución queda registrada para reproducir la demostración
    assert trace_file.exists()
    first_record = json.loads(trace_file.read_text(encoding="utf-8").splitlines()[0])
    assert first_record["run_id"] == response.run_id
    assert first_record["route_label"] == response.route_label
    assert first_record["tool_executions"][0]["tool_name"] == TOOL_REVIEW_SENTIMENT


def test_caso_2_ruta_documental_recupera_y_cita_la_seccion(
    gateway, knowledge_base, trace_file
):
    """Solicitud válida que activa otro especialista y evidencia el encadenamiento."""
    llm = ScriptedLLM(
        [
            _router_response("consulta_documental", 0.91),
            {"query": "wifi conectividad falla de conexion en la habitacion", "top_k": 2},
            (
                "Comprueba si la falla afecta a otros equipos antes de reiniciar el punto de "
                "acceso. Fuente: 02_quejas_operativas.md · Wifi y conectividad"
            ),
        ]
    )
    runner = _build_runner(llm, gateway, knowledge_base, trace_file)

    response = runner.run(
        "Que hago si un huesped reporta que el wifi no funciona en su habitacion?"
    )

    assert response.intent is AgentIntent.DOCUMENTARY
    assert response.prediction is None
    assert response.citations, "El especialista documental debe recuperar fragmentos"
    assert response.citations[0].section == "Wifi y conectividad"
    assert response.tool_executions[0].tool_name == TOOL_KNOWLEDGE_SEARCH
    assert "Fuente:" in response.answer
    assert set(response.patterns_used) == {
        AgentPattern.ROUTER,
        AgentPattern.TOOL_USE,
        AgentPattern.PROMPT_CHAINING,
    }


def test_caso_3_solicitud_incompleta_pide_informacion(gateway, knowledge_base, trace_file):
    """Solicitud incompleta: el agente pausa la ejecución y pide el dato faltante."""
    llm = ScriptedLLM(
        [
            _router_response(
                "solicitud_incompleta", 0.87, missing=["texto completo de la resena"]
            )
        ]
    )
    runner = _build_runner(llm, gateway, knowledge_base, trace_file)

    response = runner.run("Necesito el analisis de sentimiento de una resena.")

    assert response.intent is AgentIntent.INCOMPLETE
    assert response.requires_more_info is True
    assert response.missing_fields == ["texto completo de la resena"]
    assert response.llm_calls == 1
    assert response.tool_calls == 0
    assert response.tool_executions == []
    assert "Necesito información adicional" in response.answer


def test_caso_4_solicitud_fuera_de_alcance(gateway, knowledge_base, trace_file):
    """Solicitud fuera del alcance: se rechaza sin ejecutar herramientas."""
    llm = ScriptedLLM([_router_response("fuera_de_alcance", 0.96)])
    runner = _build_runner(llm, gateway, knowledge_base, trace_file)

    response = runner.run("Quiero reservar una habitacion doble para el proximo fin de semana.")

    assert response.intent is AgentIntent.OUT_OF_SCOPE
    assert response.tool_calls == 0
    assert response.tool_executions == []
    assert "fuera del alcance" in response.answer.lower()
    assert response.error is None


def test_caso_5_fallo_del_servicio_de_prediccion(knowledge_base, trace_file):
    """Fallo del servicio de predicción: respuesta clara para el usuario y error trazado."""
    llm = ScriptedLLM(
        [
            _router_response("analisis_resena", 0.93),
            {"tool": TOOL_REVIEW_SENTIMENT, "arguments": {"text": REVIEW_TEXT}},
        ]
    )
    runner = _build_runner(llm, FailingGateway(), knowledge_base, trace_file)

    response = runner.run(f"Analiza esta resena: {REVIEW_TEXT}")

    assert response.intent is AgentIntent.REVIEW_ANALYSIS
    assert response.prediction is None
    assert response.error is not None
    assert "503" in response.error
    assert "no está disponible" in response.answer
    assert response.tool_executions[0].status.value == "error"
    assert response.llm_calls == 2  # enrutador y selección; no se redacta sin resultado real

    assert trace_file.exists()
    stored_record = json.loads(trace_file.read_text(encoding="utf-8").splitlines()[0])
    assert stored_record["error"] == response.error


def test_caso_6_limite_de_llamadas_detiene_la_ejecucion(
    gateway, knowledge_base, trace_file, monkeypatch
):
    """Los límites acotan las llamadas al modelo por ejecución."""
    monkeypatch.setattr("src.agent.runner.AGENT_MAX_LLM_CALLS", 1)
    llm = ScriptedLLM([_router_response("analisis_resena", 0.92)])
    runner = _build_runner(llm, gateway, knowledge_base, trace_file)

    response = runner.run(f"Analiza esta resena: {REVIEW_TEXT}")

    assert response.llm_calls == 1
    assert response.tool_calls == 0
    assert response.error is not None
    assert "límite" in response.error
    assert "Se alcanzó el límite de ejecución" in response.answer


def test_caso_7_endpoint_del_agente_expone_capacidades_y_traza(
    gateway, knowledge_base, trace_file
):
    """La aplicación web accede al agente y recupera la traza de la ejecución."""
    client = TestClient(app)

    info_response = client.get("/api/agent/info")
    assert info_response.status_code == 200
    info_payload = info_response.json()
    assert info_payload["agent_name"]
    assert any(tool["name"] == TOOL_REVIEW_SENTIMENT for tool in info_payload["tools"])
    assert info_payload["limits"]["max_llm_calls"] > 0
    assert info_payload["knowledge_documents"]

    llm = ScriptedLLM(
        [
            _router_response("analisis_resena", 0.9),
            {"tool": TOOL_REVIEW_SENTIMENT, "arguments": {"text": REVIEW_TEXT}},
            "Recomendacion redactada a partir del resultado real del clasificador.",
        ]
    )
    runner = _build_runner(llm, gateway, knowledge_base, trace_file)
    app.dependency_overrides[get_agent_runner] = lambda: runner
    try:
        chat_response = client.post(
            "/api/agent/chat", json={"message": f"Analiza esta resena: {REVIEW_TEXT}"}
        )
    finally:
        app.dependency_overrides.clear()

    assert chat_response.status_code == 200
    payload = chat_response.json()
    assert payload["intent"] == "analisis_resena"
    assert payload["prediction"]["sentiment_label"] in {"Positivo", "Negativo"}
    assert payload["tool_executions"][0]["status"] == "ok"

    trace_response = client.get(f"/api/agent/trace/{payload['run_id']}")
    assert trace_response.status_code == 200
    trace_payload = trace_response.json()
    assert trace_payload["run_id"] == payload["run_id"]
    assert trace_payload["patterns_used"]


def test_caso_8_endpoint_rechaza_solicitudes_invalidas():
    """La validación de frontera rechaza mensajes vacíos antes de llamar al agente."""
    client = TestClient(app)

    empty_response = client.post("/api/agent/chat", json={"message": "   "})
    assert empty_response.status_code == 422

    long_response = client.post("/api/agent/chat", json={"message": "palabra " * 500})
    assert long_response.status_code == 422


def test_caso_9_responder_resena_redacta_para_el_huesped(
    gateway, knowledge_base, trace_file
):
    """Nueva funcionalidad: redactar una respuesta profesional al huésped."""
    drafted_reply = (
        "Gracias por su comentario. Lamentamos lo ocurrido y revisaremos la humedad de "
        "inmediato. Equipo del hotel"
    )
    llm = ScriptedLLM(
        [
            _router_response("responder_resena", 0.93),
            {"tool": TOOL_REVIEW_SENTIMENT, "arguments": {"text": REVIEW_TEXT}},
            drafted_reply,
        ]
    )
    runner = _build_runner(llm, gateway, knowledge_base, trace_file)

    response = runner.run(f"Redactame una respuesta para esta resena: {REVIEW_TEXT}")

    assert response.intent is AgentIntent.REPLY
    assert response.prediction is not None
    assert response.prediction["sentiment_label"] == gateway.predict(REVIEW_TEXT)["sentiment_label"]
    assert response.tool_executions[0].tool_name == TOOL_REVIEW_SENTIMENT
    assert response.answer == drafted_reply
    assert "Equipo del hotel" in response.answer


def test_caso_10_detectar_aspectos_de_la_resena(gateway, knowledge_base, trace_file):
    """Nueva funcionalidad: detectar los temas operativos de una reseña."""
    llm = ScriptedLLM(
        [
            _router_response("analizar_aspectos", 0.91),
            {"tool": TOOL_DETECT_ASPECTS, "arguments": {"text": REVIEW_TEXT}},
            "Temas detectados: limpieza e higiene y atención en recepción.",
        ]
    )
    runner = _build_runner(llm, gateway, knowledge_base, trace_file)

    response = runner.run(f"De que temas se queja esta resena: {REVIEW_TEXT}")

    assert response.intent is AgentIntent.ASPECT_ANALYSIS
    assert response.prediction is None
    tool_record = response.tool_executions[0]
    assert tool_record.tool_name == TOOL_DETECT_ASPECTS
    assert tool_record.status.value == "ok"
    assert "Atención en recepción" in tool_record.result_summary
    assert "Limpieza e higiene" in tool_record.result_summary


def test_caso_11_explicar_la_clasificacion(gateway, knowledge_base, trace_file):
    """Nueva funcionalidad: explicar por qué el pipeline clasificó la reseña."""
    llm = ScriptedLLM(
        [
            _router_response("explicar_clasificacion", 0.92),
            {"tool": TOOL_EXPLAIN, "arguments": {"text": REVIEW_TEXT}},
            "El pipeline normalizó el texto, conservó las negaciones y aplicó lematización.",
        ]
    )
    runner = _build_runner(llm, gateway, knowledge_base, trace_file)

    response = runner.run(f"Por que la clasifico como negativa esta resena: {REVIEW_TEXT}")

    assert response.intent is AgentIntent.EXPLAIN
    assert response.prediction is None
    tool_record = response.tool_executions[0]
    assert tool_record.tool_name == TOOL_EXPLAIN
    assert tool_record.status.value == "ok"
    assert "tokens" in tool_record.result_summary
    assert "morfología" in tool_record.result_summary


def test_agente_info_publica_las_herramientas_nuevas():
    """/api/agent/info expone también las herramientas de aspectos y explicación."""
    client = TestClient(app)
    info = client.get("/api/agent/info")
    assert info.status_code == 200
    tool_names = {tool["name"] for tool in info.json()["tools"]}
    assert TOOL_DETECT_ASPECTS in tool_names
    assert TOOL_EXPLAIN in tool_names
