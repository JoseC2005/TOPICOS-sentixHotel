"""
Demostración por consola del agente de reputación hotelera.

Uso:
    python -m src.agent.cli "Analiza esta reseña: el hotel superó nuestras expectativas..."
    python -m src.agent.cli            (ejecuta las solicitudes de ejemplo)

Requiere la configuración del modelo de lenguaje (SENTIX_LLM_API_KEY o un proveedor
local). Por defecto consume la API del primer parcial en ejecución; con
SENTIX_AGENT_GATEWAY=local utiliza directamente el artefacto serializado.
"""

import sys
from typing import List

from src.agent.gateways import build_default_gateway
from src.agent.llm_client import LLMNotConfiguredError, OpenAICompatibleClient
from src.agent.runner import AgentRunner
from src.agent.schemas import AgentResponse


def _force_utf8_output() -> None:
    """
    Reconvierte la salida estándar a UTF-8 para no romper al imprimir respuestas
    que incluyen caracteres fuera del mapa de la consola de Windows (cp1252).
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                continue

EXAMPLE_REQUESTS: List[str] = [
    (
        "Analiza esta reseña: el hotel superó todas nuestras expectativas, las habitaciones "
        "muy amplias y el personal muy atento y educado."
    ),
    "Que protocolo aplico cuando un huesped reporta fallas de wifi en la habitacion?",
    "Necesito el analisis de sentimiento de una resena.",
    "Quiero reservar una habitacion doble para el proximo fin de semana.",
]


def _print_response(response: AgentResponse) -> None:
    """Imprime la respuesta y la traza de la ejecución en formato legible."""
    print("=" * 72)
    print(f"RUN ID: {response.run_id}")
    print(f"RUTA SELECCIONADA: {response.route_label}  (intencion: {response.intent.value})")
    print(f"PATRONES: {', '.join(pattern.value for pattern in response.patterns_used)}")
    print(f"LLAMADAS AL MODELO: {response.llm_calls} | HERRAMIENTAS: {response.tool_calls}")

    print("-" * 72)
    print("TRAZA DE EJECUCION:")
    for step in response.trace:
        print(f"  [{step.step}] {step.pattern.value} :: {step.name} ({step.status.value})")
        print(f"      {step.detail}")
    for tool in response.tool_executions:
        arguments = ", ".join(f"{key}={str(value)[:60]}" for key, value in tool.arguments.items())
        print(f"  [tool {tool.step}] {tool.tool_name} ({tool.status.value}) args: {arguments}")
        print(f"      resultado: {tool.result_summary or tool.error}")

    if response.citations:
        print("-" * 72)
        print("FUENTES CITADAS:")
        for citation in response.citations:
            print(f"  {citation.document} · {citation.section} (score {citation.score})")

    print("-" * 72)
    print("RESPUESTA:")
    print(response.answer)

    if response.error:
        print("-" * 72)
        print(f"ERROR REGISTRADO: {response.error}")
    print("=" * 72 + "\n")


def main(argv: List[str]) -> int:
    """Punto de entrada de la demostración por consola."""
    _force_utf8_output()
    requests = [" ".join(argv)] if argv else EXAMPLE_REQUESTS

    try:
        llm_client = OpenAICompatibleClient()
    except LLMNotConfiguredError as exc:
        print(f"[Configuracion] {exc}")
        return 1

    runner = AgentRunner(llm=llm_client, gateway=build_default_gateway())
    last_exit_code = 0

    for message in requests:
        print(f"\nSOLICITUD DEL USUARIO: {message}\n")
        response = runner.run(message)
        _print_response(response)
        if response.error:
            last_exit_code = 1

    return last_exit_code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
