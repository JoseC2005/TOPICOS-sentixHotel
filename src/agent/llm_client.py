"""
Cliente de modelo de lenguaje del agente.

Habla el protocolo /chat/completions compatible con OpenAI, por lo que funciona con
OpenAI, Groq, OpenRouter, Together o un servidor local (Ollama, LM Studio) sin
modificar el código del agente: solo cambia la configuración del entorno.
"""

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol
from urllib.parse import urlparse

import requests

from src.config import (
    AGENT_LLM_MAX_TOKENS,
    AGENT_LLM_TEMPERATURE,
    AGENT_LLM_TIMEOUT_SECONDS,
    LLM_API_KEY_ENV_VAR,
    LLM_BASE_URL_ENV_VAR,
    LLM_DEFAULT_BASE_URL,
    LLM_DEFAULT_MODEL,
    LLM_MODEL_ENV_VAR,
)

# Los proveedores locales no exigen credenciales; el resto sí.
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "host.docker.internal"}


class LLMError(RuntimeError):
    """Error de comunicación o de formato al consultar el modelo de lenguaje."""


class LLMNotConfiguredError(LLMError):
    """Falta la configuración mínima para invocar al proveedor del modelo."""


@dataclass(frozen=True)
class LLMConfig:
    """Parámetros de conexión al proveedor del modelo de lenguaje."""

    base_url: str
    model: str
    api_key: str
    timeout_seconds: float = AGENT_LLM_TIMEOUT_SECONDS
    max_tokens: int = AGENT_LLM_MAX_TOKENS
    temperature: float = AGENT_LLM_TEMPERATURE

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """Construye la configuración leyendo variables de entorno y, si existe, .env."""
        _load_dotenv_if_available()
        return cls(
            base_url=os.getenv(LLM_BASE_URL_ENV_VAR, LLM_DEFAULT_BASE_URL).strip().rstrip("/"),
            model=os.getenv(LLM_MODEL_ENV_VAR, LLM_DEFAULT_MODEL).strip(),
            api_key=os.getenv(LLM_API_KEY_ENV_VAR, "").strip(),
        )

    @property
    def is_local_provider(self) -> bool:
        """Indica si el endpoint apunta a un servidor local sin autenticación."""
        host = urlparse(self.base_url).hostname or ""
        return host.lower() in _LOCAL_HOSTS

    @property
    def is_configured(self) -> bool:
        """True cuando hay modelo y credenciales suficientes para invocar al LLM."""
        return bool(self.model) and (bool(self.api_key) or self.is_local_provider)

    def require_credentials(self) -> None:
        """Falla temprano con un mensaje accionable cuando falta la clave de API."""
        if self.is_configured:
            return
        raise LLMNotConfiguredError(
            "El modelo de lenguaje no está configurado. Defina "
            f"{LLM_API_KEY_ENV_VAR} (y opcionalmente {LLM_MODEL_ENV_VAR} y "
            f"{LLM_BASE_URL_ENV_VAR}) en el archivo .env o en el entorno del servidor."
        )


def _load_dotenv_if_available() -> None:
    """
    Carga el archivo .env una sola vez.

    La dependencia es opcional para no romper el núcleo del proyecto si falta: el
    agente también puede recibir la configuración por variables de entorno.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(override=False)


class LLMClient(Protocol):
    """Contrato mínimo que consume el agente para razonar y decidir."""

    @property
    def model_name(self) -> str:
        ...

    def complete(
        self,
        messages: List[Dict[str, str]],
        json_mode: bool = False,
        temperature: Optional[float] = None,
    ) -> str:
        ...


class OpenAICompatibleClient:
    """Cliente HTTP para endpoints compatibles con la API de chat de OpenAI."""

    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        self._config = config or LLMConfig.from_env()
        self._config.require_credentials()

    @property
    def model_name(self) -> str:
        return self._config.model

    @property
    def config(self) -> LLMConfig:
        return self._config

    def complete(
        self,
        messages: List[Dict[str, str]],
        json_mode: bool = False,
        temperature: Optional[float] = None,
    ) -> str:
        """
        Envía una conversación y retorna el contenido textual de la respuesta.

        Args:
            messages: Lista de mensajes con roles 'system', 'user' o 'assistant'.
            json_mode: Solicita al proveedor una salida JSON estricta.
            temperature: Sobrescribe la temperatura configurada.

        Returns:
            Contenido textual de la primera opción de respuesta.
        """
        payload: Dict[str, Any] = {
            "model": self._config.model,
            "messages": messages,
            "temperature": self._config.temperature if temperature is None else temperature,
            "max_tokens": self._config.max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {"Content-Type": "application/json"}
        if self._config.api_key:
            headers["Authorization"] = f"Bearer {self._config.api_key}"

        url = f"{self._config.base_url}/chat/completions"
        try:
            response = requests.post(
                url,
                json=payload,
                headers=headers,
                timeout=self._config.timeout_seconds,
            )
        except requests.RequestException as exc:
            raise LLMError(f"No fue posible contactar al modelo de lenguaje en {url}: {exc}") from exc

        # Algunos servidores locales rechazan response_format; se reintenta sin él.
        if response.status_code == 400 and json_mode:
            return self.complete(messages, json_mode=False, temperature=temperature)

        if response.status_code >= 400:
            detail = response.text[:300].replace("\n", " ")
            raise LLMError(f"El proveedor del modelo respondió HTTP {response.status_code}: {detail}")

        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError("La respuesta del modelo no tiene el formato esperado de chat/completions.") from exc

        return (content or "").strip()


def extract_json_object(raw_response: str) -> Dict[str, Any]:
    """
    Extrae el primer objeto JSON contenido en la respuesta del modelo.

    Los modelos suelen envolver el JSON en bloques Markdown o agregar texto
    introductorio, por lo que se aísla el objeto antes de deserializarlo.
    """
    if not raw_response or not raw_response.strip():
        raise LLMError("El modelo devolvió una respuesta vacía.")

    cleaned = raw_response.strip()
    fenced_match = re.search(r"```(?:json)?\s*(.+?)\s*```", cleaned, flags=re.DOTALL)
    if fenced_match:
        cleaned = fenced_match.group(1).strip()

    start_index = cleaned.find("{")
    end_index = cleaned.rfind("}")
    if start_index == -1 or end_index == -1 or end_index <= start_index:
        raise LLMError(f"El modelo no devolvió un objeto JSON válido: {raw_response[:200]}")

    candidate = cleaned[start_index : end_index + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise LLMError(f"El JSON devuelto por el modelo no se pudo interpretar: {exc}") from exc

    if not isinstance(parsed, dict):
        raise LLMError("La respuesta JSON del modelo debe ser un objeto.")
    return parsed
