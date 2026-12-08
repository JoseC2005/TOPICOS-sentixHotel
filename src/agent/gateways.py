"""
Puertas de acceso al servicio de predicción del primer parcial.

HttpPredictionGateway consume la API REST en ejecución: el agente observa exactamente
la misma clasificación, el mismo umbral vigente y el mismo artefacto que el usuario ve
en la interfaz web. LocalArtifactGateway permite demostraciones por consola cuando el
servidor no está levantado y usa el artefacto serializado idéntico.

Ninguna implementación reimplementa el preprocesamiento: se delega siempre en el
pipeline entrenado o en el servicio que lo expone.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

import joblib
import requests

from src.config import (
    AGENT_GATEWAY_ENV_VAR,
    AGENT_HTTP_TIMEOUT_SECONDS,
    API_BASE_URL,
    API_VERSION,
    DEFAULT_DECISION_THRESHOLD,
    MAX_FEATURES,
    MAX_TEXT_LENGTH,
    METRICS_REPORT_PATH,
    MIN_DF,
    MIN_WORD_COUNT,
    NEGATION_WORDS,
    NGRAM_RANGE,
    RANDOM_STATE,
    SERIALIZED_PIPELINE_PATH,
    USE_LEMMATIZATION,
)


class PredictionServiceError(RuntimeError):
    """El servicio de clasificación no pudo entregar un resultado utilizable."""


class PredictionGateway(Protocol):
    """Contrato que el agente requiere del servicio de predicción."""

    def predict(self, text: str) -> Dict[str, Any]:
        ...

    def predict_batch(self, texts: List[str]) -> Dict[str, Any]:
        ...

    def runtime_config(self) -> Dict[str, Any]:
        ...

    def metrics(self) -> Dict[str, Any]:
        ...

    def nlp_steps(self, text: str) -> Dict[str, Any]:
        ...


class HttpPredictionGateway:
    """Consume la API REST del primer parcial como servicio externo."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout_seconds: float = AGENT_HTTP_TIMEOUT_SECONDS,
    ) -> None:
        self._base_url = (base_url or os.getenv("SENTIX_API_BASE_URL", API_BASE_URL)).rstrip("/")
        self._timeout_seconds = timeout_seconds

    @property
    def base_url(self) -> str:
        return self._base_url

    def _get(self, path: str) -> Dict[str, Any]:
        return self._request("GET", path, None)

    def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._request("POST", path, payload)

    def _request(self, method: str, path: str, payload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        url = f"{self._base_url}{path}"
        try:
            response = requests.request(method, url, json=payload, timeout=self._timeout_seconds)
        except requests.RequestException as exc:
            raise PredictionServiceError(
                f"No fue posible contactar el servicio de clasificación en {url}. "
                "Verifique que la API esté en ejecución."
            ) from exc

        if response.status_code >= 400:
            detail = self._extract_error_detail(response)
            raise PredictionServiceError(
                f"El servicio de clasificación respondió HTTP {response.status_code}: {detail}"
            )

        try:
            return response.json()
        except ValueError as exc:
            raise PredictionServiceError("El servicio de clasificación devolvió una respuesta ilegible.") from exc

    @staticmethod
    def _extract_error_detail(response: "requests.Response") -> str:
        try:
            body = response.json()
        except ValueError:
            return response.text[:200] or "sin detalle"
        detail = body.get("detail") if isinstance(body, dict) else None
        return str(detail) if detail else str(body)[:200]

    def predict(self, text: str) -> Dict[str, Any]:
        return self._post("/api/predict", {"text": text})

    def predict_batch(self, texts: List[str]) -> Dict[str, Any]:
        return self._post("/api/predict-batch", {"texts": texts})

    def runtime_config(self) -> Dict[str, Any]:
        return self._get("/api/config")

    def metrics(self) -> Dict[str, Any]:
        return self._get("/api/metrics")

    def nlp_steps(self, text: str) -> Dict[str, Any]:
        return self._post("/api/nlp-steps", {"text": text})


class LocalArtifactGateway:
    """
    Ejecuta el artefacto serializado en el mismo proceso.

    Se usa en demostraciones por consola y en pruebas automatizadas donde no hay
    servidor levantado; el resultado numérico es idéntico al de la API porque ambos
    cargan el mismo archivo joblib y aplican el mismo umbral de decisión.
    """

    def __init__(
        self,
        decision_threshold: float = DEFAULT_DECISION_THRESHOLD,
        artifact_path: Path = SERIALIZED_PIPELINE_PATH,
        metrics_path: Path = METRICS_REPORT_PATH,
    ) -> None:
        self._decision_threshold = decision_threshold
        self._artifact_path = artifact_path
        self._metrics_path = metrics_path
        self._pipeline: Optional[Any] = None
        self._metrics_report: Optional[Dict[str, Any]] = None

    def _load_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        if not self._artifact_path.exists():
            raise PredictionServiceError(
                f"No se encontró el artefacto del modelo en {self._artifact_path}. "
                "Ejecute python -m src.models.train."
            )
        try:
            self._pipeline = joblib.load(self._artifact_path)
        except Exception as exc:
            raise PredictionServiceError(f"No se pudo cargar el artefacto del modelo: {exc}") from exc
        return self._pipeline

    def predict(self, text: str) -> Dict[str, Any]:
        pipeline = self._load_pipeline()
        try:
            probabilities = pipeline.predict_proba([text])[0]
        except Exception as exc:
            raise PredictionServiceError(f"Error durante la inferencia: {exc}") from exc
        return self._build_prediction(float(probabilities[0]), float(probabilities[1]))

    def predict_batch(self, texts: List[str]) -> Dict[str, Any]:
        pipeline = self._load_pipeline()
        try:
            probabilities_matrix = pipeline.predict_proba(texts)
        except Exception as exc:
            raise PredictionServiceError(f"Error durante la inferencia por lote: {exc}") from exc

        results = []
        positive_count = 0
        for index, probabilities in enumerate(probabilities_matrix, start=1):
            prediction = self._build_prediction(float(probabilities[0]), float(probabilities[1]))
            if prediction["sentiment_class"] == 1:
                positive_count += 1
            results.append({"index": index, **prediction})

        total = len(results)
        negative_count = total - positive_count
        return {
            "total_reviews": total,
            "positive_count": positive_count,
            "negative_count": negative_count,
            "positive_ratio": round(positive_count / total, 4) if total else 0.0,
            "negative_ratio": round(negative_count / total, 4) if total else 0.0,
            "results": results,
        }

    def _build_prediction(self, probability_negative: float, probability_positive: float) -> Dict[str, Any]:
        predicted_class = 1 if probability_positive >= self._decision_threshold else 0
        return {
            "sentiment_label": "Positivo" if predicted_class == 1 else "Negativo",
            "sentiment_class": predicted_class,
            "confidence": round(
                probability_positive if predicted_class == 1 else probability_negative, 4
            ),
            "probability_positive": round(probability_positive, 4),
            "probability_negative": round(probability_negative, 4),
            "model_version": API_VERSION,
        }

    def runtime_config(self) -> Dict[str, Any]:
        return {
            "model_name": self._load_metrics().get("model_name", "LogisticRegression_Tfidf"),
            "model_version": API_VERSION,
            "decision_threshold": self._decision_threshold,
            "min_word_count": MIN_WORD_COUNT,
            "max_text_length": MAX_TEXT_LENGTH,
            "use_lemmatization": USE_LEMMATIZATION,
            "active_morphology": "lemmatization" if USE_LEMMATIZATION else "stemming",
            "negation_words": list(NEGATION_WORDS),
            "ngram_range": list(NGRAM_RANGE),
            "max_features": MAX_FEATURES,
            "min_df": MIN_DF,
            "random_state": RANDOM_STATE,
        }

    def metrics(self) -> Dict[str, Any]:
        return self._load_metrics()

    def nlp_steps(self, text: str) -> Dict[str, Any]:
        """Retorna el desglose paso a paso del pipeline utilizando el propio artefacto."""
        pipeline = self._load_pipeline()
        preprocessor = pipeline.named_steps.get("preprocessor")
        if preprocessor is None:
            raise PredictionServiceError("El artefacto no expone el preprocesador para el desglose.")
        return preprocessor.get_step_by_step_breakdown(text)

    def _load_metrics(self) -> Dict[str, Any]:
        if self._metrics_report is not None:
            return self._metrics_report
        if not self._metrics_path.exists():
            raise PredictionServiceError(f"No se encontró el reporte de métricas en {self._metrics_path}.")
        try:
            with open(self._metrics_path, "r", encoding="utf-8") as metrics_file:
                self._metrics_report = json.load(metrics_file)
        except (OSError, ValueError) as exc:
            raise PredictionServiceError(f"No se pudo leer el reporte de métricas: {exc}") from exc
        return self._metrics_report


def build_default_gateway() -> PredictionGateway:
    """
    Selecciona la puerta de predicción según el entorno.

    El valor por defecto es http porque garantiza que el agente use el mismo servicio
    en ejecución que el usuario final; 'local' queda disponible para demos sin servidor.
    """
    mode = os.getenv(AGENT_GATEWAY_ENV_VAR, "http").strip().lower()
    if mode == "local":
        return LocalArtifactGateway()
    return HttpPredictionGateway()
