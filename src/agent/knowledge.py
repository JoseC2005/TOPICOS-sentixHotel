"""
Recuperación documental del manual de reputación hotelera.

Indexa los documentos Markdown de docs/knowledge/manual_hotelero y puntúa sus
secciones por solapamiento de términos ponderado con IDF. Reutiliza los módulos de
NLP del proyecto para que la consulta y los documentos se procesen con el mismo
criterio y el agente pueda citar la sección exacta consultada.
"""

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional

from src.agent.schemas import KnowledgeCitation
from src.config import AGENT_KNOWLEDGE_DIR, AGENT_KNOWLEDGE_TOP_K
from src.nlp.normalizer import normalize_text
from src.nlp.stopwords import remove_stopwords
from src.nlp.tokenizer import tokenize_text

_SNIPPET_LENGTH = 420


def _extract_terms(text: str) -> FrozenSet[str]:
    """
    Extrae los términos significativos de un texto.

    No se descarta el vocabulario propio del dominio hotelero porque justamente esas
    palabras ('wifi', 'limpieza', 'recepción') son la señal de recuperación.
    """
    normalized = normalize_text(text)
    if not normalized:
        return frozenset()
    tokens = tokenize_text(normalized)
    return frozenset(remove_stopwords(tokens, include_custom=False))


@dataclass(frozen=True)
class KnowledgeSection:
    """Sección indexada del manual, delimitada por un encabezado de nivel dos."""

    document: str
    section: str
    text: str
    terms: FrozenSet[str]


class KnowledgeBase:
    """Índice documental en memoria con búsqueda por relevancia de términos."""

    def __init__(self, directory: Optional[Path] = None, top_k: int = AGENT_KNOWLEDGE_TOP_K) -> None:
        self._directory = Path(directory) if directory is not None else Path(AGENT_KNOWLEDGE_DIR)
        self._top_k = top_k
        self._sections: List[KnowledgeSection] = self._load_sections()
        self._idf: Dict[str, float] = self._compute_idf()

    def _load_sections(self) -> List[KnowledgeSection]:
        if not self._directory.exists():
            return []

        sections: List[KnowledgeSection] = []
        for document_path in sorted(self._directory.glob("*.md")):
            try:
                raw_content = document_path.read_text(encoding="utf-8")
            except OSError:
                continue
            sections.extend(self._parse_document(document_path.name, raw_content))
        return sections

    @staticmethod
    def _parse_document(document_name: str, raw_content: str) -> List[KnowledgeSection]:
        sections: List[KnowledgeSection] = []
        current_section = "Introducción"
        buffer: List[str] = []

        def flush() -> None:
            body = "\n".join(buffer).strip()
            if body:
                sections.append(
                    KnowledgeSection(
                        document=document_name,
                        section=current_section,
                        text=body,
                        terms=_extract_terms(f"{current_section} {body}"),
                    )
                )

        for line in raw_content.splitlines():
            stripped_line = line.strip()
            if stripped_line.startswith("## "):
                flush()
                current_section = stripped_line[3:].strip()
                buffer = []
                continue
            if stripped_line.startswith("# "):
                current_section = stripped_line[2:].strip()
                buffer = []
                continue
            buffer.append(line)

        flush()
        return sections

    def _compute_idf(self) -> Dict[str, float]:
        total_sections = len(self._sections)
        if total_sections == 0:
            return {}
        document_frequency: Dict[str, int] = {}
        for section in self._sections:
            for term in section.terms:
                document_frequency[term] = document_frequency.get(term, 0) + 1
        return {
            term: math.log(1.0 + total_sections / (1.0 + frequency))
            for term, frequency in document_frequency.items()
        }

    @property
    def documents(self) -> List[str]:
        """Nombres de los documentos indexados."""
        return sorted({section.document for section in self._sections})

    @property
    def is_empty(self) -> bool:
        return not self._sections

    def search(self, query: str, top_k: Optional[int] = None) -> List[KnowledgeCitation]:
        """
        Recupera las secciones más relevantes para una consulta.

        Args:
            query: Consulta en lenguaje natural formulada por el agente.
            top_k: Cantidad máxima de fragmentos a devolver.

        Returns:
            Lista de citas ordenadas de mayor a menor relevancia.
        """
        query_terms = _extract_terms(query)
        if not query_terms or not self._sections:
            return []

        limit = max(1, top_k or self._top_k)
        scored: List[tuple] = []
        for section in self._sections:
            matched_terms = query_terms & section.terms
            if not matched_terms:
                continue
            score = sum(self._idf.get(term, 1.0) for term in matched_terms) / len(query_terms)
            scored.append((score, section))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            KnowledgeCitation(
                document=section.document,
                section=section.section,
                snippet=self._build_snippet(section.text),
                score=round(score, 4),
            )
            for score, section in scored[:limit]
        ]

    @staticmethod
    def _build_snippet(text: str) -> str:
        compact = " ".join(text.split())
        if len(compact) <= _SNIPPET_LENGTH:
            return compact
        return compact[:_SNIPPET_LENGTH].rsplit(" ", 1)[0] + "..."


@lru_cache(maxsize=1)
def get_default_knowledge_base() -> KnowledgeBase:
    """Retorna el índice del manual por defecto, cargado una sola vez por proceso."""
    return KnowledgeBase()
