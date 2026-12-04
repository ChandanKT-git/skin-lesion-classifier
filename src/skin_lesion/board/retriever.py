"""Deterministic local retrieval over a small, versioned educational reference corpus."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

CORPUS_FILENAME = "references.v1.json"
MAX_REFERENCE_ITEMS = 4
MAX_SUMMARY_CHARS = 480


@dataclass(frozen=True)
class Reference:
    id: str
    title: str
    publisher: str
    url: str
    kind: str
    section: str
    summary: str
    last_reviewed: Optional[str]
    accessed: str
    class_tags: tuple
    risk_tags: tuple
    content_sha256: str

    def as_prompt(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "publisher": self.publisher,
            "kind": self.kind,
            "section": self.section,
            "summary": self.summary[:MAX_SUMMARY_CHARS],
            "last_reviewed": self.last_reviewed,
            "url": self.url,
        }

    def as_citation(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "publisher": self.publisher,
            "url": self.url,
            "kind": self.kind,
            "section": self.section,
            "last_reviewed": self.last_reviewed,
            "accessed": self.accessed,
            "content_sha256": self.content_sha256,
        }


@dataclass(frozen=True)
class ReferenceCorpus:
    version: str
    references: tuple

    def by_id(self) -> dict:
        return {reference.id: reference for reference in self.references}


def _corpus_path() -> Path:
    return Path(__file__).with_name(CORPUS_FILENAME)


def load_corpus(path: Optional[Path] = None) -> ReferenceCorpus:
    raw = json.loads((path or _corpus_path()).read_text(encoding="utf-8"))
    references = []
    for item in raw.get("references", []):
        summary = str(item.get("summary", "")).strip()
        digest = item.get("content_sha256") or hashlib.sha256(summary.encode("utf-8")).hexdigest()
        references.append(
            Reference(
                id=str(item["id"]),
                title=str(item["title"]),
                publisher=str(item.get("publisher", "DermNet")),
                url=str(item["url"]),
                kind=str(item.get("kind", "educational")),
                section=str(item.get("section", "")),
                summary=summary,
                last_reviewed=item.get("last_reviewed"),
                accessed=str(item.get("accessed", "")),
                class_tags=tuple(item.get("class_tags", [])),
                risk_tags=tuple(item.get("risk_tags", [])),
                content_sha256=digest,
            )
        )
    return ReferenceCorpus(version=str(raw.get("version", "1")), references=tuple(references))


def _score(reference: Reference, classes: Iterable[str], risk_flags: Iterable[str]) -> int:
    class_set = {value.lower() for value in classes}
    risk_set = {value.lower() for value in risk_flags}
    tags = {tag.lower() for tag in reference.class_tags}
    risk_tags = {tag.lower() for tag in reference.risk_tags}
    score = len(class_set & tags) * 2 + len(risk_set & (tags | risk_set and risk_tags))
    if "all" in tags:
        score += 1
    return score


def retrieve_references(
    branch_classes: Sequence[str],
    risk_flags: Sequence[str],
    corpus: Optional[ReferenceCorpus] = None,
    limit: int = MAX_REFERENCE_ITEMS,
) -> List[Reference]:
    corpus = corpus or load_corpus()
    ranked = [
        (_score(reference, branch_classes, risk_flags), reference.id, reference)
        for reference in corpus.references
    ]
    ranked = [entry for entry in ranked if entry[0] > 0]
    ranked.sort(key=lambda entry: (-entry[0], entry[1]))
    selected = [entry[2] for entry in ranked[: max(1, min(limit, MAX_REFERENCE_ITEMS))]]
    if selected:
        return selected
    return [reference for reference in corpus.references if reference.id == "dermnet-dermoscopy"]
