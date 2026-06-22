"""LLM access with a real Claude backend and an offline rule-based fallback.

When ``ANTHROPIC_API_KEY`` is set, :class:`ClaudeLLM` uses the Anthropic SDK with
adaptive thinking and structured outputs (``messages.parse``) for claim
extraction and conflict classification, and ``messages.create`` for answers.

When no key is present (CI, this build sandbox, quick local demos), :class:`RuleBasedLLM`
provides deterministic heuristics so the whole pipeline still runs end to end.
Tests inject :class:`RuleBasedLLM` (or a stub) to stay offline and deterministic.
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from typing import Optional, Protocol

from .models import ClaimList, ConflictVerdict, ExtractedClaim

MODEL = "claude-opus-4-8"


class LLM(Protocol):
    def extract_claims(self, text: str) -> list[ExtractedClaim]: ...

    def classify_conflict(
        self, new_claim: ExtractedClaim, existing_object: str
    ) -> ConflictVerdict: ...

    def answer(
        self, question: str, contexts: list[str], as_of: Optional[datetime]
    ) -> str: ...


# --------------------------------------------------------------------------- #
# Real Claude backend
# --------------------------------------------------------------------------- #


class ClaudeLLM:
    def __init__(self, model: str = MODEL) -> None:
        import anthropic

        self._client = anthropic.Anthropic()
        self._model = model

    def extract_claims(self, text: str) -> list[ExtractedClaim]:
        resp = self._client.messages.parse(
            model=self._model,
            max_tokens=4000,
            thinking={"type": "adaptive"},
            system=(
                "Extract atomic, verifiable facts from the text as "
                "(subject, predicate, object) triples. Normalize predicates to "
                "snake_case. Only extract facts that could later change or be "
                "contradicted (policies, prices, dates, statuses, attributes). "
                "Skip narrative, opinions, and filler. Return an empty list if "
                "there are no such facts."
            ),
            messages=[{"role": "user", "content": text}],
            output_format=ClaimList,
        )
        out = resp.parsed_output
        return list(out.claims) if out else []

    def classify_conflict(
        self, new_claim: ExtractedClaim, existing_object: str
    ) -> ConflictVerdict:
        resp = self._client.messages.parse(
            model=self._model,
            max_tokens=1000,
            thinking={"type": "adaptive"},
            system=(
                "You compare two values asserted for the SAME subject and "
                "predicate at different times. Classify the NEW value's relation "
                "to the EXISTING value as exactly one of: 'contradicts' (mutually "
                "exclusive — the new value replaces the old), 'refines' (more "
                "specific but compatible), 'duplicate' (same meaning), or "
                "'independent' (unrelated)."
            ),
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Subject: {new_claim.subject}\n"
                        f"Predicate: {new_claim.predicate}\n"
                        f"EXISTING value: {existing_object}\n"
                        f"NEW value: {new_claim.object}"
                    ),
                }
            ],
            output_format=ConflictVerdict,
        )
        return resp.parsed_output or ConflictVerdict(relation="independent")

    def answer(
        self, question: str, contexts: list[str], as_of: Optional[datetime]
    ) -> str:
        joined = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
        asof_note = (
            f"Answer as the knowledge base stood on {as_of.date()}."
            if as_of
            else "Answer using only currently-valid knowledge."
        )
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=2000,
            thinking={"type": "adaptive"},
            system=(
                "Answer the question using ONLY the numbered context passages. "
                + asof_note
                + " If the context does not contain the answer, say so. Cite the "
                "passage numbers you used."
            ),
            messages=[
                {"role": "user", "content": f"Context:\n{joined}\n\nQuestion: {question}"}
            ],
        )
        return "".join(b.text for b in resp.content if b.type == "text")


# --------------------------------------------------------------------------- #
# Offline rule-based fallback
# --------------------------------------------------------------------------- #

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_IS_RE = re.compile(r"^(?:the\s+)?(?P<subj>.+?)\s+(?:is|are|will be)\s+(?P<obj>.+?)\.?$", re.I)
_COLON_RE = re.compile(r"^(?P<subj>[^:]{2,60}):\s+(?P<obj>.+?)\.?$")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


class RuleBasedLLM:
    """Deterministic heuristics — no network, used as the offline fallback."""

    def extract_claims(self, text: str) -> list[ExtractedClaim]:
        claims: list[ExtractedClaim] = []
        seen: set[tuple[str, str]] = set()
        for raw in _SENT_SPLIT.split(text):
            sent = raw.strip().lstrip("-*").strip()
            if not sent:
                continue
            m = _COLON_RE.match(sent) or _IS_RE.match(sent)
            if not m:
                continue
            subj = _norm(m.group("subj"))
            obj = m.group("obj").strip().rstrip(".")
            pred = "is"
            if subj and obj and (subj, pred) not in seen:
                seen.add((subj, pred))
                claims.append(ExtractedClaim(subject=subj, predicate=pred, object=obj))
        return claims

    def classify_conflict(
        self, new_claim: ExtractedClaim, existing_object: str
    ) -> ConflictVerdict:
        # Deterministic and predictable: identical values are duplicates,
        # anything else for the same (subject, predicate) is a contradiction.
        # 'refines' needs real semantic judgment (negation, units, scope) that
        # rules get wrong — the Claude backend handles that nuance.
        if _norm(new_claim.object) == _norm(existing_object):
            return ConflictVerdict(relation="duplicate", explanation="Identical value.")
        return ConflictVerdict(
            relation="contradicts",
            explanation=f"'{new_claim.object}' differs from '{existing_object}'.",
        )

    def answer(
        self, question: str, contexts: list[str], as_of: Optional[datetime]
    ) -> str:
        if not contexts:
            return "I don't have any currently-valid information to answer that."
        when = f" (as of {as_of.date()})" if as_of else ""
        lines = "\n".join(f"  [{i + 1}] {c}" for i, c in enumerate(contexts))
        return f"Based on the knowledge base{when}:\n{lines}"


def get_llm() -> LLM:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return ClaudeLLM()
    return RuleBasedLLM()
