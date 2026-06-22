"""Claim extraction and conflict classification.

The actual logic lives in two places so the backends stay swappable:

* the structured-output **schemas** (:class:`ExtractedClaim`, :class:`ClaimList`,
  :class:`ConflictVerdict`) are defined in :mod:`time_rag.models`;
* the **extraction / classification** behavior is implemented by the LLM backends
  in :mod:`time_rag.llm` (:class:`ClaudeLLM` for the real path,
  :class:`RuleBasedLLM` for the offline fallback).

This module re-exports them under one name so callers can ``import time_rag.claims``
for everything claim-related. ``ingest.py`` drives the
extract → classify-conflict → invalidate-or-keep loop.
"""

from __future__ import annotations

from .llm import LLM, ClaudeLLM, RuleBasedLLM, get_llm
from .models import ClaimList, ConflictVerdict, ExtractedClaim

__all__ = [
    "ExtractedClaim",
    "ClaimList",
    "ConflictVerdict",
    "LLM",
    "ClaudeLLM",
    "RuleBasedLLM",
    "get_llm",
]
