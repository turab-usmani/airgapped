"""LangGraph state shared by all nodes."""
from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

Route = Literal["rag_lookup", "calculation_sql", "hybrid"]


class AgentState(TypedDict, total=False):
    # input
    question: str
    role: str
    tiers: list[str]
    # router
    route: Route
    route_reason: str
    route_source: str  # llm | heuristic | heuristic_fallback
    # retriever
    retrieval_done: bool
    chunks: list[dict]
    retrieval: dict
    # calculator
    calc_done: bool
    calc: dict
    # synthesizer / enforcer
    draft: str
    answer: str
    citations: list[str]
    refused: bool
    refusal_reason: str | None
    warnings: Annotated[list[str], operator.add]
    # observability (reducers append across nodes)
    trace: Annotated[list[dict], operator.add]
    llm_calls: Annotated[list[dict], operator.add]
