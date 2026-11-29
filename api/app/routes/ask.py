"""POST /api/ask. The Ingress sends /api/* here unchanged, so the prefix stays."""

from __future__ import annotations
import os

from fastapi import APIRouter, HTTPException, Request

from ..schemas import AskRequest, AskResponse, EvaluationEvidence, EvaluationResponse, RetrievedRef
from ..services.answer import answer_question
from ..trace import query_trace, record_retrieval

router = APIRouter(prefix="/api")


@router.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, request: Request) -> AskResponse:
    state = request.app.state
    return answer_question(body.question, state.retriever, state.provider, state.settings)


@router.post("/eval/ask", response_model=EvaluationResponse, include_in_schema=False)
def evaluate_answer(body: AskRequest, request: Request) -> EvaluationResponse:
    state = request.app.state
    settings = state.settings
    if not settings.evaluation_enabled:
        raise HTTPException(status_code=404)
    evidence = EvaluationEvidence()
    response = answer_question(
        body.question, state.retriever, state.provider, settings, evaluation=evidence
    )
    return EvaluationResponse(
        response=response,
        evidence=evidence,
        collection=settings.collection,
        retriever=state.retriever.name,
        embedding_model=settings.embed_model,
        generator_model=settings.llm_model,
        generator_seed=settings.llm_seed if state.provider.name == "ollama" else None,
        temperature=settings.temperature,
        top_k=settings.top_k,
        relevance_floor=settings.relevance_floor,
        prompt_template="extractive" if os.environ.get("RAHBAR_PROMPT_TEMPLATE") == "extractive" else "standard",
    )


@router.post("/eval/retrieve", response_model=list[RetrievedRef], include_in_schema=False)
def evaluate_retrieval(body: AskRequest, request: Request) -> list[RetrievedRef]:
    state = request.app.state
    if not state.settings.evaluation_enabled:
        raise HTTPException(status_code=404)
    with query_trace(state.settings, body.question, state.provider.name, "retrieval"):
        passages = state.retriever.retrieve(body.question, k=state.settings.top_k)
        record_retrieval(passages)
        return [
            RetrievedRef(
                chunk_id=p.chunk_id, source=p.source, section=p.section, page=p.page, score=p.score
            )
            for p in passages
        ]
