from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

if __package__:
    from .agent import Decision
    from .lexical import STOP_WORDS, WORD, canonical_term
else:
    from agent import Decision
    from lexical import STOP_WORDS, WORD, canonical_term


GENERIC_WORDS = STOP_WORDS | set(
    "ca ceci cela celui celle faire fait faut il on peut peux puis pouvoir question probleme panne appareil equipement "
    "operation chose svp stp verifier reparer entretenir intervention maintenance expliquer aide qu est-ce je dois "
    "dois-je peut-on puis-je si ne pas marche maintenant ensuite do fix check repair issue "
    "doing it this something device equipment please help now next".split()
)


class SearchState(TypedDict):
    question: str
    has_reference: bool
    wants_answer: bool
    plans_search: bool
    needs_detail: bool
    strategy: NotRequired[str]
    agent: NotRequired[str]
    result: NotRequired[dict]


@dataclass(frozen=True)
class SearchContext:
    hybrid: Callable[[], Awaitable[dict]]
    reference: Callable[[], Awaitable[dict]] | None = None
    respond: Callable[[list[dict]], dict] | None = None
    plan: Callable[[], Decision | None] | None = None
    read_page: Callable[[], Awaitable[dict]] | None = None
    clarification: str | None = None


async def route_question(state: SearchState) -> Literal["reference", "hybrid", "clarify", "plan"]:
    if state["needs_detail"]:
        return "clarify"
    if state["has_reference"]:
        return "reference"
    terms = {canonical_term(word) for word in WORD.findall(state["question"])}
    if state["wants_answer"] and not terms - GENERIC_WORDS:
        return "clarify"
    if state["plans_search"]:
        return "plan"
    return "hybrid"


async def search_reference(state: SearchState, runtime: Runtime[SearchContext]) -> dict:
    reference = runtime.context.reference
    assert reference is not None
    return {"strategy": "reference", "result": await reference()}


async def search_hybrid(state: SearchState, runtime: Runtime[SearchContext]) -> dict:
    return {"strategy": "hybrid", "result": await runtime.context.hybrid()}


async def read_requested_page(state: SearchState, runtime: Runtime[SearchContext]) -> dict:
    read_page = runtime.context.read_page
    assert read_page is not None
    return {"strategy": "page", "result": await read_page()}


async def plan_search(state: SearchState, runtime: Runtime[SearchContext]) -> dict:
    plan = runtime.context.plan
    assert plan is not None
    decision = plan()
    if decision is None:
        return {"strategy": "planning", "result": {"total": 0, "results": [], "semantic_status": "loading"}}
    return {"strategy": decision["strategy"], "agent": decision["source"]}


async def route_after_plan(state: SearchState) -> str:
    return state["strategy"]


async def ask_for_detail(state: SearchState, runtime: Runtime[SearchContext]) -> dict:
    return {
        "strategy": "clarification",
        "result": {
            "total": 0,
            "results": [],
            "semantic_status": "ready",
            "vector_store": None,
            "answer": {
                "status": "clarification",
                "message": runtime.context.clarification or "Précise l’équipement, sa référence ou l’opération dont tu veux parler.",
            },
        },
    }


async def route_after_search(state: SearchState) -> Literal["answer", "__end__"]:
    result = state["result"]
    if state["wants_answer"] and result["semantic_status"] == "ready" and result["ocr_status"] != "indexing":
        return "answer"
    return END


async def prepare_response(state: SearchState, runtime: Runtime[SearchContext]) -> dict:
    respond = runtime.context.respond
    assert respond is not None
    result = state["result"]
    response = respond(result["results"])
    hits = result["results"]
    if "source_excerpt" in response:
        hits = [
            {**hit, "excerpt": response["source_excerpt"]}
            if hit["source"] == "image" and hit["page"] in response["pages"] else hit
            for hit in hits
        ]
    return {"result": {**result, "answer": response, "results": hits}}


GRAPH = (
    StateGraph(SearchState, context_schema=SearchContext)
    .add_node("reference", search_reference)
    .add_node("hybrid", search_hybrid)
    .add_node("page", read_requested_page)
    .add_node("plan", plan_search)
    .add_node("clarify", ask_for_detail)
    .add_node("answer", prepare_response)
    .add_conditional_edges(START, route_question)
    .add_conditional_edges("plan", route_after_plan, {"planning": END, "hybrid": "hybrid", "page": "page", "clarification": "clarify"})
    .add_conditional_edges("reference", route_after_search)
    .add_conditional_edges("hybrid", route_after_search)
    .add_conditional_edges("page", route_after_search)
    .add_edge("clarify", END)
    .add_edge("answer", END)
    .compile()
)


async def run_search(question: str, context: SearchContext) -> dict:
    state = {
        "question": question, "has_reference": context.reference is not None, "wants_answer": context.respond is not None,
        "plans_search": context.plan is not None, "needs_detail": context.clarification is not None,
    }
    outcome = await GRAPH.ainvoke(state, {"recursion_limit": 6}, context=context)
    return {**outcome["result"], "strategy": outcome["strategy"], "agent": outcome.get("agent", "rules")}
