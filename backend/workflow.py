from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

if __package__:
    from .lexical import STOP_WORDS, WORD, canonical_term
else:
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
    strategy: NotRequired[str]
    result: NotRequired[dict]


@dataclass(frozen=True)
class SearchContext:
    hybrid: Callable[[], Awaitable[dict]]
    reference: Callable[[], Awaitable[dict]] | None = None
    respond: Callable[[list[dict]], dict] | None = None


async def route_question(state: SearchState) -> Literal["reference", "hybrid", "clarify"]:
    if state["has_reference"]:
        return "reference"
    terms = {canonical_term(word) for word in WORD.findall(state["question"])}
    if state["wants_answer"] and not terms - GENERIC_WORDS:
        return "clarify"
    return "hybrid"


async def search_reference(state: SearchState, runtime: Runtime[SearchContext]) -> dict:
    reference = runtime.context.reference
    assert reference is not None
    return {"strategy": "reference", "result": await reference()}


async def search_hybrid(state: SearchState, runtime: Runtime[SearchContext]) -> dict:
    return {"strategy": "hybrid", "result": await runtime.context.hybrid()}


async def ask_for_detail(state: SearchState) -> dict:
    return {
        "strategy": "clarification",
        "result": {
            "total": 0,
            "results": [],
            "semantic_status": "ready",
            "vector_store": None,
            "answer": {
                "status": "clarification",
                "message": "Précise l’équipement, sa référence ou l’opération dont tu veux parler.",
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
    .add_node("clarify", ask_for_detail)
    .add_node("answer", prepare_response)
    .add_conditional_edges(START, route_question)
    .add_conditional_edges("reference", route_after_search)
    .add_conditional_edges("hybrid", route_after_search)
    .add_edge("clarify", END)
    .add_edge("answer", END)
    .compile()
)


async def run_search(question: str, context: SearchContext) -> dict:
    state = {"question": question, "has_reference": context.reference is not None, "wants_answer": context.respond is not None}
    outcome = await GRAPH.ainvoke(state, {"recursion_limit": 6}, context=context)
    return {**outcome["result"], "strategy": outcome["strategy"]}
