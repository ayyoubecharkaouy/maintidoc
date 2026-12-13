import json
import re
from typing import Literal, TypedDict

from anyio.to_thread import run_sync

if __package__:
    from .answers import MODEL
    from .lexical import STOP_WORDS, WORD, canonical_term
    from .semantic import OllamaError, ollama_request
else:
    from answers import MODEL
    from lexical import STOP_WORDS, WORD, canonical_term
    from semantic import OllamaError, ollama_request


PAGE_NUMBER = re.compile(r"\bpage\s+(?:n[°º]\s*)?(\d+)\b", re.IGNORECASE)
CACHE_SIZE = 32
TOOL_DESCRIPTIONS = {
    "search_pdf": "Cherche par sens dans le PDF pour répondre à une question précise sur un sujet ou un équipement.",
    "read_pdf_page": "Lit la page du PDF dont le numéro est explicitement demandé.",
    "ask_for_details": "Demande une précision quand le sujet, l’équipement ou l’opération restent indéterminés.",
}
STRATEGIES = {"search_pdf": "hybrid", "read_pdf_page": "page", "ask_for_details": "clarification"}
DOCUMENT_TOPICS = {"benefit", "component", "compose", "connect", "diagram", "storage", "system", "table", "tableau"}
INSTRUCTIONS = (
    "Un manuel est déjà sélectionné. Choisis un seul outil pour répondre à la question. "
    "Utilise read_pdf_page si un numéro de page unique est demandé. "
    "Utilise search_pdf pour les questions sur un sujet du manuel, ses composants ou ses schémas. "
    "La recherche par sens fonctionne sans numéro de page. Utilise ask_for_details seulement si le sujet est indéterminé."
)


class Decision(TypedDict):
    strategy: str
    source: Literal["model", "fallback"]


def requested_page(question: str) -> int | None:
    numbers = {int(number) for number in PAGE_NUMBER.findall(question)}
    return next(iter(numbers)) if len(numbers) == 1 else None


def has_document_subject(question: str) -> bool:
    words = WORD.findall(question)
    terms = {canonical_term(word) for word in words}
    if terms & {"storage", "diagram", "table", "tableau"} and len(terms & DOCUMENT_TOPICS) >= 2:
        return True
    return any(re.fullmatch(r"[A-Z][A-Z0-9]{1,9}", word) and word.casefold() not in STOP_WORDS for word in words)


def tool_spec(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name, "description": TOOL_DESCRIPTIONS[name],
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    }


def tool_name(message: dict) -> str:
    calls = message.get("tool_calls", [])
    if isinstance(calls, list) and len(calls) == 1:
        try:
            function = calls[0]["function"]
            if function.get("arguments") in (None, "", "{}", {}):
                return function["name"]
        except (AttributeError, KeyError, TypeError):
            return ""
    if calls:
        return ""
    content = message.get("content", "")
    return content.strip(" `\n\t") if isinstance(content, str) else ""


def choose_tool(question: str, page: int | None) -> Decision:
    names = ["read_pdf_page", "search_pdf", "ask_for_details"] if page is not None else ["search_pdf", "ask_for_details"]
    if page is not None:
        allowed = ["read_pdf_page"]
    elif has_document_subject(question):
        allowed = ["search_pdf"]
    else:
        allowed = names
    fallback = "page" if page is not None else "hybrid"
    request = {"question": question}
    if page is not None:
        request["page_demandee"] = page
    messages = [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content": json.dumps(request, ensure_ascii=False)},
    ]
    options = {"model": MODEL, "messages": messages, "stream": False, "keep_alive": 0,
               "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 96}}
    try:
        response = ollama_request("/api/chat", {**options, "tools": [tool_spec(name) for name in names]})
        name = tool_name(response["message"])
        if name not in allowed:
            choice_prompt = "Réexamine la demande et choisis un des outils proposés dans le champ outil. " + ", ".join(allowed)
            response = ollama_request("/api/chat", {
                **options,
                "messages": [*messages, {"role": "user", "content": choice_prompt}],
                "format": {"type": "object", "properties": {"outil": {"type": "string", "enum": allowed}},
                           "required": ["outil"], "additionalProperties": False},
            })
            name = json.loads(response["message"]["content"])["outil"]
        if name in allowed:
            return {"strategy": STRATEGIES[name], "source": "model"}
    except (OllamaError, AttributeError, KeyError, TypeError, ValueError):
        pass
    return {"strategy": fallback, "source": "fallback"}


async def prepare_decision(state, key: tuple[str, int | None]) -> None:
    async with state.embedding_limit:
        decision = await run_sync(choose_tool, *key, abandon_on_cancel=True)
    state.agent_decisions[key] = decision
    if len(state.agent_decisions) > CACHE_SIZE:
        state.agent_decisions.popitem(last=False)
    state.agent_jobs.remove(key)


def decision_for(state, question: str, page: int | None) -> Decision | None:
    key = (question, page)
    if key in state.agent_decisions:
        state.agent_decisions.move_to_end(key)
        return state.agent_decisions[key]
    if key not in state.agent_jobs:
        state.agent_jobs.add(key)
        state.tasks.start_soon(prepare_decision, state, key)
    return None
