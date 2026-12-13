import re
import unicodedata
from collections import Counter
from collections.abc import Iterable

WORD = re.compile(r"\bbuilt\s+on\b|[^\W_]+(?:[-_.][^\W_]+)*", re.IGNORECASE)
REFERENCE_BOUNDARY = r"(?<![\w-])(?<!\w\.)(?:{})(?![\w-]|\.\w)"
REFERENCE_TOKEN = re.compile(REFERENCE_BOUNDARY.format(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+){2,}"))
STOP_WORDS = set(
    "a an au aux avec ce ces cette comment dans de des du d en est et il ils la le les leur l par pour que quel "
    "quelle quels quelles qui selon sont sur un une what which the of in and for are is to does do from how that "
    "with manuel".split()
)
TERM_GROUPS = (
    ("benefit", "benefits", "advantage", "advantages", "avantage", "avantages"),
    ("major", "main", "key", "primary", "grand", "grands", "principal", "principaux"),
    ("three", "trois", "3"),
    ("component", "components", "composant", "composants", "element", "elements"),
    (
        "compose", "composent", "composee", "composees", "composed",
        "consist", "consists", "comprise", "comprises", "built on",
    ),
    ("system", "systems", "systeme", "systemes"),
    ("storage", "stockage"),
    ("connect", "connected", "connects", "relie", "relies"),
    ("central", "centralized", "centralise", "consolidated"),
    ("diagram", "schema", "figure"),
    ("maximum", "maximal", "maximale"),
)
TERM_ALIASES = {term: group[0] for group in TERM_GROUPS for term in group}


def canonical_term(text: str) -> str:
    folded = unicodedata.normalize("NFKD", " ".join(text.casefold().split()))
    term = "".join(character for character in folded if not unicodedata.combining(character))
    return TERM_ALIASES.get(term, term)


def shortest_match(matches: list[tuple[str, int, int]], coverage: int) -> tuple[int, int]:
    counts = Counter()
    left = 0
    start, stop = matches[0][1], matches[-1][2]
    for term, _, end in matches:
        counts[term] += 1
        while len(counts) == coverage:
            first, beginning, _ = matches[left]
            if end - beginning < stop - start:
                start, stop = beginning, end
            counts[first] -= 1
            if not counts[first]:
                del counts[first]
            left += 1
    return start, stop


def lexical_ranking(
    question: str, passages: Iterable[tuple[int, str, str]],
) -> list[dict[str, int | str]]:
    terms = {canonical_term(word) for word in WORD.findall(question)} - STOP_WORDS
    if not terms:
        return []

    best = {}
    for page, source, passage in passages:
        matches = []
        for token in WORD.finditer(passage):
            term = canonical_term(token.group())
            if term in terms:
                matches.append((term, token.start(), token.end()))
        if not matches:
            continue

        coverage = len({term for term, _, _ in matches})
        start, stop = shortest_match(matches, coverage)
        proximity = stop - start if coverage > 1 else 0
        rank = (coverage, -proximity, len(matches))
        if page in best and rank <= best[page][0]:
            continue

        beginning = max(0, start - 40)
        if beginning:
            beginning = passage.rfind(" ", 0, beginning + 1) + 1
        ending = min(len(passage), beginning + 300)
        if ending < len(passage):
            boundary = passage.rfind(" ", start, ending + 1)
            if boundary > start:
                ending = boundary
        excerpt = passage[beginning:ending].strip()
        if beginning:
            excerpt = "…" + excerpt
        if ending < len(passage):
            excerpt += "…"
        best[page] = (rank, {"page": page, "excerpt": excerpt, "source": source})

    if not best:
        return []

    ranked = sorted(best.values(), key=lambda item: item[0], reverse=True)
    best_coverage = ranked[0][0][0]
    return [result for (coverage, _, _), result in ranked if coverage == best_coverage]
