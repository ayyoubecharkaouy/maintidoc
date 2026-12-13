import argparse
import asyncio
import json
import os
import re
import unicodedata
from dataclasses import dataclass
from functools import partial
from getpass import getpass
from pathlib import Path
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPCookieProcessor, Request, build_opener, urlopen


QUESTIONS = Path(__file__).resolve().parents[1] / "questions-test.md"
TOP_K = 5


@dataclass(frozen=True)
class TestCase:
    question: str
    expected: str
    page: int | None
    required: str = "—"
    forbidden: str = "—"
    strategy: str = ""


def load_questions(path: Path) -> list[TestCase]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip().startswith("|"):
            continue
        columns = [column.strip() for column in line.strip().strip("|").split("|")]
        if len(columns) not in {3, 5, 6}:
            raise ValueError(f"Ligne de test invalide dans {path.name}")
        question, expected, page, *checks = columns
        if page == "Page du PDF" or set(page) == {"-"}:
            continue
        if not question or not expected or (page != "—" and (not page.isascii() or not page.isdecimal() or int(page) < 1)):
            raise ValueError(f"Ligne de test invalide dans {path.name}")
        if len(checks) == 3 and checks[-1] not in {"hybrid", "reference", "page", "clarification"}:
            raise ValueError(f"Stratégie inconnue dans {path.name}")
        cases.append(TestCase(question.replace("`", ""), expected.replace("`", ""), None if page == "—" else int(page), *checks))
    if not cases:
        raise ValueError(f"Aucune question de test dans {path.name}")
    return cases


def normalized_words(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(character for character in folded if not unicodedata.combining(character))
    return " " + re.sub(r"[\W_]+", " ", plain).strip() + " "


def answer_issues(case: TestCase, text: str) -> list[str]:
    normalized = normalized_words(text)
    missing = [
        group.strip() for group in case.required.split(";") if group.strip() not in {"", "—"}
        and not any(normalized_words(alternative) in normalized for alternative in group.split("/") if alternative.strip())
    ]
    unexpected = [
        phrase.strip() for phrase in case.forbidden.split("/") if phrase.strip() not in {"", "—"}
        and normalized_words(phrase) in normalized
    ]
    return [f"manque « {group} »" for group in missing] + [f"contient « {phrase} »" for phrase in unexpected]


def is_pending(result: dict) -> bool:
    if not isinstance(result, dict) or not isinstance(result.get("answer", {}), dict):
        raise ValueError("Le backend a renvoyé un résultat illisible.")
    semantic_status = result.get("semantic_status")
    ocr_status = result.get("ocr_status")
    answer = result.get("answer", {})
    if semantic_status == "error":
        raise ValueError(result.get("semantic_error", "Erreur de recherche par sens."))
    if ocr_status == "error":
        raise ValueError("La lecture des images du manuel a échoué.")
    if answer.get("status") == "error":
        raise ValueError(answer.get("message", "La rédaction a échoué."))

    pending = ocr_status == "indexing" or semantic_status in {"loading", "indexing"} or answer.get("status") == "generating"
    if not pending and (not isinstance(result.get("results"), list) or answer.get("status") not in {"ready", "insufficient", "clarification"}):
        raise ValueError("Le backend n’a pas renvoyé de résultat complet.")
    return pending


def search(backend_url: str, question: str, timeout: int, *, opener=None) -> dict:
    params = urlencode({"q": question, "mode": "semantic", "answer": "true"})
    url = f"{backend_url.rstrip('/')}/document/search?{params}"
    deadline = monotonic() + timeout
    announced = False
    announced_timeout = False
    open_request = opener or urlopen
    while (remaining := deadline - monotonic()) > 0:
        try:
            with open_request(url, timeout=min(remaining, 30)) as response:
                result = json.load(response)
        except HTTPError as error:
            with error:
                try:
                    detail = json.loads(error.read(4096)).get("detail")
                except (AttributeError, OSError, ValueError):
                    detail = None
            message = detail if isinstance(detail, str) else f"Erreur HTTP {error.code}"
            raise ValueError(message) from error
        except (TimeoutError, URLError) as error:
            if isinstance(error, URLError) and not isinstance(error.reason, TimeoutError):
                raise ValueError(f"Backend inaccessible à {backend_url}. Démarre MaintiDoc puis réessaie.") from error
            if not announced_timeout and monotonic() < deadline:
                print("  Requête lente, nouvel essai automatique…", flush=True)
                announced_timeout = True
        else:
            if not is_pending(result):
                return result

            if not announced:
                print("  Traitement en cours…", flush=True)
                announced = True
        sleep(max(0, min(3, deadline - monotonic())))
    raise ValueError(f"Délai de {timeout} secondes dépassé pour la question.")


def evaluate(
    backend_url: str, timeout: int, *, require_top1: bool = False,
    expected_store: str | None = None, require_agent: bool = False,
    responses: dict[str, dict] | None = None, opener=None,
) -> int:
    cases = load_questions(QUESTIONS)
    ranks = []
    citations = []
    abstentions = []
    clarifications = []
    strategies = []
    agent_checks = []
    content_checks = []
    store_checks = []
    search_question = partial(search, opener=opener) if opener else search
    for number, case in enumerate(cases, start=1):
        print(f"\n[{number}/{len(cases)}] {case.question}", flush=True)
        result = search_question(backend_url, case.question, timeout) if responses is None else responses[case.question]
        if require_agent and "agent" not in result:
            raise ValueError("Ce backend ne fournit pas les décisions de l’agent. Utilise --local pour tester le code actuel.")
        pages = [hit["page"] for hit in result["results"][:TOP_K]]
        answer = result["answer"]
        cited = answer.get("pages", [])
        text = answer.get("text", "")
        store = result.get("vector_store")
        strategy = result.get("strategy")
        print("  Pages trouvées — " + (", ".join(map(str, pages)) or "aucune"))
        if store is not None:
            print(f"  Index vectoriel — {store}")
        if expected_store and (case.strategy == "hybrid" or store is not None or "vector_store" not in result):
            store_checks.append(store == expected_store)
            if store != expected_store:
                print(f"  Index attendu {expected_store} — index obtenu {store or 'inconnu'}")
        if case.strategy:
            strategies.append(strategy == case.strategy)
            print(f"  Stratégie — {strategy or 'inconnue'} (attendue {case.strategy})")
        if require_agent and case.strategy in {"hybrid", "page"}:
            source = result.get("agent")
            agent_checks.append(source == "model")
            print(f"  Décision — {'modèle' if source == 'model' else source or 'inconnue'}")
        if case.strategy == "clarification":
            clarification = answer.get("message", "")
            passed = answer["status"] == "clarification" and bool(clarification.strip()) and not pages and not cited
            clarifications.append(passed)
            print(f"  Clarification attendue — {'OK' if passed else 'échec'}")
            text = clarification or text
        elif case.page is None:
            passed = result.get("total") == 0 and not pages and not cited and not text and answer["status"] == "insufficient"
            abstentions.append(passed)
            print(f"  Abstention attendue — {'OK' if passed else 'échec'}")
        else:
            rank = pages.index(case.page) + 1 if case.page in pages else None
            ranks.append(rank)
            citations.append(case.page in cited)
            print(f"  Page attendue {case.page} — " + (f"rang {rank}" if rank else f"absente du top {TOP_K}"))
            print("  Pages citées — " + (", ".join(map(str, cited)) or "aucune"))
            if answer["status"] == "clarification":
                issues = ["précision demandée"]
            else:
                issues = answer_issues(case, text) if text and answer["status"] == "ready" else ["aucune réponse"]
            content_checks.append(not issues)
            print("  Critères de réponse — " + (", ".join(issues) or "OK"))
        print(f"  Réponse attendue — {case.expected}")
        print("  Réponse obtenue — " + (text or answer.get("message") or "aucune réponse"))

    print()
    if ranks:
        recall = sum(rank is not None for rank in ranks)
        mrr = sum(1 / rank for rank in ranks if rank is not None) / len(ranks)
        print(f"Recall@{TOP_K} — {recall}/{len(ranks)}")
        print(f"MRR@{TOP_K} — {mrr:.3f}")
        print(f"Pages attendues au premier rang — {ranks.count(1)}/{len(ranks)}")
        print(f"Pages attendues citées — {sum(citations)}/{len(citations)}")
        print(f"Critères de réponse vérifiés — {sum(content_checks)}/{len(content_checks)}")
    if abstentions:
        print(f"Abstentions attendues — {sum(abstentions)}/{len(abstentions)}")
    if clarifications:
        print(f"Clarifications attendues — {sum(clarifications)}/{len(clarifications)}")
    if strategies:
        print(f"Stratégies attendues — {sum(strategies)}/{len(strategies)}")
    if expected_store:
        print(f"Recherches vectorielles avec {expected_store} — {sum(store_checks)}/{len(store_checks)}")
    if require_agent:
        print(f"Décisions du modèle attendues — {sum(agent_checks)}/{len(agent_checks)}")
    ranking_passes = all(rank == 1 for rank in ranks) if require_top1 else all(ranks)
    stores_pass = not expected_store or (bool(store_checks) and all(store_checks))
    agent_passes = not require_agent or (bool(agent_checks) and all(agent_checks))
    all_pass = all((
        ranking_passes, all(citations), all(content_checks), all(abstentions),
        all(clarifications), all(strategies), stores_pass, agent_passes,
    ))
    return 0 if all_pass else 1


async def local_question(client, question: str, timeout: int) -> dict:
    params = {"q": question, "mode": "semantic", "answer": "true"}
    try:
        async with asyncio.timeout(timeout):
            while True:
                response = await client.get("/document/search", params=params)
                result = response.json()
                if response.is_error:
                    raise ValueError(result.get("detail", f"Erreur HTTP {response.status_code}"))
                if not is_pending(result):
                    return result
                await asyncio.sleep(3)
    except TimeoutError as error:
        raise ValueError(f"Délai de {timeout} secondes dépassé pour la question « {question} ».") from error


async def local_responses(timeout: int) -> dict[str, dict]:
    from unittest.mock import patch

    from httpx import ASGITransport, AsyncClient

    if __package__:
        from . import auth
        from .main import app
    else:
        import auth
        from main import app

    cases = load_questions(QUESTIONS)
    results = {}
    failure = None
    async def benchmark_session():
        return auth.Session(username="evaluation", role="reader", csrf_token="")

    # This evaluator invokes the app in-process. HTTP servers never use this test session.
    with patch.dict(app.dependency_overrides, {auth.require_session: benchmark_session}):
        async with app.router.lifespan_context(app), AsyncClient(
            transport=ASGITransport(app=app), base_url="http://maintidoc.local",
        ) as client:
            for number, case in enumerate(cases, start=1):
                print(f"Test local {number}/{len(cases)}…", flush=True)
                try:
                    results[case.question] = await local_question(client, case.question, timeout)
                except ValueError as error:
                    failure = error
                    break
    if failure is not None:
        raise failure
    return results


def authenticated_opener(backend_url: str, username: str, password: str):
    open_request = build_opener(HTTPCookieProcessor()).open
    request = Request(
        f"{backend_url.rstrip('/')}/auth/login",
        data=json.dumps({"username": username, "password": password}).encode(),
        headers={"Content-Type": "application/json", "X-MaintiDoc-Login": "1"},
    )
    try:
        with open_request(request, timeout=15):
            return open_request
    except HTTPError as error:
        with error:
            raise ValueError(f"Connexion à MaintiDoc refusée (HTTP {error.code}).") from error


def main() -> int:
    parser = argparse.ArgumentParser(description="Évalue les questions du manuel SAN sur MaintiDoc.")
    parser.add_argument("--backend-url", default="http://127.0.0.1:8000", help="Adresse du backend MaintiDoc")
    parser.add_argument("--timeout", type=int, default=900, help="Délai maximal par question, en secondes")
    parser.add_argument("--top1", action="store_true", help="Exige la page attendue au premier rang")
    parser.add_argument("--store", choices=("qdrant", "sqlite"), help="Exige cet index pour les recherches vectorielles")
    parser.add_argument("--agent", action="store_true", help="Vérifie que le modèle a choisi les outils attendus")
    parser.add_argument("--local", action="store_true", help="Teste le code actuel directement, avec ses services Qdrant et Ollama")
    parser.add_argument("--username", default=os.getenv("MAINTIDOC_EVAL_USERNAME"),
                        help="Compte utilisé pour tester un backend en cours d’exécution")
    options = parser.parse_args()
    if options.timeout < 1:
        parser.error("--timeout doit être supérieur à zéro.")
    if not options.local and not options.username:
        parser.error("Indique --username pour te connecter au backend, ou utilise --local.")

    try:
        responses = asyncio.run(local_responses(options.timeout)) if options.local else None
        opener = None
        if not options.local:
            password = os.getenv("MAINTIDOC_EVAL_PASSWORD") or getpass("Mot de passe MaintiDoc : ")
            opener = authenticated_opener(options.backend_url, options.username, password)
        return evaluate(options.backend_url, options.timeout, require_top1=options.top1,
                        expected_store=options.store, require_agent=options.agent, responses=responses, opener=opener)
    except (OSError, ValueError) as error:
        print(f"\nÉvaluation interrompue — {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
