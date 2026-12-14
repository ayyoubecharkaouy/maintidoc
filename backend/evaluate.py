import argparse
import asyncio
import json
import os
import re
import unicodedata
from dataclasses import dataclass
from functools import partial
from getpass import getpass
from math import log2
from pathlib import Path
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPCookieProcessor, Request, build_opener, urlopen


QUESTIONS = Path(__file__).resolve().parents[1] / "questions-test.md"
TOP_K = 5
MRR_K = 10


@dataclass(frozen=True)
class TestCase:
    question: str
    expected: str
    page: int | None
    required: str = "—"
    forbidden: str = "—"
    strategy: str = ""
    alternate_pages: tuple[int, ...] = ()
    supporting_pages: tuple[int, ...] = ()

    @property
    def expected_pages(self) -> tuple[int, ...]:
        return (self.page, *self.alternate_pages) if self.page is not None else ()


def page_numbers(field: str) -> tuple[int, ...]:
    if field == "—":
        return ()
    pieces = [part.strip() for part in field.split(",")]
    if any(not part.isascii() or not part.isdecimal() or int(part) < 1 for part in pieces):
        raise ValueError(f"Pages de référence invalides — {field}")
    pages = tuple(map(int, pieces))
    if len(set(pages)) != len(pages):
        raise ValueError(f"Pages de référence répétées — {field}")
    return pages


def load_questions(path: Path) -> list[TestCase]:
    cases = []
    questions = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip().startswith("|"):
            continue
        columns = [column.strip() for column in line.strip().strip("|").split("|")]
        if len(columns) not in {3, 5, 6, 7}:
            raise ValueError(f"Ligne de test invalide dans {path.name}")
        question, expected, page_field, *checks = columns
        if page_field in {"Page du PDF", "Pages du PDF"} or set(page_field) == {"-"}:
            continue
        question = question.replace("`", "")
        if not 1 <= len(question) <= 160 or not expected or question in questions:
            raise ValueError(f"Ligne de test invalide dans {path.name}")
        pages = page_numbers(page_field)
        supporting = page_numbers(checks.pop()) if len(checks) == 4 else ()
        if supporting and (not pages or set(pages) & set(supporting)):
            raise ValueError(f"Pages secondaires invalides dans {path.name}")
        if len(checks) == 3 and checks[-1] not in {"hybrid", "reference", "page", "clarification"}:
            raise ValueError(f"Stratégie inconnue dans {path.name}")
        questions.add(question)
        cases.append(TestCase(
            question, expected.replace("`", ""), pages[0] if pages else None, *checks,
            alternate_pages=pages[1:], supporting_pages=supporting,
        ))
    if not cases:
        raise ValueError(f"Aucune question de test dans {path.name}")
    return cases


def discounted_gain(grades: list[int]) -> float:
    return sum((2**grade - 1) / log2(rank + 1) for rank, grade in enumerate(grades[:TOP_K], start=1))


def ranking_scores(pages: list[int], expected: tuple[int, ...], supporting: tuple[int, ...]) -> tuple[int | None, float, float]:
    relevant = set(expected)
    rank = next((rank for rank, page in enumerate(pages[:MRR_K], start=1) if page in relevant), None)
    recall = len(relevant.intersection(pages[:TOP_K])) / len(relevant)
    grades = dict.fromkeys(supporting, 1) | dict.fromkeys(expected, 2)
    ideal_gain = discounted_gain(sorted(grades.values(), reverse=True))
    # Repeated result pages do not earn additional relevance.
    gain = discounted_gain([grades.pop(page, 0) for page in pages[:TOP_K]])
    return rank, recall, gain / ideal_gain


def search_parameters(question: str) -> dict:
    return {"q": question, "mode": "semantic", "answer": "true", "limit": MRR_K}


def normalized_words(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(character for character in folded if not unicodedata.combining(character))
    words = re.findall(r"\d+(?:[.,]\d+)+|[^\W_]+", plain)
    return " " + " ".join(word.replace(",", ".") for word in words) + " "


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
    if not pending and result.get("result_limit") != MRR_K:
        raise ValueError("Ce backend ne mesure pas jusqu’au dixième résultat. Utilise --local ou redémarre le backend.")
    return pending


def search(backend_url: str, question: str, timeout: int, *, opener=None) -> dict:
    params = urlencode(search_parameters(question))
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
    expected_store: str | None = None, require_agent: bool = False, require_reranker: bool = False,
    responses: dict[str, dict] | None = None, opener=None,
    questions_path: Path | None = None, report_path: Path | None = None,
) -> int:
    cases = load_questions(questions_path or QUESTIONS)
    ranks = []
    recalls = []
    ndcgs = []
    citations = []
    abstentions = []
    clarifications = []
    strategies = []
    agent_checks = []
    reranker_checks = []
    content_checks = []
    store_checks = []
    report = []
    search_question = partial(search, opener=opener) if opener else search
    for number, case in enumerate(cases, start=1):
        print(f"\n[{number}/{len(cases)}] {case.question}", flush=True)
        result = search_question(backend_url, case.question, timeout) if responses is None else responses[case.question]
        if require_agent and "agent" not in result:
            raise ValueError("Ce backend ne fournit pas les décisions de l’agent. Utilise --local pour tester le code actuel.")
        pages = [hit["page"] for hit in result["results"][:MRR_K]]
        answer = result["answer"]
        cited = answer.get("pages", [])
        text = answer.get("text", "")
        store = result.get("vector_store")
        strategy = result.get("strategy")
        entry = {
            "question": case.question, "expected_answer": case.expected,
            "expected_pages": case.expected_pages, "supporting_pages": case.supporting_pages,
            "retrieved_pages": pages, "cited_pages": cited, "expected_strategy": case.strategy,
            "strategy": strategy, "agent": result.get("agent"), "vector_store": store,
            "answer_status": answer["status"],
        }
        issues = []
        print("  Pages trouvées — " + (", ".join(map(str, pages)) or "aucune"))
        if store is not None:
            print(f"  Index vectoriel — {store}")
        if expected_store and (case.strategy == "hybrid" or store is not None or "vector_store" not in result):
            store_checks.append(store == expected_store)
            if store != expected_store:
                print(f"  Index attendu {expected_store} — index obtenu {store or 'inconnu'}")
                issues.append("index_vectoriel")
        if case.strategy:
            strategies.append(strategy == case.strategy)
            print(f"  Stratégie — {strategy or 'inconnue'} (attendue {case.strategy})")
            if strategy != case.strategy:
                issues.append("stratégie")
        if require_agent and case.strategy in {"hybrid", "page"}:
            source = result.get("agent")
            agent_checks.append(source == "model")
            print(f"  Décision — {'modèle' if source == 'model' else source or 'inconnue'}")
            if source != "model":
                issues.append("décision_agent")
        reranking = result.get("reranker")
        if reranking is not None:
            entry["reranker"] = reranking
            print(f"  Reranker — {reranking}")
        if require_reranker and case.strategy == "hybrid" and (len(pages) > 1 or reranking is not None):
            reranker_checks.append(reranking == "applied")
            if reranking != "applied":
                issues.append("reranker")
        if case.strategy == "clarification":
            clarification = answer.get("message", "")
            passed = answer["status"] == "clarification" and bool(clarification.strip()) and not pages and not cited
            clarifications.append(passed)
            print(f"  Clarification attendue — {'OK' if passed else 'échec'}")
            if not passed:
                issues.append("clarification")
            text = clarification or text
        elif case.page is None:
            passed = not cited and not text and answer["status"] == "insufficient"
            if case.strategy == "reference":
                passed = passed and result.get("total") == 0 and not pages
            abstentions.append(passed)
            print(f"  Abstention attendue — {'OK' if passed else 'échec'}")
            if not passed:
                issues.append("abstention")
        else:
            rank, recall, ndcg = ranking_scores(pages, case.expected_pages, case.supporting_pages)
            ranks.append(rank)
            recalls.append(recall)
            ndcgs.append(ndcg)
            citation_ok = bool(set(case.expected_pages).intersection(cited))
            citations.append(citation_ok)
            entry.update(rank=rank, recall_at_5=recall, ndcg_at_5=ndcg)
            if rank is None or rank > (1 if require_top1 else TOP_K):
                issues.append("classement")
            if not citation_ok:
                issues.append("citation")
            expected_pages = ", ".join(map(str, case.expected_pages))
            print(f"  Pages attendues {expected_pages} — " + (f"rang {rank}" if rank else f"absentes du top {MRR_K}"))
            print("  Pages citées — " + (", ".join(map(str, cited)) or "aucune"))
            if answer["status"] == "clarification":
                content_issues = ["précision demandée"]
            else:
                content_issues = answer_issues(case, text) if text and answer["status"] == "ready" else ["aucune réponse"]
            content_checks.append(not content_issues)
            if content_issues:
                issues.append("contenu")
            entry["content_issues"] = content_issues
            print("  Critères de réponse — " + (", ".join(content_issues) or "OK"))
        print(f"  Réponse attendue — {case.expected}")
        obtained = text or answer.get("message") or ""
        print("  Réponse obtenue — " + (obtained or "aucune réponse"))
        entry.update(answer=obtained, issues=issues)
        report.append(entry)

    print()
    metrics = {}
    if ranks:
        mrr5 = sum(1 / rank for rank in ranks if rank is not None and rank <= TOP_K) / len(ranks)
        mrr10 = sum(1 / rank for rank in ranks if rank is not None) / len(ranks)
        metrics = {"recall_at_5": sum(recalls) / len(ranks), "ndcg_at_5": sum(ndcgs) / len(ranks),
                   "mrr_at_5": mrr5, "mrr_at_10": mrr10}
        print(f"Recall@{TOP_K} — {metrics['recall_at_5']:.3f}")
        print(f"nDCG@{TOP_K} — {metrics['ndcg_at_5']:.3f}")
        print(f"MRR@{TOP_K} — {mrr5:.3f}")
        print(f"MRR@{MRR_K} — {mrr10:.3f}")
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
    if require_reranker:
        print(f"Reclassements appliqués — {sum(reranker_checks)}/{len(reranker_checks)}")
    ranking_passes = all(rank is not None and rank <= (1 if require_top1 else TOP_K) for rank in ranks)
    stores_pass = not expected_store or (bool(store_checks) and all(store_checks))
    agent_passes = not require_agent or (bool(agent_checks) and all(agent_checks))
    reranker_passes = not require_reranker or (bool(reranker_checks) and all(reranker_checks))
    all_pass = all((
        ranking_passes, all(citations), all(content_checks), all(abstentions),
        all(clarifications), all(strategies), stores_pass, agent_passes, reranker_passes,
    ))
    if report_path:
        report_path.write_text(
            json.dumps({"passed": all_pass, "metrics": metrics, "cases": report}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Rapport JSON écrit dans {report_path}")
    return 0 if all_pass else 1


async def local_question(client, question: str, timeout: int) -> dict:
    params = search_parameters(question)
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


async def local_responses(timeout: int, questions_path: Path | None = None) -> dict[str, dict]:
    from unittest.mock import patch

    from httpx import ASGITransport, AsyncClient

    if __package__:
        from . import auth
        from .main import app
    else:
        import auth
        from main import app

    cases = load_questions(questions_path or QUESTIONS)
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
    parser.add_argument("--reranker", action="store_true", help="Exige le reranker pour les recherches hybrides avec plusieurs pages")
    parser.add_argument("--local", action="store_true", help="Teste le code actuel directement, avec ses services Qdrant et Ollama")
    parser.add_argument("--username", default=os.getenv("MAINTIDOC_EVAL_USERNAME"),
                        help="Compte utilisé pour tester un backend en cours d’exécution")
    parser.add_argument("--questions", type=Path, default=QUESTIONS, help="Fichier Markdown des questions et des pages attendues")
    parser.add_argument("--report", type=Path, help="Enregistre les mesures et les erreurs par question dans un fichier JSON")
    options = parser.parse_args()
    if options.timeout < 1:
        parser.error("--timeout doit être supérieur à zéro.")
    if not options.local and not options.username:
        parser.error("Indique --username pour te connecter au backend, ou utilise --local.")

    if options.report and options.report.resolve() == options.questions.resolve():
        parser.error("Choisis un fichier de rapport différent du fichier de questions.")

    try:
        responses = asyncio.run(local_responses(options.timeout, options.questions)) if options.local else None
        opener = None
        if not options.local:
            password = os.getenv("MAINTIDOC_EVAL_PASSWORD") or getpass("Mot de passe MaintiDoc : ")
            opener = authenticated_opener(options.backend_url, options.username, password)
        return evaluate(options.backend_url, options.timeout, require_top1=options.top1,
                        expected_store=options.store, require_agent=options.agent, responses=responses, opener=opener,
                        require_reranker=options.reranker, questions_path=options.questions, report_path=options.report)
    except (OSError, ValueError) as error:
        print(f"\nÉvaluation interrompue — {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
