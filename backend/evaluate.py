import argparse
import json
from pathlib import Path
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen


QUESTIONS = Path(__file__).resolve().parents[1] / "questions-test.md"
TOP_K = 5


def load_questions(path: Path) -> list[tuple[str, str, int | None]]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip().startswith("|"):
            continue
        columns = [column.strip() for column in line.strip().strip("|").split("|")]
        if len(columns) != 3:
            raise ValueError(f"Ligne de test invalide dans {path.name}")
        question, expected, page = columns
        if page == "Page du PDF" or set(page) == {"-"}:
            continue
        if not question or not expected or (page != "—" and (not page.isascii() or not page.isdecimal() or int(page) < 1)):
            raise ValueError(f"Ligne de test invalide dans {path.name}")
        cases.append((question.replace("`", ""), expected.replace("`", ""), None if page == "—" else int(page)))
    if not cases:
        raise ValueError(f"Aucune question de test dans {path.name}")
    return cases


def search(backend_url: str, question: str, timeout: int) -> dict:
    params = urlencode({"q": question, "mode": "semantic", "answer": "true"})
    url = f"{backend_url.rstrip('/')}/document/search?{params}"
    deadline = monotonic() + timeout
    announced = False
    while (remaining := deadline - monotonic()) > 0:
        try:
            with urlopen(url, timeout=min(remaining, 30)) as response:
                result = json.load(response)
        except HTTPError as error:
            with error:
                try:
                    detail = json.loads(error.read(4096)).get("detail")
                except (AttributeError, OSError, ValueError):
                    detail = None
            message = detail if isinstance(detail, str) else f"Erreur HTTP {error.code}"
            raise ValueError(message) from error
        except URLError as error:
            raise ValueError(f"Backend inaccessible à {backend_url}. Démarre MaintiDoc puis réessaie.") from error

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
        if not pending:
            if not isinstance(result.get("results"), list) or answer.get("status") not in {"ready", "insufficient"}:
                raise ValueError("Le backend n’a pas renvoyé de résultat complet.")
            return result

        if not announced:
            print("  Traitement en cours…", flush=True)
            announced = True
        sleep(max(0, min(3, deadline - monotonic())))
    raise ValueError(f"Délai de {timeout} secondes dépassé pour la question.")


def evaluate(backend_url: str, timeout: int) -> int:
    cases = load_questions(QUESTIONS)
    ranks = []
    citations = []
    abstentions = []
    for number, (question, expected, page) in enumerate(cases, start=1):
        print(f"\n[{number}/{len(cases)}] {question}", flush=True)
        result = search(backend_url, question, timeout)
        pages = [hit["page"] for hit in result["results"][:TOP_K]]
        answer = result["answer"]
        cited = answer.get("pages", [])
        print("  Pages trouvées — " + (", ".join(map(str, pages)) or "aucune"))
        if page is None:
            passed = result.get("total") == 0 and not pages and answer["status"] == "insufficient"
            abstentions.append(passed)
            print(f"  Abstention attendue — {'OK' if passed else 'échec'}")
        else:
            rank = pages.index(page) + 1 if page in pages else None
            ranks.append(rank)
            citations.append(page in cited)
            print(f"  Page attendue {page} — " + (f"rang {rank}" if rank else f"absente du top {TOP_K}"))
            print("  Pages citées — " + (", ".join(map(str, cited)) or "aucune"))
        print(f"  Réponse attendue — {expected}")
        print("  Réponse obtenue — " + (answer.get("text") or "aucune réponse"))

    print()
    if ranks:
        recall = sum(rank is not None for rank in ranks)
        mrr = sum(1 / rank for rank in ranks if rank is not None) / len(ranks)
        print(f"Recall@{TOP_K} — {recall}/{len(ranks)}")
        print(f"MRR@{TOP_K} — {mrr:.3f}")
        print(f"Pages attendues citées — {sum(citations)}/{len(citations)}")
    if abstentions:
        print(f"Abstentions attendues — {sum(abstentions)}/{len(abstentions)}")
    return 0 if all(ranks) and all(citations) and all(abstentions) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Évalue les questions du manuel SAN sur MaintiDoc.")
    parser.add_argument("--backend-url", default="http://127.0.0.1:8000", help="Adresse du backend MaintiDoc")
    parser.add_argument("--timeout", type=int, default=900, help="Délai maximal par question, en secondes")
    options = parser.parse_args()
    if options.timeout < 1:
        parser.error("--timeout doit être supérieur à zéro.")

    try:
        return evaluate(options.backend_url, options.timeout)
    except (OSError, ValueError) as error:
        print(f"\nÉvaluation interrompue — {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
