import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path
from textwrap import dedent
from urllib.error import HTTPError
from urllib.request import Request, urlopen


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = Path(tempfile.gettempdir()) / "maintidoc-evaluation-compose.json"
CONTAINER_EVALUATION = dedent("""\
    import os
    import subprocess
    import sys
    from pathlib import Path
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(prefix="maintidoc-evaluation-") as directory:
        questions = Path(directory) / "questions.md"
        report = Path(directory) / "rapport.json"
        questions.write_bytes(sys.stdin.buffer.read())
        store = "qdrant" if os.getenv("QDRANT_URL", "").strip() else "sqlite"
        result = subprocess.run([
            sys.executable, "evaluate.py", "--local", "--store", store,
            "--questions", str(questions), "--report", str(report), *sys.argv[1:],
        ], stdout=sys.stderr)
        if report.is_file():
            sys.stdout.buffer.write(report.read_bytes())
        raise SystemExit(result.returncode)
""")


def check(label: str, url: str, expected: int = 200, api_key: str = "") -> None:
    request = Request(url)
    if api_key:
        request.add_unredirected_header("api-key", api_key)
    try:
        with urlopen(request, timeout=5) as response:
            status = response.status
    except HTTPError as error:
        with error:
            status = error.code
    except OSError as error:
        raise SystemExit(f"{label} inaccessible ({type(error).__name__}).") from None
    if status != expected:
        raise SystemExit(f"{label} a répondu HTTP {status}, attendu HTTP {expected}.")
    print(f"{label} — OK", flush=True)


def check_services() -> None:
    backend = f"http://127.0.0.1:{os.getenv('MAINTIDOC_API_PORT', '8001')}"
    frontend = f"http://127.0.0.1:{os.getenv('MAINTIDOC_WEB_PORT', '3001')}"
    check("Backend", f"{backend}/healthz")
    check("Frontend et proxy vers le backend", f"{frontend}/api/healthz")
    check("Accès anonyme au PDF refusé", f"{frontend}/api/document", 401)

    ollama = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    check("Ollama", f"{ollama}/api/version")
    qdrant = os.getenv("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/")
    if qdrant:
        check("Qdrant", f"{qdrant}/readyz", api_key=os.getenv("QDRANT_API_KEY", ""))


def evaluate_compose(report_path: Path, require_reranker: bool) -> int:
    command = ["docker", "compose", "exec", "-T", "backend", "python", "-c", CONTAINER_EVALUATION]
    if require_reranker:
        command.append("--reranker")
    with (PROJECT / "questions-evaluation.md").open("rb") as questions:
        run = subprocess.run(command, cwd=PROJECT, stdin=questions, stdout=subprocess.PIPE)
    if not run.stdout and run.returncode:
        print("L’évaluation s’est arrêtée avant de produire un rapport.", flush=True)
        return run.returncode

    report = json.loads(run.stdout)
    if not isinstance(report, dict) or not isinstance(report.get("cases"), list):
        raise ValueError("Le conteneur n’a pas renvoyé un rapport d’évaluation.")
    if run.returncode not in (0, 1) or report.get("passed") is not (run.returncode == 0):
        raise ValueError("Le rapport et le code de sortie de l’évaluation sont incohérents.")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=report_path.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(run.stdout)
        temporary.replace(report_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    print(f"Rapport JSON enregistré sur la machine — {report_path}", flush=True)
    return run.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Vérifie MaintiDoc sous Docker Compose.")
    parser.add_argument("--evaluate", action="store_true", help="Rejoue les 13 scénarios après les contrôles de disponibilité")
    parser.add_argument("--reranker", action="store_true", help="Exige le reclassement pour les recherches hybrides")
    parser.add_argument("--report", type=Path, help=f"Enregistre le rapport JSON (par défaut {DEFAULT_REPORT})")
    options = parser.parse_args()
    check_services()
    if options.evaluate or options.reranker or options.report:
        try:
            return evaluate_compose(options.report or DEFAULT_REPORT, options.reranker)
        except (OSError, ValueError) as error:
            parser.exit(2, f"Évaluation interrompue — {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
