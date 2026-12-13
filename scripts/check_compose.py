import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen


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
    print(f"{label} — OK")


def main() -> None:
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


if __name__ == "__main__":
    main()
