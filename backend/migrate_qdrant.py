import argparse
from pathlib import Path

from fastapi import HTTPException

if __package__:
    from . import main, semantic
    from .qdrant_store import QdrantError, QdrantIndex, qdrant_api_key
else:
    import main
    import semantic
    from qdrant_store import QdrantError, QdrantIndex, qdrant_api_key


def migrate(pdf: Path, url: str) -> None:
    version = main.pdf_version(pdf)
    cache = main.image_cache(pdf)
    index = cache / f"{semantic.MODEL.replace(':', '-')}.sqlite3"
    if not index.is_file() or not (cache / "complete").is_file():
        raise ValueError("Lance d’abord une recherche par sens jusqu’à la fin de l’indexation de ce PDF.")

    passages = list(semantic.document_passages(main.manual_pages(version), cache))
    fingerprints = {fingerprint for _, _, _, fingerprint in passages}
    vectors = semantic.stored_vectors(index)
    if not fingerprints or not fingerprints <= vectors.keys():
        raise ValueError("L’index SQLite ne contient pas encore tous les passages de ce PDF.")

    dimensions = {len(vectors[fingerprint]) for fingerprint in fingerprints}
    if len(dimensions) != 1 or 0 in dimensions:
        raise ValueError("L’index SQLite contient des vecteurs de dimensions incompatibles.")
    if main.pdf_version(pdf) != version:
        raise ValueError("Le PDF a changé pendant la lecture de l’index.")

    remote = QdrantIndex(url, semantic.MODEL, dimensions.pop(), passages, qdrant_api_key())
    remote.publish(vectors)
    print(f"Vecteurs existants réutilisés — {len(fingerprints)}")
    for source, collection in remote.collections.items():
        if remote.passages[source]:
            print(f"{collection} — {remote.count(source)} passages")


def cli() -> int:
    parser = argparse.ArgumentParser(description="Copie les vecteurs SQLite d’un PDF vers Qdrant.")
    parser.add_argument("--pdf", type=Path, default=main.MANUAL_PATH, help="Chemin du PDF déjà indexé")
    parser.add_argument("--url", default=semantic.QDRANT_URL or "http://127.0.0.1:6333", help="Adresse de Qdrant")
    args = parser.parse_args()
    try:
        migrate(args.pdf.resolve(), args.url)
    except HTTPException as error:
        print(f"Migration interrompue — {error.detail}")
        return 1
    except (OSError, QdrantError, ValueError) as error:
        print(f"Migration interrompue — {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
