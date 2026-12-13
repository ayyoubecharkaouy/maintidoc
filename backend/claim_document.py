import argparse
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from .auth import database
from .main import upload_paths


def claim_document(document_id: UUID, username: str) -> None:
    username = username.strip().lower()
    with closing(database()) as db:
        if not db.execute("SELECT 1 FROM accounts WHERE username = ?", (username,)).fetchone():
            raise ValueError("Compte introuvable.")

    pdf, owner = upload_paths(document_id)
    if not pdf.is_file():
        raise ValueError("PDF importé introuvable.")

    with TemporaryDirectory(dir=owner.parent) as directory:
        temporary = Path(directory) / "owner.txt"
        temporary.write_text(username, encoding="utf-8")
        try:
            owner.hardlink_to(temporary)
        except FileExistsError as error:
            if owner.read_text(encoding="utf-8") != username:
                raise ValueError("Ce PDF est déjà rattaché à un autre compte.") from error


def main() -> None:
    parser = argparse.ArgumentParser(description="Rattache un ancien PDF importé à un compte MaintiDoc.")
    parser.add_argument("document_id", type=UUID)
    parser.add_argument("username")
    options = parser.parse_args()
    try:
        claim_document(options.document_id, options.username)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print("PDF rattaché au compte.")


if __name__ == "__main__":
    main()
