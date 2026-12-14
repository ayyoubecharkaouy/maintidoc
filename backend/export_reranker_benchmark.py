import argparse
import json
from hashlib import file_digest
from pathlib import Path

if __package__:
    from . import answers, main
    from .evaluate import load_questions
else:
    import answers
    import main
    from evaluate import load_questions


ROOT = Path(__file__).resolve().parents[1]


def export_benchmark(report_path: Path, questions_path: Path, pdf: Path) -> dict:
    questions = load_questions(questions_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    saved_cases = report["cases"]
    if [row["question"] for row in saved_cases] != [case.question for case in questions]:
        raise ValueError("Le rapport et les questions doivent correspondre dans le même ordre.")

    pages = main.extract_pages(pdf)
    cache = main.image_cache(pdf)
    if not (cache / "complete").is_file():
        raise ValueError("Le cache OCR de ce PDF est incomplet. Termine l’indexation dans MaintiDoc.")

    cases = []
    for question, row in zip(questions, saved_cases, strict=True):
        strategy = row["strategy"]
        if strategy != question.strategy or tuple(row["expected_pages"]) != question.expected_pages:
            raise ValueError(f"Le rapport est incohérent pour « {question.question} ».")
        ranking = row["retrieved_pages"]
        if len(ranking) != len(set(ranking)) or any(type(page) is not int or not 1 <= page <= len(pages) for page in ranking):
            raise ValueError(f"Pages invalides pour « {question.question} ».")
        if strategy == "hybrid" and question.expected_pages and not ranking:
            raise ValueError(f"Aucune page à reclasser pour « {question.question} ».")
        passages = []
        if strategy == "hybrid" and question.expected_pages:
            terms = answers.evidence_terms(question.question)
            subject = answers.question_subject(question.question)

            def score(text: str) -> float:
                return answers.evidence_score(terms, subject, text)

            for page in ranking:
                ocr = cache / f"{page}.txt"
                sources = [("text", pages[page - 1])]
                if ocr.is_file():
                    sources.append(("image", ocr.read_text(encoding="utf-8")))
                for source, raw in sources:
                    passage = max(answers.passage_options(raw), key=score, default="")
                    if passage:
                        passages.append({"page": page, "text": passage, "source": source})
        cases.append({
            "question": question.question,
            "strategy": strategy,
            "expected_pages": question.expected_pages,
            "supporting_pages": question.supporting_pages,
            "current_pages": ranking,
            "recorded_answer_status": row["answer_status"],
            "passages": passages,
        })

    with pdf.open("rb") as document:
        fingerprint = file_digest(document, "sha256").hexdigest()
    return {"schema": 1, "pdf_sha256": fingerprint, "source_report": report_path.name, "cases": cases}


def cli() -> None:
    parser = argparse.ArgumentParser(description="Reconstitue les passages des pages d’un rapport MaintiDoc pour Colab.")
    parser.add_argument("report", type=Path, help="Rapport JSON produit par backend/evaluate.py")
    parser.add_argument("output", type=Path, help="Fichier JSON de passages et de classements")
    parser.add_argument("--questions", type=Path, default=ROOT / "questions-evaluation.md")
    options = parser.parse_args()
    try:
        benchmark = export_benchmark(options.report, options.questions, main.manual_pdf())
        with options.output.open("x", encoding="utf-8") as output:
            json.dump(benchmark, output, ensure_ascii=False, indent=2)
            output.write("\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Export interrompu — {error}\n")
    print(f"{len(benchmark['cases'])} questions exportées — {options.output}")


if __name__ == "__main__":
    cli()
