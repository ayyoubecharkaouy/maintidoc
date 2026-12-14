from functools import cached_property, lru_cache
from math import isfinite
from pathlib import Path

if __package__:
    from . import answers
else:
    import answers


MODEL_DIRECTORY_ENV = "MAINTIDOC_RERANKER_MODEL_DIR"
BATCH_SIZE = 8
MAX_LENGTH = 256


def candidate_passages(question: str, pages: list[str], cache: Path, ranking: list[int]) -> list[dict]:
    terms = answers.evidence_terms(question)
    subject = answers.question_subject(question)

    def score(text: str) -> float:
        return answers.evidence_score(terms, subject, text)

    passages = []
    for page in ranking:
        ocr = cache / f"{page}.txt"
        sources = [("text", pages[page - 1])]
        if ocr.is_file():
            sources.append(("image", ocr.read_text(encoding="utf-8")))
        for source, raw in sources:
            passage = max(answers.passage_options(raw), key=score, default="")
            if passage:
                passages.append({"page": page, "text": passage, "source": source})
    return passages


class Reranker:
    def __init__(self, model_path: Path):
        self.model_path = model_path

    @cached_property
    def score(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not self.model_path.is_dir():
            raise ValueError(f"{MODEL_DIRECTORY_ENV} doit désigner le dossier model du ZIP Colab.")
        options = {"local_files_only": True, "trust_remote_code": False}
        # Transformers 4.57.6 can misidentify a local XLM-R tokenizer as Mistral.
        tokenizer = AutoTokenizer.from_pretrained(self.model_path, fix_mistral_regex=False, **options)
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_path, use_safetensors=True, **options,
        ).eval()
        if model.config.num_labels != 1:
            raise ValueError("Le reranker doit produire un seul score par passage.")

        @lru_cache(maxsize=32)
        def score_passages(question: str, passages: tuple[str, ...]) -> tuple[float, ...]:
            scores = []
            with torch.inference_mode():
                for offset in range(0, len(passages), BATCH_SIZE):
                    batch = passages[offset:offset + BATCH_SIZE]
                    tokens = tokenizer(
                        [question] * len(batch), list(batch), padding=True, truncation=True,
                        max_length=MAX_LENGTH, return_tensors="pt",
                    )
                    scores.extend(model(**tokens).logits.flatten().tolist())
            if len(scores) != len(passages) or not all(map(isfinite, scores)):
                raise ValueError("Le reranker a renvoyé des scores invalides.")
            return tuple(scores)

        return score_passages

    def rank(self, question: str, pages: list[str], cache: Path, hits: list[dict]) -> list[dict] | None:
        passages = candidate_passages(question, pages, cache, [hit["page"] for hit in hits])
        if len({item["page"] for item in passages}) < 2:
            return None

        page_scores = {}
        scores = self.score(question, tuple(item["text"] for item in passages))
        for item, score in zip(passages, scores, strict=True):
            page = item["page"]
            page_scores[page] = max(page_scores.get(page, float("-inf")), score)
        return sorted(hits, key=lambda hit: page_scores.get(hit["page"], float("-inf")), reverse=True)
