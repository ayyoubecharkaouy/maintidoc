import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from backend import main, workflow


class WorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def test_clarifies_vague_questions_without_searching(self):
        search = AsyncMock()
        respond = Mock()
        context = workflow.SearchContext(hybrid=search, respond=respond)

        result = await workflow.run_search("Que vérifier ?", context)

        self.assertEqual(result["strategy"], "clarification")
        self.assertEqual(result["results"], [])
        self.assertEqual(result["answer"]["status"], "clarification")
        search.assert_not_awaited()
        respond.assert_not_called()

    async def test_a_short_technical_question_can_use_hybrid_search(self):
        search = AsyncMock(return_value={
            "total": 0, "results": [], "semantic_status": "loading", "ocr_status": "ready",
        })
        respond = Mock()
        result = await workflow.run_search("SAN ?", workflow.SearchContext(hybrid=search, respond=respond))

        self.assertEqual(result["strategy"], "hybrid")
        search.assert_awaited_once()
        respond.assert_not_called()

    async def test_abstains_for_an_absent_reference_without_hybrid_fallback(self):
        reference = AsyncMock(return_value={
            "total": 0, "results": [], "semantic_status": "ready", "ocr_status": "ready", "vector_store": None,
        })
        hybrid = AsyncMock()
        respond = Mock(return_value={"status": "insufficient"})
        context = workflow.SearchContext(hybrid=hybrid, reference=reference, respond=respond)

        result = await workflow.run_search("Quel est le numéro de série de SAN-MD-042 ?", context)

        self.assertEqual(result["strategy"], "reference")
        self.assertEqual(result["answer"], {"status": "insufficient"})
        reference.assert_awaited_once()
        hybrid.assert_not_awaited()
        respond.assert_called_once_with([])

    async def test_waits_for_search_and_preserves_the_answer_excerpt(self):
        hits = [{"page": 39, "source": "image", "excerpt": "Ancien OCR"}]
        search = AsyncMock(side_effect=[
            {"total": 0, "results": [], "semantic_status": "loading", "ocr_status": "ready"},
            {"total": 1, "results": hits, "semantic_status": "ready", "ocr_status": "ready", "vector_store": "qdrant"},
        ])
        respond = Mock(return_value={"status": "ready", "pages": [39], "text": "Power Systems", "source_excerpt": "Power Systems"})
        context = workflow.SearchContext(hybrid=search, respond=respond)
        question = "Quels systèmes se trouvent dans le schéma ?"

        waiting = await workflow.run_search(question, context)
        self.assertEqual(waiting["strategy"], "hybrid")
        self.assertEqual(waiting["semantic_status"], "loading")
        respond.assert_not_called()

        complete = await workflow.run_search(question, context)
        self.assertEqual(complete["answer"]["pages"], [39])
        self.assertEqual(complete["results"][0]["excerpt"], "Power Systems")
        self.assertEqual(complete["vector_store"], "qdrant")
        respond.assert_called_once_with(hits)

    async def test_clarification_in_search_entry_point_skips_ocr(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "document.pdf"
            path.touch()
            with patch.object(main, "start_image_index") as ocr:
                result = await main.search_document(main.app, path, ["Le SAN"], "Que vérifier ?", "semantic", answer=True)
        self.assertEqual(result["answer"]["status"], "clarification")
        ocr.assert_not_called()


if __name__ == "__main__":
    unittest.main()
