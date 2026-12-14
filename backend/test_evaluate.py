import io
import json
import unittest
from contextlib import redirect_stdout
from math import log2
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import URLError

from backend import evaluate


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(evaluate, "monotonic", side_effect=lambda: self.now))
        self.enterContext(patch.object(evaluate, "sleep", side_effect=self.advance))

    def advance(self, seconds):
        self.now += seconds

    def test_retries_a_timed_out_poll_after_generation_starts(self):
        complete = {"results": [{"page": 65}], "result_limit": 10,
                    "answer": {"status": "ready", "text": "10 km.", "pages": [65]}}
        responses = iter([{"answer": {"status": "generating"}}, TimeoutError(), URLError(TimeoutError()), complete])

        def open_request(_url, timeout):
            result = next(responses)
            if isinstance(result, Exception):
                self.advance(timeout)
                raise result
            return io.BytesIO(json.dumps(result).encode())

        with patch.object(evaluate, "urlopen", side_effect=open_request) as request:
            self.assertEqual(evaluate.search("http://localhost:8000", "Distance maximale ?", 75), complete)
        self.assertEqual(request.call_count, 4)
        self.assertEqual(self.output.getvalue().count("Requête lente"), 1)

    def test_stops_when_the_question_deadline_is_reached(self):
        def open_request(_url, timeout):
            self.advance(timeout)
            raise TimeoutError()

        with patch.object(evaluate, "urlopen", side_effect=open_request) as request:
            with self.assertRaisesRegex(ValueError, "Délai de 35 secondes dépassé"):
                evaluate.search("http://localhost:8000", "Distance maximale ?", 35)
        self.assertEqual([call.kwargs["timeout"] for call in request.call_args_list], [30, 2])

    def test_reports_connection_refused_without_retrying(self):
        refusal = URLError(ConnectionRefusedError())
        with patch.object(evaluate, "urlopen", side_effect=refusal) as request:
            with self.assertRaisesRegex(ValueError, "Backend inaccessible"):
                evaluate.search("http://localhost:8000", "Distance maximale ?", 75)
        request.assert_called_once()

    def test_remote_search_reuses_the_authenticated_client(self):
        complete = {"results": [], "result_limit": 10, "answer": {"status": "insufficient"}}
        with patch.object(evaluate, "build_opener") as build:
            open_request = build.return_value.open
            open_request.side_effect = [io.BytesIO(b"{}"), io.BytesIO(json.dumps(complete).encode())]
            opener = evaluate.authenticated_opener("http://localhost:8000/", "lecteur", "mot de passe fictif")
            self.assertEqual(evaluate.search("http://localhost:8000", "Question ?", 30, opener=opener), complete)
        login_request = open_request.call_args_list[0].args[0]
        self.assertEqual(login_request.full_url, "http://localhost:8000/auth/login")
        self.assertEqual(login_request.get_method(), "POST")
        self.assertEqual(login_request.get_header("X-maintidoc-login"), "1")
        self.assertIsInstance(build.call_args.args[0], evaluate.HTTPCookieProcessor)
        self.assertTrue(open_request.call_args.args[0].startswith("http://localhost:8000/document/search?"))
        self.assertIn("limit=10", open_request.call_args.args[0])

    def test_old_backend_with_five_results_cannot_report_mrr_at_ten(self):
        response = {"results": [], "answer": {"status": "insufficient"}}
        with patch.object(evaluate, "urlopen", return_value=io.BytesIO(json.dumps(response).encode())):
            with self.assertRaisesRegex(ValueError, "jusqu’au dixième résultat"):
                evaluate.search("http://localhost:8000", "Question ?", 30)

    def test_ndcg_credits_useful_pages_and_mrr_includes_rank_six_to_ten(self):
        pages = [1, 2, 3, 4, 5, 6, 7, 42, 8, 9, 99]
        rank, recall, ndcg = evaluate.ranking_scores(pages, (42, 99), (3,))
        self.assertEqual(rank, 8)
        self.assertEqual(recall, 0)
        self.assertAlmostEqual(ndcg, (1 / log2(4)) / (3 + 3 / log2(3) + 1 / log2(4)))
        self.assertEqual(evaluate.ranking_scores([42, 99, 3], (42, 99), (3,)), (1, 1.0, 1.0))

    def test_decimal_distances_do_not_count_as_the_expected_integer(self):
        case = evaluate.TestCase("Quelle distance ?", "2 km", 65, required="2 km")
        self.assertTrue(evaluate.answer_issues(case, "1,2 km"))
        self.assertFalse(evaluate.answer_issues(case, "De 0,5 m à 2 km."))

    def test_report_includes_metric_at_ten_and_flags_rank_outside_top_five(self):
        case = evaluate.TestCase("Quelle distance ?", "10 km", 65, required="10 km")
        responses = {case.question: {
            "results": [{"page": page} for page in [1, 2, 3, 4, 5, 65]],
            "answer": {"status": "ready", "text": "10 km.", "pages": [65]},
        }}
        directory = Path(self.enterContext(TemporaryDirectory()))
        report = directory / "report.json"
        with patch.object(evaluate, "load_questions", return_value=[case]):
            code = evaluate.evaluate("http://localhost:8000", 30, responses=responses, report_path=report)
        self.assertEqual(code, 1)
        saved = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(saved["metrics"]["mrr_at_10"], 1 / 6)
        self.assertEqual(saved["metrics"]["mrr_at_5"], 0)
        self.assertEqual(saved["cases"][0]["issues"], ["classement"])
        self.assertEqual(saved["cases"][0]["rank"], 6)

    def test_relevant_and_supporting_pages_from_the_extended_file(self):
        dataset = evaluate.QUESTIONS.with_name("questions-evaluation.md")
        cases = evaluate.load_questions(dataset)
        self.assertEqual(len(cases), 13)
        case = next(case for case in cases if case.question.startswith("Can members"))
        self.assertEqual(case.expected_pages, (140, 141))
        self.assertEqual(case.supporting_pages, (146,))
        self.assertFalse(evaluate.answer_issues(case, "Les membres de zones différentes ne peuvent pas communiquer entre eux."))
        self.assertFalse(evaluate.answer_issues(case, "Members of different zones cannot communicate."))
        self.assertTrue(evaluate.answer_issues(case, "Les membres de zones différentes peuvent communiquer entre eux."))

    def test_hybrid_abstention_can_return_search_results(self):
        case = evaluate.TestCase("Quel forfait ?", "Le manuel ne le donne pas.", None, strategy="hybrid")
        results = {case.question: {
            "strategy": "hybrid", "total": 1, "results": [{"page": 40}], "answer": {"status": "insufficient"},
        }}
        with patch.object(evaluate, "load_questions", return_value=[case]):
            self.assertEqual(evaluate.evaluate("http://localhost:8000", 30, responses=results), 0)

    def test_required_reranker_rejects_fallback_even_when_the_answer_is_correct(self):
        case = evaluate.TestCase("Quel transport ?", "TCP/IP", 45, strategy="hybrid")
        result = {"strategy": "hybrid", "results": [{"page": 45}, {"page": 101}], "reranker": "fallback",
                  "answer": {"status": "ready", "text": "TCP/IP", "pages": [45]}}
        with patch.object(evaluate, "load_questions", return_value=[case]):
            options = {"responses": {case.question: result}, "require_reranker": True}
            self.assertEqual(evaluate.evaluate("http://localhost:8000", 30, **options), 1)
            result["reranker"] = "applied"
            self.assertEqual(evaluate.evaluate("http://localhost:8000", 30, **options), 0)

    def test_agent_check_stops_on_an_old_backend(self):
        old_response = {"results": [], "strategy": "hybrid", "answer": {"status": "ready"}}
        with patch.object(evaluate, "search", return_value=old_response) as search:
            with self.assertRaisesRegex(ValueError, "Utilise --local"):
                evaluate.evaluate("http://localhost:8000", 30, require_agent=True)
        search.assert_called_once()

    def test_unexpected_clarification_counts_as_a_missed_vector_search(self):
        case = evaluate.TestCase("Quels éléments composent un SAN ?", "Serveurs et stockage.", 40, strategy="hybrid")
        responses = {case.question: {
            "results": [], "strategy": "clarification", "agent": "model", "vector_store": None,
            "answer": {"status": "clarification", "message": "Précise l’équipement."},
        }}
        with patch.object(evaluate, "load_questions", return_value=[case]):
            self.assertEqual(evaluate.evaluate("http://localhost:8000", 30, expected_store="qdrant", responses=responses), 1)
        report = self.output.getvalue()
        self.assertIn("Recherches vectorielles avec qdrant — 0/1", report)
        self.assertIn("Réponse obtenue — Précise l’équipement.", report)


if __name__ == "__main__":
    unittest.main()
