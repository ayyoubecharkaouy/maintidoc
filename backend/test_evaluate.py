import io
import json
import unittest
from contextlib import redirect_stdout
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
        complete = {"results": [{"page": 65}], "answer": {"status": "ready", "text": "10 km.", "pages": [65]}}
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
        complete = {"results": [], "answer": {"status": "insufficient"}}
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
