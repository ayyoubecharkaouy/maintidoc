import unittest
from unittest.mock import AsyncMock, Mock, patch

from backend import agent, workflow


def tool_call(name, arguments=None):
    return {"message": {"tool_calls": [{"function": {"name": name, "arguments": arguments or {}}}]}}


class AgentTests(unittest.TestCase):
    def test_model_can_choose_the_requested_page_tool(self):
        question = "Que dit la page 38 sur le SAN ?"
        with patch.object(agent, "ollama_request", return_value=tool_call("read_pdf_page")) as chat:
            self.assertEqual(agent.choose_tool(question, agent.requested_page(question)), {"strategy": "page", "source": "model"})
        chat.assert_called_once()
        names = [item["function"]["name"] for item in chat.call_args.args[1]["tools"]]
        self.assertIn("read_pdf_page", names)

    def test_model_can_choose_clarification_for_a_specific_missing_detail(self):
        with patch.object(agent, "ollama_request", return_value=tool_call("ask_for_details")):
            result = agent.choose_tool("Quel est son code d’erreur ?", None)
        self.assertEqual(result, {"strategy": "clarification", "source": "model"})

    def test_reconsiders_clarification_on_questions_with_a_document_subject(self):
        questions = (
            "Quels éléments composent un SAN ?",
            "Quels systèmes sont reliés au stockage central dans le schéma ?",
        )
        for question in questions:
            with self.subTest(question=question), patch.object(agent, "ollama_request", side_effect=[
                tool_call("ask_for_details"), {"message": {"content": '{"outil":"search_pdf"}'}},
            ]) as chat:
                self.assertEqual(agent.choose_tool(question, None), {"strategy": "hybrid", "source": "model"})
                self.assertEqual(chat.call_count, 2)
                choices = chat.call_args.args[1]["format"]["properties"]["outil"]["enum"]
                self.assertEqual(choices, ["search_pdf"])

    def test_repeated_clarification_cannot_block_a_document_search(self):
        with patch.object(agent, "ollama_request", side_effect=[
            tool_call("ask_for_details"), {"message": {"content": '{"outil":"ask_for_details"}'}},
        ]):
            result = agent.choose_tool("Quels éléments composent un SAN ?", None)
        self.assertEqual(result, {"strategy": "hybrid", "source": "fallback"})

    def test_unknown_action_gets_one_corrective_model_call(self):
        with patch.object(agent, "ollama_request", side_effect=[
            tool_call("write_pdf"), {"message": {"content": '{"outil":"search_pdf"}'}},
        ]) as chat:
            decision = agent.choose_tool("Quels sont les avantages du SAN ?", None)
        self.assertEqual(decision, {"strategy": "hybrid", "source": "model"})
        self.assertEqual(chat.call_count, 2)

    def test_model_cannot_change_the_page_number_or_read_an_unrequested_page(self):
        with patch.object(agent, "ollama_request", side_effect=[
            tool_call("read_pdf_page", {"page": 40}), {"message": {"content": '{"outil":"search_pdf"}'}},
        ]) as chat:
            self.assertEqual(agent.choose_tool("Que dit la page 38 ?", 38), {"strategy": "page", "source": "fallback"})
        self.assertEqual(chat.call_count, 2)
        with patch.object(agent, "ollama_request", side_effect=[
            tool_call("read_pdf_page"), {"message": {"content": '{"outil":"read_pdf_page"}'}},
        ]):
            self.assertEqual(agent.choose_tool("Quels sont les avantages du SAN ?", None), {"strategy": "hybrid", "source": "fallback"})


class AgentWorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def test_waits_for_decision_then_executes_only_the_selected_tool(self):
        hits = [{"page": 38, "source": "text", "excerpt": "SAN benefits"}]
        read_page = AsyncMock(return_value={"total": 1, "results": hits, "semantic_status": "ready", "ocr_status": "ready"})
        hybrid = AsyncMock()
        respond = Mock(return_value={"status": "ready", "text": "Réponse", "pages": [38]})
        plan = Mock(side_effect=[None, {"strategy": "page", "source": "model"}])
        context = workflow.SearchContext(hybrid=hybrid, respond=respond, plan=plan, read_page=read_page)

        waiting = await workflow.run_search("Que dit la page 38 sur le SAN ?", context)
        self.assertEqual(waiting["strategy"], "planning")
        read_page.assert_not_awaited()
        respond.assert_not_called()

        result = await workflow.run_search("Que dit la page 38 sur le SAN ?", context)
        self.assertEqual((result["strategy"], result["agent"]), ("page", "model"))
        self.assertEqual(result["answer"]["pages"], [38])
        hybrid.assert_not_awaited()
        read_page.assert_awaited_once()
        respond.assert_called_once_with(hits)

    async def test_out_of_range_page_skips_the_model(self):
        plan = Mock()
        context = workflow.SearchContext(hybrid=AsyncMock(), respond=Mock(), plan=plan, clarification="Choisis une page valide.")
        result = await workflow.run_search("Lis la page 999.", context)
        self.assertEqual((result["strategy"], result["agent"]), ("clarification", "rules"))
        plan.assert_not_called()


if __name__ == "__main__":
    unittest.main()
