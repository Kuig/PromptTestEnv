from __future__ import annotations

import json
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

from prompttestenv.mcp_tools import register_tools
from prompttestenv.projectedit import EditResult


class FakeMCP:
    """Minimal stand-in for MCPServer: captures decorated tool functions by name."""

    def __init__(self):
        self.tools: dict[str, callable] = {}

    def tool(self):
        def decorator(fn):
            self.tools[fn.__name__] = fn
            return fn
        return decorator


class TestRealServer(unittest.TestCase):
    """`prompttestenv mcp` itself, over stdio.

    The stand-in above cannot notice that the library moved or renamed its
    server class, which is how the command once stopped starting at all.
    """

    def test_it_starts_and_serves_the_tools(self):
        server = subprocess.Popen(
            [sys.executable, "-m", "prompttestenv", "mcp"], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8",
        )
        timer = threading.Timer(60, server.kill)
        timer.start()
        try:
            def ask(method, params, request_id=None):
                message = {"jsonrpc": "2.0", "method": method, "params": params}
                if request_id is not None:
                    message["id"] = request_id
                server.stdin.write(json.dumps(message) + "\n")
                server.stdin.flush()
                if request_id is None:
                    return None
                line = server.stdout.readline()
                self.assertTrue(line, "the server closed without answering")
                return json.loads(line)["result"]

            info = ask("initialize", {
                "protocolVersion": "2025-06-18", "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            }, 1)
            self.assertEqual(info["serverInfo"]["name"], "PromptTestEnv")
            ask("notifications/initialized", {})
            tools = {tool["name"] for tool in ask("tools/list", {}, 2)["tools"]}
            self.assertEqual(len(tools), 7)
            answer = ask("tools/call", {
                "name": "prompttest_get_results", "arguments": {"project_dir": "no/such/project"},
            }, 3)
            self.assertIn("does not exist", answer["content"][0]["text"])
        finally:
            timer.cancel()
            server.kill()
            server.communicate()


class TestRegisterTools(unittest.TestCase):
    def setUp(self):
        self.mcp = FakeMCP()
        register_tools(self.mcp)

    def test_registers_the_seven_expected_tools(self):
        self.assertEqual(
            set(self.mcp.tools.keys()),
            {
                "prompttest_init_project",
                "prompttest_list_models",
                "prompttest_read_project",
                "prompttest_edit_project",
                "prompttest_run_project",
                "prompttest_analyze_reasoning",
                "prompttest_get_results",
            },
        )

    @patch("prompttestenv.catalog.list_catalog")
    def test_list_models_returns_the_catalog_as_json(self, mock_list):
        mock_list.return_value = {"provider": "ollama", "models": [], "error": None}
        result = json.loads(self.mcp.tools["prompttest_list_models"]("ollama", False))
        mock_list.assert_called_once_with("ollama", probe_local=False)
        self.assertEqual(result["provider"], "ollama")

    @patch("prompttestenv.catalog.list_catalog")
    def test_list_models_without_a_provider_lists_providers(self, mock_list):
        mock_list.return_value = {"providers": [], "error": None}
        self.mcp.tools["prompttest_list_models"]()
        mock_list.assert_called_once_with(None, probe_local=True)

    @patch("prompttestenv.config.init_project")
    def test_init_project_delegates_and_returns_confirmation(self, mock_init):
        result = self.mcp.tools["prompttest_init_project"]("Projects/Foo")
        mock_init.assert_called_once_with("Projects/Foo")
        self.assertIn("successfully initialized", result)

    @patch("prompttestenv.config.init_project")
    def test_init_project_wraps_exceptions(self, mock_init):
        mock_init.side_effect = RuntimeError("disk full")
        result = self.mcp.tools["prompttest_init_project"]("Projects/Foo")
        self.assertEqual(result, "Error: disk full")

    @patch("prompttestenv.runner.run_project")
    def test_run_project_delegates_with_defaults(self, mock_run):
        mock_run.return_value = "Report/out.html"
        result = self.mcp.tools["prompttest_run_project"]("Projects/Foo")
        mock_run.assert_called_once_with("Projects/Foo", "html", False, False, "stop", None, False)
        self.assertEqual(result, "Report/out.html")

    @patch("prompttestenv.runner.run_project")
    def test_run_project_forwards_retry_scores(self, mock_run):
        mock_run.return_value = "done"
        self.mcp.tools["prompttest_run_project"]("Projects/Foo", retry_scores=True)
        mock_run.assert_called_once_with("Projects/Foo", "html", False, False, "stop", None, True)

    @patch("prompttestenv.runner.run_project")
    def test_run_project_forwards_retry_errors(self, mock_run):
        mock_run.return_value = "Report/out.html"
        self.mcp.tools["prompttest_run_project"]("Projects/Foo", retry_errors=True, verdict=False)
        mock_run.assert_called_once_with("Projects/Foo", "html", False, True, "stop", False, False)

    @patch("prompttestenv.runner.run_project")
    def test_run_project_wraps_exceptions(self, mock_run):
        mock_run.side_effect = RuntimeError("boom")
        result = self.mcp.tools["prompttest_run_project"]("Projects/Foo")
        self.assertEqual(result, "Error: boom")

    @patch("prompttestenv.runner.render_from_progress")
    def test_get_results_delegates(self, mock_render):
        mock_render.return_value = "Report content"
        result = self.mcp.tools["prompttest_get_results"]("Projects/Foo")
        mock_render.assert_called_once_with("Projects/Foo", "html", None)
        self.assertEqual(result, "Report content")

    @patch("prompttestenv.runner.render_from_progress")
    def test_get_results_passes_the_output_mode_through(self, mock_render):
        mock_render.return_value = "JSON report: /x/y.json"
        self.mcp.tools["prompttest_get_results"]("Projects/Foo", "json", False)
        mock_render.assert_called_once_with("Projects/Foo", "json", False)

    @patch("prompttestenv.runner.render_from_progress")
    def test_get_results_wraps_exceptions(self, mock_render):
        mock_render.side_effect = RuntimeError("boom")
        result = self.mcp.tools["prompttest_get_results"]("Projects/Foo")
        self.assertEqual(result, "Error: boom")


class TestEditingTools(unittest.TestCase):
    """The two tools an agent uses to author a project without file access."""

    def setUp(self):
        self.mcp = FakeMCP()
        register_tools(self.mcp)

    @patch("prompttestenv.projectedit.read_project")
    def test_read_project_returns_json(self, mock_read):
        mock_read.return_value = {"candidates": [], "impact": None}
        result = self.mcp.tools["prompttest_read_project"]("Projects/Foo")
        mock_read.assert_called_once_with("Projects/Foo")
        self.assertEqual(json.loads(result), {"candidates": [], "impact": None})

    @patch("prompttestenv.projectedit.read_project")
    def test_read_project_wraps_exceptions(self, mock_read):
        mock_read.side_effect = RuntimeError("boom")
        self.assertEqual(
            self.mcp.tools["prompttest_read_project"]("Projects/Foo"), "Error: boom"
        )

    @patch("prompttestenv.projectedit.edit_project")
    def test_edit_project_passes_its_flags_through(self, mock_edit):
        mock_edit.return_value = EditResult(ok=True, written=["candidates.json"])
        patch_doc = {"candidates": [{"name": "A"}]}
        result = self.mcp.tools["prompttest_edit_project"](
            "Projects/Foo", patch_doc, dry_run=True
        )
        mock_edit.assert_called_once_with(
            "Projects/Foo", patch_doc, dry_run=True
        )
        self.assertEqual(json.loads(result)["written"], ["candidates.json"])

    @patch("prompttestenv.projectedit.edit_project")
    def test_edit_project_reports_a_refusal_as_data_not_an_exception(self, mock_edit):
        """A blocked edit is a normal result an agent has to read, not a crash."""
        mock_edit.return_value = EditResult(ok=False, errors=["Candidate 'A' has no model."])
        payload = json.loads(
            self.mcp.tools["prompttest_edit_project"]("Projects/Foo", {})
        )
        self.assertFalse(payload["ok"])
        self.assertIn("no model", payload["errors"][0])

    @patch("prompttestenv.projectedit.edit_project")
    def test_edit_project_wraps_exceptions(self, mock_edit):
        mock_edit.side_effect = RuntimeError("boom")
        self.assertEqual(
            self.mcp.tools["prompttest_edit_project"]("Projects/Foo", {}), "Error: boom"
        )


if __name__ == "__main__":
    unittest.main()
