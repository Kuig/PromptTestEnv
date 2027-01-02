from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

from prompttestenv.models import (
    OUTPUT_MODES,
    Candidate,
    CandidatePerformance,
    GlobalCriteria,
    JudgeConfig,
    TestCase,
    TestCaseResult,
)
from prompttestenv.progress import (
    GEN_ERROR_TEXT, GEN_TIMEOUT_TEXT, TIMEOUT_EVAL_TEXT, ProgressState, RunKey,
)
from prompttestenv.runner import (
    analyze_project,
    _generate_output,
    _initialize_test_results,
    render_from_progress,
    run_project,
)
from testutils import LoggerResetTestCase, make_temp_project, stamped, write_log


class TestInitializeTestResults(unittest.TestCase):
    def test_builds_results_with_media_path_when_file_set(self):
        test_cases = [
            TestCase(id="t1", prompt="p", criteria="c"),
            TestCase(id="t2", prompt="p2", criteria="c2", file="test_files/sample.txt"),
        ]
        results = _initialize_test_results(test_cases, "/fake/project")

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].files_used, [])
        self.assertEqual(results[0].media_file_paths, [])
        self.assertEqual(results[1].files_used, ["test_files/sample.txt"])
        self.assertEqual(len(results[1].media_file_paths), 1)
        self.assertIn("test_files", results[1].media_file_paths[0])

    def test_keeps_every_attachment_of_a_multi_file_test_case(self):
        test_cases = [
            TestCase(
                id="t1", prompt="p", criteria="c",
                file=["test_files/a.txt", "test_files/b.md"],
            ),
        ]
        results = _initialize_test_results(test_cases, "/fake/project")

        self.assertEqual(results[0].files_used, ["test_files/a.txt", "test_files/b.md"])
        self.assertEqual(len(results[0].media_file_paths), 2)

    def test_normalises_windows_separators(self):
        test_cases = [TestCase(id="t1", prompt="p", criteria="c",
                               file="test_files\\sample.txt")]
        results = _initialize_test_results(test_cases, "/fake/project")

        self.assertEqual(results[0].files_used, ["test_files/sample.txt"])
        self.assertTrue(results[0].media_file_paths[0].endswith("test_files/sample.txt"))


class TestMissingAttachmentsAbortTheRun(LoggerResetTestCase):
    def setUp(self):
        self.project_dir = make_temp_project()
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)

    def _write_attachment(self, value):
        path = Path(self.project_dir) / "test_cases.json"
        cases = json.loads(path.read_text(encoding="utf-8"))
        cases[1]["file"] = value
        path.write_text(json.dumps(cases, indent=4), encoding="utf-8")

    def test_run_project_refuses_and_calls_no_llm(self):
        self._write_attachment("test_files/typo.txt")

        with patch("prompttestenv.runner.run_generation_phase") as mock_gen:
            result = run_project(self.project_dir, output_mode="winner_only")

        self.assertIn("missing attachment(s)", result)
        self.assertIn("test_files/typo.txt", result)
        mock_gen.assert_not_called()
        # The check runs before ProgressState.load, so a typo does not even
        # leave an empty log behind.
        self.assertFalse((Path(self.project_dir) / "progress.jsonl").exists())

    def test_every_missing_attachment_is_listed(self):
        self._write_attachment(["test_files/one.txt", "test_files/two.txt"])

        with patch("prompttestenv.runner.run_generation_phase"):
            result = run_project(self.project_dir, output_mode="winner_only")

        self.assertIn("test_files/one.txt", result)
        self.assertIn("test_files/two.txt", result)

    def test_malformed_file_value_is_reported_as_an_error(self):
        self._write_attachment(42)

        result = run_project(self.project_dir, output_mode="winner_only")

        self.assertTrue(result.startswith("Error:"), result)
        self.assertIn("file_analysis", result)

    def test_render_still_works_with_a_missing_attachment(self):
        self._write_attachment("test_files/typo.txt")

        # No progress.jsonl: render must fail on THAT, not on the attachment.
        result = render_from_progress(self.project_dir)

        self.assertIn("No progress found", result)


class TestCapabilityChecksGateTheRun(LoggerResetTestCase):
    """offline_findings runs beside _missing_attachments: errors block, warnings do not."""

    def setUp(self):
        self.project_dir = make_temp_project()
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)

    def _set_test_judge_provider(self, provider):
        path = Path(self.project_dir) / "judge_config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        config["test_judge"]["provider"] = provider
        path.write_text(json.dumps(config, indent=4), encoding="utf-8")

    def test_a_judge_error_refuses_before_any_log_or_call(self):
        self._set_test_judge_provider("anthropic")
        with patch("prompttestenv.runner.run_generation_phase") as mock_gen:
            result = run_project(self.project_dir, output_mode="winner_only")

        self.assertTrue(result.startswith("Error: a judge cannot run"), result)
        self.assertIn("anthropic", result)
        mock_gen.assert_not_called()
        self.assertFalse((Path(self.project_dir) / "progress.jsonl").exists())

    def test_a_candidate_warning_does_not_block(self):
        warning = "Candidate 'A' will skip test 't1': nope"
        with patch("prompttestenv.runner.offline_findings", return_value=([], [warning])), \
             patch("prompttestenv.runner.run_generation_phase", return_value=[]) as mock_gen, \
             patch("prompttestenv.runner.run_evaluation_phase"), \
             patch("prompttestenv.runner.logger.log_warning") as mock_warn:
            run_project(self.project_dir, output_mode="winner_only")

        mock_gen.assert_called_once()
        self.assertTrue(any(warning in str(c.args[0]) for c in mock_warn.call_args_list))

    def test_winner_only_does_not_check_the_verdict_judge(self):
        with patch("prompttestenv.runner.offline_findings",
                   return_value=(["x"], [])) as mock_check:
            run_project(self.project_dir, output_mode="winner_only")
        self.assertIs(mock_check.call_args.kwargs["verdict"], False)


class TestGenerateOutput(LoggerResetTestCase):
    def setUp(self):
        self.project_dir = make_temp_project()
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)
        self.candidates = [Candidate(name="A", provider="google", model="m")]
        result = TestCaseResult(test_id="t1", prompt="p", criteria="c")
        perf = CandidatePerformance()
        perf.scores.append(8.0)
        result.candidates_perf["A"] = perf
        self.results = [result]
        self.judge_config = JudgeConfig()
        self.global_criteria = GlobalCriteria(mode="none")

    def test_winner_only_mode_skips_verdict_generation(self):
        with patch("prompttestenv.runner.generate_verdict") as mock_verdict:
            result = _generate_output(
                "winner_only", self.candidates, self.results, self.project_dir,
                self.judge_config, self.global_criteria, ProgressState(),
            )
        self.assertIn("Winner", result)
        mock_verdict.assert_not_called()

    def test_resumed_verdict_is_not_regenerated(self):
        with patch("prompttestenv.runner.generate_verdict") as mock_verdict, \
             patch("prompttestenv.runner.generate_html_report", return_value="/fake/report.html"):
            progress = ProgressState(verdict="Already generated verdict")
            _generate_output(
                "html", self.candidates, self.results, self.project_dir,
                self.judge_config, self.global_criteria, progress,
            )
        mock_verdict.assert_not_called()

    def test_md_mode_writes_markdown_file(self):
        with patch("prompttestenv.runner.generate_verdict", return_value="Plain verdict."):
            result = _generate_output(
                "md", self.candidates, self.results, self.project_dir,
                self.judge_config, self.global_criteria, ProgressState(),
            )
        self.assertIn("Markdown generated", result)
        md_files = list((Path(self.project_dir) / "Report").glob("*.md"))
        self.assertEqual(len(md_files), 1)
        self.assertEqual(md_files[0].read_text(encoding="utf-8"), "Plain verdict.")

    def test_grouped_json_verdict_converted_to_markdown_sections(self):
        grouped = json.dumps({
            "is_grouped": True,
            "groups": [{"group_name": "G1", "verdict": "G1 text"}],
            "global_verdict": "Global text",
        })
        with patch("prompttestenv.runner.generate_verdict", return_value=grouped):
            _generate_output(
                "md", self.candidates, self.results, self.project_dir,
                self.judge_config, self.global_criteria, ProgressState(),
            )
        md_files = list((Path(self.project_dir) / "Report").glob("*.md"))
        content = md_files[0].read_text(encoding="utf-8")
        self.assertIn("VERDICT FOR GROUP: G1", content)
        self.assertIn("GLOBAL VERDICT", content)

    def test_json_mode_writes_a_parsable_report(self):
        with patch("prompttestenv.runner.generate_verdict", return_value="Plain verdict."):
            result = _generate_output(
                "json", self.candidates, self.results, self.project_dir,
                self.judge_config, self.global_criteria, ProgressState(),
            )
        self.assertIn("JSON report:", result)
        json_files = list((Path(self.project_dir) / "Report").glob("*.json"))
        self.assertEqual(len(json_files), 1)
        payload = json.loads(json_files[0].read_text(encoding="utf-8"))
        self.assertEqual(payload["verdict"]["text"], "Plain verdict.")
        self.assertIn("A", payload["aggregate"])

    def test_json_mode_needs_the_verdict_like_the_other_file_modes(self):
        """It carries the verdict, so it cannot skip the judge the way winner_only does."""
        with patch("prompttestenv.runner.generate_verdict", return_value="Plain verdict.") as mock_verdict:
            _generate_output(
                "json", self.candidates, self.results, self.project_dir,
                self.judge_config, self.global_criteria, ProgressState(),
            )
        mock_verdict.assert_called_once()

    def test_json_report_filename_matches_the_other_modes(self):
        with patch("prompttestenv.runner.generate_verdict", return_value="Plain verdict."):
            _generate_output(
                "json", self.candidates, self.results, self.project_dir,
                self.judge_config, self.global_criteria, ProgressState(),
            )
        name = list((Path(self.project_dir) / "Report").glob("*.json"))[0].stem
        self.assertTrue(name.endswith("_1C_1T"), name)

    def test_html_mode_delegates_to_generate_html_report(self):
        with patch("prompttestenv.runner.generate_verdict", return_value="Plain verdict."), \
             patch("prompttestenv.runner.generate_html_report", return_value="/fake/report.html") as mock_html:
            result = _generate_output(
                "html", self.candidates, self.results, self.project_dir,
                self.judge_config, self.global_criteria, ProgressState(),
            )
        mock_html.assert_called_once()
        self.assertIn("/fake/report.html", result)


class TestRunProject(LoggerResetTestCase):
    def setUp(self):
        self.project_dir = make_temp_project()
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)

    def test_missing_project_dir_returns_error(self):
        result = run_project("/definitely/does/not/exist")
        self.assertIn("ERROR", result)

    def test_missing_config_file_returns_error_string(self):
        (Path(self.project_dir) / "candidates.json").unlink()
        result = run_project(self.project_dir)
        self.assertIn("Error", result)

    def test_empty_candidates_returns_error(self):
        (Path(self.project_dir) / "candidates.json").write_text("[]", encoding="utf-8")
        result = run_project(self.project_dir)
        self.assertIn("No candidates configured", result)

    def test_empty_test_cases_returns_error(self):
        (Path(self.project_dir) / "test_cases.json").write_text("[]", encoding="utf-8")
        result = run_project(self.project_dir)
        self.assertIn("No test cases found", result)

    def test_a_config_edited_mid_run_does_not_disturb_the_run(self):
        """Two Streamlit apps are meant to run side by side, one executing and
        one editing, so a config saved during a benchmark is ordinary."""
        def _edit_the_config(*args, **kwargs):
            path = Path(self.project_dir) / "judge_config.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            data["repetitions"] = data.get("repetitions", 1) + 6
            path.write_text(json.dumps(data), encoding="utf-8")

        with patch("prompttestenv.runner.run_generation_phase") as mock_gen, \
             patch("prompttestenv.runner.run_evaluation_phase", side_effect=_edit_the_config), \
             patch("prompttestenv.runner.generate_verdict", return_value="V"), \
             patch("prompttestenv.runner.teardown"):
            mock_gen.return_value = [{"fake": "pending_eval"}]
            result = run_project(self.project_dir, output_mode="md")

        self.assertIn("Markdown generated", result)
        self.assertEqual([p.name for p in Path(self.project_dir).glob("progress.jsonl*")],
                         ["progress.jsonl"])

    def _seed_failed_run(self, with_verdict=True):
        """A finished run whose only repetition timed out."""
        cand = "Baseline (Flash 2.5)"
        events = [
            {
                "type": "gen", "cand_id": cand, "test_id": "customer_email", "rep": 0,
                "output": "⛔ [TIMEOUT EXCEEDED]", "tokens": 0, "reasoning_tokens": 0,
                "reasoning_text": "", "elapsed": 240.0,
            },
            {
                "type": "eval", "cand_id": cand, "test_id": "customer_email", "rep": 0,
                "score": 1, "global_score": 1,
                "reason": TIMEOUT_EVAL_TEXT, "g_reason": TIMEOUT_EVAL_TEXT,
            },
        ]
        if with_verdict:
            events.append({"type": "verdict", "content": "Verdict about the placeholders."})
        write_log(self.project_dir, *events)
        return (cand, "customer_email", 0)

    def _append(self, *events):
        with open(Path(self.project_dir) / "progress.jsonl", "a", encoding="utf-8") as f:
            for event in events:
                f.write(json.dumps(stamped(self.project_dir, event)) + "\n")

    def _repaired_gen(self, cand):
        return {"type": "gen", "cand_id": cand, "test_id": "customer_email", "rep": 0,
                "output": "a real answer", "tokens": 30, "reasoning_tokens": 0,
                "reasoning_text": "", "elapsed": 2.5}

    def _good_eval(self, cand):
        return {"type": "eval", "cand_id": cand, "test_id": "customer_email", "rep": 0,
                "score": 9, "global_score": -1, "reason": "excellent", "g_reason": "N/A"}

    def _run_with_mocks(self, **kwargs):
        """Run with both phases mocked out, returning the three mocks."""
        with patch("prompttestenv.runner.run_generation_phase") as mock_gen, \
             patch("prompttestenv.runner.run_evaluation_phase") as mock_eval, \
             patch("prompttestenv.runner.generate_verdict", return_value="Fresh verdict.") as mock_verdict, \
             patch("prompttestenv.runner.teardown"):
            mock_gen.return_value = [{"fake": "pending_eval"}]
            run_project(self.project_dir, output_mode="md", **kwargs)
        return mock_gen, mock_eval, mock_verdict

    def test_an_orphaned_eval_is_rejudged_without_any_flag(self):
        """An interrupted retry leaves a good response next to the score of the
        placeholder it replaced. That is a log contradicting itself, so a plain
        run repairs it: no failure placeholder survives for a predicate to see."""
        key = self._seed_failed_run()
        self._append(self._repaired_gen(key[0]))

        mock_gen, mock_eval, _ = self._run_with_mocks()

        self.assertEqual(mock_gen.call_args.args[5], frozenset())
        self.assertEqual(mock_eval.call_args.args[4], frozenset({key}))

    def test_a_verdict_older_than_the_results_is_rewritten_without_any_flag(self):
        key = self._seed_failed_run()
        self._append(self._repaired_gen(key[0]), self._good_eval(key[0]))

        _, _, mock_verdict = self._run_with_mocks()

        mock_verdict.assert_called_once()

    def test_a_second_retry_over_a_repaired_log_does_nothing(self):
        """Idempotence, and the reason every signal reads the LAST line of a key:
        the placeholder is still in the log's history forever. A signal scanning
        the whole log instead would rebuy every response on every run."""
        key = self._seed_failed_run()
        # What a completed retry leaves behind: repaired response, fresh score,
        # fresh verdict, all appended after the failed originals.
        self._append(
            self._repaired_gen(key[0]),
            self._good_eval(key[0]),
            {"type": "verdict", "content": "Verdict about the repaired results."},
        )

        mock_gen, mock_eval, mock_verdict = self._run_with_mocks(retry_errors=True)

        self.assertEqual(mock_gen.call_args.args[5], frozenset())
        self.assertEqual(mock_eval.call_args.args[4], frozenset())
        mock_verdict.assert_not_called()

    def test_a_regeneration_that_failed_again_is_still_selected(self):
        """The deliberate exception to idempotence: the newest gen is once more
        a placeholder, so the generation really did fail again."""
        key = self._seed_failed_run()
        self._append(
            {"type": "gen", "cand_id": key[0], "test_id": "customer_email", "rep": 0,
             "output": "⛔ [TIMEOUT EXCEEDED]", "tokens": 0, "reasoning_tokens": 0,
             "reasoning_text": "", "elapsed": 240.0},
            {"type": "eval", "cand_id": key[0], "test_id": "customer_email", "rep": 0,
             "score": 1, "global_score": -1, "reason": "no answer", "g_reason": "N/A"},
        )

        mock_gen, _, _ = self._run_with_mocks(retry_errors=True)

        self.assertEqual(mock_gen.call_args.args[5], frozenset({key}))

    def test_retry_errors_passes_the_failed_keys_to_both_phases(self):
        key = self._seed_failed_run()
        with patch("prompttestenv.runner.run_generation_phase") as mock_gen, \
             patch("prompttestenv.runner.run_evaluation_phase") as mock_eval, \
             patch("prompttestenv.runner.generate_verdict", return_value="Fresh verdict."), \
             patch("prompttestenv.runner.teardown"):
            mock_gen.return_value = [{"fake": "pending_eval"}]
            run_project(self.project_dir, output_mode="md", retry_errors=True)

        self.assertEqual(mock_gen.call_args.args[5], frozenset({key}))
        self.assertEqual(mock_eval.call_args.args[4], frozenset({key}))

    def test_without_retry_errors_the_failed_keys_are_left_alone(self):
        self._seed_failed_run()
        with patch("prompttestenv.runner.run_generation_phase") as mock_gen, \
             patch("prompttestenv.runner.run_evaluation_phase") as mock_eval, \
             patch("prompttestenv.runner.generate_verdict", return_value="Fresh verdict."), \
             patch("prompttestenv.runner.teardown"):
            mock_gen.return_value = [{"fake": "pending_eval"}]
            run_project(self.project_dir, output_mode="md")

        self.assertEqual(mock_gen.call_args.args[5], frozenset())
        self.assertEqual(mock_eval.call_args.args[4], frozenset())

    def _judged_placeholder(self, output, error=None, score=8):
        """A log from before the rule: a judge scored this placeholder."""
        cand = "Baseline (Flash 2.5)"
        gen = {"type": "gen", "cand_id": cand, "test_id": "customer_email", "rep": 0,
               "output": output, "tokens": -1, "reasoning_tokens": -1,
               "reasoning_text": "", "elapsed": -1.0}
        if error:
            gen["error"] = error
        write_log(self.project_dir, gen, {
            "type": "eval", "cand_id": cand, "test_id": "customer_email", "rep": 0,
            "score": score, "global_score": -1, "reason": "Polite.", "g_reason": "N/A",
        })
        return (cand, "customer_email", 0)

    def test_a_judged_placeholder_is_scored_again_on_every_run(self):
        for output, error, score in (
            (GEN_ERROR_TEXT, "HTTP Error 429", 8), (GEN_TIMEOUT_TEXT, None, 8),
            (GEN_ERROR_TEXT, "token repeat limit reached", -1),
        ):
            with self.subTest(output=output, error=error):
                key = self._judged_placeholder(output, error, score)
                mock_gen, mock_eval, _ = self._run_with_mocks()
                self.assertEqual(mock_gen.call_args.args[5], frozenset())
                self.assertEqual(mock_eval.call_args.args[4], frozenset({key}))

    def test_render_only_warns_about_a_judged_placeholder(self):
        self._judged_placeholder(GEN_ERROR_TEXT, "HTTP Error 429")
        before = (Path(self.project_dir) / "progress.jsonl").read_bytes()
        with patch("prompttestenv.logger.log_warning") as warn:
            render_from_progress(self.project_dir, output_mode="html", verdict=False)
        self.assertTrue(any("never obtained" in c.args[0] for c in warn.call_args_list))
        self.assertEqual((Path(self.project_dir) / "progress.jsonl").read_bytes(), before)

    def test_retry_scores_judges_again_and_generates_nothing(self):
        """The timed-out response stays: only the judge's own failure is redone."""
        timed_out = self._seed_failed_run(with_verdict=False)
        other = self._repaired_gen(timed_out[0])
        test_ids = [t["id"] for t in json.loads(
            (Path(self.project_dir) / "test_cases.json").read_text("utf-8"))]
        other["test_id"] = next(t for t in test_ids if t != timed_out[1])
        self._append(other, self._good_eval(timed_out[0]) | {
            "test_id": other["test_id"], "score": -1, "reason": "LLM evaluation failed: 503"})
        mock_gen, mock_eval, _ = self._run_with_mocks(retry_scores=True)
        self.assertEqual(mock_gen.call_args.args[5], frozenset())
        self.assertEqual(mock_eval.call_args.args[4],
                         frozenset({(timed_out[0], other["test_id"], 0)}))

    def _seed_verdict(self, content, *after):
        """A finished, healthy run whose log ends with this verdict."""
        key = self._seed_failed_run(with_verdict=False)
        self._append(self._repaired_gen(key[0]), self._good_eval(key[0]),
                     {"type": "verdict", "content": content}, *after)
        return key

    def _grouped(self, final, group="group text"):
        return json.dumps({"is_grouped": True, "global_verdict": final,
                           "groups": [{"group_name": "G", "verdict": group}]})

    def test_a_stored_verdict_with_an_empty_final_is_completed_from_its_groups(self):
        self._seed_verdict(self._grouped(""))
        _, _, mock_verdict = self._run_with_mocks()
        mock_verdict.assert_called_once()
        self.assertEqual(mock_verdict.call_args.kwargs["known_group_verdicts"], {"G": "group text"})

    def test_its_groups_are_not_trusted_once_the_results_moved(self):
        key = self._seed_verdict(self._grouped(""))
        self._append(self._good_eval(key[0]))
        _, _, mock_verdict = self._run_with_mocks()
        mock_verdict.assert_called_once()
        self.assertIsNone(mock_verdict.call_args.kwargs["known_group_verdicts"])

    def test_a_whole_stored_verdict_is_still_resumed(self):
        self._seed_verdict(self._grouped("final text"))
        self._run_with_mocks()[2].assert_not_called()

    def test_group_verdicts_are_logged_as_they_come_and_offered_back(self):
        self._seed_verdict("", {"type": "group_verdict", "group": "G", "payload_hash": "h",
                                "content": "text"})
        _, _, mock_verdict = self._run_with_mocks()
        kwargs = mock_verdict.call_args.kwargs
        self.assertEqual(kwargs["stored_group_verdicts"], {"h": "text"})
        kwargs["save_group_verdict"]("G2", "h2", "more")
        last = (Path(self.project_dir) / "progress.jsonl").read_text("utf-8").splitlines()[-1]
        self.assertEqual(json.loads(last), {"type": "group_verdict", "group": "G2",
                                            "payload_hash": "h2", "content": "more"})

    def test_render_only_warns_about_an_empty_verdict(self):
        for content in ("", self._grouped("")):
            with self.subTest(content=content):
                self._seed_verdict(content)
                before = (Path(self.project_dir) / "progress.jsonl").read_bytes()
                with patch("prompttestenv.runner.generate_verdict") as mock_verdict, \
                        patch("prompttestenv.logger.log_warning") as warn:
                    result = render_from_progress(self.project_dir, output_mode="html")
                mock_verdict.assert_not_called()
                self.assertIn("HTML Report", result)
                self.assertTrue(any("empty part" in c.args[0] for c in warn.call_args_list))
                self.assertEqual((Path(self.project_dir) / "progress.jsonl").read_bytes(), before)

    def test_a_retry_regenerates_the_stored_verdict(self):
        """The stored verdict describes the placeholders this run just replaced."""
        self._seed_failed_run()
        with patch("prompttestenv.runner.run_generation_phase") as mock_gen, \
             patch("prompttestenv.runner.run_evaluation_phase"), \
             patch("prompttestenv.runner.generate_verdict", return_value="Fresh verdict.") as mock_verdict, \
             patch("prompttestenv.runner.teardown"):
            mock_gen.return_value = [{"fake": "pending_eval"}]
            run_project(self.project_dir, output_mode="md", retry_errors=True)

        mock_verdict.assert_called_once()

    def test_a_plain_resume_keeps_the_stored_verdict(self):
        self._seed_failed_run()
        with patch("prompttestenv.runner.run_generation_phase") as mock_gen, \
             patch("prompttestenv.runner.run_evaluation_phase"), \
             patch("prompttestenv.runner.generate_verdict") as mock_verdict, \
             patch("prompttestenv.runner.teardown"):
            mock_gen.return_value = [{"fake": "pending_eval"}]
            run_project(self.project_dir, output_mode="md")

        mock_verdict.assert_not_called()

    def test_retry_errors_on_a_clean_log_redoes_nothing(self):
        with patch("prompttestenv.runner.run_generation_phase") as mock_gen, \
             patch("prompttestenv.runner.run_evaluation_phase") as mock_eval, \
             patch("prompttestenv.runner.generate_verdict", return_value="Verdict text."), \
             patch("prompttestenv.runner.teardown"):
            mock_gen.return_value = [{"fake": "pending_eval"}]
            result = run_project(self.project_dir, output_mode="md", retry_errors=True)

        self.assertEqual(mock_gen.call_args.args[5], frozenset())
        self.assertEqual(mock_eval.call_args.args[4], frozenset())
        self.assertIn("Markdown generated", result)

    def test_happy_path_runs_all_phases_and_calls_teardown(self):
        with patch("prompttestenv.runner.run_generation_phase") as mock_gen, \
             patch("prompttestenv.runner.run_evaluation_phase") as mock_eval, \
             patch("prompttestenv.runner.generate_verdict", return_value="Verdict text."), \
             patch("prompttestenv.runner.teardown") as mock_teardown:
            mock_gen.return_value = [{"fake": "pending_eval"}]
            result = run_project(self.project_dir, output_mode="md")

        mock_gen.assert_called_once()
        mock_eval.assert_called_once()
        mock_teardown.assert_called_once()
        self.assertIn("Markdown generated", result)

    def test_teardown_still_called_when_generation_phase_raises(self):
        with patch("prompttestenv.runner.run_generation_phase", side_effect=RuntimeError("boom")), \
             patch("prompttestenv.runner.teardown") as mock_teardown:
            with self.assertRaises(RuntimeError):
                run_project(self.project_dir, output_mode="winner_only")
        mock_teardown.assert_called_once()

    def test_no_pending_evals_returns_error(self):
        with patch("prompttestenv.runner.run_generation_phase", return_value=[]), \
             patch("prompttestenv.runner.teardown"):
            result = run_project(self.project_dir, output_mode="winner_only")
        self.assertIn("No results produced", result)


class TestOutputModeGate(LoggerResetTestCase):
    """An unknown output_mode is refused, not rendered as HTML.

    argparse was the only check, so the library, the MCP tools and both GUIs
    each accepted any string and fell through to a full HTML report. For an
    agent driving this over MCP that silently defeats the one lever the tool
    docs offer for keeping the report out of its context.
    """

    def setUp(self):
        self.project_dir = make_temp_project()
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)

    def test_run_project_refuses_before_touching_anything(self):
        with patch("prompttestenv.runner.Candidate.load_all") as mock_load:
            result = run_project(self.project_dir, output_mode="markdown")
        self.assertTrue(result.startswith("Error: unknown output_mode"), result)
        mock_load.assert_not_called()

    def test_the_check_is_case_sensitive(self):
        self.assertTrue(run_project(self.project_dir, output_mode="HTML").startswith("Error:"))

    def test_render_from_progress_refuses_too(self):
        result = render_from_progress(self.project_dir, output_mode="markdown")
        self.assertTrue(result.startswith("Error: unknown output_mode"), result)

    def test_every_documented_mode_is_accepted(self):
        for mode in OUTPUT_MODES:
            with self.subTest(mode):
                result = render_from_progress(self.project_dir, output_mode=mode)
                self.assertFalse(result.startswith("Error: unknown output_mode"), result)

    def test_an_unlisted_mode_is_never_silently_rendered_as_html(self):
        """_generate_output used to end in a bare call to the HTML renderer."""
        with patch("prompttestenv.runner.generate_html_report") as mock_html:
            out = _generate_output(
                "markdown", [], [], self.project_dir, JudgeConfig(), GlobalCriteria(),
                ProgressState(verdict="stored"),
            )
        mock_html.assert_not_called()
        self.assertTrue(out.startswith("Error:"), out)


class TestConfigValidationGate(LoggerResetTestCase):
    """run_project runs the same pre-flight the editing surfaces run.

    Without it a project both editors call invalid could still be run, and the
    most expensive case is silent: two candidates sharing a name key the same
    progress.jsonl events, so they merge into one and the report describes
    results that never existed.
    """

    def setUp(self):
        self.project_dir = make_temp_project()
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)

    def _write(self, name, data):
        (Path(self.project_dir) / name).write_text(json.dumps(data), encoding="utf-8")

    def _json(self, name):
        return json.loads((Path(self.project_dir) / name).read_text(encoding="utf-8"))

    def test_a_duplicate_candidate_name_aborts_before_any_llm_call(self):
        cands = self._json("candidates.json")
        cands[1]["name"] = cands[0]["name"]
        self._write("candidates.json", cands)

        with patch("prompttestenv.runner.run_generation_phase") as mock_gen:
            result = run_project(self.project_dir, output_mode="winner_only")

        self.assertTrue(result.startswith("Error:"), result)
        self.assertIn("used more than once", result)
        mock_gen.assert_not_called()
        # The gate precedes start_log, so a refused project is not
        # even given an empty log.
        self.assertFalse((Path(self.project_dir) / "progress.jsonl").exists())

    def test_a_malformed_test_judge_block_is_refused_instead_of_crashing(self):
        """JudgeConfig.load raises AttributeError on this, which the old except
        tuple did not catch: the run died with a traceback."""
        self._write("judge_config.json", {"test_judge": "oops"})

        result = run_project(self.project_dir, output_mode="winner_only")

        self.assertTrue(result.startswith("Error:"), result)
        self.assertIn("must be an object", result)

    def test_every_problem_is_listed_not_just_the_first(self):
        """A pre-flight that reveals one of four duplicates costs four runs."""
        cands = self._json("candidates.json")
        cands[1]["name"] = cands[0]["name"]
        self._write("candidates.json", cands)
        tests = self._json("test_cases.json")
        tests[1]["id"] = tests[0]["id"]
        self._write("test_cases.json", tests)

        result = run_project(self.project_dir, output_mode="winner_only")

        self.assertIn("Candidate name", result)
        self.assertIn("Test case id", result)

    def test_a_warning_only_project_still_runs(self):
        """Warnings inform, they never block. Half the decision rests on this."""
        cands = self._json("candidates.json")
        cands[0]["system_prompt_file"] = "not_there.txt"
        self._write("candidates.json", cands)

        with patch("prompttestenv.runner.run_generation_phase") as mock_gen, \
             patch("prompttestenv.runner.run_evaluation_phase"), \
             patch("prompttestenv.runner.generate_verdict", return_value="V"), \
             patch("prompttestenv.runner.teardown"):
            mock_gen.return_value = [{"fake": "pending_eval"}]
            run_project(self.project_dir, output_mode="md")

        mock_gen.assert_called_once()

    def test_the_gate_does_not_promote_a_missing_attachment_to_its_own_error(self):
        """validate warns about anything outside test_files/, which is a lint on
        the editor's convention. _missing_attachments is what decides whether a
        declared file actually exists, and it accepts any path the run can read.
        Merging the two would refuse a project that works."""
        data_dir = Path(self.project_dir) / "data"
        data_dir.mkdir()
        (data_dir / "note.txt").write_text("ground truth", encoding="utf-8")
        tests = self._json("test_cases.json")
        tests[0]["file"] = "data/note.txt"
        self._write("test_cases.json", tests)

        with patch("prompttestenv.runner.run_generation_phase") as mock_gen, \
             patch("prompttestenv.runner.run_evaluation_phase"), \
             patch("prompttestenv.runner.generate_verdict", return_value="V"), \
             patch("prompttestenv.runner.teardown"):
            mock_gen.return_value = [{"fake": "pending_eval"}]
            result = run_project(self.project_dir, output_mode="md")

        self.assertNotIn("Error", result)
        mock_gen.assert_called_once()

    def test_render_skips_the_gate(self):
        """render only consumes stored results, so it must keep working on a
        project the gate would refuse."""
        cands = self._json("candidates.json")
        cands[1]["name"] = cands[0]["name"]
        self._write("candidates.json", cands)
        write_log(self.project_dir, {"type": "verdict", "content": "Stored verdict."})

        result = render_from_progress(self.project_dir, output_mode="md")

        self.assertNotIn("invalid project configuration", result)


class TestAnalyzeProject(LoggerResetTestCase):
    KEY = RunKey("Baseline (Flash 2.5)", "customer_email", 0)

    def setUp(self):
        self.project_dir = make_temp_project()
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)
        self.judge_path = Path(self.project_dir) / "judge_config.json"

    def _set_scope(self, scope: str) -> None:
        data = json.loads(self.judge_path.read_text(encoding="utf-8"))
        data["reasoning_analysis"] = scope
        self.judge_path.write_text(json.dumps(data), encoding="utf-8")

    def test_missing_project_dir_returns_error(self):
        result = analyze_project("/definitely/does/not/exist")
        self.assertIn("ERROR", result)

    def test_a_malformed_test_judge_block_is_refused_instead_of_crashing(self):
        self.judge_path.write_text(json.dumps({"test_judge": "oops"}), encoding="utf-8")
        result = analyze_project(self.project_dir)
        self.assertTrue(result.startswith("Error:"), result)
        self.assertIn("has no attribute", result)

    def test_none_scope_is_refused_instead_of_silently_doing_nothing(self):
        self._set_scope("none")
        result = analyze_project(self.project_dir)
        self.assertIn("Error", result)
        self.assertIn("reasoning_analysis", result)

    def test_enabled_scope_reports_the_scope_it_ran_under(self):
        self._set_scope("best")
        with patch("prompttestenv.runner.ProgressState.load") as mock_load, \
                patch("prompttestenv.runner.run_analysis_phase") as mock_phase:
            mock_load.return_value = ProgressState(
                gen_events={self.KEY: {"reasoning_text": "A thought."}},
            )
            mock_phase.return_value = {}
            result = analyze_project(self.project_dir)
        self.assertIn("scope 'best'", result)
        self.assertIn("0/1", result)

    def test_traces_no_longer_configured_are_not_paid_for(self):
        self._set_scope("all")
        gone = RunKey("Removed", "customer_email", 0)
        with patch("prompttestenv.runner.ProgressState.load") as mock_load, \
                patch("prompttestenv.runner.run_analysis_phase", return_value={}) as mock_phase:
            mock_load.return_value = ProgressState(
                gen_events={k: {"reasoning_text": "A thought."} for k in (self.KEY, gone)},
            )
            analyze_project(self.project_dir)
        self.assertEqual(list(mock_phase.call_args.args[3].gen_events), [self.KEY])

    def test_stale_analyses_are_forced_through(self):
        """analyze already buys reasoning-judge calls, so unlike render it is
        allowed to repair an analysis describing a trace that no longer exists."""
        self._set_scope("best")
        stale = frozenset({self.KEY})
        with patch("prompttestenv.runner.ProgressState.load") as mock_load, \
                patch("prompttestenv.runner.run_analysis_phase") as mock_phase:
            mock_load.return_value = ProgressState(
                gen_events={self.KEY: {"reasoning_text": "A thought."}},
                stale_reasoning_keys=stale,
            )
            mock_phase.return_value = {}
            analyze_project(self.project_dir)

        self.assertEqual(mock_phase.call_args.kwargs["force_keys"], stale)

    def test_system_prompts_reach_the_phase_and_candidates_stay_optional(self):
        self._set_scope("best")
        root = Path(self.project_dir)
        (root / "system_prompts").mkdir(exist_ok=True)
        (root / "system_prompts" / "pirate.md").write_text("Answer as a pirate.", encoding="utf-8")
        candidates = root / "candidates.json"
        candidates.write_text(json.dumps([
            {"name": "A", "provider": "ollama", "model": "m", "system_prompt_file": "pirate.md"},
            {"name": "B", "provider": "ollama", "model": "m"},
        ]), encoding="utf-8")
        with patch("prompttestenv.runner.ProgressState.load") as mock_load, \
                patch("prompttestenv.runner.run_analysis_phase", return_value={}) as mock_phase:
            mock_load.return_value = ProgressState(
                gen_events={RunKey("A", "customer_email", 0): {"reasoning_text": "A thought."}},
            )
            analyze_project(self.project_dir)
            candidates.unlink()
            result = analyze_project(self.project_dir)

        passed = [c.kwargs["system_prompts"] for c in mock_phase.call_args_list]
        self.assertEqual(passed, [{"A": "Answer as a pirate."}, {}])
        self.assertNotIn("Error", result)


class TestRenderFromProgress(LoggerResetTestCase):
    def setUp(self):
        self.project_dir = make_temp_project()
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)

    def test_missing_project_dir_returns_error(self):
        result = render_from_progress("/definitely/does/not/exist")
        self.assertIn("ERROR", result)

    def test_empty_candidates_returns_error(self):
        """Pins the crash the guard exists for: a winner_only render on an
        empty candidates.json used to reach max() on an empty dict inside
        evaluate_best_candidate_fast and raise ValueError uncaught, instead of
        the clean error run_project already gave for the same input."""
        (Path(self.project_dir) / "candidates.json").write_text("[]", encoding="utf-8")
        result = render_from_progress(self.project_dir, output_mode="winner_only")
        self.assertIn("No candidates configured", result)

    def test_a_malformed_test_judge_block_is_refused_instead_of_crashing(self):
        """JudgeConfig.load raises AttributeError on this; the old except tuple
        here did not catch it, so render died with a traceback."""
        (Path(self.project_dir) / "judge_config.json").write_text(
            json.dumps({"test_judge": "oops"}), encoding="utf-8"
        )
        result = render_from_progress(self.project_dir)
        self.assertTrue(result.startswith("Error:"), result)
        self.assertIn("has no attribute", result)

    def test_no_progress_file_reports_none_found(self):
        result = render_from_progress(self.project_dir)
        self.assertIn("No progress found", result)

    def _set_repetitions(self, count):
        path = Path(self.project_dir) / "judge_config.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps({**data, "repetitions": count}), encoding="utf-8")

    def test_rebuilds_results_from_events_and_tracks_best_score(self):
        self._set_repetitions(2)
        events = [
            {"type": "gen", "cand_id": "Baseline (Flash 2.5)", "test_id": "customer_email", "rep": 0, "output": "low quality", "tokens": 10, "reasoning_tokens": 0, "elapsed": 1.0},
            {"type": "eval", "cand_id": "Baseline (Flash 2.5)", "test_id": "customer_email", "rep": 0, "score": 4, "global_score": -1, "reason": "meh", "g_reason": "N/A"},
            {"type": "gen", "cand_id": "Baseline (Flash 2.5)", "test_id": "customer_email", "rep": 1, "output": "great quality", "tokens": 12, "reasoning_tokens": 0, "elapsed": 1.0},
            {"type": "eval", "cand_id": "Baseline (Flash 2.5)", "test_id": "customer_email", "rep": 1, "score": 9, "global_score": -1, "reason": "excellent", "g_reason": "N/A"},
        ]
        write_log(self.project_dir, *events)

        result = render_from_progress(self.project_dir)
        self.assertIn("Partial progress", result)
        self.assertIn("2 generation(s)", result)
        self.assertIn("2 evaluation(s)", result)

    def test_verdict_present_generates_final_output(self):
        events = [
            {"type": "gen", "cand_id": "Baseline (Flash 2.5)", "test_id": "customer_email", "rep": 0, "output": "x", "tokens": 1, "reasoning_tokens": 0, "elapsed": 0.1},
            {"type": "eval", "cand_id": "Baseline (Flash 2.5)", "test_id": "customer_email", "rep": 0, "score": 8, "global_score": -1, "reason": "ok", "g_reason": "N/A"},
            {"type": "verdict", "content": "Final verdict text."},
        ]
        write_log(self.project_dir, *events)

        with patch("prompttestenv.runner.generate_html_report", return_value="/fake/report.html") as mock_html:
            result = render_from_progress(self.project_dir)

        mock_html.assert_called_once()
        self.assertIn("/fake/report.html", result)

    def test_output_mode_reaches_the_renderer(self):
        """A completed run can be re-rendered in another format at no LLM cost."""
        # The candidate name must be one candidates.json actually declares: the
        # exporter walks the configured candidates, so a log naming an unknown
        # one contributes nothing to the payload.
        cand = "Baseline (Flash 2.5)"
        events = [
            {"type": "gen", "cand_id": cand, "test_id": "customer_email", "rep": 0, "output": "x", "tokens": 1, "reasoning_tokens": 0, "elapsed": 0.1},
            {"type": "eval", "cand_id": cand, "test_id": "customer_email", "rep": 0, "score": 8, "global_score": -1, "reason": "ok", "g_reason": "N/A"},
            {"type": "verdict", "content": "Final verdict text."},
        ]
        write_log(self.project_dir, *events)

        with patch("prompttestenv.runner.generate_verdict") as mock_verdict:
            result = render_from_progress(self.project_dir, output_mode="json")

        mock_verdict.assert_not_called()
        self.assertIn("JSON report:", result)
        payload = json.loads(
            list((Path(self.project_dir) / "Report").glob("*.json"))[0].read_text(encoding="utf-8")
        )
        self.assertEqual(payload["verdict"]["text"], "Final verdict text.")
        self.assertEqual(payload["test_cases"][0]["candidates"][cand]["score"]["values"], [8])
        self.assertEqual(payload["aggregate"][cand]["score"]["mean"], 8)

    def test_output_mode_defaults_to_html(self):
        events = [
            {"type": "verdict", "content": "Final verdict text."},
        ]
        write_log(self.project_dir, *events)

        with patch("prompttestenv.runner.generate_html_report", return_value="/fake/report.html") as mock_html:
            render_from_progress(self.project_dir)

        mock_html.assert_called_once()


class TestRenderFromProgressDeduplicates(LoggerResetTestCase):
    """--retry-errors appends a corrected event, so a key can span several lines.

    The renderer must read the deduplicated dicts, where the last line wins,
    rather than the raw event list, where every superseded attempt would be
    counted again.
    """

    def setUp(self):
        self.project_dir = make_temp_project()
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)
        self.cand = "Baseline (Flash 2.5)"

    def _write(self, *events):
        # Two repetitions, so that a second one belongs to the project.
        path = Path(self.project_dir) / "judge_config.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps({**data, "repetitions": 2}), encoding="utf-8")
        write_log(self.project_dir, *events, {"type": "verdict", "content": "Final verdict text."})

    def _payload(self):
        render_from_progress(self.project_dir, output_mode="json")
        return json.loads(
            list((Path(self.project_dir) / "Report").glob("*.json"))[0].read_text(encoding="utf-8")
        )

    def _gen(self, rep, output, tokens, elapsed):
        return {
            "type": "gen", "cand_id": self.cand, "test_id": "customer_email", "rep": rep,
            "output": output, "tokens": tokens, "reasoning_tokens": 0, "elapsed": elapsed,
        }

    def _eval(self, rep, score, reason):
        return {
            "type": "eval", "cand_id": self.cand, "test_id": "customer_email", "rep": rep,
            "score": score, "global_score": -1, "reason": reason, "g_reason": "N/A",
        }

    def test_a_retried_key_contributes_once_carrying_the_last_value(self):
        self._write(
            self._gen(0, "⛔ [TIMEOUT EXCEEDED]", 0, 240.0),
            self._eval(0, -1, "⛔ [JUDGE TIMEOUT EXCEEDED]"),
            self._gen(0, "a real answer", 30, 2.5),
            self._eval(0, 8, "good"),
        )
        payload = self._payload()

        cell = payload["test_cases"][0]["candidates"][self.cand]
        self.assertEqual(cell["score"]["values"], [8])
        self.assertEqual(cell["tokens"]["values"], [30])
        self.assertEqual(cell["time"]["values"], [2.5])
        self.assertEqual(cell["best"]["output"], "a real answer")

    def test_a_duplicate_free_log_renders_exactly_as_before(self):
        self._write(self._gen(0, "x", 12, 1.5), self._eval(0, 7, "fine"))
        payload = self._payload()

        cell = payload["test_cases"][0]["candidates"][self.cand]
        self.assertEqual(cell["score"]["values"], [7])
        self.assertEqual(cell["tokens"]["values"], [12])
        self.assertEqual(cell["best"]["output"], "x")

    def test_an_eval_without_its_gen_event_renders_instead_of_raising(self):
        """The perf record is per test case, so ordering alone does not save this."""
        self._write(
            self._gen(0, "x", 1, 0.1),
            {
                "type": "eval", "cand_id": self.cand, "test_id": "file_analysis", "rep": 0,
                "score": 5, "global_score": -1, "reason": "ok", "g_reason": "N/A",
            },
        )
        result = render_from_progress(self.project_dir, output_mode="json")
        self.assertIn("JSON report:", result)

    def test_a_stale_log_is_rendered_as_it_is_without_any_llm_call(self):
        """render is documented everywhere as free, so a stale log is reported,
        never repaired: repairing needs judge and verdict calls, and `run` owns
        that. This pins the one thing keeping generate_verdict unreachable here."""
        self._write(
            self._gen(0, "⛔ [TIMEOUT EXCEEDED]", 0, 240.0),
            self._eval(0, -1, "⛔ [JUDGE TIMEOUT EXCEEDED]"),
            self._gen(0, "a real answer", 30, 2.5),
        )
        with patch("prompttestenv.runner.generate_verdict") as mock_verdict:
            result = render_from_progress(self.project_dir, output_mode="json")

        mock_verdict.assert_not_called()
        self.assertIn("JSON report:", result)

    def test_a_retried_score_tying_a_later_rep_keeps_the_earlier_one_as_best(self):
        """Matches evaluator.py and analysis._best_key: ties go to the earliest rep."""
        self._write(
            self._gen(0, "first rep", 10, 1.0),
            self._eval(0, 5, "meh"),
            self._gen(1, "second rep", 10, 1.0),
            self._eval(1, 9, "great"),
            self._eval(0, 9, "great after retry"),
        )
        payload = self._payload()

        cell = payload["test_cases"][0]["candidates"][self.cand]
        self.assertEqual(cell["best"]["output"], "first rep")



if __name__ == "__main__":
    unittest.main()
