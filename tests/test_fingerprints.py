"""Tests for the per-step fingerprints and for what run_project does with them."""
from __future__ import annotations

import contextlib
import dataclasses
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import prompttestenv.projectio as pio
from prompttestenv.fingerprints import compare, eval_inputs, gen_inputs, verdict_inputs
from prompttestenv.models import (
    Candidate,
    FinalVerdictJudgeSettings,
    GlobalCriteria,
    JudgeConfig,
    LlmResult,
    SimilarityJudgeSettings,
    TestCase,
    TestCaseResult,
    TestJudgeSettings,
    VerdictJudgeSettings,
)
from prompttestenv.progress import ProgressState, RunKey
from prompttestenv.runner import render_from_progress, run_project
from testutils import LoggerResetTestCase, ResidencyResetTestCase


def _config(mode="none", **fields) -> JudgeConfig:
    return JudgeConfig(global_criteria=GlobalCriteria(mode=mode), **fields)


def _all_inputs(candidate, test, config) -> dict[str, str]:
    """Every fingerprint one step of each kind would store."""
    return {
        **{f"gen.{k}": v for k, v in gen_inputs(candidate, test).items()},
        **{f"eval.{k}": v for k, v in eval_inputs(test, config).items()},
        **{f"verdict.{k}": v
           for k, v in verdict_inputs([candidate], {test.id: test.group}, config).items()},
    }


class TestClassificationGuard(unittest.TestCase):
    """Every field of a hashed dataclass is declared inside or outside.

    A field nobody classified would be a setting that changes results without
    any stored step noticing.
    """

    # Field -> the fingerprints it must move; empty for one left out on purpose.
    CANDIDATE = {
        "name": {"verdict.scope"},
        "provider": {"gen.candidate"}, "model": {"gen.candidate"},
        "temperature": {"gen.candidate"}, "disable_safety": {"gen.candidate"},
        "thinking": {"gen.candidate"}, "system_prompt_file": {"gen.candidate"},
        "role": set(),
        # Its text is outside on purpose, as the attachments' contents are.
        "resolved_system_instruction": set(),
    }
    TEST = {
        "id": {"verdict.scope"}, "group": {"verdict.scope"},
        "prompt": {"gen.test"}, "json_output": {"gen.test"},
        # Attaching a file also moves the judge, which is shown the attachments.
        "file": {"gen.test", "eval.test_judge"},
        "criteria": {"eval.criteria"},
        # "assert" calls no judge, so its fingerprint disappears.
        "judge_type": {"eval.criteria", "eval.test_judge"},
    }
    TEST_JUDGE = {f: {"eval.test_judge"} for f in (
        "provider", "model", "temperature", "disable_safety", "thinking",
        "evaluation_system_prompt", "evaluation_template")}
    VERDICT_JUDGE = {
        **{f: {"verdict.judge", "verdict.final"} for f in (
            "provider", "model", "temperature", "disable_safety", "thinking",
            "verdict_system_prompt")},
        "verdict_template": {"verdict.judge"},
        "global_verdict_template": {"verdict.final"},
    }
    JUDGE = {
        "repetitions": {"verdict.scope"},
        "group_verdicts": {"verdict.scope", "verdict.final"},
        "pass_media_to_judge": {"eval.test_judge"},
        "repetition_delay_seconds": set(), "evaluation_delay_seconds": set(),
        "max_response_timeout_seconds": set(), "write_verdict": set(),
        "reasoning_analysis": set(), "reasoning_judge": set(),
        # Blocks, checked field by field below.
        "global_criteria": None, "test_judge": None, "similarity_judge": None,
        "verdict_judge": None, "global_verdict_judge": None,
    }
    FINAL_JUDGE = {f: {"verdict.final"} for f in (
        "provider", "model", "temperature", "disable_safety", "thinking")}
    VALUES = {"file": "test_files/b.txt", "judge_type": "assert", "role": "baseline",
              "reasoning_analysis": "all", "temperature": 0.3}

    def _changed(self, value, name):
        if name in self.VALUES:
            return self.VALUES[name]
        if isinstance(value, bool):
            return not value
        if isinstance(value, (int, float)):
            return value + 1
        return "other"

    def _check(self, cls, table, build):
        self.assertEqual({f.name for f in dataclasses.fields(cls)}, set(table))
        for name, expected in table.items():
            if expected is None:
                continue
            with self.subTest(cls=cls.__name__, field=name):
                before, after = build(None), build(name)
                moved = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
                self.assertEqual(moved, expected)

    def _with(self, obj, name):
        if name is None:
            return obj
        return dataclasses.replace(obj, **{name: self._changed(getattr(obj, name), name)})

    def setUp(self):
        self.cand = Candidate(name="A", provider="p", model="m")
        self.test = TestCase(id="t", prompt="p", criteria="c", file="test_files/a.txt")
        self.config = _config(group_verdicts=True, pass_media_to_judge=True)

    def test_candidate(self):
        self._check(Candidate, self.CANDIDATE,
                    lambda n: _all_inputs(self._with(self.cand, n), self.test, self.config))

    def test_test_case(self):
        def build(name):
            if name == "file":
                base = dataclasses.replace(self.test, file=None)
                return _all_inputs(self.cand, base, self.config)
            return _all_inputs(self.cand, self._with(self.test, name), self.config)
        self._check(TestCase, self.TEST, build)

    def test_judge_config(self):
        self._check(JudgeConfig, self.JUDGE,
                    lambda n: _all_inputs(self.cand, self.test, self._with(self.config, n)))

    def test_judge_blocks(self):
        for block, cls, table in (
            ("test_judge", TestJudgeSettings, self.TEST_JUDGE),
            ("verdict_judge", VerdictJudgeSettings, self.VERDICT_JUDGE),
        ):
            def build(name, block=block):
                changed = self._with(getattr(self.config, block), name)
                return _all_inputs(self.cand, self.test,
                                   dataclasses.replace(self.config, **{block: changed}))
            self._check(cls, table, build)

    def test_the_final_verdicts_own_judge(self):
        own = dataclasses.replace(
            self.config, global_verdict_judge=FinalVerdictJudgeSettings("p", "own"))
        self._check(FinalVerdictJudgeSettings, self.FINAL_JUDGE, lambda n: _all_inputs(
            self.cand, self.test, dataclasses.replace(
                own, global_verdict_judge=self._with(own.global_verdict_judge, n))))
        # The verdict judge's settings then shape the group verdicts alone. Its
        # system prompt is still shared.
        self._check(VerdictJudgeSettings, {
            **self.VERDICT_JUDGE,
            **{f: {"verdict.judge"} for f in self.FINAL_JUDGE},
        }, lambda n: _all_inputs(self.cand, self.test, dataclasses.replace(
            own, verdict_judge=self._with(own.verdict_judge, n))))

    def test_similarity_judge(self):
        test = dataclasses.replace(self.test, judge_type="similarity")
        self._check(
            SimilarityJudgeSettings,
            {"provider": {"eval.similarity_judge"}, "model": {"eval.similarity_judge"}},
            lambda n: _all_inputs(self.cand, test, dataclasses.replace(
                self.config, similarity_judge=self._with(self.config.similarity_judge, n))),
        )


class TestInputs(unittest.TestCase):
    def test_equal_spellings_are_not_a_change(self):
        test = TestCase(id="t", prompt="p", criteria="c", file="test_files\\a.txt")
        same = TestCase(id="t", prompt="p", criteria="c", file=["test_files/a.txt"])
        a = Candidate(name="A", provider="p", model="m", temperature=1, thinking=True)
        b = Candidate(name="A", provider="p", model="m", temperature=1.0, thinking="true",
                      system_prompt_file="")
        self.assertEqual(gen_inputs(a, test), gen_inputs(b, same))

    def test_the_phases_compute_what_the_comparison_expects(self):
        """generation.py and evaluator.py hold a TestCaseResult, compare a TestCase."""
        test = TestCase(id="t", prompt="p", criteria="c", file="test_files/a.txt", json_output=True)
        row = TestCaseResult(test_id="t", prompt="p", criteria="c",
                             files_used=test.attachments(), json_output=True)
        cand, config = Candidate(name="A", provider="p", model="m"), _config("llm-judge")
        self.assertEqual(gen_inputs(cand, test), gen_inputs(cand, row))
        self.assertEqual(eval_inputs(test, config), eval_inputs(row, config))

    def test_only_the_judges_a_score_calls_are_recorded(self):
        def judges(judge_type, criteria="c", **config):
            test = TestCase(id="t", prompt="p", criteria=criteria, judge_type=judge_type)
            return eval_inputs(test, _config(**config)).keys() - {"criteria", "global"}

        self.assertEqual(judges("assert"), set())
        self.assertEqual(judges("llm-judge"), {"test_judge"})
        self.assertEqual(judges("similarity"), {"similarity_judge"})
        self.assertEqual(judges("assert", "s: (similarity(s, 'x'), '')"), {"similarity_judge"})
        self.assertEqual(judges("assert", mode="llm-judge"), {"test_judge"})

    def test_an_unused_global_criterion_does_not_count(self):
        test = TestCase(id="t", prompt="p", criteria="c", judge_type="assert")
        config = _config("assert")
        edited = JudgeConfig(global_criteria=GlobalCriteria(mode="assert", llm_judge_criteria="x"))
        self.assertEqual(eval_inputs(test, config), eval_inputs(test, edited))


class TestDescribe(unittest.TestCase):
    """The one message every interface shows."""

    def _state(self, candidates, tests, config, reps=1, stamped=True):
        gen, ev = {}, {}
        for c in candidates:
            for t in tests:
                for rep in range(reps):
                    key = RunKey(c.name, t.id, rep)
                    gen[key] = {"inputs": gen_inputs(c, t)} if stamped else {}
                    ev[key] = {"inputs": eval_inputs(t, config)} if stamped else {}
        return ProgressState(gen_events=gen, eval_events=ev)

    def setUp(self):
        self.config = _config(repetitions=5)
        self.cand = Candidate(name="Baseline", provider="p", model="m")
        self.tests = [TestCase(id=f"t{i}", prompt="p", criteria="c") for i in (1, 2, 3)]
        self.state = self._state([self.cand], self.tests, self.config, reps=5)

    def test_changes_and_additions_are_listed_apart(self):
        edited = dataclasses.replace(self.cand, temperature=0.5)
        new = Candidate(name="Challenger", provider="p", model="m2")
        tests = [*self.tests[:2], dataclasses.replace(self.tests[2], criteria="stricter")]
        found = compare(self.state, [edited, new], tests, self.config)
        self.assertEqual(found.describe(), "\n".join([
            "Changed since the stored results:",
            "  candidate 'Baseline': 15 responses, 15 scores",
            "  criteria of test 't3': 5 scores",
            "  in all: 15 responses, 15 scores",
            "New: candidate 'Challenger' (15 responses)",
        ]))

    def test_many_entries_of_one_kind_are_counted(self):
        tests = [TestCase(id=f"t{i}", prompt="p", criteria="c") for i in range(8)]
        state = self._state([self.cand], tests, self.config, reps=5)
        edited = [dataclasses.replace(t, criteria="new") for t in tests]
        self.assertEqual(compare(state, [self.cand], edited, self.config).describe(),
                         "Changed since the stored results:\n  criteria of 8 tests: 40 scores")

    def test_steps_without_inputs_are_one_line(self):
        state = self._state([self.cand], self.tests, self.config, reps=5, stamped=False)
        self.assertEqual(
            compare(state, [self.cand], self.tests, self.config).describe(),
            "Changed since the stored results:\n"
            "  stored without a record of what they depend on: 15 responses, 15 scores",
        )

    def test_missing_repetitions_and_an_unchanged_project(self):
        found = compare(self.state, [self.cand], self.tests, _config(repetitions=6))
        self.assertEqual(found.describe(), "New: 3 missing responses")
        self.assertEqual(compare(self.state, [self.cand], self.tests, self.config).describe(), "")


class TestRunWithChanges(LoggerResetTestCase, ResidencyResetTestCase):
    """run_project end to end, with only the calls themselves replaced."""

    def setUp(self):
        super().setUp()
        self.dir = Path(tempfile.mkdtemp(prefix="prompttestenv_test_"))
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.candidates = [{"name": n, "provider": "ollama", "model": n.lower()} for n in "AB"]
        self.tests = [
            {"id": "judged", "prompt": "p1", "criteria": "c1"},
            {"id": "asserted", "prompt": "p2", "criteria": "s: (10, 'ok')", "judge_type": "assert"},
        ]
        self.judge = {
            "repetitions": 2, "repetition_delay_seconds": 0, "evaluation_delay_seconds": 0,
            "test_judge": {"provider": "ollama", "model": "j", "evaluation_template": "t"},
            "verdict_judge": {"provider": "ollama", "model": "v", "verdict_template": "t",
                              "global_verdict_template": "g"},
        }
        self.log = self.dir / "progress.jsonl"
        self._save()
        self._run()

    def _save(self):
        for name, data in (("candidates", self.candidates), ("test_cases", self.tests),
                           ("judge_config", self.judge), ("global_criteria", {"mode": "none"})):
            (self.dir / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")

    @contextlib.contextmanager
    def _calls(self):
        with patch("prompttestenv.generation.get_llm_response",
                   return_value=LlmResult(text="answer", output_tokens=3)) as gen, \
             patch("prompttestenv.evaluator.evaluate_with_judge", return_value={
                 "score": 7, "reasoning": "r", "global_score": -1, "global_reasoning": "N/A"}) as ev, \
             patch("prompttestenv.runner.generate_verdict", return_value="V") as verdict, \
             patch("prompttestenv.generation.warm_up_for_run", return_value=False), \
             patch("prompttestenv.generation.release_previous_candidate"), \
             patch("prompttestenv.evaluator.preload_model_for_run"), \
             patch("prompttestenv.runner.teardown"):
            yield gen, ev, verdict

    def _run(self, on_change="stop", output_mode="md", **kwargs):
        """Save the project and run it: (responses, scores, verdicts bought, result)."""
        self._save()
        with self._calls() as (gen, ev, verdict):
            result = run_project(str(self.dir), output_mode, on_change=on_change, **kwargs)
        self.verdict_kwargs = verdict.call_args.kwargs if verdict.called else None
        return gen.call_count, ev.call_count, verdict.call_count, result

    def _bought(self, *args, **kwargs):
        return self._run(*args, **kwargs)[:3]

    def test_an_unchanged_project_buys_nothing(self):
        self.assertEqual(self._bought(), (0, 0, 0))

    def test_reformatting_and_unrelated_settings_buy_nothing(self):
        self.judge.update(repetition_delay_seconds=0.0, max_response_timeout_seconds=99,
                          reasoning_judge={"model": "x"})
        self.candidates[0].update(role="baseline", temperature=None)
        self.assertEqual(self._bought(), (0, 0, 0))

    def test_additions_run_without_asking(self):
        self.candidates.append({"name": "C", "provider": "ollama", "model": "c"})
        self.assertEqual(self._bought(), (4, 4, 1))
        self.tests.append({"id": "new", "prompt": "p3", "criteria": "c3"})
        self.assertEqual(self._bought(), (6, 6, 1))
        self.judge["repetitions"] = 3
        self.assertEqual(self._bought(), (9, 9, 1))

    def test_a_change_stops_and_leaves_the_log_untouched(self):
        self.candidates[0]["temperature"] = 0.5
        before = self.log.read_bytes()
        *bought, result = self._run()
        self.assertEqual(bought, [0, 0, 0])
        self.assertEqual(self.log.read_bytes(), before)
        self.assertTrue(result.startswith("Error:"), result)
        for text in ("candidate 'A': 4 responses, 4 scores", "--redo-changed", "--keep-changed",
                     "--force-restart"):
            self.assertIn(text, result)

    def test_redo_buys_only_what_changed_and_then_settles(self):
        self.candidates[0]["temperature"] = 0.5
        self.assertEqual(self._bought("redo"), (4, 4, 1))
        self.assertEqual(self._bought(), (0, 0, 0))

    def test_keep_buys_nothing_and_does_not_ask_again(self):
        self.candidates[0]["temperature"] = 0.5
        self.tests[0]["criteria"] = "other"
        self.assertEqual(self._bought("keep"), (0, 0, 0))
        self.assertEqual(self._bought(), (0, 0, 0))
        # The decision was about that value, not about the candidate.
        self.candidates[0]["temperature"] = 0.9
        self.assertIn("candidate 'A'", self._run()[3])

    def test_going_back_after_a_kept_change_asks_only_about_what_ran_since(self):
        self.candidates[0]["temperature"] = 0.5
        self.judge["repetitions"] = 3
        self.assertEqual(self._bought("keep"), (4, 4, 1))
        del self.candidates[0]["temperature"]
        self.assertIn("candidate 'A': 2 responses, 2 scores", self._run()[3])

    def test_an_edited_criterion_redoes_only_its_scores(self):
        self.tests[0]["criteria"] = "other"
        self.assertIn("criteria of test 'judged': 4 scores", self._run()[3])
        self.assertEqual(self._bought("redo"), (0, 4, 1))

    def test_another_test_judge_leaves_the_assert_scores_alone(self):
        self.judge["test_judge"]["model"] = "j2"
        self.assertIn("test judge: 4 scores", self._run()[3])
        self.assertEqual(self._bought("redo"), (0, 4, 1))

    def test_an_edited_prompt_redoes_that_test(self):
        self.tests[1]["prompt"] = "other"
        self.assertEqual(self._bought("redo"), (4, 4, 1))

    def test_an_interrupted_redo_goes_on_from_where_it_stopped(self):
        self.candidates[0]["temperature"] = 0.5
        self._save()
        with self._calls() as (gen, _, _):
            gen.side_effect = [LlmResult(text="new", output_tokens=1), KeyboardInterrupt]
            # KeyboardInterrupt ends the run as closing the terminal would.
            with patch("prompttestenv.generation.call_with_timeout",
                       side_effect=lambda fn, *a, fn_kwargs, timeout: (fn(*a, **fn_kwargs), False)), \
                    self.assertRaises(KeyboardInterrupt):
                run_project(str(self.dir), "md", on_change="redo")
        # Three responses left, and all four scores: one is of a new response.
        self.assertIn("3 responses, 3 scores", self._run()[3])
        self.assertEqual(self._bought("redo"), (3, 4, 1))

    def test_redo_combines_with_retry_errors(self):
        self.candidates[0]["temperature"] = 0.5
        failed = {"type": "gen", "cand_id": "B", "test_id": "judged", "rep": 0,
                  "output": "⛔ [GENERATION FAILED]", "tokens": -1, "reasoning_tokens": -1,
                  "elapsed": -1, "inputs": json.loads(next(
                      line for line in self.log.read_text(encoding="utf-8").splitlines()
                      if '"B"' in line and '"judged"' in line and '"gen"' in line))["inputs"]}
        with open(self.log, "a", encoding="utf-8") as f:
            f.write(json.dumps(failed) + "\n")
        self.assertEqual(self._bought("redo", retry_errors=True), (5, 5, 1))

    def test_a_removed_candidate_costs_only_the_verdict_and_comes_back_for_free(self):
        removed = self.candidates.pop()
        self.assertEqual(self._bought(), (0, 0, 1))
        self.assertEqual(self._bought(), (0, 0, 0))
        self.candidates.append(removed)
        self.assertEqual(self._bought(), (0, 0, 1))

    def test_another_verdict_judge_rewrites_only_the_verdict(self):
        self.judge["verdict_judge"]["model"] = "v2"
        self.assertEqual(self._bought(), (0, 0, 1))
        self.assertIsNone(self.verdict_kwargs["known_group_verdicts"])
        self.judge["verdict_judge"]["model"] = "v3"
        self.assertEqual(self._bought("keep"), (0, 0, 0))

    def test_a_new_final_prompt_or_judge_reuses_the_stored_group_verdicts(self):
        changes = {
            "prompt": lambda: self.judge["verdict_judge"].update(global_verdict_template="g2"),
            "judge": lambda: self.judge.update(
                global_verdict_judge={"provider": "ollama", "model": "own"}),
        }
        for name, change in changes.items():
            with self.subTest(name):
                self._check_group_verdicts_are_reused(change)

    def _check_group_verdicts_are_reused(self, change):
        self.judge["group_verdicts"] = True
        grouped = json.dumps({"is_grouped": True, "global_verdict": "final",
                              "groups": [{"group_name": "Default", "verdict": "text"}]})
        self._save()
        with self._calls() as (_, _, verdict):
            verdict.return_value = grouped
            run_project(str(self.dir), "md", force_restart=True)
        change()
        self.assertEqual(self._bought(), (0, 0, 1))
        self.assertEqual(self.verdict_kwargs["known_group_verdicts"], {"Default": "text"})

    def test_a_final_judge_without_group_verdicts_changes_nothing(self):
        self.judge["global_verdict_judge"] = {"provider": "ollama", "model": "own"}
        self.assertEqual(self._bought(), (0, 0, 0))

    def _report(self, result):
        return json.loads(Path(result.removeprefix("JSON report: ")).read_text(encoding="utf-8"))

    def test_without_a_verdict_none_is_bought_shown_or_worried_about(self):
        # An outdated verdict in the log, then one the project never had.
        self.judge["verdict_judge"]["model"] = "v2"
        for restart in (False, True):
            for off in ("flag", "key"):
                with self.subTest(off, restart=restart), patch("prompttestenv.logger.log_info") as info:
                    self.judge["write_verdict"] = off != "key"
                    kwargs = {"verdict": False} if off == "flag" else {}
                    *_, verdicts, result = self._run(
                        output_mode="json", force_restart=restart, **kwargs)
                    self.assertEqual(verdicts, 0)
                    self.assertIsNone(self._report(result)["verdict"])
                    self.assertNotIn("Writing it again", str(info.call_args_list))
        # The flag wins over the key, and buys the verdict alone.
        self.assertEqual(self._bought(verdict=True), (0, 0, 1))

    def test_an_outdated_verdict_is_no_impact_on_a_project_without_one(self):
        self.judge["verdict_judge"]["model"] = "v2"
        for write, outdated in ((True, True), (False, False)):
            self.judge["write_verdict"] = write
            self._save()
            impact = pio.save_status(pio.load_project(self.dir)).impact
            self.assertIs(impact.to_dict()["verdict_outdated"], outdated)
            self.assertEqual(bool(impact.describe_impact()), outdated)

    def test_md_without_a_verdict_is_refused_before_any_call(self):
        self.candidates.append({"name": "C", "provider": "ollama", "model": "c"})
        before = self.log.read_bytes()
        responses, scores, verdicts, result = self._run(verdict=False)
        self.assertEqual((responses, scores, verdicts), (0, 0, 0))
        self.assertTrue(result.startswith("Error: an md report is the verdict alone"), result)
        self.assertEqual(render_from_progress(str(self.dir), "md", verdict=False), result)
        self.assertEqual(self.log.read_bytes(), before)

    def test_render_without_a_verdict_needs_only_results(self):
        self._run(output_mode="winner_only", force_restart=True)
        lines = self.log.read_text(encoding="utf-8").splitlines(keepends=True)
        whole = "".join(lines)
        # Interrupted after a few responses, before any score.
        interrupted = "".join(line for line in lines if '"type": "eval"' not in line)
        interrupted = "".join(interrupted.splitlines(keepends=True)[:4])
        for name, log in (("no verdict", whole), ("interrupted", interrupted)):
            with self.subTest(name), self._calls() as calls:
                self.log.write_text(log, encoding="utf-8")
                self.assertIn("--no-verdict", render_from_progress(str(self.dir), "html"))
                page = render_from_progress(str(self.dir), "html", verdict=False)
                self.assertIn("HTML Report", page)
                report = self._report(render_from_progress(str(self.dir), "json", verdict=False))
                self.assertIsNone(report["verdict"])
                self.assertEqual([c.call_count for c in calls], [0, 0, 0])
                self.assertEqual(self.log.read_text(encoding="utf-8"), log)

    def test_a_log_without_inputs_stops_and_can_be_adopted(self):
        lines = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
        for line in lines:
            line.pop("inputs", None)
        self.log.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
        self.assertIn("without a record of what they depend on: 8 responses, 8 scores", self._run()[3])
        self.assertEqual(self._bought("keep"), (0, 0, 0))
        self.assertEqual(self._bought(), (0, 0, 0))

    def test_an_unknown_on_change_and_an_unreadable_log_are_errors(self):
        self.assertTrue(self._run("maybe")[3].startswith("Error: unknown on_change"))
        self.log.write_text("garbage\n", encoding="utf-8")
        self.assertIn("--force-restart", self._run()[3])
        self.assertEqual(self.log.read_text(encoding="utf-8"), "garbage\n")
        self.assertEqual(self._bought(force_restart=True), (8, 8, 1))

    def test_render_describes_the_change_and_buys_nothing(self):
        self.candidates[0]["temperature"] = 0.5
        self.candidates.pop()
        self._save()
        before = self.log.read_bytes()
        with self._calls() as calls, patch("prompttestenv.logger.log_warning") as warn:
            result = render_from_progress(str(self.dir), "json")
        self.assertEqual([c.call_count for c in calls], [0, 0, 0])
        self.assertEqual(self.log.read_bytes(), before)
        said = "\n".join(c.args[0] for c in warn.call_args_list)
        self.assertIn("candidate 'A': 4 responses, 4 scores", said)
        self.assertIn("Changed since the stored verdict: the candidates", said)
        report = json.loads(Path(result.removeprefix("JSON report: ")).read_text(encoding="utf-8"))
        self.assertEqual(list(report["test_cases"][0]["candidates"]), ["A"])


if __name__ == "__main__":
    unittest.main()
