from __future__ import annotations

import json
import os
import shutil
import statistics
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from prompttestenv.progress import GEN_ERROR_TEXT, GEN_TIMEOUT_TEXT, GEN_UNSUPPORTED_TEXT
from prompttestenv.models import (
    OUTCOME_COUNTERS,
    CandidatePerformance,
    Candidate,
    GenerationOutcome,
    TestCaseResult,
    apply_eval_event,
    apply_gen_event,
    pool_by_candidate,
    GlobalCriteria,
    JudgeConfig,
    TestCase,
    attachment_paths,
    calculate_stats,
    compute_cost_per_point,
    is_incomplete_verdict,
    project_name,
)
from testutils import LoggerResetTestCase


class TestCalculateStats(unittest.TestCase):
    def test_empty_list_returns_default(self):
        mean, std = calculate_stats([], default_val=-1.0)
        self.assertEqual(mean, -1.0)
        self.assertEqual(std, 0.0)

    def test_negative_values_filtered_out(self):
        mean, std = calculate_stats([-1, -1, 8.0])
        self.assertEqual(mean, 8.0)
        self.assertEqual(std, 0.0)

    def test_single_value_has_zero_std(self):
        mean, std = calculate_stats([7.0])
        self.assertEqual(mean, 7.0)
        self.assertEqual(std, 0.0)

    def test_normal_case(self):
        mean, std = calculate_stats([2.0, 4.0, 6.0])
        self.assertAlmostEqual(mean, 4.0)
        self.assertGreater(std, 0.0)


class TestCandidatePerformance(unittest.TestCase):
    def test_defaults_are_empty(self):
        perf = CandidatePerformance()
        self.assertEqual(perf.score_mean, -1.0)
        self.assertEqual(perf.score_std, 0.0)

    def test_global_score_mean_defaults_to_negative_one(self):
        perf = CandidatePerformance()
        self.assertEqual(perf.global_score_mean, -1.0)

    def test_mean_std_reflect_appended_values(self):
        perf = CandidatePerformance()
        perf.scores.extend([6.0, 8.0])
        perf.tokens.extend([100, 200])
        self.assertAlmostEqual(perf.score_mean, 7.0)
        self.assertAlmostEqual(perf.tokens_mean, 150.0)


class TestCandidateLoadAll(LoggerResetTestCase):
    def setUp(self):
        self.project_dir = tempfile.mkdtemp(prefix="prompttestenv_test_")
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            Candidate.load_all(self.project_dir)

    def test_loads_defaults_when_fields_omitted(self):
        cand_file = Path(self.project_dir) / "candidates.json"
        cand_file.write_text(json.dumps([{"name": "A", "model": "m"}]), encoding="utf-8")
        candidates = Candidate.load_all(self.project_dir)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].provider, "google")
        self.assertIsNone(candidates[0].temperature)
        self.assertIsNone(candidates[0].resolved_system_instruction)

    def test_resolves_system_prompt_file(self):
        sys_dir = Path(self.project_dir) / "system_prompts"
        sys_dir.mkdir()
        (sys_dir / "p.txt").write_text("Be nice.", encoding="utf-8")
        cand_file = Path(self.project_dir) / "candidates.json"
        cand_file.write_text(
            json.dumps([{"name": "A", "model": "m", "system_prompt_file": "p.txt"}]),
            encoding="utf-8",
        )
        candidates = Candidate.load_all(self.project_dir)
        self.assertEqual(candidates[0].resolved_system_instruction, "Be nice.")

    def test_missing_referenced_system_prompt_file_warns_but_does_not_raise(self):
        cand_file = Path(self.project_dir) / "candidates.json"
        cand_file.write_text(
            json.dumps([{"name": "A", "model": "m", "system_prompt_file": "missing.txt"}]),
            encoding="utf-8",
        )
        candidates = Candidate.load_all(self.project_dir)
        self.assertIsNone(candidates[0].resolved_system_instruction)


class TestTestCaseLoadAll(unittest.TestCase):
    def setUp(self):
        self.project_dir = tempfile.mkdtemp(prefix="prompttestenv_test_")
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            TestCase.load_all(self.project_dir)

    def test_defaults_applied(self):
        test_file = Path(self.project_dir) / "test_cases.json"
        test_file.write_text(json.dumps([{"id": "t1", "prompt": "p", "criteria": "c"}]), encoding="utf-8")
        cases = TestCase.load_all(self.project_dir)
        self.assertEqual(cases[0].group, "Default group")
        self.assertEqual(cases[0].judge_type, "llm-judge")
        self.assertIsNone(cases[0].file)
        self.assertIs(cases[0].json_output, False)

    def test_json_output_is_read_when_set(self):
        test_file = Path(self.project_dir) / "test_cases.json"
        test_file.write_text(
            json.dumps([{"id": "t1", "prompt": "p", "criteria": "c", "json_output": True}]),
            encoding="utf-8",
        )
        self.assertIs(TestCase.load_all(self.project_dir)[0].json_output, True)

    def test_malformed_file_value_raises_naming_the_test_case(self):
        test_file = Path(self.project_dir) / "test_cases.json"
        test_file.write_text(
            json.dumps([{"id": "t1", "prompt": "p", "criteria": "c", "file": 7}]),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError) as ctx:
            TestCase.load_all(self.project_dir)
        self.assertIn("t1", str(ctx.exception))

    def test_list_of_files_survives_the_load(self):
        test_file = Path(self.project_dir) / "test_cases.json"
        test_file.write_text(
            json.dumps([{
                "id": "t1", "prompt": "p", "criteria": "c",
                "file": ["test_files/a.txt", "test_files/b.md"],
            }]),
            encoding="utf-8",
        )
        cases = TestCase.load_all(self.project_dir)
        self.assertEqual(
            cases[0].attachments(), ["test_files/a.txt", "test_files/b.md"]
        )


class TestAttachmentPaths(unittest.TestCase):
    def test_absent_or_empty_means_no_attachment(self):
        self.assertEqual(attachment_paths(None), [])
        self.assertEqual(attachment_paths(""), [])
        self.assertEqual(attachment_paths("   "), [])
        self.assertEqual(attachment_paths([]), [])
        self.assertEqual(attachment_paths(["", "  "]), [])

    def test_single_string_is_the_legacy_spelling(self):
        self.assertEqual(attachment_paths("test_files/a.txt"), ["test_files/a.txt"])

    def test_backslashes_are_normalised(self):
        self.assertEqual(attachment_paths("test_files\\a.txt"), ["test_files/a.txt"])
        self.assertEqual(
            attachment_paths(["test_files\\a.txt", "test_files/b.md"]),
            ["test_files/a.txt", "test_files/b.md"],
        )

    def test_list_order_is_preserved(self):
        self.assertEqual(
            attachment_paths(["b.md", "a.txt"]), ["b.md", "a.txt"]
        )

    def test_duplicates_are_kept(self):
        # The author's call: UnifiedAiClient attaches what it is given.
        self.assertEqual(attachment_paths(["a.txt", "a.txt"]), ["a.txt", "a.txt"])

    def test_other_shapes_raise(self):
        for bad in (7, 3.5, True, {"path": "a.txt"}, ["a.txt", 7], [None]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                attachment_paths(bad)


class TestGlobalCriteriaLoad(LoggerResetTestCase):
    def setUp(self):
        self.project_dir = tempfile.mkdtemp(prefix="prompttestenv_test_")
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)

    def test_missing_file_degrades_to_none_mode(self):
        gc = GlobalCriteria.load(self.project_dir)
        self.assertEqual(gc.mode, "none")

    def test_corrupted_json_degrades_to_none_mode(self):
        gc_file = Path(self.project_dir) / "global_criteria.json"
        gc_file.write_text("{not valid json", encoding="utf-8")
        gc = GlobalCriteria.load(self.project_dir)
        self.assertEqual(gc.mode, "none")

    def test_valid_file_loads_correctly(self):
        gc_file = Path(self.project_dir) / "global_criteria.json"
        gc_file.write_text(json.dumps({"mode": "assert", "assert_criteria": "s: (10,'ok') if s else (1,'no')"}), encoding="utf-8")
        gc = GlobalCriteria.load(self.project_dir)
        self.assertEqual(gc.mode, "assert")
        self.assertEqual(gc.assert_criteria, "s: (10,'ok') if s else (1,'no')")

class TestReasoningScopeParsing(unittest.TestCase):
    """reasoning_analysis is a three-way scope, and a bad value must not enable it."""

    def test_the_three_scopes_round_trip(self):
        for scope in ("none", "best", "worst", "best+worst", "all"):
            with self.subTest(scope=scope):
                jc = JudgeConfig.from_dict({"reasoning_analysis": scope})
                self.assertEqual(jc.reasoning_analysis, scope)

    def test_scope_is_case_insensitive(self):
        jc = JudgeConfig.from_dict({"reasoning_analysis": "BEST"})
        self.assertEqual(jc.reasoning_analysis, "best")

    def test_missing_key_disables_analysis(self):
        self.assertFalse(JudgeConfig.from_dict({}).reasoning_enabled)

    def test_unknown_scope_disables_analysis_with_a_warning(self):
        """It must not fall through to a truthiness test, which any string passes."""
        with patch("prompttestenv.logger.log_warning") as mock_warning:
            jc = JudgeConfig.from_dict({"reasoning_analysis": "sometimes"})
        self.assertEqual(jc.reasoning_analysis, "none")
        self.assertFalse(jc.reasoning_enabled)
        mock_warning.assert_called_once()

    def test_boolean_is_rejected_like_any_other_non_scope(self):
        """The old boolean spelling is gone: nothing on disk ever used it, so
        reading `true` as "all" would only hide a typo."""
        for raw in (True, False):
            with self.subTest(raw=raw):
                with patch("prompttestenv.logger.log_warning") as mock_warning:
                    jc = JudgeConfig.from_dict({"reasoning_analysis": raw})
                self.assertEqual(jc.reasoning_analysis, "none")
                self.assertFalse(jc.reasoning_enabled)
                mock_warning.assert_called_once()


class TestSettingsFromDict(unittest.TestCase):
    """Exercised indirectly through JudgeConfig.from_dict elsewhere; these
    pin the helper's own contract directly against the dataclass it fills."""

    def test_empty_dict_uses_the_dataclasss_own_defaults(self):
        from prompttestenv.models import TestJudgeSettings, _settings_from_dict

        settings = _settings_from_dict(TestJudgeSettings, {})
        self.assertEqual(settings, TestJudgeSettings())

    def test_an_unknown_key_is_dropped_rather_than_raising(self):
        from prompttestenv.models import TestJudgeSettings, _settings_from_dict

        settings = _settings_from_dict(
            TestJudgeSettings, {"provider": "ollama", "not_a_real_field": "x"}
        )
        self.assertEqual(settings.provider, "ollama")

    def test_a_known_key_overrides_the_default(self):
        from prompttestenv.models import TestJudgeSettings, _settings_from_dict

        settings = _settings_from_dict(TestJudgeSettings, {"temperature": 0.9})
        self.assertEqual(settings.temperature, 0.9)
        self.assertEqual(settings.provider, TestJudgeSettings().provider)

    def test_no_judge_invents_a_temperature(self):
        jc = JudgeConfig.from_dict({})
        for block in (jc.test_judge, jc.verdict_judge, jc.reasoning_judge):
            with self.subTest(block=type(block).__name__):
                self.assertIsNone(block.temperature)


class TestFormatTemperature(unittest.TestCase):
    def test_unset_reads_as_default(self):
        from prompttestenv.models import TEMPERATURE_DEFAULT, format_temperature

        self.assertEqual(format_temperature(None), TEMPERATURE_DEFAULT)

    def test_zero_is_a_real_setting_not_unset(self):
        from prompttestenv.models import format_temperature

        self.assertEqual(format_temperature(0.0), "0.0")


class TestJudgeConfigFromDict(unittest.TestCase):
    def test_empty_dict_uses_all_defaults(self):
        jc = JudgeConfig.from_dict({})
        self.assertEqual(jc.repetitions, 5)
        self.assertEqual(jc.test_judge.provider, "google")
        self.assertEqual(jc.global_criteria.mode, "llm-judge")

    def test_global_criteria_as_dict(self):
        jc = JudgeConfig.from_dict({"global_criteria": {"mode": "assert", "assert_criteria": "x"}})
        self.assertEqual(jc.global_criteria.mode, "assert")
        self.assertEqual(jc.global_criteria.assert_criteria, "x")

    def test_global_criteria_as_instance_passthrough(self):
        gc = GlobalCriteria(mode="similarity", similarity_criteria="y")
        jc = JudgeConfig.from_dict({"global_criteria": gc})
        self.assertIs(jc.global_criteria, gc)

    def test_global_criteria_scalar_fallback(self):
        jc_truthy = JudgeConfig.from_dict({"global_criteria": "be polite"})
        self.assertEqual(jc_truthy.global_criteria.mode, "llm-judge")
        self.assertEqual(jc_truthy.global_criteria.llm_judge_criteria, "be polite")

        jc_falsy = JudgeConfig.from_dict({"global_criteria": ""})
        self.assertEqual(jc_falsy.global_criteria.mode, "none")

    def test_reasoning_judge_keeps_only_call_parameters(self):
        """Prompts and taxonomy live in config.json, so judge_config only picks the judge."""
        jc = JudgeConfig.from_dict({
            "reasoning_judge": {
                "provider": "ollama",
                "model": "qwen",
                "context_size": 32000,
                "dimension_mode": "joint",
            }
        })
        self.assertEqual(jc.reasoning_judge.provider, "ollama")
        self.assertEqual(jc.reasoning_judge.context_size, 32000)
        self.assertEqual(jc.reasoning_judge.dimension_mode, "joint")

    def test_reasoning_judge_knobs_default_to_none_so_config_json_decides(self):
        jc = JudgeConfig.from_dict({"reasoning_judge": {}})
        self.assertIsNone(jc.reasoning_judge.dimension_mode)
        self.assertIsNone(jc.reasoning_judge.reliability_k)
        self.assertIsNone(jc.reasoning_judge.max_units_per_call)

    def test_retired_reasoning_prompt_keys_are_ignored(self):
        """Old project configs still load; their dead prompt keys are simply dropped."""
        jc = JudgeConfig.from_dict({
            "reasoning_judge": {
                "model": "m",
                "segmentation_template": "dead",
                "metrics_template": "dead",
                "reasoning_system_prompt": "dead",
            }
        })
        self.assertEqual(jc.reasoning_judge.model, "m")
        self.assertFalse(hasattr(jc.reasoning_judge, "segmentation_template"))


class TestJudgeConfigLoad(unittest.TestCase):
    def setUp(self):
        self.project_dir = tempfile.mkdtemp(prefix="prompttestenv_test_")
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            JudgeConfig.load(self.project_dir)

    def test_valid_file_loads(self):
        cfg_file = Path(self.project_dir) / "judge_config.json"
        cfg_file.write_text(json.dumps({"repetitions": 3}), encoding="utf-8")
        jc = JudgeConfig.load(self.project_dir)
        self.assertEqual(jc.repetitions, 3)


class TestReasoningCostPerPoint(unittest.TestCase):
    """Thinking tokens per point of task score, with a sentinel instead of a crash."""

    def _perf(self, scores, thinking) -> CandidatePerformance:
        perf = CandidatePerformance()
        perf.scores.extend(scores)
        perf.reasoning_tokens.extend(thinking)
        return perf

    def test_divides_thinking_by_score(self):
        self.assertAlmostEqual(self._perf([8.0], [200]).reasoning_cost_per_point, 25.0)

    def test_uses_the_means_not_the_totals(self):
        perf = self._perf([8.0, 8.0], [100, 300])
        self.assertAlmostEqual(perf.reasoning_cost_per_point, 25.0)

    def test_not_measured_without_thinking_tokens(self):
        self.assertEqual(self._perf([8.0], []).reasoning_cost_per_point, -1.0)
        self.assertEqual(self._perf([8.0], [0]).reasoning_cost_per_point, -1.0)

    def test_not_measured_without_a_score(self):
        """A zero mean score must not raise, and must not read as free thinking."""
        self.assertEqual(self._perf([], [200]).reasoning_cost_per_point, -1.0)
        self.assertEqual(self._perf([0.0], [200]).reasoning_cost_per_point, -1.0)

    def test_empty_record_is_not_measured(self):
        self.assertEqual(CandidatePerformance().reasoning_cost_per_point, -1.0)


class TestComputeCostPerPoint(unittest.TestCase):
    """The shared arithmetic behind both the pooled and the per-repetition cost figure."""

    def test_divides_numerator_by_denominator(self):
        self.assertAlmostEqual(compute_cost_per_point(200, 8), 25.0)

    def test_not_measured_when_numerator_is_zero_or_negative(self):
        self.assertEqual(compute_cost_per_point(0, 8), -1.0)
        self.assertEqual(compute_cost_per_point(-5, 8), -1.0)

    def test_not_measured_when_denominator_is_zero_or_negative(self):
        self.assertEqual(compute_cost_per_point(200, 0), -1.0)
        self.assertEqual(compute_cost_per_point(200, -1), -1.0)

    def test_mean_of_ratios_diverges_from_ratio_of_means(self):
        """The whole reason the per-repetition and pooled figures can disagree."""
        pooled = compute_cost_per_point((300 + 300) / 2, (10 + 1) / 2)
        mean_of_ratios = statistics.mean(
            [compute_cost_per_point(300, 10), compute_cost_per_point(300, 1)]
        )
        self.assertAlmostEqual(pooled, 54.5454545, places=5)
        self.assertAlmostEqual(mean_of_ratios, 165.0)
        self.assertNotAlmostEqual(pooled, mean_of_ratios, places=0)


class TestMeanCostPerPoint(unittest.TestCase):
    """The mean of each repetition's own ratio, always available (no reasoning analysis needed).

    The property this is really about: run_analysis_phase never touches these
    lists, so mean_cost_per_point/std_cost_per_point work identically whether
    or not judge_config.reasoning_analysis is enabled at all.
    """

    def _perf(self, thinking: list[int], scores: list[float]) -> CandidatePerformance:
        perf = CandidatePerformance()
        perf.reasoning_tokens.extend(thinking)
        perf.scores.extend(scores)
        return perf

    def test_single_repetition_matches_the_pooled_figure(self):
        perf = self._perf([200], [8.0])
        self.assertAlmostEqual(perf.mean_cost_per_point, 25.0)
        self.assertAlmostEqual(perf.reasoning_cost_per_point, 25.0)

    def test_diverges_from_the_pooled_figure_when_score_varies(self):
        """The exact 300/10 vs 300/1 example: mean of ratios is 165, not 54.5."""
        perf = self._perf([300, 300], [10.0, 1.0])
        self.assertAlmostEqual(perf.mean_cost_per_point, 165.0)
        self.assertAlmostEqual(perf.reasoning_cost_per_point, 54.5454545, places=5)

    def test_std_is_the_spread_of_the_ratios_not_of_the_raw_lists(self):
        perf = self._perf([300, 300], [10.0, 1.0])
        self.assertGreater(perf.std_cost_per_point, 0.0)

    def test_constant_ratio_gives_zero_std(self):
        """Same ratio each time (12.5), even though neither tokens nor score is constant."""
        perf = self._perf([100, 200], [8.0, 16.0])
        self.assertAlmostEqual(perf.std_cost_per_point, 0.0)

    def test_not_measured_without_any_repetition(self):
        """calculate_stats' own convention: std defaults to 0.0, not the mean's sentinel."""
        perf = CandidatePerformance()
        self.assertEqual(perf.mean_cost_per_point, -1.0)
        self.assertEqual(perf.std_cost_per_point, 0.0)

    def test_unmeasurable_repetitions_are_excluded_not_averaged_as_zero(self):
        """A rep with no thinking tokens must not drag the mean toward zero."""
        perf = self._perf([0, 300], [8.0, 6.0])
        self.assertAlmostEqual(perf.mean_cost_per_point, 50.0)

    def test_safe_against_unequal_length_lists(self):
        """An interrupted run: scores is a prefix of reasoning_tokens. zip() truncates."""
        perf = self._perf([100, 200, 300], [8.0])
        self.assertAlmostEqual(perf.mean_cost_per_point, 12.5)


class TestCombinedAvg(unittest.TestCase):
    def test_averages_task_and_global(self):
        perf = CandidatePerformance()
        perf.scores.append(8.0)
        perf.global_scores.append(6.0)
        self.assertAlmostEqual(perf.combined_avg, 7.0)

    def test_falls_back_to_task_alone_when_global_is_disabled(self):
        """A global mean of -1 means "not computed", not a bad mark."""
        perf = CandidatePerformance()
        perf.scores.append(8.0)
        self.assertAlmostEqual(perf.combined_avg, 8.0)

    def test_falls_back_to_global_alone_when_every_task_judge_call_failed(self):
        """A task mean of -1 means "not measured", not a bad mark either."""
        perf = CandidatePerformance()
        perf.scores.append(-1.0)
        perf.global_scores.append(7.0)
        self.assertAlmostEqual(perf.combined_avg, 7.0)

    def test_returns_negative_one_when_neither_side_was_measured(self):
        perf = CandidatePerformance()
        perf.scores.append(-1.0)
        self.assertAlmostEqual(perf.combined_avg, -1.0)


class TestPoolByCandidate(unittest.TestCase):
    """The single aggregation the report, the verdict and winner_only all read."""

    def setUp(self):
        self.candidates = [
            Candidate(name="A", provider="p", model="m"),
            Candidate(name="B", provider="p", model="m"),
        ]

    def _row(self, test_id: str, score: float) -> TestCaseResult:
        row = TestCaseResult(test_id=test_id, prompt="p", criteria="c")
        perf = CandidatePerformance()
        perf.scores.append(score)
        perf.global_scores.append(score)
        perf.times.append(1.0)
        perf.tokens.append(10)
        perf.reasoning_tokens.append(20)
        perf.reasoning_profiles.setdefault("all", []).append({"avg_density": 1.0})
        row.candidates_perf["A"] = perf
        return row

    def test_pools_every_test_case_into_one_record(self):
        pooled = pool_by_candidate(self.candidates, [self._row("t1", 6.0), self._row("t2", 8.0)])
        self.assertAlmostEqual(pooled["A"].score_mean, 7.0)
        self.assertEqual(len(pooled["A"].tokens), 2)
        self.assertEqual(len(pooled["A"].times), 2)

    def test_pools_each_reasoning_profile_on_its_own(self):
        """Their absence is why the verdict's aggregate carried no profile."""
        pooled = pool_by_candidate(self.candidates, [self._row("t1", 6.0), self._row("t2", 8.0)])
        self.assertEqual(len(pooled["A"].reasoning_profiles["all"]), 2)

        rows = [self._row("t1", 6.0), self._row("t2", 8.0)]
        for index, row in enumerate(rows):
            row.candidates_perf["A"].reasoning_profiles = {"best": [{"n": index}], "worst": [{"n": -index}]}
        profiles = pool_by_candidate(self.candidates, rows)["A"].reasoning_profiles
        self.assertEqual(profiles, {"best": [{"n": 0}, {"n": 1}], "worst": [{"n": 0}, {"n": -1}]})

    def test_candidate_without_data_gets_an_empty_record(self):
        pooled = pool_by_candidate(self.candidates, [self._row("t1", 6.0)])
        self.assertIn("B", pooled)
        self.assertEqual(pooled["B"].scores, [])
        self.assertEqual(pooled["B"].score_mean, -1.0)

    def test_does_not_mutate_the_source_records(self):
        rows = [self._row("t1", 6.0)]
        pool_by_candidate(self.candidates, rows)
        pool_by_candidate(self.candidates, rows)
        self.assertEqual(len(rows[0].candidates_perf["A"].scores), 1)

    def test_sums_the_refusals(self):
        rows = [self._row("t1", 6.0), self._row("t2", 8.0)]
        rows[0].candidates_perf["A"].refusals = 2
        rows[1].candidates_perf["A"].refusals = 1
        self.assertEqual(pool_by_candidate(self.candidates, rows)["A"].refusals, 3)


class TestApplyGenEvent(unittest.TestCase):
    """The one place a gen event's measurements become a CandidatePerformance."""

    def test_appends_all_three_fields(self):
        perf = CandidatePerformance()
        apply_gen_event(perf, {"tokens": 10, "reasoning_tokens": 5, "elapsed": 1.5})
        self.assertEqual(perf.tokens, [10])
        self.assertEqual(perf.reasoning_tokens, [5])
        self.assertEqual(perf.times, [1.5])

    def test_missing_fields_fall_back_like_a_log_written_before_they_existed(self):
        perf = CandidatePerformance()
        apply_gen_event(perf, {})
        self.assertEqual(perf.tokens, [0])
        self.assertEqual(perf.reasoning_tokens, [0])
        self.assertEqual(perf.times, [-1.0])

    def test_two_events_append_in_order(self):
        perf = CandidatePerformance()
        apply_gen_event(perf, {"tokens": 1, "elapsed": 0.1})
        apply_gen_event(perf, {"tokens": 2, "elapsed": 0.2})
        self.assertEqual(perf.tokens, [1, 2])
        self.assertEqual(perf.times, [0.1, 0.2])

    def test_counts_each_way_of_not_answering_once(self):
        perf = CandidatePerformance()
        for event in (
            {"output": GEN_TIMEOUT_TEXT}, {"output": GEN_UNSUPPORTED_TEXT},
            {"output": GEN_ERROR_TEXT, "error": "429"}, {"output": "fine"}, {"output": ""},
            {"output": "half an ans", "finish_reason": "length"},
            {"output": "", "finish_reason": "length"}, {"output": "x", "finish_reason": "stop"},
            {"output": GEN_ERROR_TEXT, "error": "Token repeat limit reached"},
            {"output": "", "refused": True, "error": "declined"},
        ):
            apply_gen_event(perf, event)
        self.assertEqual({c: getattr(perf, c) for c in OUTCOME_COUNTERS},
                         {"refusals": 1, "timeouts": 1, "malfunctions": 1, "unanswered": 2, "truncated": 2})

    def test_counts_only_refused_events(self):
        perf = CandidatePerformance()
        apply_gen_event(perf, {"tokens": 1, "elapsed": 0.1, "refused": True})
        apply_gen_event(perf, {"tokens": 2, "elapsed": 0.2})
        self.assertEqual(perf.refusals, 1)
        self.assertEqual(len(perf.tokens), 2)


class TestApplyEvalEvent(unittest.TestCase):
    """The one place an eval event's scores become a CandidatePerformance.

    Deliberately does not touch best/worst: see
    analysis.attach_best_and_worst, the single place that's decided now.
    """

    def test_appends_both_scores(self):
        perf = CandidatePerformance()
        apply_eval_event(perf, {"score": 8, "global_score": 6})
        self.assertEqual(perf.scores, [8])
        self.assertEqual(perf.global_scores, [6])

    def test_missing_fields_default_to_not_measured(self):
        perf = CandidatePerformance()
        apply_eval_event(perf, {})
        self.assertEqual(perf.scores, [-1])
        self.assertEqual(perf.global_scores, [-1])

    def test_does_not_touch_best_fields(self):
        perf = CandidatePerformance()
        apply_eval_event(perf, {"score": 9, "global_score": 9})
        self.assertEqual(perf.best.output, "")
        self.assertEqual(perf.best.reason, "")


class TestGenerationOutcome(unittest.TestCase):
    """Replaces the pending_evals dict; only the fields evaluator.py reads."""

    def test_round_trips_the_seven_live_fields(self):
        test_result = TestCaseResult(test_id="t1", prompt="p", criteria="c")
        perf = CandidatePerformance()
        outcome = GenerationOutcome(
            cand_id="A", cand_model="m", test_result=test_result, cand_perf=perf,
            output="hi", rep=0, repetitions=1,
        )
        self.assertEqual(outcome.cand_id, "A")
        self.assertIs(outcome.test_result, test_result)
        self.assertIs(outcome.cand_perf, perf)
        self.assertEqual(outcome.output, "hi")


class TestConfigWriters(unittest.TestCase):
    """The four save() writers: atomic, LF-only, byte-faithful.

    These files are versioned and written by hand, so a save must not rewrite
    lines nobody edited.
    """

    def setUp(self):
        self.project_dir = tempfile.mkdtemp(prefix="prompttestenv_test_")
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)

    def _raw(self, name):
        return (Path(self.project_dir) / name).read_bytes()

    def test_each_writer_round_trips_through_its_loader(self):
        Candidate.save_all(self.project_dir, [
            {"name": "A", "provider": "ollama", "model": "m", "temperature": 0.3},
        ])
        TestCase.save_all(self.project_dir, [
            {"id": "t1", "prompt": "p", "criteria": "c", "judge_type": "assert"},
        ])
        JudgeConfig.save(self.project_dir, {"repetitions": 3, "test_judge": {"model": "j"}})
        GlobalCriteria.save(self.project_dir, {"mode": "similarity", "similarity_criteria": "x"})

        cands = Candidate.load_all(self.project_dir)
        self.assertEqual([c.name for c in cands], ["A"])
        self.assertEqual(cands[0].temperature, 0.3)

        tests = TestCase.load_all(self.project_dir)
        self.assertEqual(tests[0].judge_type, "assert")

        jc = JudgeConfig.load(self.project_dir)
        self.assertEqual(jc.repetitions, 3)
        self.assertEqual(jc.test_judge.model, "j")

        gc = GlobalCriteria.load(self.project_dir)
        self.assertEqual((gc.mode, gc.similarity_criteria), ("similarity", "x"))

    def test_defaults_to_lf_even_on_windows(self):
        """Left to the platform, Python would write CRLF and change every byte."""
        TestCase.save_all(self.project_dir, [{"id": "t1", "prompt": "p", "criteria": "c"}])
        self.assertNotIn(b"\r\n", self._raw("test_cases.json"))

    def test_crlf_is_reproduced_when_asked(self):
        """A checkout made with git's core.autocrlf really does hold CRLF, and
        writing LF there would rewrite every line."""
        TestCase.save_all(
            self.project_dir, [{"id": "t1", "prompt": "p", "criteria": "c"}], newline="\r\n",
        )
        raw = self._raw("test_cases.json")
        self.assertIn(b"\r\n", raw)
        # No bare LF survives: every newline is part of a CRLF pair.
        self.assertNotIn(b"\n", raw.replace(b"\r\n", b""))

    def test_trailing_newline_is_controllable_in_both_directions(self):
        Candidate.save_all(self.project_dir, [], trailing_newline=True)
        self.assertTrue(self._raw("candidates.json").endswith(b"\n"))
        Candidate.save_all(self.project_dir, [], trailing_newline=False)
        self.assertFalse(self._raw("candidates.json").endswith(b"\n"))

    def test_uses_indent_four_and_does_not_escape_non_ascii(self):
        GlobalCriteria.save(self.project_dir, {"mode": "llm-judge", "llm_judge_criteria": "però"})
        text = self._raw("global_criteria.json").decode("utf-8")
        self.assertIn('\n    "mode"', text)
        self.assertIn("però", text)
        self.assertNotIn("\\u", text)

    def test_leaves_no_temp_file_behind(self):
        Candidate.save_all(self.project_dir, [{"name": "A"}])
        leftovers = [p for p in os.listdir(self.project_dir) if p.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    def test_failed_serialization_leaves_the_original_intact_and_no_temp(self):
        Candidate.save_all(self.project_dir, [{"name": "original"}])
        before = self._raw("candidates.json")

        class Unserialisable:
            pass

        with self.assertRaises(TypeError):
            Candidate.save_all(self.project_dir, [{"name": Unserialisable()}])

        self.assertEqual(self._raw("candidates.json"), before)
        self.assertEqual([p for p in os.listdir(self.project_dir) if p.endswith(".tmp")], [])

    def test_a_no_op_rewrite_is_byte_identical(self):
        """The invariant the editor depends on: same data in, same bytes out."""
        data = [{"name": "A", "provider": "google", "model": "m"}]
        Candidate.save_all(self.project_dir, data)
        first = self._raw("candidates.json")
        Candidate.save_all(self.project_dir, json.loads(first))
        self.assertEqual(self._raw("candidates.json"), first)


class TestIsIncompleteVerdict(unittest.TestCase):
    def _grouped(self, group="text", final="text"):
        return json.dumps({
            "is_grouped": True, "groups": [{"group_name": "G", "verdict": group}],
            "global_verdict": final,
        })

    def test_any_empty_part_counts(self):
        for text in ("", "  \n", self._grouped(final=""), self._grouped(group=" ")):
            with self.subTest(text=text):
                self.assertTrue(is_incomplete_verdict(text))

    def test_whole_verdicts(self):
        for text in ("Plain.", self._grouped()):
            with self.subTest(text=text):
                self.assertFalse(is_incomplete_verdict(text))


if __name__ == "__main__":
    unittest.main()


class TestProjectName(unittest.TestCase):
    """A trailing separator is what shell completion produces on Windows."""

    def test_a_trailing_separator_does_not_empty_the_name(self):
        for value in ("Projects/MyBench", "Projects/MyBench/",
                      "Projects\\MyBench", "Projects\\MyBench\\"):
            with self.subTest(value):
                self.assertEqual(project_name(value), "MyBench")

    def test_a_bare_name_is_returned_unchanged(self):
        self.assertEqual(project_name("MyBench"), "MyBench")

