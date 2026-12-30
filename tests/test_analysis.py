"""Tests for the reasoning-analysis phase, mainly its scope selection.

The scope decides how many judge calls a run buys: "all" analyses every
repetition, "best" and "worst" one per candidate x test, "best+worst" both, the
repetitions the report draws anyway.
"""
import unittest
from unittest.mock import patch

from prompttestenv.analysis import (
    attach_best_and_worst,
    attach_reasoning,
    keys_to_analyze,
    run_analysis_phase,
)
from prompttestenv.models import (
    REASONING_SCOPE_ALL,
    REASONING_SCOPE_BEST,
    REASONING_SCOPE_BEST_WORST,
    REASONING_SCOPE_NONE,
    REASONING_SCOPE_WORST,
    REASONING_SCOPES,
    CandidatePerformance,
    JudgeConfig,
    ReasoningStats,
    TestCaseResult,
)
from prompttestenv.progress import GEN_ERROR_TEXT, GEN_TIMEOUT_TEXT, ProgressState


def _state(gen: dict, evals: dict = None, reasoning: dict = None) -> ProgressState:
    """Build a ProgressState holding just the event indexes the phase reads."""
    return ProgressState(
        gen_events=gen,
        eval_events=evals or {},
        reasoning_events=reasoning or {},
    )


def _gen(**overrides) -> dict:
    event = {"reasoning_text": "A thought. Another thought.", "output": "answer"}
    event.update(overrides)
    return event


class TestKeysToAnalyze(unittest.TestCase):
    """Which traces a given scope spends judge calls on."""

    def setUp(self):
        # Two repetitions of one test, plus a second test, for one candidate.
        self.gen = {
            ("Alpha", "t1", 0): _gen(),
            ("Alpha", "t1", 1): _gen(),
            ("Alpha", "t2", 0): _gen(),
        }
        self.evals = {
            ("Alpha", "t1", 0): {"score": 4},
            ("Alpha", "t1", 1): {"score": 9},
            ("Alpha", "t2", 0): {"score": 7},
        }

    def test_all_scope_covers_every_repetition(self):
        keys = keys_to_analyze(_state(self.gen, self.evals), REASONING_SCOPE_ALL, False)
        self.assertEqual(
            keys, [("Alpha", "t1", 0), ("Alpha", "t1", 1), ("Alpha", "t2", 0)]
        )

    def test_best_scope_keeps_one_repetition_per_test(self):
        keys = keys_to_analyze(_state(self.gen, self.evals), REASONING_SCOPE_BEST, False)
        self.assertEqual(keys, [("Alpha", "t1", 1), ("Alpha", "t2", 0)])

    def test_worst_scope_takes_the_lowest_scoring_repetition(self):
        """t2 has a single repetition, which is its worst as well as its best."""
        keys = keys_to_analyze(_state(self.gen, self.evals), REASONING_SCOPE_WORST, False)
        self.assertEqual(keys, [("Alpha", "t1", 0), ("Alpha", "t2", 0)])

    def test_best_and_worst_scope_never_lists_a_trace_twice(self):
        keys = keys_to_analyze(_state(self.gen, self.evals), REASONING_SCOPE_BEST_WORST, False)
        self.assertEqual(
            keys, [("Alpha", "t1", 0), ("Alpha", "t1", 1), ("Alpha", "t2", 0)]
        )

    def test_a_tie_costs_a_single_analysis_under_best_and_worst(self):
        evals = {k: {"score": 8} for k in self.gen}
        keys = keys_to_analyze(_state(self.gen, evals), REASONING_SCOPE_BEST_WORST, False)
        self.assertEqual(keys, [("Alpha", "t1", 0), ("Alpha", "t2", 0)])

    def test_none_scope_selects_nothing(self):
        self.assertEqual(
            keys_to_analyze(_state(self.gen, self.evals), REASONING_SCOPE_NONE, True), []
        )

    def test_best_scope_is_what_makes_it_cheaper(self):
        """The whole point: cost drops by the repetition count, not by a constant."""
        state = _state(self.gen, self.evals)
        self.assertLess(
            len(keys_to_analyze(state, REASONING_SCOPE_BEST, False)),
            len(keys_to_analyze(state, REASONING_SCOPE_ALL, False)),
        )

    def test_best_scope_falls_back_to_the_earliest_repetition_without_evals(self):
        """A run analysed before evaluation must still pick deterministically."""
        keys = keys_to_analyze(_state(self.gen), REASONING_SCOPE_BEST, False)
        self.assertEqual(keys, [("Alpha", "t1", 0), ("Alpha", "t2", 0)])

    def test_best_scope_breaks_ties_on_the_earliest_repetition(self):
        evals = {k: {"score": 8} for k in self.gen}
        keys = keys_to_analyze(_state(self.gen, evals), REASONING_SCOPE_BEST, False)
        self.assertEqual(keys, [("Alpha", "t1", 0), ("Alpha", "t2", 0)])

    def test_traces_that_are_empty_or_absent_are_never_analyzed(self):
        gen = {
            ("Alpha", "t1", 0): _gen(reasoning_text=""),
            ("Alpha", "t1", 1): _gen(reasoning_text="   \n "),
            ("Alpha", "t1", 2): _gen(),
        }
        del gen[("Alpha", "t1", 2)]["reasoning_text"]
        gen[("Alpha", "t1", 2)]["reasoning_text"] = None
        gen[("Alpha", "t2", 0)] = _gen()
        for scope in (REASONING_SCOPE_ALL, REASONING_SCOPE_BEST):
            with self.subTest(scope=scope):
                self.assertEqual(
                    keys_to_analyze(_state(gen), scope, False), [("Alpha", "t2", 0)]
                )

    def test_existing_analyses_are_skipped_unless_forced(self):
        state = _state(self.gen, self.evals, {("Alpha", "t1", 1): {"type": "reasoning"}})
        self.assertEqual(
            keys_to_analyze(state, REASONING_SCOPE_BEST, False), [("Alpha", "t2", 0)]
        )
        self.assertEqual(
            keys_to_analyze(state, REASONING_SCOPE_BEST, True),
            [("Alpha", "t1", 1), ("Alpha", "t2", 0)],
        )

    def test_force_keys_reanalyzes_just_those_keys(self):
        """A regenerated trace invalidates its analysis: the unit offsets
        would otherwise resolve into text that no longer exists."""
        state = _state(
            self.gen, self.evals,
            {("Alpha", "t1", 1): {"type": "reasoning"}, ("Alpha", "t2", 0): {"type": "reasoning"}},
        )
        self.assertEqual(keys_to_analyze(state, REASONING_SCOPE_BEST, False), [])
        self.assertEqual(
            keys_to_analyze(
                state, REASONING_SCOPE_BEST, False, frozenset({("Alpha", "t1", 1)})
            ),
            [("Alpha", "t1", 1)],
        )


class TestScopeIsResumable(unittest.TestCase):
    """Changing scope must never discard analyses already paid for."""

    def setUp(self):
        self.gen = {
            ("Alpha", "t1", 0): _gen(),
            ("Alpha", "t1", 1): _gen(),
        }
        self.evals = {("Alpha", "t1", 0): {"score": 3}, ("Alpha", "t1", 1): {"score": 9}}
        self.judge_config = JudgeConfig()
        self.judge_config.evaluation_delay_seconds = 0.0
        self.results = [TestCaseResult(test_id="t1", prompt="p", criteria="c")]

    def test_narrowing_to_best_keeps_the_wider_analyses_already_stored(self):
        stored = {
            ("Alpha", "t1", 0): {"type": "reasoning"},
            ("Alpha", "t1", 1): {"type": "reasoning"},
        }
        self.judge_config.reasoning_analysis = REASONING_SCOPE_BEST
        with patch("prompttestenv.analysis.analyze_reasoning") as mock_analyze:
            analyzed = run_analysis_phase(
                self.results, self.judge_config, "proj", _state(self.gen, self.evals, stored)
            )
        mock_analyze.assert_not_called()
        self.assertEqual(set(analyzed), set(stored))

    def test_widening_to_all_analyzes_only_the_missing_repetition(self):
        stored = {("Alpha", "t1", 1): {"type": "reasoning"}}
        self.judge_config.reasoning_analysis = REASONING_SCOPE_ALL
        with patch("prompttestenv.analysis.analyze_reasoning") as mock_analyze, \
                patch("prompttestenv.analysis.append_event"):
            mock_analyze.return_value = ReasoningStats()
            run_analysis_phase(
                self.results, self.judge_config, "proj", _state(self.gen, self.evals, stored)
            )
        self.assertEqual(mock_analyze.call_count, 1)

    def test_each_trace_gets_its_own_candidates_system_prompt(self):
        self.judge_config.reasoning_analysis = REASONING_SCOPE_ALL
        gen = {("Alpha", "t1", 0): _gen(), ("Beta", "t1", 0): _gen()}
        with patch("prompttestenv.analysis.analyze_reasoning") as mock_analyze, \
                patch("prompttestenv.analysis.append_event"):
            mock_analyze.return_value = ReasoningStats()
            run_analysis_phase(
                self.results, self.judge_config, "proj", _state(gen, {}, {}),
                system_prompts={"Alpha": "Be brief."},
            )
        self.assertEqual(
            [c.kwargs["system_prompt"] for c in mock_analyze.call_args_list], ["Be brief.", ""]
        )


class TestAttachReasoningAgreesWithTheScope(unittest.TestCase):
    """The trace on screen must be the one the analysis phase chose to measure."""

    def test_best_repetition_is_the_same_one_both_places(self):
        gen = {
            ("Alpha", "t1", 0): _gen(reasoning_text="losing trace"),
            ("Alpha", "t1", 1): _gen(reasoning_text="winning trace"),
        }
        evals = {("Alpha", "t1", 0): {"score": 2}, ("Alpha", "t1", 1): {"score": 9}}
        chosen = keys_to_analyze(_state(gen, evals), REASONING_SCOPE_BEST, False)
        self.assertEqual(chosen, [("Alpha", "t1", 1)])

        row = TestCaseResult(test_id="t1", prompt="p", criteria="c")
        row.candidates_perf["Alpha"] = CandidatePerformance()
        reasoning = {key: {"type": "reasoning"} for key in chosen}
        # Both runner.py call sites run attach_best_and_worst right before
        # attach_reasoning; exercising the real sequence here, not just
        # attach_reasoning alone, is what would have caught the two
        # disagreeing before this test was written to assume they wouldn't.
        attach_best_and_worst([row], evals, gen)
        attach_reasoning([row], reasoning, evals, gen, REASONING_SCOPE_BEST)

        perf = row.candidates_perf["Alpha"]
        self.assertEqual(perf.best.output, "answer")
        self.assertEqual(perf.best.reasoning_text, "winning trace")
        self.assertIsNotNone(perf.best.reasoning_analysis)

    def test_no_trace_shown_when_the_actual_winner_has_none(self):
        """The bug this fixes: a winner with no trace used to borrow one.

        Rep 1 wins on score but has no reasoning trace at all. Before the
        fix, attach_reasoning restricted its own _best_key search to traced
        keys and picked rep 0's trace instead — showing it next to rep 1's
        response, a trace that belongs to a different, losing repetition.
        """
        gen = {
            ("Alpha", "t1", 0): _gen(output="loser", reasoning_text="a trace that exists"),
            ("Alpha", "t1", 1): _gen(output="winner", reasoning_text=""),
        }
        evals = {("Alpha", "t1", 0): {"score": 2}, ("Alpha", "t1", 1): {"score": 9}}
        row = TestCaseResult(test_id="t1", prompt="p", criteria="c")
        row.candidates_perf["Alpha"] = CandidatePerformance()
        reasoning = {("Alpha", "t1", 0): {"type": "reasoning"}}

        attach_best_and_worst([row], evals, gen)
        attach_reasoning([row], reasoning, evals, gen, REASONING_SCOPE_BEST)

        perf = row.candidates_perf["Alpha"]
        self.assertEqual(perf.best.output, "winner")
        self.assertEqual(perf.best.reasoning_text, "")
        self.assertIsNone(perf.best.reasoning_analysis)


class TestAttachBest(unittest.TestCase):
    """The single computation of "which repetition wins", response side."""

    def _row(self, test_id="t1"):
        row = TestCaseResult(test_id=test_id, prompt="p", criteria="c")
        row.candidates_perf["Alpha"] = CandidatePerformance()
        return row

    def test_picks_the_highest_scoring_repetition(self):
        gen = {
            ("Alpha", "t1", 0): _gen(output="mediocre"),
            ("Alpha", "t1", 1): _gen(output="great"),
        }
        evals = {
            ("Alpha", "t1", 0): {"score": 4, "reason": "meh", "g_reason": "meh"},
            ("Alpha", "t1", 1): {"score": 9, "reason": "excellent", "g_reason": "excellent"},
        }
        row = self._row()
        attach_best_and_worst([row], evals, gen)
        perf = row.candidates_perf["Alpha"]
        self.assertEqual(perf.best.output, "great")
        self.assertEqual(perf.best.reason, "excellent")

    def test_a_tie_goes_to_the_earliest_repetition(self):
        gen = {
            ("Alpha", "t1", 0): _gen(output="first"),
            ("Alpha", "t1", 1): _gen(output="second"),
        }
        evals = {k: {"score": 7, "reason": "ok", "g_reason": "ok"} for k in gen}
        row = self._row()
        attach_best_and_worst([row], evals, gen)
        self.assertEqual(row.candidates_perf["Alpha"].best.output, "first")

    def test_winner_without_reasoning_trace_still_wins_the_response(self):
        """The disagreement attach_reasoning used to hide: see that test too.

        attach_best_and_worst does not look at reasoning at all, so a repetition with
        no trace is exactly as eligible to win as one with a trace — the
        restriction belongs to attach_reasoning, applied on top afterwards.
        """
        gen = {
            ("Alpha", "t1", 0): _gen(output="untraced winner", reasoning_text=""),
            ("Alpha", "t1", 1): _gen(output="traced but worse"),
        }
        evals = {
            ("Alpha", "t1", 0): {"score": 9, "reason": "excellent", "g_reason": "excellent"},
            ("Alpha", "t1", 1): {"score": 3, "reason": "weak", "g_reason": "weak"},
        }
        row = self._row()
        attach_best_and_worst([row], evals, gen)
        self.assertEqual(row.candidates_perf["Alpha"].best.output, "untraced winner")

    def test_all_evaluations_failed_still_shows_the_earliest_repetitions_text(self):
        """The one deliberate behavior change: no more silent blank best response.

        Every score is -1 ("not measured"), so nothing is a real evaluated
        winner — but the response text is real, and the -1 rendered beside it
        already says the evaluation failed. Showing it removes a special case
        instead of adding one, and beats leaving the failure invisible.
        """
        gen = {
            ("Alpha", "t1", 0): _gen(output="first attempt"),
            ("Alpha", "t1", 1): _gen(output="second attempt"),
        }
        evals = {k: {"score": -1, "reason": "Error: judge down", "g_reason": "N/A"} for k in gen}
        row = self._row()
        attach_best_and_worst([row], evals, gen)
        perf = row.candidates_perf["Alpha"]
        self.assertEqual(perf.best.output, "first attempt")
        self.assertEqual(perf.best.reason, "Error: judge down")

    def test_a_candidate_with_no_generated_keys_is_left_untouched(self):
        row = self._row()
        attach_best_and_worst([row], {}, {})
        perf = row.candidates_perf["Alpha"]
        self.assertEqual(perf.best.output, "")

    def test_only_considers_keys_for_this_candidate_and_test(self):
        gen = {
            ("Alpha", "t1", 0): _gen(output="alpha t1"),
            ("Beta", "t1", 0): _gen(output="beta t1"),
            ("Alpha", "t2", 0): _gen(output="alpha t2"),
        }
        evals = {k: {"score": 5, "reason": "ok", "g_reason": "ok"} for k in gen}
        row = self._row("t1")
        row.candidates_perf["Beta"] = CandidatePerformance()
        attach_best_and_worst([row], evals, gen)
        self.assertEqual(row.candidates_perf["Alpha"].best.output, "alpha t1")
        self.assertEqual(row.candidates_perf["Beta"].best.output, "beta t1")


class TestAttachWorst(unittest.TestCase):
    """Which repetition is the worst one, and when there is none."""

    def _attach(self, *repetitions: tuple) -> CandidatePerformance:
        """Attach a group given as (score, output) or (score, output, trace) per repetition."""
        gen, evals = {}, {}
        for rep, (score, output, *trace) in enumerate(repetitions):
            key = ("Alpha", "t1", rep)
            gen[key] = {"output": output, "reasoning_text": trace[0] if trace else ""}
            evals[key] = {"score": score, "global_score": 5, "reason": f"r{rep}", "g_reason": "g"}
        row = TestCaseResult(test_id="t1", prompt="p", criteria="c")
        row.candidates_perf["Alpha"] = CandidatePerformance()
        attach_best_and_worst([row], evals, gen)
        return row.candidates_perf["Alpha"]

    def test_the_lowest_score_is_the_worst_with_everything_about_it(self):
        perf = self._attach((6, "mid"), (9, "great"), (2, "bad"))
        self.assertEqual((perf.best.rep, perf.best.score), (1, 9))
        worst = perf.worst
        self.assertEqual(
            (worst.rep, worst.score, worst.global_score, worst.output, worst.reason),
            (2, 2, 5, "bad", "r2"),
        )
        self.assertEqual(perf.worst_note, "")

    def test_a_tie_among_the_worst_goes_to_the_earliest(self):
        self.assertEqual(self._attach((9, "a"), (2, "b"), (2, "c")).worst.rep, 1)

    def test_timeouts_and_provider_errors_are_never_the_worst(self):
        perf = self._attach((9, "a"), (1, GEN_TIMEOUT_TEXT), (1, GEN_ERROR_TEXT), (5, "b"))
        self.assertEqual(perf.worst.output, "b")

    def test_not_even_when_nothing_else_is_left(self):
        perf = self._attach((9, "a"), (1, GEN_TIMEOUT_TEXT))
        self.assertIsNone(perf.worst)
        self.assertIn("timeouts or provider errors", perf.worst_note)

    def test_an_unmeasured_repetition_is_never_the_worst(self):
        self.assertEqual(self._attach((9, "a"), (-1, "unjudged"), (4, "b")).worst.output, "b")
        perf = self._attach((9, "a"), (-1, "unjudged"))
        self.assertIsNone(perf.worst)
        self.assertEqual(perf.worst_note, "")

    def test_an_empty_response_with_a_trace_is_a_response(self):
        """A model that ran out of context while thinking."""
        perf = self._attach((9, "a"), (3, "b"), (1, "", "long thinking"))
        self.assertEqual(perf.worst.rep, 2)
        self.assertTrue(perf.worst.is_empty)
        self.assertTrue(perf.worst.only_reasoning)

    def test_an_empty_response_without_a_trace_gives_way_to_any_other(self):
        self.assertEqual(self._attach((9, "a"), (3, "b"), (1, " \n")).worst.output, "b")

    def test_an_empty_response_without_a_trace_is_shown_when_it_is_the_only_lower_one(self):
        for repetitions in (((9, "a"), (1, "")), ((9, "a"), (9, "b"), (1, None))):
            with self.subTest(repetitions):
                perf = self._attach(*repetitions)
                self.assertEqual(perf.worst.score, 1)
                self.assertTrue(perf.worst.is_empty)
                self.assertFalse(perf.worst.only_reasoning)

    def test_equal_scores_have_no_worst_and_the_note_says_so(self):
        perf = self._attach((10, "a"), (10, "b"))
        self.assertIsNone(perf.worst)
        self.assertIn("same task score (10)", perf.worst_note)

    def test_a_single_repetition_has_no_worst_and_needs_no_note(self):
        perf = self._attach((7, "a"))
        self.assertIsNone(perf.worst)
        self.assertEqual(perf.worst_note, "")


class TestProfilesFollowTheScope(unittest.TestCase):
    """A profile averages what its label says, whatever else the log holds."""

    def setUp(self):
        self.gen = {("Alpha", t, r): _gen() for t in ("t1", "t2") for r in range(3)}
        self.evals = {k: {"score": 8} for k in self.gen}
        self.evals[("Alpha", "t1", 1)] = {"score": 9}
        self.evals[("Alpha", "t1", 2)] = {"score": 2}
        # Everything analysed, as an earlier "all" run leaves it.
        self.reasoning = {k: {"type": "reasoning", "key": k} for k in self.gen}

    def _profiles(self, scope: str) -> dict[str, list]:
        rows = [TestCaseResult(test_id=t, prompt="p", criteria="c") for t in ("t1", "t2")]
        for row in rows:
            row.candidates_perf["Alpha"] = CandidatePerformance()
        attach_best_and_worst(rows, self.evals, self.gen)
        attach_reasoning(rows, self.reasoning, self.evals, self.gen, scope)
        self.rows = rows
        merged: dict[str, list] = {}
        for row in rows:
            for label, analyses in row.candidates_perf["Alpha"].reasoning_profiles.items():
                merged.setdefault(label, []).extend(a["key"][1:] for a in analyses)
        return merged

    def test_each_scope_averages_its_own_repetitions(self):
        everything = [(t, r) for t in ("t1", "t2") for r in range(3)]
        best, worst = [("t1", 1), ("t2", 0)], [("t1", 2), ("t2", 0)]
        for scope, expected in (
            (REASONING_SCOPE_NONE, {}),
            (REASONING_SCOPE_BEST, {"best": best}),
            (REASONING_SCOPE_WORST, {"worst": worst}),
            (REASONING_SCOPE_BEST_WORST, {"best": best, "worst": worst}),
            (REASONING_SCOPE_ALL, {"all": everything}),
        ):
            with self.subTest(scope):
                self.assertEqual(self._profiles(scope), expected)

    def test_a_trace_already_analysed_is_shown_even_out_of_scope(self):
        self._profiles(REASONING_SCOPE_BEST)
        perf = self.rows[0].candidates_perf["Alpha"]
        self.assertIsNotNone(perf.best.reasoning_analysis)
        self.assertIsNotNone(perf.worst.reasoning_analysis)

    def test_a_missing_analysis_leaves_the_trace_out(self):
        del self.reasoning[("Alpha", "t1", 2)]
        self.assertEqual(self._profiles(REASONING_SCOPE_WORST), {"worst": [("t2", 0)]})
        worst = self.rows[0].candidates_perf["Alpha"].worst
        self.assertIsNone(worst.reasoning_analysis)
        self.assertEqual(worst.reasoning_text, "")


class TestReasoningEnabled(unittest.TestCase):
    """"none" is a truthy string: every gate has to go through the property."""

    def test_none_scope_is_disabled_despite_being_truthy(self):
        config = JudgeConfig(reasoning_analysis=REASONING_SCOPE_NONE)
        self.assertTrue(config.reasoning_analysis, "the string itself is truthy")
        self.assertFalse(config.reasoning_enabled)

    def test_every_other_scope_is_enabled(self):
        for scope in REASONING_SCOPES[1:]:
            with self.subTest(scope=scope):
                self.assertTrue(JudgeConfig(reasoning_analysis=scope).reasoning_enabled)


if __name__ == "__main__":
    unittest.main()
