from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from unittest.mock import patch

from prompttestenv.config import AppConfig, ReasoningDimension, ReasoningSchema
from prompttestenv.frontier_plot import BLUE, GREEN, RED, YELLOW, score_color
from prompttestenv.models import (
    FinalVerdictJudgeSettings,
    NOT_MEASURED,
    REASONING_SCOPE_ALL,
    REASONING_SCOPE_BEST,
    REASONING_SCOPE_BEST_WORST,
    REASONING_SCOPE_NONE,
    Candidate,
    CandidatePerformance,
    GlobalCriteria,
    JudgeConfig,
    ReasoningStats,
    ReasoningUnit,
    ShownRepetition,
    TestCaseResult,
)
from prompttestenv.reporting import (
    build_trace_segments,
    format_cost_per_point,
    format_thinking_value,
    generate_html_report,
    get_badge_class,
    md_to_html,
)


def _reasoning_app_config() -> AppConfig:
    """Minimal AppConfig carrying just what build_trace_segments reads."""
    return AppConfig(
        reasoning_schema=ReasoningSchema(
            intensity_scale=3,
            dimensions=[
                ReasoningDimension(name="framing", color="#111111", definition="frame"),
                ReasoningDimension(name="solving", color="#222222", definition="solve"),
                ReasoningDimension(name="presentation", color="#333333", definition="present"),
            ],
        ),
    )


class TestGetBadgeClass(unittest.TestCase):
    def test_top_score(self):
        self.assertEqual(get_badge_class(9.0), "top-score")
        self.assertEqual(get_badge_class(10), "top-score")

    def test_high_score(self):
        self.assertEqual(get_badge_class(8.0), "high-score")
        self.assertEqual(get_badge_class(8.99), "high-score")

    def test_mid_score(self):
        self.assertEqual(get_badge_class(6.0), "mid-score")
        self.assertEqual(get_badge_class(7.99), "mid-score")

    def test_low_score(self):
        self.assertEqual(get_badge_class(0), "low-score")
        self.assertEqual(get_badge_class(5.99), "low-score")

    def test_non_numeric_input_falls_back_to_low_score(self):
        # Documents the current bare-except behavior in get_badge_class():
        # any exception (including a bad cast here) yields "low-score".
        self.assertEqual(get_badge_class("not-a-number"), "low-score")
        self.assertEqual(get_badge_class(None), "low-score")

    def test_badges_and_frontier_colors_change_at_the_same_scores(self):
        expected = {"top-score": BLUE, "high-score": GREEN, "mid-score": YELLOW, "low-score": RED}
        for tenths in range(0, 101):
            score = tenths / 10
            self.assertEqual(score_color(score), expected[get_badge_class(score)], score)


class TestFormatThinkingValue(unittest.TestCase):
    def test_bool_true(self):
        self.assertEqual(format_thinking_value(True), "ON")

    def test_bool_false(self):
        self.assertEqual(format_thinking_value(False), "OFF")

    def test_none(self):
        self.assertEqual(format_thinking_value(None), "OFF")

    def test_string_variants(self):
        self.assertEqual(format_thinking_value("true"), "ON")
        self.assertEqual(format_thinking_value("ON"), "ON")
        self.assertEqual(format_thinking_value("false"), "OFF")
        self.assertEqual(format_thinking_value("off"), "OFF")
        self.assertEqual(format_thinking_value("none"), "OFF")
        self.assertEqual(format_thinking_value(""), "OFF")
        self.assertEqual(format_thinking_value("default"), "DEFAULT")

    def test_other_string_uppercased(self):
        self.assertEqual(format_thinking_value("budget"), "BUDGET")

    def test_other_type_stringified_and_uppercased(self):
        self.assertEqual(format_thinking_value(42), "42")


class TestMdToHtml(unittest.TestCase):
    def test_code_fence(self):
        self.assertIn("<pre><code>print(1)</code></pre>", md_to_html("```print(1)```"))

    def test_inline_code(self):
        self.assertIn("<code>x</code>", md_to_html("`x`"))

    def test_bullet_list(self):
        html = md_to_html("- one\n- two")
        self.assertIn("<ul>", html)
        self.assertIn("<li>one</li>", html)
        self.assertIn("<li>two</li>", html)

    def test_headers(self):
        self.assertIn("<h1>Title</h1>", md_to_html("# Title"))
        self.assertIn("<h3>Sub</h3>", md_to_html("### Sub"))

    def test_image(self):
        self.assertIn('<img src="x.png" alt="alt">', md_to_html("![alt](x.png)"))

    def test_link(self):
        self.assertIn('<a href="http://x">text</a>', md_to_html("[text](http://x)"))

    def test_bold(self):
        self.assertIn("<strong>b</strong>", md_to_html("**b**"))

    def test_italic(self):
        self.assertIn("<em>i</em>", md_to_html("*i*"))

    def test_table(self):
        html = md_to_html("| A | B |\n|---|---|\n| 1 | 2 |")
        self.assertIn("<table", html)
        self.assertIn("<th>A</th>", html)
        self.assertIn("<td>1</td>", html)

    def test_html_special_chars_are_escaped(self):
        self.assertIn("&lt;script&gt;", md_to_html("<script>"))

    def test_markers_inside_words_code_and_links_are_text(self):
        for source in ("qwen_3_32b and llama_4_8b", "a*b*c", "2 * 3 * 4"):
            with self.subTest(source=source):
                self.assertEqual(md_to_html(source), source)
        self.assertEqual(md_to_html("`a *b* _c_`"), "<code>a *b* _c_</code>")
        self.assertEqual(md_to_html("[the *page*](http://x/_a_/b)"),
                         '<a href="http://x/_a_/b">the <em>page</em></a>')
        self.assertNotIn("\x00", md_to_html("![`x`](y.png)"))

    def test_an_indented_table_keeps_its_columns_aligned(self):
        html = md_to_html("  | A | B |\n  |---|---|\n  | qwen_3_b | |\n  | 1 | 2 |")
        self.assertIn("<th>A</th><th>B</th></tr>", html)
        self.assertIn("<tr><td>qwen_3_b</td><td></td></tr><tr><td>1</td><td>2</td></tr>", html)


class TestGenerateHtmlReport(unittest.TestCase):
    def setUp(self):
        self.project_dir = tempfile.mkdtemp(prefix="prompttestenv_test_")
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)
        self.candidates = [Candidate(name="Baseline", provider="google", model="gemini")]
        result = TestCaseResult(test_id="t1", prompt="p", criteria="c")
        perf = CandidatePerformance()
        perf.scores.append(9.0)
        perf.times.append(1.2)
        perf.tokens.append(50)
        perf.best.output = "hello"
        perf.best.reason = "good"
        result.candidates_perf["Baseline"] = perf
        self.results = [result]
        self.judge_config = JudgeConfig()
        self.global_criteria = GlobalCriteria(mode="none")

    def test_writes_html_file_under_report_dir(self):
        html_file = generate_html_report(
            self.project_dir, self.results, self.candidates, "Plain verdict text.",
            self.global_criteria, self.judge_config, filename="test.html",
        )
        self.assertTrue(Path(html_file).exists())
        content = Path(html_file).read_text(encoding="utf-8")
        self.assertIn("Baseline", content)
        # score 9.0 -> get_badge_class() renders "top-score" as the badge's CSS class
        self.assertIn('class="score-val top-score"', content)

    def _page(self, name):
        return Path(generate_html_report(
            self.project_dir, self.results, self.candidates, None,
            self.global_criteria, self.judge_config, filename=name,
        )).read_text(encoding="utf-8")

    def test_an_unmeasured_time_or_token_count_is_not_a_zero(self):
        perf = self.results[0].candidates_perf["Baseline"]
        perf.times, perf.tokens, perf.reasoning_tokens = [-1.0], [-1], [-1]
        page = self._page("unmeasured.html").split("<body>")[1]
        self.assertIn("N/A", page)
        self.assertNotIn("0.00s", page)

    def test_a_candidate_without_data_is_not_a_zero(self):
        self.candidates.append(Candidate(name="Idle", provider="google", model="g"))
        page = self._page("idle.html").split("<body>")[1]
        self.assertNotIn(">0.00<", page)
        self.assertNotIn("low-score", page)
        self.assertIn("No response recorded.", page)

    def test_a_broken_unicode_character_does_not_block_the_report(self):
        self.results[0].candidates_perf["Baseline"].best.output = "half \ud83d emoji"
        self.assertIn("half ? emoji", self._page("surrogate.html"))

    def test_every_attachment_gets_its_own_link(self):
        self.results[0].files_used = ["test_files/a.txt", "test_files/b.md"]
        html_file = generate_html_report(
            self.project_dir, self.results, self.candidates, "Plain verdict text.",
            self.global_criteria, self.judge_config, filename="attachments.html",
        )
        content = Path(html_file).read_text(encoding="utf-8")
        self.assertIn('href="../test_files/a.txt"', content)
        self.assertIn('href="../test_files/b.md"', content)

    def test_no_attachment_renders_no_link(self):
        html_file = generate_html_report(
            self.project_dir, self.results, self.candidates, "Plain verdict text.",
            self.global_criteria, self.judge_config, filename="none.html",
        )
        # .file-badge is a stylesheet rule, always present — the link is not.
        self.assertNotIn('<span class="file-badge">', Path(html_file).read_text(encoding="utf-8"))

    def test_the_test_judge_is_named_only_when_something_uses_it(self):
        for judge_type, mode, named in (
            ("llm-judge", "none", True), ("assert", "llm-judge", True), ("assert", "none", False),
        ):
            with self.subTest(judge_type, mode=mode):
                self.results[0].judge_type = judge_type
                html_file = generate_html_report(
                    self.project_dir, self.results, self.candidates, "Plain verdict text.",
                    GlobalCriteria(mode=mode), self.judge_config, filename="judge.html",
                )
                page = Path(html_file).read_text(encoding="utf-8")
                self.assertEqual("Test Judge Configuration" in page, named)

    def test_grouped_json_verdict_renders_details_blocks(self):
        grouped_verdict = json.dumps({
            "is_grouped": True,
            "groups": [{"group_name": "G1", "verdict": "Group verdict text"}],
            "global_verdict": "Overall verdict text",
        })
        html_file = generate_html_report(
            self.project_dir, self.results, self.candidates, grouped_verdict,
            self.global_criteria, self.judge_config, filename="grouped.html",
        )
        content = Path(html_file).read_text(encoding="utf-8")
        self.assertIn("Verdict for Group: G1", content)
        self.assertIn("Global Verdict", content)
        self.assertIn("Overall verdict text", content)



class TestBuildTraceSegments(unittest.TestCase):
    """A unit's -1.0 ('not measured') intensity must never render as a scored 0.

    See reasoning.analyze_reasoning: a dimension whose judge call failed for
    the whole trace propagates -1.0 to every unit's intensity on it (§1.14),
    not the ReasoningUnit dataclass default of 0.0. These tests are the render
    side of that fix, and the first direct test of this function at all.
    """

    def setUp(self):
        patcher = patch("prompttestenv.reporting.get_app_config", return_value=_reasoning_app_config())
        patcher.start()
        self.addCleanup(patcher.stop)

    def _shown(self, unit: ReasoningUnit) -> ShownRepetition:
        return ShownRepetition(
            reasoning_text="0123456789", reasoning_analysis=ReasoningStats(units=[unit]),
        )

    def test_measured_dimension_is_tinted(self):
        unit = ReasoningUnit(start=0, end=10, framing=3.0, solving=0.0, presentation=0.0)
        segments = build_trace_segments(self._shown(unit))
        self.assertEqual(len(segments), 1)
        self.assertNotEqual(segments[0]["background"], "transparent")

    def test_unmeasured_dimension_never_wins_as_the_dominant_one(self):
        """framing is -1.0 (not measured), solving/presentation are a real 0.0.

        Naively picking max() by raw intensity would pick framing (-1.0 sorts
        above nothing else here only if the others were also negative; the
        real risk this guards is a future regression where the -1 sentinel is
        summed or compared without the sentinel check). The tooltip is where
        the sentinel must show up explicitly instead of a misleading -1.0/3.
        """
        unit = ReasoningUnit(start=0, end=10, framing=-1.0, solving=0.0, presentation=0.0)
        segments = build_trace_segments(self._shown(unit))
        title = segments[0]["title"]
        self.assertIn(f"framing: {NOT_MEASURED}", title)
        self.assertIn("solving: 0.0/3", title)

    def test_fully_unmeasured_unit_renders_with_no_colour(self):
        unit = ReasoningUnit(start=0, end=10, framing=-1.0, solving=-1.0, presentation=-1.0)
        segments = build_trace_segments(self._shown(unit))
        self.assertEqual(segments[0]["background"], "transparent")
        self.assertIn(f"framing: {NOT_MEASURED}", segments[0]["title"])


class TestFormatCostPerPoint(unittest.TestCase):
    def test_rounds_to_a_whole_number(self):
        self.assertEqual(format_cost_per_point(25.4), "25")

    def test_sentinel_renders_as_not_available(self):
        self.assertEqual(format_cost_per_point(-1.0), "N/A")

    def test_zero_is_a_real_value_not_a_sentinel(self):
        self.assertEqual(format_cost_per_point(0.0), "0")


class TestReportStatsSurviveTheTemplate(unittest.TestCase):
    """A stale key in report_template.html must not pass silently.

    Whether Jinja raises or renders nothing depends on how the value is used:
    a formatted figure blows up, a bare interpolation quietly renders empty.
    Only the second case is silent, and it is the one a "the file was written"
    assertion would miss, so these check the figures themselves.
    """

    def setUp(self):
        self.project_dir = tempfile.mkdtemp(prefix="prompttestenv_test_")
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)
        self.candidates = [Candidate(name="Baseline", provider="google", model="gemini")]
        row = TestCaseResult(test_id="t1", prompt="p", criteria="c")
        perf = CandidatePerformance()
        perf.scores.append(8.0)
        perf.global_scores.append(6.0)
        perf.times.append(1.25)
        perf.tokens.append(150)
        perf.reasoning_tokens.append(200)
        perf.best.output = "hello"
        perf.best.reason = "good"
        row.candidates_perf["Baseline"] = perf
        self.results = [row]
        self.judge_config = JudgeConfig()
        self.global_criteria = GlobalCriteria(mode="none")

    def _render(self) -> str:
        html_file = generate_html_report(
            self.project_dir, self.results, self.candidates, "Plain verdict text.",
            self.global_criteria, self.judge_config, filename="stats.html",
        )
        return Path(html_file).read_text(encoding="utf-8")

    def test_every_pooled_figure_reaches_the_html(self):
        content = self._render()
        for figure in ("8.00", "6.00", "1.25", "150", "200"):
            self.assertIn(figure, content, f"{figure} did not survive the template")

    def test_the_final_verdicts_own_judge_is_shown_only_when_used(self):
        self.judge_config.global_verdict_judge = FinalVerdictJudgeSettings("google", "big-model")
        self.assertNotIn("big-model", self._render())
        self.judge_config.group_verdicts = True
        self.assertIn("big-model", self._render())

    def _set_worst(self, **fields) -> None:
        self.results[0].candidates_perf["Baseline"].worst = ShownRepetition(
            rep=3, score=2, global_score=6, **fields
        )

    def test_both_repetitions_are_shown_with_their_own_scores(self):
        self.results[0].candidates_perf["Baseline"].best.rep = 0
        self.results[0].candidates_perf["Baseline"].best.score = 9
        self._set_worst(output="a poor answer", reason="wrong total")
        self.global_criteria = GlobalCriteria(mode="llm-judge")
        content = self._render()
        self.assertIn("<strong>Best response</strong> (rep 1, task 9, global N/A)", content)
        self.assertIn("<strong>Worst response</strong> (rep 4, task 2, global 6)", content)
        self.assertIn("a poor answer", content)
        self.assertIn("wrong total", content)

    def test_without_a_worst_the_note_says_why(self):
        self.results[0].candidates_perf["Baseline"].worst_note = "No worst response: a reason."
        content = self._render()
        self.assertNotIn("<strong>Worst response</strong>", content)
        self.assertIn("No worst response: a reason.", content)

    def test_an_empty_response_is_declared(self):
        self._set_worst(output=" ")
        self.assertIn("Empty response.", self._render())
        self._set_worst(output="", only_reasoning=True)
        self.assertIn("Empty response: the model returned only its reasoning.", self._render())

    def test_each_repetition_draws_its_own_trace(self):
        self.judge_config.reasoning_analysis = REASONING_SCOPE_BEST_WORST
        best = self.results[0].candidates_perf["Baseline"].best
        best.reasoning_text = "winning thought"
        self._set_worst(output="x", reasoning_text="losing thought")
        for shown in (best, self.results[0].candidates_perf["Baseline"].worst):
            shown.reasoning_analysis = ReasoningStats(units=[ReasoningUnit(start=0, end=7)])
        content = self._render()
        self.assertLess(content.index(">winning</span>"), content.index(">losing </span>"))

    def test_two_profiles_are_titled_and_one_is_not(self):
        profiles = self.results[0].candidates_perf["Baseline"].reasoning_profiles
        profiles["best"] = [ReasoningStats(density=1.5).to_dict()]
        self.judge_config.reasoning_analysis = REASONING_SCOPE_BEST
        self.assertNotIn("Reasoning in the", self._render())
        profiles["worst"] = [ReasoningStats(density=0.5).to_dict()]
        self.judge_config.reasoning_analysis = REASONING_SCOPE_BEST_WORST
        content = self._render()
        self.assertIn("Reasoning in the best repetitions", content)
        self.assertIn("Reasoning in the worst repetitions", content)

    def test_combined_average_reaches_the_header_badge(self):
        self.assertIn("7.0", self._render())

    def test_cost_per_point_is_shown_when_analysis_is_enabled(self):
        self.judge_config.reasoning_analysis = REASONING_SCOPE_ALL
        self.results[0].candidates_perf["Baseline"].reasoning_profiles.setdefault("all", []).append(
            ReasoningStats(density=1.5).to_dict()
        )
        content = self._render()
        self.assertIn("lower is cheaper", content)
        self.assertIn("25/point", content, "200 thinking tokens at a score of 8 is 25 per point")

    def test_cost_per_point_is_shown_with_the_analysis_switched_off(self):
        """It needs thinking tokens, not the analysis phase.

        PaperReviewer runs with reasoning_analysis "none" and still bills over a
        thousand thinking tokens per generation; the figure used to reach the
        verdict judge but not the project's own report.
        """
        self.judge_config.reasoning_analysis = REASONING_SCOPE_NONE
        content = self._render()
        self.assertIn("25/point", content)

    def test_per_test_case_row_carries_its_own_mean_of_ratios_cost(self):
        """Distinct from the pooled STATS-row figure, and shown regardless of analysis.

        Two repetitions with the same tokens but very different scores: the
        pooled ratio-of-means (STATS row, Think/point) and the per-test-case
        mean-of-ratios (this row's own Cost figure) must diverge and both be
        visible in the same render, proving neither line is silently reusing
        the other's number.
        """
        self.judge_config.reasoning_analysis = REASONING_SCOPE_NONE
        perf = self.results[0].candidates_perf["Baseline"]
        perf.reasoning_tokens.clear()
        perf.scores.clear()
        perf.reasoning_tokens.extend([300, 300])
        perf.scores.extend([10.0, 1.0])
        content = self._render()
        self.assertIn("55/point", content, "STATS row: ratio of the pooled means (300/5.5, rounded)")
        self.assertIn("165.0", content, "per-test-case row: mean of each repetition's own ratio")

    def test_cost_per_point_is_omitted_without_thinking_tokens(self):
        self.results[0].candidates_perf["Baseline"].reasoning_tokens.clear()
        self.assertNotIn("/point", self._render())

    def test_task_box_renders_not_available_when_never_scored(self):
        """Every task-judge call failing must read N/A, not the raw -1 sentinel."""
        self.results[0].candidates_perf["Baseline"].scores.clear()
        content = self._render()
        self.assertIn("N/A", content)
        self.assertNotIn("-1.00", content)

    def test_header_badge_renders_not_available_when_neither_side_was_scored(self):
        perf = self.results[0].candidates_perf["Baseline"]
        perf.scores.clear()
        perf.global_scores.clear()
        content = self._render()
        self.assertIn("N/A", content)
        self.assertNotIn("-1.0", content)

    def test_reasoning_profile_cells_render_the_canonical_spelling(self):
        """The template used to spell this sentinel "n/a" itself, independently
        of every formatter in verdict.py/reporting.py (§3.5): confirms the
        Jinja `measured` filter, not just the Python-side formatters, now
        renders the one canonical N/A."""
        self.judge_config.reasoning_analysis = REASONING_SCOPE_ALL
        self.results[0].candidates_perf["Baseline"].reasoning_profiles.setdefault("all", []).append(
            ReasoningStats(alt_path=-1, autocorrect=3, alignment_score=8).to_dict()
        )
        content = self._render()
        self.assertIn("N/A", content)
        self.assertNotIn("n/a", content)


class TestScoreTables(unittest.TestCase):
    """The computed tables beside the verdicts."""

    def setUp(self):
        self.project_dir = tempfile.mkdtemp(prefix="prompttestenv_test_")
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)
        self.candidates = [Candidate(name=n, provider="google", model="m") for n in ("Low<b>", "Top")]
        self.results = []
        for group, low, top in (("G&1", [2.0, 4.0], [9.0, 9.0]), ("G2", [-1, -1], [8.0, 8.0])):
            row = TestCaseResult(test_id=group, prompt="p", criteria="c", group=group)
            for name, scores in (("Low<b>", low), ("Top", top)):
                row.candidates_perf[name] = CandidatePerformance(
                    scores=scores, global_scores=[-1, -1], times=[1.0, 3.0],
                    tokens=[-1, -1], reasoning_tokens=[0, 0],
                )
            self.results.append(row)

    def _html(self, grouped=True, frontiers=None, verdict=True):
        text = json.dumps({
            "is_grouped": True, "groups": [{"group_name": "G&1", "verdict": "x"}],
            "global_verdict": "y",
        }) if grouped else "plain"
        path = generate_html_report(
            self.project_dir, self.results, self.candidates, text if verdict else None,
            GlobalCriteria(mode="none"), JudgeConfig(), frontiers=frontiers,
        )
        return Path(path).read_text(encoding="utf-8")

    def test_group_table_carries_every_figure_and_says_not_measured(self):
        page = self._html()
        self.assertIn("<td>Low&lt;b&gt;</td><td>3.00 &plusmn; 1.41</td><td>N/A</td><td>2.00s</td>"
                      "<td>N/A</td><td>0</td>", page)
        self.assertIn("G&amp;1: every candidate", page)

    def test_final_matrix_is_ranked_and_marks_partial_coverage(self):
        page = self._html()
        matrix = page[page.index("score-matrix\">"):]
        matrix = matrix[:matrix.index("</table>")]
        self.assertLess(matrix.index("<td>Top"), matrix.index("<td>Low"))
        self.assertIn(">8.50</span></td>", matrix)
        self.assertIn(">3.00</span> (1/2 tests)</td>", matrix)
        self.assertIn("<td>N/A</td>", matrix)

    def test_without_a_verdict_the_figures_stay_and_the_judges_go(self):
        page = self._html(verdict=False)
        body = page[page.index("<body>"):]
        self.assertNotIn("Verdict", body)
        self.assertLess(body.index("score-matrix"), body.index("<strong>G&amp;1</strong>"))
        self.assertIn("G&amp;1: every candidate", body)
        self.assertIn("G2: every candidate", body)
        self.assertEqual(body.count("class=\"frontier-svg\""), 3)

    def test_without_a_verdict_one_group_gets_one_plot_and_one_table(self):
        self.results = self.results[:1]
        body = self._html(verdict=False).split("<body>")[1]
        self.assertNotIn("score-matrix", body)
        self.assertEqual(body.count('class="score-table"'), 1)
        self.assertEqual(body.count("class=\"frontier-svg\""), 1)

    def test_ungrouped_verdict_gets_one_pooled_table(self):
        page = self._html(grouped=False)
        self.assertEqual(page.count('<table class="score-table">'), 1)
        self.assertNotIn('score-matrix">', page)
        self.assertIn("pooled across all test cases", page)

    def test_the_switch_removes_the_tables_and_keeps_the_plots(self):
        from prompttestenv.frontier import GroupClusters, build_panels
        frontiers = build_panels(self.candidates, self.results,
                                 GroupClusters(include_score_tables=False))
        for grouped in (True, False):
            page = self._html(grouped, frontiers)
            self.assertNotIn('<table class="score-table', page)
            self.assertIn("frontier-svg", page)


if __name__ == "__main__":
    unittest.main()
