from __future__ import annotations

import hashlib
import json
import os
import re
import traceback
from collections.abc import Callable, Mapping
from functools import partial

import prompttestenv.logger as logger
from prompttestenv.api import (
    _strip_code_fence,
    get_llm_response,
    release_previous_candidate,
)
from prompttestenv.models import (
    TestCaseResult,
    Candidate,
    CandidatePerformance,
    JudgeConfig,
    DEFAULT_GROUP,
    FinalVerdictJudgeSettings,
    NOT_MEASURED,
    REASONING_DIMENSIONS,
    REASONING_SCOPE_ALL,
    REASONING_SCOPE_BEST,
    REASONING_SCOPE_BEST_WORST,
    REASONING_SCOPE_WORST,
    VerdictJudgeSettings,
    format_temperature,
    pool_by_candidate,
    render_measured,
)
from prompttestenv.frontier import (
    AXIS_COLUMNS,
    AXIS_LABELS,
    FRONT_LOWER,
    X_AXIS_TIME,
    FrontierPanels,
    Panel,
    build_panels,
    format_axis_value,
)
from prompttestenv.reasoning import aggregate_reasoning_stats
from prompttestenv.verdict_payload import _build_metadata, frontier_metadata

# Set to False to skip writing verdict_prompt_debug*.txt entirely — e.g. on a
# shared machine, or once payload inspection is no longer needed. A plain module
# constant rather than a judge_config.json knob: it controls a local debugging
# side effect, not anything about the benchmark itself.
SAVE_PAYLOAD_DEBUG_FILES = True

# Output cap of a verdict call, thinking included. Without one the client sends
# Anthropic 8192, which a thinking model can spend before writing a word: that
# is how verdicts came back cut short, or empty. Not higher, because a cap above
# the model's own is refused, and some Claude 4 models stop at 32000.
VERDICT_MAX_TOKENS = 32000

# The providers for which the client imposes a cap of its own when none is
# given. Everywhere else none is sent: the model's own limit applies, and a
# number above it could be refused.
_CAPPED_PROVIDERS = frozenset({"anthropic"})

DEFAULT_DEBUG_FILENAME = "verdict_prompt_debug.txt"

# Debug files sit beside the reports they explain, not loose in the project root.
DEBUG_DIR = "Report"


def _sanitize_filename_part(text: str) -> str:
    """Turn arbitrary text (a group name) into a safe filename fragment.

    Group names are free text (e.g. the default "Default group", with a space),
    not guaranteed filesystem-safe, so every character outside [A-Za-z0-9_-] is
    folded to "_" rather than passed through.

    Args:
        text: Raw text to sanitize.

    Returns:
        A non-empty filename-safe fragment; "group" if nothing safe survives.
    """
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_") or "group"


def save_verdict_debug_file(
    project_dir: str,
    sys_prompt: str,
    prompt: str,
    provider: str,
    model: str,
    temp: float | None,
    filename: str = DEFAULT_DEBUG_FILENAME,
) -> None:
    """Save verdict judge payload and configuration to a debug file.

    Args:
        project_dir: Benchmark project directory path.
        sys_prompt: System instruction used for the verdict judge.
        prompt: Full user prompt sent to the verdict judge.
        provider: LLM provider name.
        model: Model identifier.
        temp: Sampling temperature, or None for the model's own default.
        filename: Debug file name, written under ``Report/``. Defaults to the
            single shared name; generate_verdict() picks a distinct one per
            group (plus one for the global synthesis call) so that
            group_verdicts: true does not leave every call but the last
            overwritten on disk.
    """
    debug_dir = os.path.join(project_dir, DEBUG_DIR)
    debug_path = os.path.join(debug_dir, filename)
    debug_content = (
        "=" * 72 + "\nVERDICT JUDGE DEBUG INFO\n" + "=" * 72 + "\n\n"
        f"PROVIDER: {provider}\nMODEL:    {model}\nTEMP:     {format_temperature(temp)}\n\n"
        + "-" * 72 + "\nSYSTEM INSTRUCTION:\n" + "-" * 72 + f"\n\n{sys_prompt}\n\n"
        + "-" * 72 + "\nUSER PROMPT (PAYLOAD):\n" + "-" * 72 + f"\n\n{prompt}\n"
    )
    try:
        os.makedirs(debug_dir, exist_ok=True)
        with open(debug_path, "w", encoding="utf-8") as f:
            f.write(debug_content)
    except Exception as exc:
        logger.log_warning(f"Failed to write verdict debug file: {exc}")


def _format_score(mean: float, std: float, with_std: bool) -> str:
    """Render a mean±std score, or "N/A" when it was not measured (-1).

    Args:
        mean: The score's mean, or -1 if not measured.
        std: The score's standard deviation.
        with_std: Whether to append the standard deviation.

    Returns:
        Formatted score string.
    """
    text = f"{mean:.2f} ± {std:.2f}/10" if with_std else f"{mean:.2f}/10"
    return render_measured(mean, text)


def _format_global_score(perf: CandidatePerformance, with_std: bool) -> str:
    """Render a global score, or "N/A" when global scoring produced nothing.

    Args:
        perf: Performance record to read the global score from.
        with_std: Whether to append the standard deviation.

    Returns:
        Formatted score string.
    """
    return _format_score(perf.global_score_mean, perf.global_score_std, with_std)


def _format_task_score(perf: CandidatePerformance, with_std: bool) -> str:
    """Render a task score, or "N/A" when every judge call for it failed.

    Args:
        perf: Performance record to read the task score from.
        with_std: Whether to append the standard deviation.

    Returns:
        Formatted score string.
    """
    return _format_score(perf.score_mean, perf.score_std, with_std)


def _format_metric(agg: dict, key: str, suffix: str = "", scale: float = 1.0) -> str:
    """Format one aggregated figure, or the NOT_MEASURED sentinel when it has no value.

    Args:
        agg: Aggregated reasoning stats.
        key: Base field name, without the avg_/std_ prefix.
        suffix: Unit to append, such as "%".
        scale: Multiplier applied before formatting.

    Returns:
        A "mean ± sd" string, or NOT_MEASURED.
    """
    mean = agg.get(f"avg_{key}", -1)
    std = agg.get(f"std_{key}", 0) or 0
    text = f"{mean * scale:.1f}{suffix} ± {std * scale:.1f}{suffix}" if mean is not None else ""
    return render_measured(mean, text)


# What each reasoning profile was measured on. "all" and "best" are stored
# payload text: rewording them makes every saved group verdict be bought again.
_PROFILE_MEASURED_ON = {
    REASONING_SCOPE_ALL: "every repetition",
    REASONING_SCOPE_BEST: "the highest-scoring repetition of each test case",
    REASONING_SCOPE_WORST: (
        "the lowest-scoring repetition of each test case, or its only result when "
        "none scored lower than the others"
    ),
}


def _format_reasoning_profile(analyses: list[dict], scope: str = REASONING_SCOPE_ALL) -> str:
    """Render the aggregated reasoning trace profile for one candidate.

    The three dimensions are scored independently, so their coverages do not sum
    to 100%: a sentence can belong to more than one at once, and the sum of the
    coverages is reported separately as density. Saying so in the payload matters,
    because a judge shown three percentages will otherwise read them as shares of
    a whole and "explain" the missing remainder.

    Args:
        analyses: Per-repetition reasoning analysis dicts.
        scope: Which profile this is: "all", "best" or "worst".

    Returns:
        Indented multi-line block describing the trace's composition and metrics.
    """
    agg = aggregate_reasoning_stats(analyses)
    source = "provider SUMMARY of the thinking" if agg.get("is_summary") else "raw thinking trace"
    sampled = {
        REASONING_SCOPE_BEST: (
            "the single highest-scoring repetition of each test, so this profile describes "
            "how the model reasons WHEN IT SUCCEEDS and is not a sample of its typical run"
        ),
        REASONING_SCOPE_WORST: (
            "the single lowest-scoring repetition of each test, so this profile describes "
            "how the model reasons WHEN IT DOES WORST and is not a sample of its typical run"
        ),
    }.get(scope, "every repetition of each test")
    lines = [
        f"    Reasoning profile over the {source}, measured on {sampled} "
        f"(independent coverages, NOT shares of a whole, so they need not sum to 100%):",
        f"      framing {_format_metric(agg, 'coverage_framing', '%', 100)}, "
        f"solving {_format_metric(agg, 'coverage_solving', '%', 100)}, "
        f"presentation {_format_metric(agg, 'coverage_presentation', '%', 100)}.",
        f"      Density (sum of the coverages; above 1.0 means the dimensions overlap): "
        f"{_format_metric(agg, 'density')}.",
        f"      Alternatives explored: {_format_metric(agg, 'alt_path')}. "
        f"Self-corrections: {_format_metric(agg, 'autocorrect')}. "
        f"Both are counts of cited sentences, so 0 means none were found, not none occurred.",
        f"      Response/reasoning alignment: {_format_metric(agg, 'alignment_score')} out of 10. "
        f"Trace/response similarity: {_format_metric(agg, 'trace_response_drift')}.",
        f"      Repeated-trigram share of the trace: {_format_metric(agg, 'repetition_rate', '%', 100)}.",
    ]
    return "\n".join(lines) + "\n"


def _render_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a padded Markdown table.

    Columns are padded to a common width purely so the payload stays readable
    when a human opens verdict_prompt_debug.txt; the judge reads it either way.

    Args:
        headers: Column headings.
        rows: One list of pre-formatted cells per row, same length as headers.

    Returns:
        The table as text, ending in a newline.
    """
    widths = [
        max([len(headers[i])] + [len(row[i]) for row in rows])
        for i in range(len(headers))
    ]
    lines = [
        "| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths)) + " |",
        "|" + "|".join("-" * (w + 2) for w in widths) + "|",
    ]
    lines += [
        "| " + " | ".join(c.rjust(w) for c, w in zip(row, widths)) + " |" for row in rows
    ]
    return "\n".join(lines) + "\n"


def _metric_cell(
    agg: dict,
    key: str,
    suffix: str = "",
    scale: float = 1.0,
    decimals: int = 2,
) -> str:
    """Format one aggregated figure as a table cell, mean only.

    The pooled standard deviation is left out on purpose: across test cases it
    is mostly between-task variance, not the run-to-run stability a reader
    assumes a "±" describes. The per-test-case sections still carry both.

    Args:
        agg: Aggregated reasoning stats.
        key: Base field name, without the avg_ prefix.
        suffix: Unit to append, such as "%".
        scale: Multiplier applied before formatting.
        decimals: Digits after the decimal point.

    Returns:
        The formatted value, or the NOT_MEASURED sentinel when it was not measured.
    """
    mean = agg.get(f"avg_{key}", -1)
    text = f"{mean * scale:.{decimals}f}{suffix}" if mean is not None else ""
    return render_measured(mean, text)


def _format_cost_cell(perf: CandidatePerformance) -> str:
    """Format reasoning cost per point, or the NOT_MEASURED sentinel when not measurable.

    Args:
        perf: Pooled performance record.

    Returns:
        The rounded ratio, or NOT_MEASURED.
    """
    cost = perf.reasoning_cost_per_point
    return render_measured(cost, f"{cost:.0f}")


def _format_cost_suffix(perf: CandidatePerformance) -> str:
    """Format the per-test-case mean-of-ratios cost, or "" when not measurable.

    Needs only reasoning_tokens and scores, both always recorded regardless of
    whether reasoning_analysis is enabled, so unlike _format_cost_cell's
    sibling this never depends on the reasoning-analysis phase having run. An
    empty string rather than "not measured" because the line it appends to has
    never needed a placeholder for an absent figure.

    Args:
        perf: The row's own performance record (repetitions of one test case),
            or a pooled one; the statistic is defined the same way for both.

    Returns:
        " | Cost: X.X ± Y.Y/point" or "".
    """
    mean = perf.mean_cost_per_point
    if mean < 0:
        return ""
    return f" | Cost: {mean:.1f} ± {perf.std_cost_per_point:.1f}/point"


def _source_cell(analyses: list[dict]) -> str:
    """Say whether the traces are raw chains of thought, summaries, or unknown.

    "raw" is a positive claim, so it must not be the fallback for a missing
    flag: traces recorded before the provider reported it carry None, and
    labelling those raw is exactly the mistake that leads a judge to compare a
    Google summary against a real transcript on length and composition.

    Args:
        analyses: Per-repetition analysis dicts for one candidate.

    Returns:
        "summary", "raw", "unknown", or "mixed".
    """
    flags = {a.get("reasoning_is_summary") for a in analyses}
    known = flags - {None}
    if not known:
        # Covers the empty pool too, which used to fall through to "raw".
        return "unknown"
    if len(known) > 1 or None in flags:
        # An unreported flag beside a known one cannot be labelled either way.
        # The dangerous half is {None, False}: it used to answer "raw", which
        # is the one claim this function exists to refuse.
        return "mixed"
    return "summary" if True in known else "raw"


def _build_overall_aggregate(
    pooled: dict[str, CandidatePerformance],
    judge_config: JudgeConfig,
) -> tuple[str, bool]:
    """Render the pooled per-candidate view as one or two tables.

    The reasoning table is emitted only when there is a profile to show, so a
    project with the analysis switched off gets no empty columns to explain
    away. Before this existed the judge saw no reasoning figures at all in the
    pooled view, only fragmented per-test-case ones.

    Args:
        pooled: Per-candidate pooled records, from models.pool_by_candidate.
        judge_config: JudgeConfig, for the reasoning scope.

    Returns:
        The section text and whether the reasoning profile table was emitted,
        which decides whether the metadata explains how to read one.
    """
    parts = ["\n# OVERALL AGGREGATE (pooled across all test cases and repetitions)\n\n"]
    parts.append(_render_table(
        ["Candidate", "Task", "Global", "Time", "Out tok", "Think tok", "Think/point"],
        [
            [
                name,
                render_measured(perf.score_mean, f"{perf.score_mean:.2f}"),
                _format_global_score(perf, with_std=False),
                f"{perf.time_mean:.2f}s",
                f"{perf.tokens_mean:.0f}",
                f"{perf.reasoning_tokens_mean:.0f}",
                _format_cost_cell(perf),
            ]
            for name, perf in pooled.items()
        ],
    ))

    if not judge_config.reasoning_enabled:
        return "".join(parts), False

    profiles = [
        (name, label, aggregate_reasoning_stats(analyses), analyses)
        for name, perf in pooled.items()
        for label, analyses in perf.reasoning_profiles.items()
        if analyses
    ]
    if not profiles:
        return "".join(parts), False

    two_profiles = judge_config.reasoning_analysis == REASONING_SCOPE_BEST_WORST
    measured_on = (
        "two repetitions of each test case, one row each: best = the highest-scoring, "
        "worst = the lowest-scoring. A test case where no repetition scored lower than "
        "the others counts in both rows"
        if two_profiles
        else _PROFILE_MEASURED_ON[judge_config.reasoning_analysis]
    )
    parts.append(
        f"\n## REASONING PROFILE (measured on {measured_on}; coverages are independent "
        "axes, NOT shares of a whole, so they need not sum to 100%)\n\n"
    )
    parts.append(_render_table(
        ["Candidate"] + (["reps"] if two_profiles else []) + list(REASONING_DIMENSIONS)
        + ["density", "alt", "corr", "align", "drift", "repet", "n", "source"],
        [
            [name] + ([label] if two_profiles else [])
            + [_metric_cell(agg, f"coverage_{d}", "%", 100, 0) for d in REASONING_DIMENSIONS]
            + [
                _metric_cell(agg, "density"),
                _metric_cell(agg, "alt_path", decimals=1),
                _metric_cell(agg, "autocorrect", decimals=1),
                _metric_cell(agg, "alignment_score", decimals=1),
                _metric_cell(agg, "trace_response_drift"),
                _metric_cell(agg, "repetition_rate", "%", 100, 0),
                str(agg.get("n", 0)),
                _source_cell(analyses),
            ]
            for name, label, agg, analyses in profiles
        ],
    ))
    parts.append(
        "Legend: alt = alternative approaches explored, corr = self-corrections, "
        "align = how faithfully the response followed the trace (1-10), "
        "drift = trace/response embedding similarity, repet = repeated-trigram share, "
        "n = traces analysed, source = raw chain of thought, provider summary, "
        "unknown when the provider did not report it, or mixed when the pooled "
        "traces are not all of the same kind. "
        "A summarised trace is not the model's own wording: never rank it against a raw "
        "one on length, composition or self-correction counts.\n"
    )

    stamps = sorted({
        stamp for _, _, agg, _ in profiles for stamp in agg.get("schema_stamps", [])
    })
    if len(stamps) > 1:
        parts.append(
            "WARNING: these profiles were produced by DIFFERENT analysis schemas "
            f"({', '.join(stamps)}), so their coverages are not comparable with "
            "each other. Re-run `prompttestenv analyze --force-reanalyze` to align them.\n"
        )

    return "".join(parts), True


def _format_frontier_section(panel: Panel) -> str:
    """Render one frontier panel as payload sections, or "" when it has no points.

    One section per role with points in the panel, since each role has its own
    frontier. A project with a single role (the usual case) gets exactly one
    section, with no role in its heading.

    Only the listed frontier is sent, not every point: the OVERALL AGGREGATE
    table above already carries every candidate's figures, and what the judge
    cannot reliably work out from it is exactly this two-axis dominance.

    Args:
        panel: The panel, from frontier.build_panels.

    Returns:
        The sections separated by a blank line, with no trailing blank line.
    """
    if not panel.points:
        return ""
    multi_role = len(panel.roles) > 1
    return "\n\n".join(
        _format_role_frontier(panel, role, role_in_heading=multi_role)
        for role in panel.present_roles
    )


def _format_role_frontier(panel: Panel, role: str, *, role_in_heading: bool) -> str:
    """One role's frontier in one panel: a heading plus a table."""
    options = panel.options
    front = "lower front" if options.front == FRONT_LOWER else "upper front"
    title = f"{panel.name}, role {role}" if role_in_heading else panel.name
    heading = (
        f"# EFFICIENCY FRONTIER: {title} "
        f"({AXIS_LABELS[options.x_axis]} vs mean task score, {front}"
    )
    if options.threshold is not None:
        sign = "<" if options.front == FRONT_LOWER else ">"
        heading += f", listing scores {sign} {options.threshold:g}"
    heading += ")\n\n"

    listed = panel.listed_of(role)
    if not listed:
        return heading + "No frontier candidate passes the threshold."
    pooled = len(panel.groups) > 1
    headers = ["Candidate", "Task", AXIS_COLUMNS[options.x_axis]] + (["Groups"] if pooled else [])
    rows = [
        [p.candidate, f"{p.y:.2f}", format_axis_value(p.x, options.x_axis)]
        + ([f"{p.n}/{len(panel.groups)}"] if pooled else [])
        for p in listed
    ]
    return heading + _render_table(headers, rows).rstrip("\n")


def _format_ranking_section(frontiers: FrontierPanels) -> tuple[str, bool]:
    """Render the overall ranking the final verdict call receives.

    Computed here rather than left to the judge, which would otherwise have to
    average figures out of the group verdicts' prose. It stands in for the
    cross-group frontier tables: the "All tests" one survives as the Frontier
    column, which include_in_verdict: false removes together with the columns
    that only serve to read it.

    Args:
        frontiers: The panels, from frontier.build_panels.

    Returns:
        The section, with no trailing newline, and whether it has the Frontier
        column, which decides whether the metadata explains what a frontier is.
    """
    panel = frontiers.overall
    x_axis = panel.options.x_axis
    with_frontier = frontiers.include_in_verdict and bool(panel.points)
    with_role = with_frontier and frontiers.multi_role
    with_tokens = with_frontier and x_axis != X_AXIS_TIME
    points = {p.candidate: p for p in panel.points}

    headers = ["Rank", "Candidate"] + (["Role"] if with_role else []) + ["Task", "Global", "Time"]
    if with_tokens:
        headers.append(AXIS_COLUMNS[x_axis])
    if with_frontier:
        headers.append("Frontier")

    rows = []
    for row in frontiers.ranking:
        point = points.get(row.candidate)
        cells = [render_measured(row.rank, str(row.rank)), row.candidate]
        if with_role:
            cells.append(row.role)
        cells += [
            render_measured(row.task, f"{row.task:.2f}"),
            render_measured(row.global_score, f"{row.global_score:.2f}"),
            render_measured(row.time, format_axis_value(row.time, X_AXIS_TIME)),
        ]
        if with_tokens:
            cells.append(format_axis_value(point.x, x_axis) if point else NOT_MEASURED)
        if with_frontier:
            cells.append(NOT_MEASURED if point is None else "yes" if point.on_front else "no")
        rows.append(cells)

    n_groups = len(frontiers.group_stats)
    notes = [
        "Every figure is the mean of the per-group means, so every group weighs the same. "
        "Candidates are ordered by Task; equal scores share a rank. N/A means not measured."
    ]
    if with_frontier:
        front = "lower" if panel.options.front == FRONT_LOWER else "upper"
        notes.append(
            f"Frontier: whether the candidate is on the {front} front of "
            f"{AXIS_LABELS[x_axis]} vs mean task score; N/A when it is left out of the frontiers."
        )
    incomplete = [f"{r.candidate} ({r.n}/{n_groups})" for r in frontiers.ranking if r.n < n_groups]
    if incomplete:
        notes.append(
            "Scored in only some of the groups, so not averaged over the same ones as the "
            f"others: {', '.join(incomplete)}."
        )
    return (
        "# OVERALL RANKING (computed)\n\n" + _render_table(headers, rows) + "\n" + "\n".join(notes),
        with_frontier,
    )


def _build_summary_data(
    rows: list[TestCaseResult],
    candidates: list[Candidate],
    judge_config: JudgeConfig,
    frontier_panel: Panel | None = None,
) -> tuple[str, str]:
    """Build the two halves of a verdict prompt: metadata and results.

    Split so metadata_text — the code-owned "how to read these figures" text
    (repetition count, metric semantics, judge-type legend) — can be appended
    to the verdict judge's SYSTEM prompt by _run_verdict_call instead of
    sitting inside the USER prompt every call re-sends: with group_verdicts,
    the same explanatory text (only its conditional sections vary) used to be
    regenerated and resent verbatim once per group. summary_data stays pure
    data: the OVERALL AGGREGATE table, then the per-test-case results.

    Args:
        rows: Test case results to summarize (one group's rows, or all rows).
        candidates: Resolved candidate configurations.
        judge_config: JudgeConfig instance (repetition count and the
            reasoning_analysis scope).
        frontier_panel: The efficiency frontier these rows describe (the
            group's panel, or "All tests" for an ungrouped verdict), placed
            right after OVERALL AGGREGATE; None sends none.

    Returns:
        (metadata_text, summary_data): metadata_text is ready to append to
        verdict_system_prompt; summary_data is ready to interpolate into
        {summary_data} in verdict_template.
    """
    pooled = pool_by_candidate(candidates, rows)
    aggregate, profile_shown = _build_overall_aggregate(pooled, judge_config)
    frontier = _format_frontier_section(frontier_panel) if frontier_panel is not None else ""
    metadata_text = _build_metadata(
        rows, pooled, judge_config, profile_shown, frontier_shown=bool(frontier),
    )

    parts = [aggregate]
    if frontier:
        parts.append(f"\n{frontier}\n")
    parts.append("\n# TEST RESULTS\n")
    for row in rows:
        parts.append(
            f"\n## TEST ID: {row.test_id}\n"
            f"JUDGE TYPE: {row.judge_type}\n"
            f"ATTACHMENT: {', '.join(row.files_used) or 'none'}\n"
            f"PROMPT:\n{row.prompt}\n"
            f"EVALUATION CRITERIA (rubric, NOT shown to the candidate):\n{row.criteria}\n"
        )
        for cand in candidates:
            perf = row.candidates_perf.get(cand.name)
            parts.append(f"\n  > CANDIDATE: {cand.name}\n")
            if not perf:
                parts.append("    N/A (no completed repetitions)\n")
                continue
            parts.append(
                f"    Task Score: {_format_task_score(perf, with_std=True)} | "
                f"Global Score: {_format_global_score(perf, with_std=True)} | "
                f"Time: {perf.time_mean:.2f}s ± {perf.time_std:.2f}s\n"
                f"    Output Tokens: {perf.tokens_mean:.0f} ± {perf.tokens_std:.0f} | "
                f"Reasoning Tokens: {perf.reasoning_tokens_mean:.0f} ± {perf.reasoning_tokens_std:.0f}"
                f"{_format_cost_suffix(perf)}\n"
            )

            # EXCLUDED reasoning profile per-test-case to save context. Only kept in the AGGREGATE table.
            # DO NOT DELETE THE FOLLOWING COMMENTED BLOCK! It's a reminder in case I want to put it back in later.
            #
            # if judge_config.reasoning_enabled and perf.reasoning_profiles:
            #     for label, analyses in perf.reasoning_profiles.items():
            #         parts.append(_format_reasoning_profile(analyses, label))

            # Notes go last: best.reason is free-form judge prose that may span
            # several lines, so indenting its continuations keeps them visibly
            # subordinate and leaves the blank line before the next candidate as
            # the one unambiguous record boundary.
            notes = perf.best.reason.replace("\n", "\n      ")
            parts.append(f"    Notes: {notes}\n")

    # .strip(), not .rstrip(): aggregate (now the first element) opens with its
    # own leading "\n", and no trailing blank line either — the surrounding
    # verdict template owns the spacing between {summary_data} and whatever
    # follows it.
    summary_data = "".join(parts).strip()
    return metadata_text, summary_data


def _verdict_max_tokens(provider: str) -> int | None:
    """The output cap to ask for, or None where the client imposes none."""
    return VERDICT_MAX_TOKENS if provider.lower() in _CAPPED_PROVIDERS else None


def _call_verdict_judge(
    vj: VerdictJudgeSettings | FinalVerdictJudgeSettings,
    judge_config: JudgeConfig, sys_prompt: str, prompt: str, label: str,
) -> tuple[str, bool]:
    """Make one verdict call and check that it came back whole.

    The client does not expose why a reply stopped. For the capped providers
    output_tokens + reasoning_tokens is the total that was billed, though, so
    reaching the cap is the sign that the text was cut.

    Args:
        vj: The judge to call, the final verdict's or the other ones'.
        judge_config: JudgeConfig instance, for the timeout.
        sys_prompt: Full system prompt.
        prompt: Full user prompt.
        label: What the call writes, for the log messages.

    Returns:
        ``(text, truncated)``: the reply with any wrapping code fence stripped,
        "" when there was none, which is an error already logged.
    """
    # A local model stays loaded until something lets it go, and two of them (the
    # test judge and this one, or two verdict judges) may not fit in memory.
    release_previous_candidate(vj.provider, vj.model)
    max_tokens = _verdict_max_tokens(vj.provider)
    result = get_llm_response(
        provider=vj.provider,
        model_name=vj.model,
        system_instruction=sys_prompt,
        user_prompt=prompt,
        temp=vj.temperature,
        thinking=vj.thinking,
        disable_safety=vj.disable_safety,
        max_response_timeout_seconds=judge_config.max_response_timeout_seconds,
        max_tokens=max_tokens,
    )
    text = _strip_code_fence(result.text.strip())
    truncated = (
        max_tokens is not None
        and result.output_tokens + result.reasoning_tokens >= max_tokens
    )
    if truncated:
        logger.log_warning(
            f"The verdict judge reached its {max_tokens}-token output limit on the {label}: "
            "the text is probably cut short."
        )
    if not text:
        logger.log_error(f"The verdict judge returned no text for the {label}.")
    return text, truncated


def payload_hash(vj: VerdictJudgeSettings, sys_prompt: str, prompt: str) -> str:
    """Identify a verdict request by everything that shapes its answer.

    What lets a stored group verdict be reused safely: any change to the
    results, the judge or the wording gives a different hash.
    """
    request = [
        vj.provider, vj.model, vj.temperature, vj.thinking, vj.disable_safety, sys_prompt, prompt,
    ]
    return hashlib.sha256(json.dumps(request).encode("utf-8")).hexdigest()


def _run_verdict_call(
    rows: list[TestCaseResult],
    candidates: list[Candidate],
    judge_config: JudgeConfig,
    verdict_template: str,
    sys_prompt: str,
    project_dir: str,
    debug_filename: str = DEFAULT_DEBUG_FILENAME,
    frontier_panel: Panel | None = None,
    label: str = "verdict",
    stored: Mapping[str, str] | None = None,
    save: Callable[[str, str], None] | None = None,
) -> str:
    """Build one verdict payload, call the verdict judge, return its response text.

    Shared by generate_verdict()'s per-group and ungrouped paths: both build a
    payload from a set of rows and a verdict_template the same way, differing
    only in which rows they cover and which debug file they write to.

    Both halves of the call are built by prepending/appending code-owned
    boilerplate rather than through str.format() placeholders — nothing else
    was ever interpolated into either piece, and a project's own template text
    can now contain literal braces (e.g. a JSON example in its analysis
    instructions) without needing to escape them:
      - system_instruction is sys_prompt with metadata_text appended: the
        BENCHMARK METADATA block follows the project's own standing
        instructions instead of sitting ahead of the data in the user prompt
        (see _build_summary_data / _build_metadata).
      - the user prompt is summary_data with verdict_template appended: the
        project's own template is just the trailer (typically ANALYSIS
        INSTRUCTIONS) that follows the data, not a wrapper around it.

    Args:
        rows: Test case results this call covers (one group's rows, or every row).
        candidates: Resolved candidate configurations.
        judge_config: JudgeConfig instance.
        verdict_template: Text appended after summary_data — the project's own
            instructions to the verdict judge, used verbatim (no placeholders).
        sys_prompt: The project's own verdict_system_prompt, before the
            metadata tail is appended.
        project_dir: Benchmark project directory path, for the debug file.
        debug_filename: Name of the debug file to write, relative to
            project_dir. Callers pass a distinct name per group (and for the
            global synthesis call) so group_verdicts: true does not leave
            every payload but the last overwritten on disk.
        frontier_panel: Passed through to _build_summary_data.
        label: What the call writes, for the log messages.
        stored: Texts already paid for, by payload_hash; a match is returned
            instead of calling the judge.
        save: Called with (payload_hash, text) for a new, complete reply. Not
            for a truncated one: it is used now, but must not be reused.

    Returns:
        The judge's response text, with any wrapping code fence stripped, or
        "" when it returned none.
    """
    vj = judge_config.verdict_judge
    metadata_text, summary_data = _build_summary_data(
        rows, candidates, judge_config, frontier_panel,
    )
    call_sys_prompt = f"{sys_prompt}\n\n{metadata_text}"
    prompt = f"{summary_data}\n\n---\n\n{verdict_template}"

    if SAVE_PAYLOAD_DEBUG_FILES:
        save_verdict_debug_file(
            project_dir, call_sys_prompt, prompt, vj.provider, vj.model, vj.temperature,
            filename=debug_filename,
        )

    request_hash = payload_hash(vj, call_sys_prompt, prompt)
    if stored and request_hash in stored:
        logger.log_info(f"Resumed from log: {label}.")
        return stored[request_hash]
    text, truncated = _call_verdict_judge(vj, judge_config, call_sys_prompt, prompt, label)
    if save is not None and text and not truncated:
        save(request_hash, text)
    return text


def generate_verdict(
    candidates: list[Candidate],
    results: list[TestCaseResult],
    project_dir: str,
    judge_config: JudgeConfig,
    frontiers: FrontierPanels | None = None,
    stored_group_verdicts: Mapping[str, str] | None = None,
    known_group_verdicts: Mapping[str, str] | None = None,
    save_group_verdict: Callable[[str, str, str], None] | None = None,
) -> str | None:
    """Generate a final comparative verdict across all candidates.

    Each payload carries the efficiency frontier of what it covers: a group's
    own panel, or "All tests" for an ungrouped verdict. The global synthesis
    call gets the overall ranking instead, after the group verdicts.
    group_clusters.json's include_in_verdict: false sends no frontier, and its
    include_score_tables: false no ranking.

    An empty reply fails the whole verdict. The group verdicts written until
    then are not lost: save_group_verdict receives each one as it is produced,
    and handing them back through stored_group_verdicts resumes from there.

    Args:
        candidates: Resolved candidate configurations.
        results: Completed test case results with scores.
        project_dir: Benchmark project directory path.
        judge_config: JudgeConfig instance.
        frontiers: The efficiency-frontier panels, from frontier.build_panels.
            None computes them with the default settings, as if the project
            had no group_clusters.json, exactly as the report renderers do.
        stored_group_verdicts: Group verdicts by payload_hash, reused when the
            request would be identical.
        known_group_verdicts: Group verdicts by group name, reused as they are.
            For a log whose stored verdict lacks only its final part: the
            caller vouches that the results behind them have not changed.
        save_group_verdict: Called with (group, payload_hash, text) after each
            new group verdict. None saves nothing.

    Returns:
        Verdict text (Markdown, or JSON if grouped) from the verdict judge, or
        None if it could not be produced. None must never be written to the
        progress log: a persisted failure is resumed forever instead of retried.
    """
    logger.log_separator()
    logger.log_ai("Generating final verdict...")

    vj = judge_config.verdict_judge
    sys_prompt = vj.verdict_system_prompt

    if frontiers is None:
        frontiers = build_panels(candidates, results)
    send_frontiers = frontiers.include_in_verdict

    try:
        verdict_template = vj.verdict_template
        if not verdict_template:
            logger.log_error("No verdict template provided in judge_config.json.")
            return None

        if judge_config.group_verdicts:
            groups = {}
            for row in results:
                g = row.group or DEFAULT_GROUP
                groups.setdefault(g, []).append(row)

            group_verdicts_list = []

            for group_name, group_results in groups.items():
                if known_group_verdicts and group_name in known_group_verdicts:
                    logger.log_info(f"Resumed from log: verdict for group '{group_name}'.")
                    response_text = known_group_verdicts[group_name]
                else:
                    logger.log_ai(f"Generating verdict for group: {group_name}...")
                    response_text = _run_verdict_call(
                        group_results, candidates, judge_config, verdict_template,
                        sys_prompt, project_dir,
                        debug_filename=f"verdict_prompt_debug_group_{_sanitize_filename_part(group_name)}.txt",
                        frontier_panel=frontiers.group_panel(group_name) if send_frontiers else None,
                        label=f"verdict for group '{group_name}'",
                        stored=stored_group_verdicts,
                        save=partial(save_group_verdict, group_name) if save_group_verdict else None,
                    )
                if not response_text:
                    # Stop here: a verdict with a hole in it is not stored, and
                    # the groups already written are saved for the next run.
                    return None
                group_verdicts_list.append({"group_name": group_name, "verdict": response_text})

            logger.log_ai("Generating global verdict...")
            global_verdict_template = vj.global_verdict_template
            if not global_verdict_template:
                logger.log_error(
                    "No global verdict template provided in judge_config.json."
                )
                return None

            group_verdicts_data = ""
            for g in group_verdicts_list:
                group_verdicts_data += f"## GROUP: {g['group_name']}\n{g['verdict']}\n\n"

            # "# GROUP VERDICTS:" is code-owned, like "---" above: it is the
            # same heading in every project, so global_verdict_template is
            # just the trailer text (typically ANALYSIS INSTRUCTIONS) that
            # follows it, used verbatim rather than through str.format().
            # The overall ranking is the one set of figures this call sees: it
            # pools every group, which no group verdict could describe.
            ranking, frontier_shown = "", False
            if frontiers.include_score_tables:
                ranking, frontier_shown = _format_ranking_section(frontiers)
                ranking = f"\n{ranking}\n"
            global_prompt = (
                f"# GROUP VERDICTS:\n{group_verdicts_data}{ranking}\n\n---\n\n"
                f"{global_verdict_template}"
            )

            # Otherwise no metadata tail here: the global call never sees
            # {summary_data}, only the prose of the already-written group
            # verdicts, so the frontier caveat is the only thing left to explain.
            global_sys_prompt = (
                f"{sys_prompt}\n\n{frontier_metadata()}" if frontier_shown else sys_prompt
            )
            final_judge = judge_config.separate_final_judge or vj
            if SAVE_PAYLOAD_DEBUG_FILES:
                save_verdict_debug_file(
                    project_dir, global_sys_prompt, global_prompt,
                    final_judge.provider, final_judge.model, final_judge.temperature,
                    filename="verdict_prompt_debug_global.txt",
                )

            global_response_text, _ = _call_verdict_judge(
                final_judge, judge_config, global_sys_prompt, global_prompt, "final verdict",
            )
            if not global_response_text:
                return None

            final_json = {
                "is_grouped": True,
                "groups": group_verdicts_list,
                "global_verdict": global_response_text
            }
            return json.dumps(final_json)

        else:
            response_text = _run_verdict_call(
                results, candidates, judge_config, verdict_template, sys_prompt, project_dir,
                frontier_panel=frontiers.overall if send_frontiers else None,
            )
            return response_text or None
    except Exception as exc:
        logger.log_error(f"Verdict generation failed: {exc}\n{traceback.format_exc()}")
        return None


def evaluate_best_candidate_fast(
    candidates: list[Candidate],
    results: list[TestCaseResult],
) -> str:
    """Determine the winner by average task score without generating a full verdict.

    Args:
        candidates: Resolved candidate configurations.
        results: Completed test case results.

    Returns:
        String naming the winning candidate and their average score.
    """
    stats = {
        name: agg.score_mean
        for name, agg in pool_by_candidate(candidates, results).items()
    }
    best_cand = max(stats, key=lambda k: stats[k])
    return f"Winner (by Average Task Score): {best_cand} with a score of {stats[best_cand]:.2f}/10"
