from __future__ import annotations

import html
import importlib.resources
import os
import re

import jinja2

from prompttestenv.config import get_app_config
from prompttestenv.models import (
    REASONING_DIMENSIONS,
    Candidate,
    CandidatePerformance,
    ShownRepetition,
    calculate_stats,
    parse_grouped_verdict,
    pool_by_candidate,
    project_name,
    format_temperature,
    format_mean_std,
    partial_coverage,
    render_measured,
    JudgeConfig,
    TestCaseResult,
    GlobalCriteria,
)
from prompttestenv.frontier import FrontierPanels, build_panels
from prompttestenv.frontier_plot import render_panel_html, render_panels_grid, score_band
from prompttestenv.reasoning import aggregate_reasoning_stats


def get_badge_class(score):
    try:
        return f"{score_band(float(score))}-score"
    except Exception:
        return "low-score"


def format_thinking_value(val: bool | str | None) -> str:
    if val is True:
        return "ON"
    if val is False or val is None:
        return "OFF"
    if isinstance(val, str):
        v = val.lower().strip()
        if v in ("true", "on"):
            return "ON"
        if v in ("false", "off", "none", ""):
            return "OFF"
        if v == "default":
            return "DEFAULT"
        return val.upper()
    return str(val).upper()


NEUTRAL_UNIT_COLOR = "#9e9e9e"


def _tint(hex_color: str, ratio: float) -> str:
    """Build a translucent background from a dimension colour and an intensity.

    Tinting the background rather than fading the whole span keeps the trace
    readable at every intensity, which matters because the point of the view is
    that the reader can check the analysis against the actual words.

    Args:
        hex_color: Dimension colour as ``#rrggbb``.
        ratio: Intensity in [0, 1].

    Returns:
        An ``rgba(...)`` CSS colour, or ``transparent`` when the intensity is 0.
    """
    if ratio <= 0:
        return "transparent"
    value = hex_color.lstrip("#")
    if len(value) != 6:
        return "transparent"
    red, green, blue = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    alpha = round(0.15 + 0.55 * min(1.0, ratio), 3)
    return f"rgba({red}, {green}, {blue}, {alpha})"


def build_trace_segments(shown: ShownRepetition) -> list[dict]:
    """Turn a scored trace into renderable, colour-coded spans.

    The report shows the whole trace tinted in place rather than four buckets of
    copied text: since the units are character offsets the reader can see that
    every word is accounted for, which is the property the old rewrite-based
    segmentation could not offer.

    Args:
        shown: The repetition holding reasoning_text and reasoning_analysis.

    Returns:
        Ordered list of span dicts. Gap spans (whitespace between units) carry
        ``unit_id`` 0 and no colour.

    A unit's per-dimension intensity is -1.0 ("not measured") on any dimension
    whose judge call failed for the whole trace (analyze_reasoning), never the
    dataclass default 0.0 a real zero would use. ``top``/``peak`` never pick a
    -1.0 dimension as dominant while another one is actually measured (a real
    measurement is always >= 0 > -1), and when every dimension of a unit is
    -1.0, ``peak`` is negative and ``_tint`` already renders that as
    transparent (its ``ratio <= 0`` branch) rather than as a coloured "scored
    zero" — only the tooltip needs render_measured to say so explicitly.
    """
    analysis = shown.reasoning_analysis
    text = shown.reasoning_text
    if analysis is None or not text or not analysis.units:
        return []

    colors = {d.name: d.color for d in get_app_config().reasoning_schema.dimensions}
    scale = max(1, get_app_config().reasoning_schema.intensity_scale)
    segments: list[dict] = []
    cursor = 0
    for index, unit in enumerate(analysis.units, start=1):
        if unit.start > cursor:
            segments.append({"text": text[cursor:unit.start], "unit_id": 0})
        intensities = {d: unit.intensity(d) for d in REASONING_DIMENSIONS}
        top = max(intensities, key=lambda d: intensities[d])
        peak = intensities[top]
        markers = ""
        if index in analysis.alt_path_units:
            markers += "⑂"
        if index in analysis.autocorrect_units:
            markers += "↺"
        if index in analysis.alignment_evidence:
            markers += "⚠"
        segments.append({
            "text": text[unit.start:unit.end],
            "unit_id": index,
            "background": _tint(colors.get(top, NEUTRAL_UNIT_COLOR), peak / scale),
            "title": " | ".join(
                f"{d}: {render_measured(intensities[d], f'{intensities[d]:.1f}/{scale}')}"
                for d in REASONING_DIMENSIONS
            ),
            "markers": markers,
        })
        cursor = unit.end
    if cursor < len(text):
        segments.append({"text": text[cursor:], "unit_id": 0})
    return segments


def format_cost_per_point(cost: float) -> str:
    """Format CandidatePerformance.reasoning_cost_per_point for display.

    Formatting only: the arithmetic and the -1 "not measured" sentinel belong
    to the record, so the verdict payload and the report cannot disagree about
    what a candidate cost.

    Args:
        cost: The ratio, or -1.0 when it was not measurable.

    Returns:
        The rounded figure, or the NOT_MEASURED sentinel.
    """
    return render_measured(cost, f"{cost:.0f}")


_TABLE_RE = re.compile(
    r"(?:^[ \t]*\|.*\|[ \t]*\n)(?:^[ \t]*\|[\s\-:|]+\|[ \t]*\n)(?:^[ \t]*\|.*\|[ \t]*(?:\n|$))*",
    re.MULTILINE,
)


def _table_to_html(match: re.Match) -> str:
    def cells(row: str) -> list[str]:
        return [cell.strip() for cell in row.strip().removeprefix("|").removesuffix("|").split("|")]

    header, _, *body = match.group(0).strip().split("\n")
    headers = cells(header)
    parts = ['<table border="1"><thead><tr>', *(f"<th>{h}</th>" for h in headers), "</tr></thead><tbody>"]
    for row in map(cells, body):
        row += [""] * (len(headers) - len(row))
        parts += ["<tr>", *(f"<td>{cell}</td>" for cell in row), "</tr>"]
    return "".join(parts) + "</tbody></table>\n"


def md_to_html(md_text: str) -> str:
    """Convert the Markdown a verdict judge writes to HTML.

    A small subset, but it must leave names alone: a marker inside a word
    (qwen_3_32b), in code or in a link's address is text, not emphasis.
    """
    # quote=True (the default): the link rule below builds href="..." out
    # of this same text, so an unescaped quote in a verdict the judge wrote
    # would close the attribute and inject markup.
    output = html.escape(md_text.replace("\x00", ""))
    kept: list[str] = []

    def keep(text: str) -> str:
        """Put text out of the reach of the rules below, until the last line."""
        kept.append(text)
        return f"\x00{len(kept) - 1}\x00"

    output = re.sub(
        r"```(.*?)```", lambda m: keep(f"<pre><code>{m[1]}</code></pre>"), output, flags=re.DOTALL,
    )
    output = re.sub(r"`([^`\n]+)`", lambda m: keep(f"<code>{m[1]}</code>"), output)
    output = _TABLE_RE.sub(_table_to_html, output)
    output = re.sub(r"^\s*[\-\*]\s+(.*?)$", r"<li>\1</li>", output, flags=re.MULTILINE)
    output = re.sub(r"(<li>.*?</li>(\n\s*<li>.*?</li>)*)", r"<ul>\n\1\n</ul>", output, flags=re.MULTILINE)
    output = re.sub(
        r"^(#{1,6})\s+(.*?)$", lambda m: f"<h{len(m[1])}>{m[2]}</h{len(m[1])}>", output,
        flags=re.MULTILINE,
    )
    output = re.sub(r"!\[(.*?)\]\((.*?)\)", lambda m: keep(f'<img src="{m[2]}" alt="{m[1]}">'), output)
    output = re.sub(
        r"\[(.*?)\]\((.*?)\)", lambda m: keep(f'<a href="{m[2]}">') + m[1] + "</a>", output,
    )
    for marker, tag in ((r"\*\*", "strong"), ("__", "strong"), (r"\*", "em"), ("_", "em")):
        output = re.sub(
            rf"(?<!\w){marker}(?=\S)(.+?)(?<=\S){marker}(?!\w)", rf"<{tag}>\1</{tag}>", output,
        )
    output = output.replace("\n\n", "<br>")
    # Backwards, since what was kept later can hold what was kept earlier.
    for index in reversed(range(len(kept))):
        output = output.replace(f"\x00{index}\x00", kept[index])
    return output


def _stat_cell(
    values: list, form: str, unit: str = "", with_std: bool = False, note: str = "",
) -> str:
    """One measured quantity as a table cell, "N/A" when nothing measured it."""
    mean, std = calculate_stats(values, default_val=-1.0)
    text = f"{mean:{form}}{unit}"
    if with_std:
        text += f" &plusmn; {std:{form}}{unit}"
    if note:
        text += f" ({note})"
    return f"<td>{render_measured(mean, text)}</td>"


def render_score_table(
    stats: dict[str, CandidatePerformance], caption: str,
) -> str:
    """The figures a verdict talks about, one row per candidate.

    Args:
        stats: Pooled records by candidate, from pool_by_candidate.
        caption: Plain text naming what the records pool.

    Returns:
        The table's HTML.
    """
    rows = "".join(
        f"<tr><td>{html.escape(name)}</td>"
        + _stat_cell(perf.scores, ".2f", with_std=True,
                     note=partial_coverage(perf.tests_measured, perf.tests))
        + _stat_cell(perf.global_scores, ".2f")
        + _stat_cell(perf.times, ".2f", "s")
        + _stat_cell(perf.tokens, ",.0f")
        + _stat_cell(perf.reasoning_tokens, ",.0f")
        + "</tr>"
        for name, perf in stats.items()
    )
    return (
        f'<div class="score-scroll"><table class="score-table"><caption>{html.escape(caption)}</caption>'
        "<thead><tr><th>Candidate</th><th>Task &plusmn; SD</th><th>Global</th><th>Time</th>"
        f"<th>Out tok</th><th>Think tok</th></tr></thead><tbody>{rows}</tbody></table></div>"
    )


def render_group_matrix(frontiers: FrontierPanels) -> str:
    """Mean task score of every candidate in every group, best overall first.

    The overall mean comes right after the name, ahead of the groups, so it
    stays in sight when a project with many groups makes the table scroll.
    """
    def score(value: float, coverage: str) -> str:
        if value < 0:
            return f"<td>{render_measured(value, '')}</td>"
        note = f" ({coverage})" if coverage else ""
        return f'<td><span class="{get_badge_class(value)}">{value:.2f}</span>{note}</td>'

    def group_cell(perf: CandidatePerformance) -> str:
        return score(perf.score_mean, partial_coverage(perf.tests_measured, perf.tests))

    groups = frontiers.group_stats
    rows = [
        f"<tr><td>{html.escape(row.candidate)}</td>" + score(row.task, row.coverage)
        + "".join(group_cell(stats[row.candidate]) for stats in groups.values())
        + "</tr>"
        for row in frontiers.ranking
    ]
    headers = "".join(f"<th>{html.escape(name)}</th>" for name in groups)
    return (
        '<div class="score-scroll"><table class="score-table score-matrix">'
        "<caption>Mean task score by group. Mean is the mean of the group means, so every "
        "group weighs the same. A count of tests marks a mean that leaves some out, which is "
        "not comparable with the others.</caption>"
        f"<thead><tr><th>Candidate</th><th>Mean</th>{headers}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def generate_html_report(
    project_dir: str,
    results: list[TestCaseResult],
    candidates: list[Candidate],
    verdict_text: str | None,
    global_criteria: GlobalCriteria,
    judge_config: JudgeConfig,
    filename: str = "report_benchmark.html",
    frontiers: FrontierPanels | None = None,
) -> str:
    """Render the full HTML report and write it under Report/.

    Same inputs as generate_json_report, the JSON alternative renderer — both
    read the pooled figures from pool_by_candidate and the reasoning profile
    from aggregate_reasoning_stats, so the two surfaces cannot disagree.

    This is the only surface with the colour-coded reasoning traces; the
    other three output modes (md, json, winner_only) are cheaper renderings
    of the same underlying results.

    Args:
        project_dir: Path to the benchmark project directory.
        results: Completed test case results, reasoning already attached.
        candidates: Resolved candidate configurations.
        verdict_text: The verdict as stored, grouped JSON or plain text, or
            None for a report of charts and tables alone.
        global_criteria: The project's global criteria.
        judge_config: The project's judge configuration.
        filename: Report file name, written under ``Report/``.
        frontiers: The efficiency-frontier panels, from frontier.build_panels.
            None computes them with the default settings, as if the project
            had no group_clusters.json.

    Returns:
        Path to the written HTML file.
    """
    if frontiers is None:
        frontiers = build_panels(candidates, results)
    verdict_data = parse_grouped_verdict(verdict_text) if verdict_text is not None else None
    is_grouped = verdict_data is not None
    show_tables = frontiers.include_score_tables

    # One aggregation for every surface: the same pooled records the verdict
    # payload reads. This used to be a second, hand-rolled copy returning raw
    # dicts, which is why the cost-per-point figure could only live in the
    # template instead of on the record it describes.
    stats = pool_by_candidate(candidates, results)

    def beside(figure: str, table: str) -> str:
        return f'<div class="score-row">{figure}{table}</div>' if table else figure

    def group_section(name: str) -> str:
        # Looked up by name: a stored verdict may predate a group rename, and a
        # group with no panel simply gets no plot and no table.
        panel = frontiers.group_panel(name)
        if panel is None:
            return ""
        table = (
            render_score_table(frontiers.group_stats[panel.name], f"{panel.name}: every candidate")
            if show_tables else ""
        )
        return beside(render_panel_html(panel), table)

    if is_grouped:
        verdict_html = ""
        for g in verdict_data["groups"]:
            # Escaped: this whole string reaches the template through |safe,
            # and the group name is author-written free text.
            group_name = html.escape(str(g["group_name"]))
            verdict_html += f"<details>\n<summary><strong>Verdict for Group: {group_name}</strong></summary>\n<div style='padding-top: 10px;'>\n"
            verdict_html += md_to_html(g["verdict"])
            verdict_html += group_section(str(g["group_name"]))
            verdict_html += "\n</div>\n</details>\n<br>\n"
        verdict_html += "<details open>\n<summary><strong>Global Verdict</strong></summary>\n<div style='padding-top: 10px;'>\n"
        verdict_html += md_to_html(verdict_data["global_verdict"])
        if show_tables:
            verdict_html += render_group_matrix(frontiers)
        verdict_html += render_panel_html(frontiers.overall)
        verdict_html += "\n</div>\n</details>"
    elif verdict_text is None and len(frontiers.groups) > 1:
        # The grouped report's figures without its text, overview first.
        verdict_html = render_group_matrix(frontiers) if show_tables else ""
        verdict_html += render_panel_html(frontiers.overall)
        for panel in frontiers.groups:
            verdict_html += (
                f"<details open><summary><strong>{html.escape(panel.name)}</strong></summary>"
                f"{group_section(panel.name)}</details>\n"
            )
    else:
        verdict_html = md_to_html(verdict_text or "")
        table = (
            render_score_table(stats, "Every candidate, pooled across all test cases")
            if show_tables else ""
        )
        verdict_html += beside(render_panel_html(frontiers.overall), table)
        # Groups without per-group verdicts still get their panels, folded
        # away: there is no verdict for each one to sit under.
        if len(frontiers.groups) > 1:
            verdict_html += (
                "<details><summary><strong>Efficiency frontier by group</strong></summary>"
                + render_panels_grid(frontiers.groups) + "</details>"
            )
    frontier_clusters_html = render_panels_grid(frontiers.clusters) if frontiers.clusters else ""

    reasoning_stats = {
        name: {
            label: aggregate_reasoning_stats(analyses)
            for label, analyses in perf.reasoning_profiles.items()
        }
        for name, perf in stats.items()
    }

    template_text = importlib.resources.files("prompttestenv").joinpath("templates/report_template.html").read_text(encoding="utf-8")
    env = jinja2.Environment(autoescape=True)
    # Pipe-friendly argument order (text | measured(value)), swapped from
    # render_measured's own (value, text): the -1/"not measured" wording is
    # decided in one place (models.render_measured) for both the verdict
    # payload and this template, so the two surfaces cannot show different
    # text for the same sentinel.
    env.filters["measured"] = lambda text, value: render_measured(value, text)
    env.globals["mean_std"] = format_mean_std
    template = env.from_string(template_text)
    html_content = template.render(
        project_name=project_name(project_dir),
        verdict_html=verdict_html,
        has_verdict=verdict_text is not None,
        frontier_clusters_html=frontier_clusters_html,
        candidates=candidates,
        results=results,
        stats=stats,
        global_criteria=global_criteria,
        judge_config=judge_config,
        reasoning_stats=reasoning_stats,
        reasoning_analysis_enabled=judge_config.reasoning_enabled,
        reasoning_dimensions=get_app_config().reasoning_schema.dimensions,
        get_badge_class=get_badge_class,
        format_thinking_value=format_thinking_value,
        build_trace_segments=build_trace_segments,
        format_cost_per_point=format_cost_per_point,
        format_temperature=format_temperature,
    )
    report_dir = os.path.join(project_dir, "Report")
    os.makedirs(report_dir, exist_ok=True)
    html_file = os.path.join(report_dir, filename)
    # A model can return half of a surrogate pair, which UTF-8 cannot hold.
    with open(html_file, "w", encoding="utf-8", errors="replace") as f:
        f.write(html_content)
    return html_file
