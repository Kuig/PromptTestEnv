"""Phase 3: reasoning-trace analysis over an existing progress log.

This phase reads the traces already stored in ``progress.jsonl`` by the
generation phase, so it makes no generation and no judging calls of its own and
can be re-run as often as the schema is retuned. No fingerprint covers the
reasoning settings (see fingerprints.py) for the same reason: iterating on how
traces are measured must not cost a re-run of every candidate.

Results are appended as their own ``"reasoning"`` events rather than nested
inside the ``"eval"`` records, which is what makes them independently resumable.
"""
from __future__ import annotations

import time
from collections.abc import Iterable

import prompttestenv.logger as logger
from prompttestenv.api import is_local_provider, preload_model_for_run
from prompttestenv.models import (
    REASONING_SCOPE_ALL,
    REASONING_SCOPE_BEST,
    REASONING_SCOPE_BEST_WORST,
    REASONING_SCOPE_NONE,
    REASONING_SCOPE_WORST,
    JudgeConfig,
    ReasoningStats,
    ShownRepetition,
    TestCaseResult,
)
from prompttestenv.progress import ProgressState, RunKey, append_event, is_failed_gen
from prompttestenv.reasoning import analyze_reasoning

_SCOPE_LOG_TEXT = {
    REASONING_SCOPE_BEST: "the highest-scoring repetition",
    REASONING_SCOPE_WORST: "the lowest-scoring repetition",
    REASONING_SCOPE_BEST_WORST: "the highest- and the lowest-scoring repetition",
}


def _best_key(
    keys: list[RunKey],
    eval_events: dict[RunKey, dict],
) -> RunKey:
    """Pick the highest-scoring repetition out of one candidate x test group.

    Sole definition of "best" in the codebase. Two questions get asked of it,
    each over its own key set: attach_best_and_worst asks it over every
    repetition, to decide which response the report shows; _scope_keys asks it
    over traced keys only, to decide what is worth spending a judge call on.

    A repetition whose evaluation is missing or failed scores -1 and therefore
    loses to any evaluated one; ties go to the earliest repetition, so the
    choice stays deterministic when scores are missing or identical.

    Args:
        keys: Non-empty list of (candidate, test_id, repetition) keys.
        eval_events: Eval events keyed the same way.

    Returns:
        The winning key.
    """
    return max(keys, key=lambda k: (_score(k, eval_events), -k[2]))


def _worst_key(
    keys: list[RunKey],
    eval_events: dict[RunKey, dict],
    gen_events: dict[RunKey, dict],
) -> RunKey | None:
    """Pick the lowest-scoring repetition out of one candidate x test group.

    Sole definition of "worst", asked over the same two key sets as _best_key.
    It must score below the best one, so a tie has no worst. Two kinds of
    repetition never qualify: one with no measured score, and a timeout or
    provider error, which holds no answer of the model. A blank response with a
    trace is an answer (a model that ran out of context while thinking); one
    without a trace is picked only when nothing else scored below the best.

    Args:
        keys: Non-empty list of (candidate, test_id, repetition) keys.
        eval_events: Eval events keyed the same way.
        gen_events: Generation events keyed the same way.

    Returns:
        The worst key, the earliest one on a tie, or None when there is none.
    """
    lower = [
        k for k in _scored_below_best(keys, eval_events) if not is_failed_gen(gen_events[k])
    ]
    with_content = [
        k for k in lower
        if _text(gen_events[k], "output") or _text(gen_events[k], "reasoning_text")
    ]
    pool = with_content or lower
    if not pool:
        return None
    return min(pool, key=lambda k: (_score(k, eval_events), k[2]))


def _scored_below_best(keys: list[RunKey], eval_events: dict[RunKey, dict]) -> list[RunKey]:
    """The keys with a measured score lower than the best one's."""
    top = _score(_best_key(keys, eval_events), eval_events)
    return [k for k in keys if 0 <= _score(k, eval_events) < top]


def _score(key: RunKey, eval_events: dict[RunKey, dict]) -> float:
    """A repetition's task score, -1 when it was not evaluated."""
    return eval_events.get(key, {}).get("score", -1)


def _text(event: dict, name: str) -> str:
    """A text field of an event without surrounding blanks, "" when absent or null."""
    return (event.get(name) or "").strip()


def _by_group(keys: Iterable[RunKey]) -> dict[tuple[str, str], list[RunKey]]:
    """Split keys by (candidate, test_id), keeping their order."""
    groups: dict[tuple[str, str], list[RunKey]] = {}
    for key in keys:
        groups.setdefault((key[0], key[1]), []).append(key)
    return groups


def attach_best_and_worst(
    results: list[TestCaseResult],
    eval_events: dict[RunKey, dict],
    gen_events: dict[RunKey, dict],
) -> None:
    """Populate best, worst and worst_note in place.

    The single computation of "which repetitions does the report show", in one
    pass after every event for the run is loaded rather than chased one event
    at a time.

    Runs over every repetition gen_events holds for a (candidate, test) pair,
    traced or not: the choice is about the response, and attach_reasoning then
    adds the trace of whatever was chosen here.

    When every evaluation in a group failed, best is still that group's
    earliest response rather than blank: the -1/"not measured" score rendered
    beside it says the evaluation failed, so the text is never mistaken for a
    real result and the failure does not go undisplayed.

    Args:
        results: Test case results to populate.
        eval_events: Eval events keyed by (candidate, test_id, repetition).
        gen_events: Generation events keyed the same way.
    """
    groups = _by_group(gen_events)
    for row in results:
        for cand_id, perf in row.candidates_perf.items():
            keys = groups.get((cand_id, row.test_id))
            if not keys:
                continue
            perf.best = _shown(_best_key(keys, eval_events), eval_events, gen_events)
            worst_key = _worst_key(keys, eval_events, gen_events)
            if worst_key is None:
                perf.worst = None
                perf.worst_note = _no_worst_note(keys, eval_events)
            else:
                perf.worst = _shown(worst_key, eval_events, gen_events)
                perf.worst_note = ""


def _shown(
    key: RunKey, eval_events: dict[RunKey, dict], gen_events: dict[RunKey, dict],
) -> ShownRepetition:
    """Collect one repetition's response and evaluation, without its trace."""
    gen_event = gen_events[key]
    eval_event = eval_events.get(key, {})
    return ShownRepetition(
        rep=key[2],
        score=eval_event.get("score", -1),
        global_score=eval_event.get("global_score", -1),
        output=gen_event.get("output") or "",
        reason=eval_event.get("reason", ""),
        global_reason=eval_event.get("g_reason", ""),
        only_reasoning=not _text(gen_event, "output") and bool(_text(gen_event, "reasoning_text")),
    )


def _no_worst_note(keys: list[RunKey], eval_events: dict[RunKey, dict]) -> str:
    """Say why a group has no worst repetition, "" when there was nothing to compare."""
    if _scored_below_best(keys, eval_events):
        return "No worst response: the lower-scoring repetitions are timeouts or provider errors."
    measured = [score for score in (_score(k, eval_events) for k in keys) if score >= 0]
    if len(measured) > 1:
        return f"No worst response: every scored repetition has the same task score ({measured[0]:g})."
    return ""


def _scope_keys(
    gen_events: dict[RunKey, dict],
    eval_events: dict[RunKey, dict],
    scope: str,
) -> dict[str, list[RunKey]]:
    """Apply a reasoning_analysis scope: which traces belong to which profile.

    The single place the scope is applied, both to decide what to analyse and
    to decide which stored analyses a profile averages, so the figures always
    describe what their label says.

    A test with no distinct worst repetition contributes its best one to the
    worst profile too. Both profiles then cover the same tests, and a gap
    between them is about the reasoning rather than about which tests happen to
    have uneven results.

    Args:
        gen_events: Generation events, the source of the traces.
        eval_events: Eval events keyed the same way.
        scope: One of REASONING_SCOPES.

    Returns:
        Profile label ("best", "worst" or "all") to sorted keys. The same key
        can sit under two labels. Empty when the scope is "none".
    """
    if scope == REASONING_SCOPE_NONE:
        return {}
    traced = [key for key, event in gen_events.items() if _text(event, "reasoning_text")]
    if scope == REASONING_SCOPE_ALL:
        return {REASONING_SCOPE_ALL: sorted(traced)}

    groups = _by_group(traced).values()
    selected = {}
    if scope in (REASONING_SCOPE_BEST, REASONING_SCOPE_BEST_WORST):
        selected[REASONING_SCOPE_BEST] = sorted(_best_key(g, eval_events) for g in groups)
    if scope in (REASONING_SCOPE_WORST, REASONING_SCOPE_BEST_WORST):
        selected[REASONING_SCOPE_WORST] = sorted(
            _worst_key(g, eval_events, gen_events) or _best_key(g, eval_events) for g in groups
        )
    return selected


def keys_to_analyze(
    progress_state: ProgressState,
    scope: str,
    force_reanalyze: bool,
    force_keys: frozenset[RunKey] = frozenset(),
) -> list[RunKey]:
    """List the traces this run should spend judge calls on.

    Args:
        progress_state: ProgressState snapshot holding gen, eval and reasoning events.
        scope: One of REASONING_SCOPES.
        force_reanalyze: If True, include traces that already have an analysis.
        force_keys: Keys whose trace was regenerated in this run, so any
            analysis already stored for them describes text that no longer
            exists (its unit offsets would resolve into the wrong string).
            Belt and braces: a regenerated key is a generation placeholder,
            and those carry an empty trace, so today no analysis can exist for
            one. This drops the dependency on that invariant, which lives in
            generation.py rather than here.

    Returns:
        Keys into progress_state.gen_events, in a stable order, each one once.
    """
    selected = _scope_keys(progress_state.gen_events, progress_state.eval_events, scope)
    return [
        key
        for key in sorted({key for keys in selected.values() for key in keys})
        if force_reanalyze
        or key in force_keys
        or key not in progress_state.reasoning_events
    ]


def run_analysis_phase(
    results: list[TestCaseResult],
    judge_config: JudgeConfig,
    project_dir: str,
    progress_state: ProgressState,
    force_reanalyze: bool = False,
    force_keys: frozenset[RunKey] = frozenset(),
    system_prompts: dict[str, str] | None = None,
) -> dict[RunKey, dict]:
    """Analyze the stored reasoning traces that have no analysis yet.

    Which traces those are depends on judge_config.reasoning_analysis: "all"
    covers every repetition, "best" and "worst" one per test, "best+worst" at
    most two, the repetitions the report shows. Analyses already in the log are
    kept and reused either way, so narrowing the scope never discards work
    already paid for, and widening it later fills in only what is missing.

    Args:
        results: Test case results, used to recover each test's prompt and
            criteria. The judge needs them to tell a model restating the
            request apart from one reasoning about it.
        judge_config: JudgeConfig carrying the reasoning_judge settings.
        project_dir: Benchmark project directory path.
        progress_state: ProgressState snapshot holding the gen and reasoning events.
        force_reanalyze: If True, recompute analyses that already exist.
        force_keys: Keys whose trace was regenerated in this run, recomputed
            even when an analysis exists. See keys_to_analyze.
        system_prompts: Candidate name to the system prompt it runs with. The
            judge sees it beside the task, since a tone or a format assigned
            there is part of the request.

    Returns:
        Mapping of (candidate, test_id, repetition) to reasoning event dicts,
        covering both pre-existing and newly computed analyses.
    """
    logger.log_separator()
    logger.log_info("PHASE 3: Reasoning Analysis")

    tests_by_id = {row.test_id: row for row in results}
    analyzed: dict[RunKey, dict] = dict(progress_state.reasoning_events)

    scope = judge_config.reasoning_analysis
    pending = [
        (key, progress_state.gen_events[key])
        for key in keys_to_analyze(progress_state, scope, force_reanalyze, force_keys)
    ]
    if scope in _SCOPE_LOG_TEXT:
        logger.log_info(f"Scope '{scope}': analyzing only {_SCOPE_LOG_TEXT[scope]} of each test.")
    if not pending:
        logger.log_info("No reasoning traces to analyze.")
        return analyzed

    rj = judge_config.reasoning_judge
    if is_local_provider(rj.provider):
        logger.log_info(
            f"Reasoning judge '{rj.model}' is local: dimension calls run sequentially."
        )
        preload_model_for_run(rj.provider, rj.model, context_size=rj.context_size)

    delay = judge_config.evaluation_delay_seconds
    for position, (key, event) in enumerate(pending):
        cand_id, test_id, rep = key
        test_result = tests_by_id.get(test_id)
        if test_result is None:
            logger.log_warning(f"Test '{test_id}' is no longer configured. Skipping its analysis.")
            continue

        logger.log_action(f"Analyzing trace: {cand_id} / {test_id} [rep {rep + 1}]...")
        stats = analyze_reasoning(
            event["reasoning_text"],
            judge_config,
            candidate_response=event.get("output", ""),
            user_prompt=test_result.prompt,
            criteria=test_result.criteria,
            reasoning_is_summary=event.get("reasoning_is_summary"),
            system_prompt=(system_prompts or {}).get(cand_id, ""),
        )
        if stats is None:
            continue

        record = {
            "type": "reasoning",
            "cand_id": cand_id,
            "test_id": test_id,
            "rep": rep,
            **stats.to_dict(),
        }
        append_event(project_dir, record)
        analyzed[key] = record

        logger.log_metric(
            "  " + " | ".join(
                f"{dim} {stats.coverage(dim) * 100:.0f}%"
                for dim in ("framing", "solving", "presentation")
                if stats.coverage(dim) >= 0
            )
            + f" | density {stats.density:.2f} | align {stats.alignment_score}/10"
        )

        if delay > 0 and position < len(pending) - 1:
            time.sleep(delay)

    return analyzed


def attach_reasoning(
    results: list[TestCaseResult],
    reasoning_events: dict[RunKey, dict],
    eval_events: dict[RunKey, dict],
    gen_events: dict[RunKey, dict],
    scope: str,
) -> None:
    """Populate the reasoning fields of every CandidatePerformance in place.

    The profiles average only the analyses the current scope covers. The log
    may hold more, left over from a wider scope, and averaging those in would
    make the figures disagree with the scope the report states.

    The traces shown are a different matter: they belong to the repetitions
    attach_best_and_worst already chose, so call that first. Each one appears
    whenever its analysis exists, in scope or not, and a repetition without one
    shows no trace rather than borrowing another's.

    Args:
        results: Test case results to populate.
        reasoning_events: Reasoning events keyed by (candidate, test_id, repetition).
        eval_events: Eval events, used to apply the scope.
        gen_events: Generation events, used to recover the trace text itself.
        scope: One of REASONING_SCOPES, the project's reasoning_analysis.
    """
    selected = {
        label: _by_group(key for key in keys if key in reasoning_events)
        for label, keys in _scope_keys(gen_events, eval_events, scope).items()
    }
    for row in results:
        for cand_id, perf in row.candidates_perf.items():
            perf.reasoning_profiles = {
                label: [reasoning_events[key] for key in groups[(cand_id, row.test_id)]]
                for label, groups in selected.items()
                if (cand_id, row.test_id) in groups
            }
            for shown in (perf.best, perf.worst):
                if shown is None:
                    continue
                key = RunKey(cand_id, row.test_id, shown.rep)
                if key in reasoning_events:
                    shown.reasoning_analysis = ReasoningStats.from_dict(reasoning_events[key])
                    shown.reasoning_text = gen_events.get(key, {}).get("reasoning_text", "")
