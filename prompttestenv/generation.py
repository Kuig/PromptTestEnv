from __future__ import annotations

import time

import prompttestenv.logger as logger
from prompttestenv.api import (
    ModelRefusalError,
    UnsupportedFileError,
    call_with_timeout,
    get_llm_response,
    release_previous_candidate,
    warm_up_for_run,
)
from prompttestenv.config import get_app_config
from prompttestenv.fingerprints import gen_inputs
from prompttestenv.progress import (
    GEN_ERROR_TEXT, GEN_TIMEOUT_TEXT, GEN_UNSUPPORTED_TEXT, ProgressState, RunKey,
    append_event, generation_fault,
)
from prompttestenv.models import (
    Candidate, TestCaseResult, CandidatePerformance, GenerationOutcome, JudgeConfig, LlmResult,
    apply_gen_event, format_temperature,
)

# Candidate generation does not retry: a retry lands on the measured elapsed
# time, and several retries of a transient failure can burst
# max_response_timeout_seconds. A failed generation is left for resume /
# --retry-errors to redo instead.
GENERATION_MAX_RETRIES = 0


def _placeholder(text: str) -> LlmResult:
    """A result standing in for an answer that was never obtained.

    Its token counts are the -1 "not measured" sentinel rather than 0: no call
    completed, so nothing was counted, and a 0 would drag tokens_mean down as if
    the model had answered in no tokens at all. calculate_stats filters it out,
    and the per-repetition lists keep their length, so the zip-by-index in
    CandidatePerformance._cost_ratios stays aligned.
    """
    return LlmResult(text=text, output_tokens=-1, reasoning_tokens=-1)



def _pending_tests(
    cand_id: str,
    results: list[TestCaseResult],
    repetitions: int,
    progress_state: ProgressState,
    redo_keys: frozenset[RunKey] = frozenset(),
) -> list[TestCaseResult]:
    """The test cases this candidate still has generation work left for.

    A resumed run must not pay to warm up a candidate whose every repetition is
    already in the log, and must not upload the attachments of a test case it
    will never call again.

    A key being logged is not on its own enough to call it done: a key in
    redo_keys is about to be called again, so it counts as pending here too.
    Otherwise a --retry-errors run would charge the SDK import, the handshake
    and every attachment upload to the retried call's own elapsed time.

    Args:
        cand_id: Candidate name.
        results: All test case results, in declaration order.
        repetitions: Repetitions configured for this run.
        progress_state: Resume state built from progress.jsonl.
        redo_keys: Keys that will be generated again despite being logged.

    Returns:
        The results holding at least one (cand_id, test_id, rep) key that is
        not yet completed or is due to be redone, in declaration order.
    """
    return [
        test_result
        for test_result in results
        if any(
            RunKey(cand_id, test_result.test_id, rep) not in progress_state.completed_gen
            or RunKey(cand_id, test_result.test_id, rep) in redo_keys
            for rep in range(repetitions)
        )
    ]


def _warm_up_candidate(
    cand: Candidate,
    results: list[TestCaseResult],
    repetitions: int,
    progress_state: ProgressState,
    redo_keys: frozenset[RunKey] = frozenset(),
    max_response_timeout_seconds: float | None = None,
) -> None:
    """Pay this candidate's one-off provider costs before the clock starts.

    Runs outside the timed block so the SDK import, the client construction,
    the TLS handshake and every attachment upload are not charged to whichever
    candidate happens to go first. The upload cache lives on the provider
    instance shared by every candidate, so handing each one its full list of
    attachments is idempotent: the first candidate uploads, the rest get the
    cached reference without a round-trip.

    Args:
        cand: The candidate about to be timed.
        results: All test case results, in declaration order.
        repetitions: Repetitions configured for this run.
        progress_state: Resume state built from progress.jsonl.
        redo_keys: Keys that will be generated again despite being logged, so
            a candidate whose only outstanding work is a retry is still warmed.
        max_response_timeout_seconds: Bound this candidate's calls run under,
            used as the load's own timeout so a slow local model is not cut off
            by the client's default.
    """
    if not get_app_config().warmup.enabled:
        return

    pending = _pending_tests(cand.name, results, repetitions, progress_state, redo_keys)
    if not pending:
        return

    # dict.fromkeys: de-duplicated, declaration order preserved. A file shared
    # by several test cases is uploaded once anyway, but sending it once is
    # also what the log should show.
    media = list(dict.fromkeys(
        path for test_result in pending for path in test_result.media_file_paths
    ))

    t_start = time.time()
    if warm_up_for_run(
        cand.provider,
        cand.model,
        media or None,
        max_response_timeout_seconds=max_response_timeout_seconds,
    ):
        detail = f", {len(media)} attachment(s)" if media else ""
        logger.log_metric(f"Warmed up in {time.time() - t_start:.2f}s{detail}.")
    else:
        # The client does not tell the two cases apart, and its own warning is
        # silenced by the shipped logging level.
        logger.log_info(
            "Not warmed up: there was nothing to prepare, or it failed. In the "
            "second case the first response time includes the start-up costs."
        )


def run_generation_phase(
    candidates: list[Candidate],
    results: list[TestCaseResult],
    judge_config: JudgeConfig,
    project_dir: str,
    progress_state: ProgressState,
    redo_keys: frozenset[RunKey] = frozenset(),
) -> list[GenerationOutcome]:
    """Execute Phase 1: generate LLM responses for all candidates x test cases.

    Args:
        candidates: Resolved candidate configurations.
        results: Initialized test case result objects.
        judge_config: JudgeConfig instance.
        project_dir: Benchmark project directory path.
        progress_state: Current progress state (for resume support).
        redo_keys: Keys to generate again even though the log already holds
            them, because what it holds is a failure placeholder rather than a
            real answer. The new event is appended and supersedes the old one.

    Returns:
        List of pending evaluation outcomes.
    """
    logger.log_separator()
    logger.log_info("PHASE 1: Response Generation")

    for test_result in results:
        for cand in candidates:
            if cand.name not in test_result.candidates_perf:
                test_result.candidates_perf[cand.name] = CandidatePerformance()

    pending_evals = []

    repetitions = judge_config.repetitions
    timeout_val = judge_config.max_response_timeout_seconds
    rep_delay = judge_config.repetition_delay_seconds

    for cand in candidates:
        cand_id = cand.name
        provider = cand.provider
        logger.log_ai(
            f"Generation with: {cand_id} [{cand.model}, {provider}, T={format_temperature(cand.temperature)}]"
        )

        # Before the clock, and before this candidate's model is loaded: the
        # previous one is pinned until something lets it go.
        release_previous_candidate(provider, cand.model)
        _warm_up_candidate(
            cand, results, repetitions, progress_state, redo_keys, timeout_val
        )

        sys_instr = cand.resolved_system_instruction
        thinking = cand.thinking

        for test_result in results:
            logger.log_action(f"Test: {test_result.test_id}...")
            cand_perf = test_result.candidates_perf[cand_id]

            for rep in range(repetitions):
                prefix = f"[Rep {rep + 1}/{repetitions}] " if repetitions > 1 else ""

                # Resume logic
                key = RunKey(cand_id, test_result.test_id, rep)
                if key in progress_state.completed_gen and key not in redo_keys:
                    # .get throughout: a log written before a field existed is
                    # still a log this run can resume from, and half these
                    # reads already tolerated that while the other half raised
                    # KeyError two lines away.
                    event = progress_state.gen_events[key]
                    apply_gen_event(cand_perf, event)
                    pending_evals.append(GenerationOutcome(
                        cand_id=cand_id,
                        cand_model=cand.model,
                        test_result=test_result,
                        cand_perf=cand_perf,
                        output=event.get("output", ""),
                        rep=rep,
                        repetitions=repetitions,
                        fault=generation_fault(event),
                    ))
                    logger.log_info(f"{prefix}Resumed from log.")
                    continue

                t_start = time.time()
                failure = None
                refused = False
                try:
                    result, timed_out = call_with_timeout(
                        get_llm_response,
                        fn_kwargs=dict(
                            provider=provider,
                            model_name=cand.model,
                            system_instruction=sys_instr,
                            user_prompt=test_result.prompt,
                            local_media_paths=test_result.media_file_paths or None,
                            temp=cand.temperature,
                            response_mime_type=(
                                "application/json" if test_result.json_output else None
                            ),
                            thinking=thinking,
                            disable_safety=cand.disable_safety,
                            max_response_timeout_seconds=timeout_val,
                            max_retries=GENERATION_MAX_RETRIES,
                        ),
                        timeout=timeout_val,
                    )
                except ModelRefusalError as exc:
                    # A measured outcome, not a failure: the model was asked and
                    # declined, and asking again gets the same answer. Whatever
                    # it produced before the refusal is its response, judged as
                    # any other, and the event says it was a refusal.
                    # No usage comes back with a refusal, so tokens are -1.
                    result = LlmResult(text=exc.partial_text or "", output_tokens=-1,
                                       reasoning_tokens=-1)
                    timed_out, refused = False, True
                    failure = f"{type(exc).__name__}: {exc}"
                    logger.log_warning(f"{prefix}Refused: {failure}")
                except UnsupportedFileError as exc:
                    # Raised before anything was sent: this candidate cannot be
                    # given this test's attachment, so the test is skipped for it.
                    result, timed_out = _placeholder(GEN_UNSUPPORTED_TEXT), False
                    failure = f"{type(exc).__name__}: {exc}"
                    logger.log_warning(f"{prefix}Skipped: {failure}")
                except Exception as exc:
                    # call_ai raises once its retries are spent, and this phase
                    # passes GENERATION_MAX_RETRIES = 0, so a single 429 or a
                    # dropped connection used to end the whole benchmark with a
                    # traceback. A placeholder instead makes the sentence above
                    # ("a failed generation is left for resume / --retry-errors
                    # to redo") true of every failure and not only of timeouts.
                    failure = f"{type(exc).__name__}: {exc}"
                    # The provider's own timer expires with ours, so its
                    # exception can land first. Whatever it says, the model has
                    # used up its time.
                    timed_out = time.time() - t_start >= timeout_val
                    if not timed_out:
                        result = _placeholder(GEN_ERROR_TEXT)
                        logger.log_error(f"{prefix}Generation failed: {failure}")

                if timed_out:
                    result = _placeholder(GEN_TIMEOUT_TEXT)
                    elapsed = timeout_val
                    logger.log_warning(f"{prefix}Timeout hit ({timeout_val}s).")
                elif refused:
                    # The model did take this long to decline: a measurement.
                    elapsed = time.time() - t_start
                elif failure is not None:
                    # -1, not the real wall clock, and unlike the timeout above,
                    # which stores its deadline. A timeout is a measurement (the
                    # model took at least that long); a provider error that came
                    # back in 0.3s measures nothing about the model, and letting
                    # it into times would drag time_mean down. calculate_stats
                    # filters anything below zero.
                    elapsed = -1.0
                else:
                    elapsed = time.time() - t_start
                output = result.text
                tokens = result.output_tokens
                reasoning_tokens = result.reasoning_tokens

                if failure is None:
                    logger.log_metric(f"{prefix}Generated ({elapsed:.2f}s) — tokens: {tokens}")

                event = {
                    "type": "gen",
                    "cand_id": cand_id,
                    "test_id": test_result.test_id,
                    "rep": rep,
                    "output": output,
                    "tokens": tokens,
                    "reasoning_tokens": reasoning_tokens,
                    "reasoning_text": result.reasoning_text,
                    "reasoning_is_summary": result.reasoning_is_summary,
                    "elapsed": elapsed,
                    "inputs": gen_inputs(cand, test_result),
                }
                if result.finish_reason is not None:
                    event["finish_reason"] = result.finish_reason
                if result.truncated:
                    logger.log_warning(f"{prefix}Cut off: the model ran out of output tokens.")
                if refused:
                    event["refused"] = True
                if failure is not None:
                    # Diagnostic only, and kept out of "output" on purpose:
                    # is_failed_gen compares the payload by equality, and the
                    # judge would otherwise score the exception text.
                    event["error"] = failure
                apply_gen_event(cand_perf, event)

                pending_evals.append(GenerationOutcome(
                    cand_id=cand_id,
                    cand_model=cand.model,
                    test_result=test_result,
                    cand_perf=cand_perf,
                    output=output,
                    rep=rep,
                    repetitions=repetitions,
                    fault=generation_fault(event),
                ))

                append_event(project_dir, event)

                if rep_delay > 0 and rep < repetitions - 1:
                    time.sleep(rep_delay)

    return pending_evals
