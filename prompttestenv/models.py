from __future__ import annotations

import json
import os
import statistics
import tempfile
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path

import prompttestenv.logger as logger
from prompttestenv.progress import (
    FAULT_MODEL, FAULT_PROVIDER, GEN_TIMEOUT_TEXT, generation_fault,
)

DEFAULT_GROUP = "Default group"
JUDGE_TYPE_LLM = "llm-judge"
JUDGE_TYPE_SIMILARITY = "similarity"
JUDGE_TYPE_ASSERT = "assert"
GLOBAL_MODE_NONE = "none"

# How much of a run the reasoning-analysis phase covers, cheapest first. "best"
# and "worst" analyse one repetition of each candidate x test, the ones the
# report shows, and cost `repetitions` times less than "all". "best+worst"
# measures both and keeps them as two separate profiles.
REASONING_SCOPE_NONE = "none"
REASONING_SCOPE_BEST = "best"
REASONING_SCOPE_WORST = "worst"
REASONING_SCOPE_BEST_WORST = "best+worst"
REASONING_SCOPE_ALL = "all"
REASONING_SCOPES = (
    REASONING_SCOPE_NONE, REASONING_SCOPE_BEST, REASONING_SCOPE_WORST,
    REASONING_SCOPE_BEST_WORST, REASONING_SCOPE_ALL,
)

# The report formats every entry point offers. "md" is the verdict alone, "json"
# the machine-readable twin of the HTML (see report.schema.json), "winner_only"
# writes no file at all.
#
# Here rather than in __main__ because argparse used to be the ONLY gate: the
# library, the MCP server and the GUI each accepted any string and fell through
# to HTML, so an agent asking for "markdown" got a full HTML report and no
# warning. Here rather than in runner because build_parser() needs it at module
# level, and importing runner there would drag jinja2 and unified_ai_client into
# the startup of every subcommand.
OUTPUT_MODES = ("html", "md", "json", "winner_only")

# The default value of a candidate's `role`, a free-text label that groups
# candidates for the efficiency frontiers: each role gets a frontier of its own
# (see frontier.py), and nothing else in the run reads it, so changing one
# outdates no stored result.
CANDIDATE_ROLE_CANDIDATE = "candidate"

# Axes of the reasoning profile. Mirrored as fields on ReasoningUnit and
# ReasoningStats as real fields rather than a dict, so changing this
# tuple is a code change, not a config change: config.json may reword a
# dimension's definition or colour, but not invent a new one.
REASONING_DIMENSIONS: tuple[str, ...] = ("framing", "solving", "presentation")


def _write_json_atomic(
    path: Path, data, *, trailing_newline: bool = True, newline: str = "\n"
) -> None:
    """Write JSON to `path` atomically, byte-faithfully.

    These files are written by hand and versioned, so an edit must not reformat
    what it does not change (see projectio.py). Every formatting choice here is
    therefore explicit rather than left to a default:

    - ``newline`` is never left to the platform. Python would otherwise turn
      every ``\\n`` into ``\\r\\n`` on Windows. Callers pass whatever the file
      already used (a repo checked out with ``core.autocrlf`` genuinely holds
      CRLF), and ``"\\n"`` for a file being created.
    - ``ensure_ascii=False`` keeps non-ASCII prompts readable instead of
      escaping them.
    - ``trailing_newline`` is likewise preserved from what the file had:
      ``json.dump`` writes none, and the shipped templates disagree among
      themselves.

    The temp file is created in the target's own directory so ``os.replace``
    stays within one volume, which is what makes it atomic.

    Args:
        path: Destination file.
        data: Any JSON-serialisable value.
        trailing_newline: Whether to end the file with a newline.
        newline: Line terminator to write, ``"\\n"`` or ``"\\r\\n"``.

    Raises:
        OSError: If the file cannot be written or replaced (a locked target, as
            OneDrive and some antivirus products can produce, arrives here as
            PermissionError).
    """
    path = Path(path)
    fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline=newline) as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
            if trailing_newline:
                f.write("\n")
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def compute_cost_per_point(numerator: float, denominator: float) -> float:
    """Divide two run figures with the shared -1 "not measured" sentinel.

    Used both by CandidatePerformance.reasoning_cost_per_point (pooled across a
    run: mean tokens / mean score, "how much does this candidate cost overall")
    and by CandidatePerformance.mean_cost_per_point, applied once per
    repetition before averaging (this rep's own tokens / this rep's own score,
    "how much does a typical single run cost, and how much does that vary").
    The two need not agree numerically: the mean of several ratios is not the
    ratio of the means, and diverges further the more the score varies between
    repetitions.

    Args:
        numerator: E.g. reasoning tokens.
        denominator: E.g. task score.

    Returns:
        numerator / denominator, or -1.0 if either is <= 0.
    """
    if numerator <= 0 or denominator <= 0:
        return -1.0
    return numerator / denominator


def project_name(project_dir: str) -> str:
    """The benchmark's display name: the last component of its directory.

    os.path.basename alone returns "" for a path ending in a separator, which
    is exactly what shell completion produces on Windows, so a run launched as
    ``Projects/MyBench/`` gave the report an empty title and the JSON an empty
    project_name. Lives here because both renderers need it and they are
    deliberately kept free of any import of each other.

    Args:
        project_dir: Path to the benchmark project directory.

    Returns:
        The directory's own name, with any trailing separator ignored.
    """
    return os.path.basename(os.path.normpath(project_dir))


def calculate_stats(scores_list: list[float], default_val: float = 0.0) -> tuple[float, float]:
    valid_scores = [s for s in scores_list if s >= 0]
    if not valid_scores:
        return default_val, 0.0
    mean = statistics.mean(valid_scores)
    try:
        std = statistics.stdev(valid_scores)
    except statistics.StatisticsError:
        std = 0.0
    return mean, std


# AiResponse.finish_reason of a reply that ran out of tokens.
FINISH_LENGTH = "length"


# The one canonical text for the -1 "not measured" sentinel wherever a figure
# derived from it reaches a human or the verdict judge. Chosen to match
# config.json's own verdict_metadata prose ("'N/A' means not computed"), which
# a report spelling it any other way would contradict.
NOT_MEASURED = "N/A"


def format_mean_std(mean: float, std: float, form: str, unit: str = "", joiner: str = " ± ") -> str:
    """"12.3s ± 0.4s", or NOT_MEASURED when nothing was measured."""
    return render_measured(mean, f"{mean:{form}}{unit}{joiner}{std:{form}}{unit}")


def render_measured(value: float | None, text: str) -> str:
    """Render a figure that may be the -1 "not measured" sentinel (or None).

    The one place a -1/None value becomes user-facing text. Every formatter
    that used to spell "not measured" its own way ("N/A", "n/a", "not
    measured") now computes its "if it were measured" text unconditionally
    (cheap, and harmless even when it will be discarded) and lets this
    function decide whether to show it.

    Args:
        value: The raw measurement, or -1 (or None) when not measured.
        text: The text to show when value is a real (>= 0) measurement.

    Returns:
        text, or the canonical NOT_MEASURED sentinel.
    """
    return NOT_MEASURED if value is None or value < 0 else text


def partial_coverage(measured: int, tests: int) -> str:
    """"3/4 tests" when a mean leaves some tests out, "" when it covers them all.

    A mean over fewer tests is not comparable with one over all of them, so
    every surface that prints one prints this beside it.
    """
    return f"{measured}/{tests} tests" if measured < tests else ""


# How an unset temperature reads in logs and reports. Unset is not "unknown":
# it means no temperature was sent, so the model ran at its own default.
TEMPERATURE_DEFAULT = "default"


def format_temperature(value: float | None) -> str:
    """Render a configured temperature, or TEMPERATURE_DEFAULT when none is set."""
    return TEMPERATURE_DEFAULT if value is None else str(value)


@dataclass
class LlmResult:
    """One completed LLM call, as returned by api.get_llm_response().

    Replaces the positional tuple this used to be: reasoning_is_summary was
    the fifth field, and five positional values unpacked at three call sites
    is the same problem a dict would be.
    """

    text: str = ""
    output_tokens: int = 0
    reasoning_tokens: int = 0
    reasoning_text: str = ""
    reasoning_is_summary: bool = False
    # Why the reply ended, as the client reports it: None when it does not know.
    finish_reason: str | None = None

    @property
    def truncated(self) -> bool:
        """Whether the reply ran out of tokens, so its text is cut off or empty."""
        return self.finish_reason == FINISH_LENGTH


@dataclass
class GenerationOutcome:
    """One repetition's generation result, handed from phase 1 to phase 2.

    Replaces the ad hoc dict ``pending_evals`` used to carry, same precedent as
    LlmResult above. Carries only the fields evaluator.py actually reads:
    reasoning_text, reasoning_is_summary and elapsed used to ride along too
    (built into every dict, in both the resume and the live branch of
    generation.py) but nothing ever read them back off it — the "gen" event
    already written to progress.jsonl carries them for whatever does need
    them (analysis.py, reporting).
    """

    cand_id: str
    cand_model: str
    test_result: TestCaseResult
    cand_perf: CandidatePerformance
    output: str
    rep: int
    repetitions: int
    # progress.generation_fault of the event: set when output is a placeholder.
    fault: str | None = None


@dataclass
class ShownRepetition:
    """One repetition as the reports show it: the response and all that is about it.

    Everything here belongs to the same repetition, so a trace can never end up
    beside a response it did not produce. ``rep`` counts from 0 like the log and
    is -1 when there is no repetition to show; the scores use the usual -1.
    """

    rep: int = -1
    score: float = -1
    global_score: float = -1
    output: str = ""
    reason: str = ""
    global_reason: str = ""
    # Filled by analysis.attach_reasoning, only when this trace was analysed.
    reasoning_text: str = ""
    reasoning_analysis: ReasoningStats | None = None
    # True when the response is blank but the model did return a trace, which
    # is what running out of context while thinking looks like.
    only_reasoning: bool = False

    @property
    def is_empty(self) -> bool:
        """Whether the response has no text at all."""
        return not self.output.strip()


# The CandidatePerformance counts of repetitions that did not end in an ordinary
# answer: declined by the model, out of time, broken by the model, with no
# answer for a cause that is not the model's (the only ones left unscored), and
# cut off by the token limit, which are judged like any other.
OUTCOME_COUNTERS = ("refusals", "timeouts", "malfunctions", "unanswered", "truncated")


@dataclass
class CandidatePerformance:
    scores: list[float] = field(default_factory=list)
    global_scores: list[float] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)
    reasoning_tokens: list[int] = field(default_factory=list)
    times: list[float] = field(default_factory=list)
    # The analyses behind each reasoning profile, keyed by the repetitions it
    # describes: "best", "worst" or "all". "best+worst" fills two.
    reasoning_profiles: dict[str, list[dict]] = field(default_factory=dict)
    # How many repetitions ended in each of these ways (see OUTCOME_COUNTERS).
    # Counts rather than lists: nothing is averaged over them.
    refusals: int = 0
    timeouts: int = 0
    malfunctions: int = 0
    unanswered: int = 0
    truncated: int = 0
    # Set by pool_by_candidate alone: how many tests the record pools, and how
    # many of them have a task score.
    tests: int = 0
    tests_measured: int = 0

    # Chosen by analysis.attach_best_and_worst. worst is None when no
    # repetition did worse than the best one, and worst_note then says why.
    best: ShownRepetition = field(default_factory=ShownRepetition)
    worst: ShownRepetition | None = None
    worst_note: str = ""

    @property
    def score_mean(self) -> float: return calculate_stats(self.scores, default_val=-1.0)[0]

    @property
    def score_std(self) -> float: return calculate_stats(self.scores, default_val=0.0)[1]
    
    @property
    def global_score_mean(self) -> float: return calculate_stats(self.global_scores, default_val=-1.0)[0]

    @property
    def global_score_std(self) -> float: return calculate_stats(self.global_scores, default_val=0.0)[1]
    
    @property
    def tokens_mean(self) -> float: return calculate_stats(self.tokens, default_val=-1.0)[0]

    @property
    def tokens_std(self) -> float: return calculate_stats(self.tokens, default_val=0.0)[1]
    
    @property
    def reasoning_tokens_mean(self) -> float: return calculate_stats(self.reasoning_tokens, default_val=-1.0)[0]

    @property
    def reasoning_tokens_std(self) -> float: return calculate_stats(self.reasoning_tokens, default_val=0.0)[1]

    @property
    def time_mean(self) -> float: return calculate_stats(self.times, default_val=-1.0)[0]

    @property
    def time_std(self) -> float: return calculate_stats(self.times, default_val=0.0)[1]

    @property
    def reasoning_cost_per_point(self) -> float:
        """Thinking tokens spent per point of task score. Lower is better.

        The ratio of the pooled means: mean(reasoning_tokens) / mean(scores).
        See mean_cost_per_point for the mean of each repetition's OWN ratio,
        a different statistic that need not agree with this one.

        Read it as a diagnostic, never as a ranking key. The task score floors
        at 1 rather than 0 and spans only 10x, while reasoning tokens span far
        more, so the ratio is largely a token count in disguise: a candidate
        that thinks little and fails scores WELL on it.

        Returns:
            The ratio, or -1.0 ("not measured") when there is no thinking to
            price or no score to price it against. Zero is not used, since a
            real ratio can legitimately round towards it.
        """
        return compute_cost_per_point(self.reasoning_tokens_mean, self.score_mean)

    def _cost_ratios(self) -> list[float]:
        """This record's own reasoning-tokens/score ratio, one per repetition.

        Safe to zip by index despite tokens and scores being appended in two
        separate phases (generation.py, then evaluator.py): evaluate_with_judge()
        never lets an exception escape (its own try/except degrades to a
        sentinel score instead), so every generated repetition gets exactly one
        score appended, in the same relative order tokens were appended. An
        interrupted run leaves scores as a PREFIX of tokens, never a mismatch in
        the middle, so zip()'s truncation to the shorter list is the correct
        degradation rather than a silent misalignment.

        Returns:
            One ratio per repetition that has both a token count and a score,
            via compute_cost_per_point (so unmeasurable pairs are already -1.0).
        """
        return [
            compute_cost_per_point(tokens, score)
            for tokens, score in zip(self.reasoning_tokens, self.scores)
        ]

    @property
    def mean_cost_per_point(self) -> float:
        """Mean of each repetition's OWN cost ratio. Lower is cheaper.

        Not the ratio of the means: see reasoning_cost_per_point for that. The
        "mean_" prefix (unlike this class's usual _mean suffix) is deliberate,
        to keep the two visually distinct at every call site. They diverge
        whenever the score varies across whatever this record spans (one
        test's repetitions, or an entire candidate pooled): a repetition that
        failed cheaply pulls this figure UP without pulling
        reasoning_cost_per_point down nearly as much, since that repetition's
        own ratio (tokens over a low score) is large on its own.

        Needs only reasoning_tokens and scores, both always recorded
        regardless of whether judge_config.reasoning_analysis is enabled.

        Returns:
            The mean ratio, or -1.0 ("not measured") when no repetition has
            both a positive token count and a positive score.
        """
        return calculate_stats(self._cost_ratios(), default_val=-1.0)[0]

    @property
    def std_cost_per_point(self) -> float:
        """Standard deviation of mean_cost_per_point. See its docstring."""
        return calculate_stats(self._cost_ratios(), default_val=-1.0)[1]

    @property
    def combined_avg(self) -> float:
        """Task and global score averaged, or whichever one is actually measured.

        A mean of -1 on either side means that side was not measured (global
        scoring disabled, or every task-judge call for this record failed), so
        it must never be averaged in as if it were a low mark.

        Returns:
            The combined figure used to rank candidates in the report header,
            or -1.0 if neither side has a measured value.
        """
        parts = [p for p in (self.score_mean, self.global_score_mean) if p >= 0]
        if not parts:
            return -1.0
        return sum(parts) / len(parts)


def apply_gen_event(cand_perf: CandidatePerformance, event: dict) -> None:
    """Append one repetition's generation measurements from a gen-event-shaped dict.

    ``event`` is anything shaped like a "gen" progress.jsonl line (tokens,
    reasoning_tokens, elapsed): works identically whether it was just read back
    off disk (resume, or render_from_progress) or built moments ago from a
    live LlmResult (see generation.py), since both are dicts with the same
    keys. The one function every rehydration site should call instead of
    repeating these three appends by hand.

    Args:
        cand_perf: The record to append this repetition's measurements to.
        event: A gen-event-shaped dict.
    """
    cand_perf.tokens.append(event.get("tokens", 0))
    cand_perf.reasoning_tokens.append(event.get("reasoning_tokens", 0))
    cand_perf.times.append(event.get("elapsed", -1.0))
    fault = generation_fault(event)
    if event.get("refused"):
        cand_perf.refusals += 1
    elif fault == FAULT_PROVIDER:
        cand_perf.unanswered += 1
    elif event.get("output") == GEN_TIMEOUT_TEXT:
        cand_perf.timeouts += 1
    elif fault == FAULT_MODEL:
        cand_perf.malfunctions += 1
    elif event.get("finish_reason") == FINISH_LENGTH:
        cand_perf.truncated += 1


def apply_eval_event(cand_perf: CandidatePerformance, event: dict) -> None:
    """Append one repetition's scores from an eval-shaped dict.

    ``event`` is anything shaped like an "eval" progress.jsonl line (score,
    global_score): works for a stored eval event and for
    evaluate_with_judge()'s raw return dict alike, both of which carry these
    two keys. Deliberately does not touch best/worst: which repetitions those
    are is analysis.attach_best_and_worst's job alone, applied once over the
    whole log rather than chased incrementally here.

    Args:
        cand_perf: The record to append this repetition's scores to.
        event: An eval-shaped dict.
    """
    cand_perf.scores.append(event.get("score", -1))
    cand_perf.global_scores.append(event.get("global_score", -1))


def pool_by_candidate(
    candidates: list[Candidate],
    rows: list[TestCaseResult],
) -> dict[str, CandidatePerformance]:
    """Pool each candidate's per-test-case performance into a single record.

    The one aggregation of its kind: the verdict payload, the HTML report and
    the winner_only shortcut all read from here, so a candidate cannot be
    described differently depending on which surface you look at. It lives in
    models.py rather than in either consumer because both would otherwise have
    to import a private symbol from the other.

    Args:
        candidates: Resolved candidate configurations.
        rows: Test case results to pool over.

    Returns:
        Mapping of candidate name to a CandidatePerformance holding every
        repetition of every test case, so its mean/std properties describe the
        candidate's run as a whole. Candidates with no data map to an empty
        record, whose means fall back to the usual defaults.
    """
    pooled: dict[str, CandidatePerformance] = {}
    for cand in candidates:
        agg = CandidatePerformance()
        for row in rows:
            agg.tests += 1
            perf = row.candidates_perf.get(cand.name)
            if not perf:
                continue
            agg.tests_measured += any(score >= 0 for score in perf.scores)
            agg.scores.extend(perf.scores)
            agg.global_scores.extend(perf.global_scores)
            agg.times.extend(perf.times)
            agg.tokens.extend(perf.tokens)
            agg.reasoning_tokens.extend(perf.reasoning_tokens)
            # Without this the reasoning profile cannot reach the pooled view
            # at all, which is why the verdict's OVERALL AGGREGATE had none.
            for label, analyses in perf.reasoning_profiles.items():
                agg.reasoning_profiles.setdefault(label, []).extend(analyses)
            for counter in OUTCOME_COUNTERS:
                setattr(agg, counter, getattr(agg, counter) + getattr(perf, counter))
        pooled[cand.name] = agg
    return pooled


def parse_grouped_verdict(verdict_text: str) -> dict | None:
    """Parse verdict_text as grouped-verdict JSON, if it is one.

    Pure deserialization, no LLM call: lives here rather than in verdict.py
    so the two renderers (reporting.py, json_report.py) that only need this
    envelope check do not import a 700+-line LLM-orchestration module for it.

    Args:
        verdict_text: Raw verdict text — either the JSON object produced by
            generate_verdict()'s grouped-verdict path, or plain/Markdown text.

    Returns:
        The parsed dict when verdict_text is valid JSON with "is_grouped": true,
        otherwise None.
    """
    stripped = verdict_text.strip()
    if not stripped.startswith("{"):
        return None
    try:
        data = json.loads(stripped)
    except Exception:
        return None
    return data if data.get("is_grouped") else None


def is_incomplete_verdict(verdict_text: str) -> bool:
    """Report whether a stored verdict is missing some of its text.

    An empty reply is a failed call, never a verdict, and generate_verdict no
    longer returns one; this recognises the ones older logs already hold. A
    verdict that was cut short but is not empty cannot be told from its text.

    Args:
        verdict_text: The verdict exactly as stored on the ``verdict`` event.

    Returns:
        True when the text is empty or, for a grouped verdict, when the final
        verdict or any group's is.
    """
    data = parse_grouped_verdict(verdict_text)
    if data is None:
        return not verdict_text.strip()
    parts = [data.get("global_verdict"), *(g.get("verdict") for g in data.get("groups", []))]
    return any(not str(part or "").strip() for part in parts)


def attachment_paths(value: str | list[str] | None) -> list[str]:
    """Normalise a test case's ``file`` value into an ordered list of paths.

    The single string is the legacy spelling and stays valid forever; a list
    attaches several files to the same test case, in the order written.

    Backslashes become forward slashes so a project authored on Windows also
    runs on POSIX (``os.path.join`` would otherwise hand ``test_files\\x.py``
    to open() as one literal filename). No legal Windows filename contains a
    backslash, so the substitution cannot lose information — and it is what
    makes the report's ``../<path>`` links valid HTML too.

    Args:
        value: The raw ``file`` value as it appears in test_cases.json.

    Returns:
        Relative paths, empty when nothing is attached.

    Raises:
        ValueError: On any other shape, so a malformed test_cases.json is
            reported before the run rather than silently attaching nothing.
    """
    if value is None:
        return []
    if isinstance(value, str):
        return [value.replace("\\", "/")] if value.strip() else []
    if isinstance(value, list):
        if not all(isinstance(item, str) for item in value):
            raise ValueError(
                f"'file' list must hold only strings, got: {value!r}"
            )
        return [item.replace("\\", "/") for item in value if item.strip()]
    raise ValueError(
        f"'file' must be a string or a list of strings, got: {value!r}"
    )


def uses_similarity(expression: str) -> bool:
    """Whether an assert lambda calls the similarity() helper, which embeds text."""
    return "similarity(" in (expression or "")


@dataclass
class TestCaseResult:
    test_id: str
    prompt: str
    criteria: str
    group: str = DEFAULT_GROUP
    files_used: list[str] = field(default_factory=list)
    media_file_paths: list[str] = field(default_factory=list)
    candidates_perf: dict[str, CandidatePerformance] = field(default_factory=dict)
    judge_type: str = JUDGE_TYPE_LLM
    json_output: bool = False

    def attachments(self) -> list[str]:
        """The attachments as normalised relative paths, as TestCase.attachments() gives them."""
        return self.files_used


@dataclass
class Candidate:
    name: str
    provider: str
    model: str
    # None sends no temperature at all, so the provider's own default applies.
    temperature: float | None = None
    disable_safety: bool = False
    thinking: bool | str = "default"
    system_prompt_file: str | None = None
    role: str = CANDIDATE_ROLE_CANDIDATE
    resolved_system_instruction: str | None = None

    @classmethod
    def load_all(cls, project_dir: str | Path) -> list[Candidate]:
        """Load and resolve all candidate configurations from a project directory.

        Reads ``<project_dir>/candidates.json`` and, for each candidate that
        references a ``system_prompt_file``, resolves its text content from
        ``<project_dir>/system_prompts/``.

        Args:
            project_dir: Path to the benchmark project directory.

        Returns:
            List of Candidate instances.

        Raises:
            FileNotFoundError: If candidates.json does not exist in project_dir.
        """
        project_dir = Path(project_dir)
        cand_file = project_dir / "candidates.json"
        if not cand_file.exists():
            raise FileNotFoundError(f"candidates.json not found in {project_dir}")

        sys_dir = project_dir / "system_prompts"
        with open(cand_file, "r", encoding="utf-8") as f:
            raw_candidates = json.load(f)

        candidates = []
        for cand in raw_candidates:
            system_instruction = None
            if cand.get("system_prompt_file"):
                file_path = sys_dir / cand["system_prompt_file"]
                if file_path.exists():
                    system_instruction = file_path.read_text(encoding="utf-8").strip()
                else:
                    logger.log_warning(
                        f"System prompt file '{file_path}' not found for candidate '{cand['name']}'."
                    )
            candidates.append(cls.from_dict(cand, system_instruction))
        return candidates

    @classmethod
    def from_dict(cls, data: dict, resolved_system_instruction: str | None = None) -> Candidate:
        """Build one candidate from its candidates.json entry.

        The loader's fallbacks live here and nowhere else, so a caller holding
        raw dicts (the editor) gets exactly the candidate a run would load.

        Args:
            data: One entry of candidates.json.
            resolved_system_instruction: The system prompt's text, when resolved.

        Returns:
            The Candidate.
        """
        return cls(
            name=data.get("name"),
            provider=data.get("provider", "google"),
            model=data.get("model"),
            temperature=data.get("temperature"),
            disable_safety=data.get("disable_safety", False),
            thinking=data.get("thinking", "default"),
            system_prompt_file=data.get("system_prompt_file"),
            role=_parse_candidate_role(data.get("role", CANDIDATE_ROLE_CANDIDATE), data.get("name")),
            resolved_system_instruction=resolved_system_instruction,
        )

    @staticmethod
    def save_all(
        project_dir: str | Path, data: list[dict], *,
        trailing_newline: bool = True, newline: str = "\n",
    ) -> None:
        """Write candidates.json from raw dicts.

        Takes plain dicts rather than Candidate instances, unlike load_all()'s
        counterpart shape, and deliberately so: load_all() drops keys it does not
        know and materialises every key it does, so round-tripping through the
        dataclass would silently delete a project's extra keys, add every omitted
        default, and persist the derived `resolved_system_instruction`. Callers
        that need that fidelity (the editor GUI) own the dict shape themselves.

        Args:
            project_dir: Path to the benchmark project directory.
            data: The list to serialise, already in its on-disk shape.
            trailing_newline: Whether to end the file with a newline.
            newline: Line terminator to write, preserved from the existing file.
        """
        _write_json_atomic(
            Path(project_dir) / "candidates.json", data, trailing_newline=trailing_newline, newline=newline,
        )


@dataclass
class TestCase:
    id: str
    prompt: str
    criteria: str
    file: str | list[str] | None = None
    group: str = DEFAULT_GROUP
    judge_type: str = JUDGE_TYPE_LLM
    # Ask the candidate for a response in the provider's JSON mode.
    json_output: bool = False

    def attachments(self) -> list[str]:
        """This test case's attachments as normalised relative paths.

        The raw ``file`` value is kept as authored; this is the only reading
        of it the run uses.
        """
        return attachment_paths(self.file)

    @classmethod
    def load_all(cls, project_dir: str | Path) -> list[TestCase]:
        """Load all test cases from a project directory.

        Args:
            project_dir: Path to the benchmark project directory.

        Returns:
            List of TestCase instances.

        Raises:
            FileNotFoundError: If test_cases.json does not exist in project_dir.
            ValueError: If a test case's `file` is neither a string, a list of
                strings, nor absent. Checked here, at load time, so the caller
                converting exceptions to an error string sees it before the run
                starts rather than mid-generation.
        """
        test_file = Path(project_dir) / "test_cases.json"
        if not test_file.exists():
            raise FileNotFoundError(f"test_cases.json not found in {project_dir}")

        with open(test_file, "r", encoding="utf-8") as f:
            raw_cases = json.load(f)
        cases = [cls.from_dict(tc) for tc in raw_cases]
        for case in cases:
            try:
                case.attachments()
            except ValueError as exc:
                raise ValueError(f"Test case '{case.id}': {exc}") from exc
        return cases

    @classmethod
    def from_dict(cls, data: dict) -> TestCase:
        """Build one test case from its test_cases.json entry, with the loader's fallbacks.

        Does not check `file`: load_all() does, so that a malformed value
        stops a run before it starts.

        Args:
            data: One entry of test_cases.json.

        Returns:
            The TestCase.
        """
        return cls(
            id=data.get("id", "N/A"),
            prompt=data.get("prompt", ""),
            criteria=data.get("criteria", ""),
            file=data.get("file"),
            group=data.get("group", DEFAULT_GROUP),
            judge_type=data.get("judge_type", JUDGE_TYPE_LLM),
            json_output=bool(data.get("json_output", False)),
        )

    @staticmethod
    def save_all(
        project_dir: str | Path, data: list[dict], *,
        trailing_newline: bool = True, newline: str = "\n",
    ) -> None:
        """Write test_cases.json from raw dicts.

        Takes plain dicts for the same fidelity reason as Candidate.save_all().

        Args:
            project_dir: Path to the benchmark project directory.
            data: The list to serialise, already in its on-disk shape.
            trailing_newline: Whether to end the file with a newline.
            newline: Line terminator to write, preserved from the existing file.
        """
        _write_json_atomic(
            Path(project_dir) / "test_cases.json", data, trailing_newline=trailing_newline, newline=newline,
        )


@dataclass
class TestJudgeSettings:
    provider: str = "google"
    model: str = "gemini-3-flash-preview"
    temperature: float | None = None
    disable_safety: bool = True
    thinking: bool | str = "default"
    evaluation_system_prompt: str = ""
    evaluation_template: str = ""


@dataclass
class SimilarityJudgeSettings:
    """Configuration for the embedding-based similarity judge."""

    provider: str = "ollama"
    model: str = "bge-m3"


@dataclass
class ReasoningJudgeSettings:
    """Which LLM analyses the reasoning traces, and how it is called.

    Only the call parameters live here. What the judge is asked (the dimensions,
    their definitions, the prompt templates) is the measurement instrument and
    lives in the root config.json, so that two projects produce comparable
    profiles. The three optional knobs below default to config.json's
    reasoning_defaults when left as None.
    """

    provider: str = "google"
    model: str = "gemini-3-flash-preview"
    temperature: float | None = None
    thinking: bool | str = False
    # Ollama allocates its context window at load time; leaving this unset lets
    # the server default silently truncate a long raw trace.
    context_size: int | None = None
    dimension_mode: str | None = None
    reliability_k: int | None = None
    max_units_per_call: int | None = None



@dataclass
class ReasoningUnit:
    """One sentence-sized span of a reasoning trace, scored on every dimension.

    ``start``/``end`` are character offsets into the trace stored in the ``gen``
    event, never a copy of the text: the trace is split procedurally and never
    round-trips through an LLM, which is what makes full coverage and zero
    overlap structural properties rather than prompt instructions.

    The per-dimension scores are independent intensities, not shares of a whole:
    a sentence that both weighs an approach and produces a step of the answer
    legitimately scores high on ``framing`` and ``solving`` at once.
    """

    start: int
    end: int
    framing: float = 0.0
    solving: float = 0.0
    presentation: float = 0.0

    @property
    def length(self) -> int:
        """Character length of the span, used as its weight when aggregating."""
        return max(0, self.end - self.start)

    def intensity(self, dimension: str) -> float:
        """Return this unit's score on one dimension.

        Args:
            dimension: One of REASONING_DIMENSIONS.

        Returns:
            The intensity, on the scale declared by the reasoning schema.
        """
        return float(getattr(self, dimension))

    def set_intensity(self, dimension: str, value: float) -> None:
        """Set this unit's score on one dimension.

        Args:
            dimension: One of REASONING_DIMENSIONS.
            value: The intensity to store.
        """
        setattr(self, dimension, float(value))


@dataclass
class ReasoningStats:
    """Reasoning analysis for a single candidate repetition.

    Every numeric field uses ``-1`` for "not measured" (a failed or skipped judge
    call), matching the sentinel ``calculate_stats`` already filters out. This
    matters most for the coverages, where ``0.0`` is a legitimate measurement:
    a trace really can spend none of itself on a dimension, and that is not the
    same as never having asked.
    """

    units: list[ReasoningUnit] = field(default_factory=list)

    # Independent per-dimension coverage in [0, 1]; they do not sum to 1.
    coverage_framing: float = -1.0
    coverage_solving: float = -1.0
    coverage_presentation: float = -1.0

    # Sum of the coverages: how many concerns the trace carries per unit of text.
    density: float = -1.0

    # Evidence-anchored judge metrics.
    alt_path: int = -1
    autocorrect: int = -1
    alignment_score: int = -1
    alt_path_units: list[int] = field(default_factory=list)
    autocorrect_units: list[int] = field(default_factory=list)
    alignment_evidence: list[int] = field(default_factory=list)

    # Procedural metrics, computed without any LLM call.
    repetition_rate: float = -1.0
    trace_response_drift: float = -1.0

    reasoning_is_summary: bool | None = None
    schema_stamp: str = ""

    def coverage(self, dimension: str) -> float:
        """Return the coverage of one dimension.

        Args:
            dimension: One of REASONING_DIMENSIONS.

        Returns:
            Coverage in [0, 1], or -1.0 when the dimension was not measured.
        """
        return float(getattr(self, f"coverage_{dimension}"))

    def set_coverage(self, dimension: str, value: float) -> None:
        """Set the coverage of one dimension.

        Args:
            dimension: One of REASONING_DIMENSIONS.
            value: Coverage in [0, 1], or -1.0 for "not measured".
        """
        setattr(self, f"coverage_{dimension}", float(value))

    def to_dict(self) -> dict:
        """Serialize to a plain dict for progress.jsonl storage.

        Returns:
            Dict representation of all fields, units included.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> ReasoningStats:
        """Rebuild a ReasoningStats from a stored progress.jsonl payload.

        Args:
            data: Dict previously produced by to_dict().

        Returns:
            A populated ReasoningStats, ignoring unknown keys so that a log
            written by a different schema still renders.
        """
        known = {f.name for f in fields(cls)}
        payload = {k: v for k, v in data.items() if k in known}
        payload["units"] = [
            ReasoningUnit(**{k: v for k, v in u.items() if k in {f.name for f in fields(ReasoningUnit)}})
            for u in data.get("units", [])
        ]
        return cls(**payload)


@dataclass
class VerdictJudgeSettings:
    provider: str = "google"
    model: str = "gemini-3-flash-preview"
    temperature: float | None = None
    disable_safety: bool = True
    thinking: bool | str = "default"
    verdict_system_prompt: str = ""
    verdict_template: str = ""
    global_verdict_template: str = ""


@dataclass
class FinalVerdictJudgeSettings:
    """Which LLM writes the final verdict, when it is not the verdict judge.

    Only the call parameters: the prompts stay in ``verdict_judge``. The block
    applies whole, inheriting nothing from there, so that a setting meant for
    one model never reaches another that refuses it. Hence no default model
    either: projectio.validate rejects a block without one.
    """

    provider: str = ""
    model: str = ""
    temperature: float | None = None
    disable_safety: bool = True
    thinking: bool | str = "default"


@dataclass
class GlobalCriteria:
    mode: str = JUDGE_TYPE_LLM  # "llm-judge", "similarity", "assert", "none"
    llm_judge_criteria: str = ""
    similarity_criteria: str = ""
    assert_criteria: str = ""

    @classmethod
    def load(cls, project_dir: str | Path) -> GlobalCriteria:
        """Load global evaluation criteria from a project directory.

        Unlike the other project config files, a missing or unreadable
        global_criteria.json gracefully degrades to mode="none" (global
        criteria scoring disabled) instead of raising — mode="none" is
        itself a legitimate, explicit way to opt out of global scoring, so
        treating "file absent" the same way is intentional, not an error.

        Args:
            project_dir: Path to the benchmark project directory.

        Returns:
            GlobalCriteria instance.
        """
        path = Path(project_dir) / "global_criteria.json"
        if not path.exists():
            logger.log_error(f"{path} not found. Using default 'none' mode.")
            return cls(mode=GLOBAL_MODE_NONE)

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Same dict-to-dataclass shape JudgeConfig.from_dict already uses
            # for every judge sub-block, reused here rather than hand-rolled a
            # second time. A key missing from data falls back to the dataclass
            # field's own default, which is JUDGE_TYPE_LLM for `mode` — the
            # same value this used to pass explicitly.
            return cls.from_dict(data)
        except Exception as exc:
            logger.log_error(f"Error reading {path}: {exc}")
            return cls(mode=GLOBAL_MODE_NONE)

    @classmethod
    def from_dict(cls, data: dict) -> GlobalCriteria:
        """Build the criteria from global_criteria.json's raw dict; unknown keys are dropped."""
        return _settings_from_dict(cls, data)

    @staticmethod
    def save(
        project_dir: str | Path, data: dict, *,
        trailing_newline: bool = True, newline: str = "\n",
    ) -> None:
        """Write global_criteria.json from a raw dict.

        Takes a plain dict for the same fidelity reason as Candidate.save_all().

        Args:
            project_dir: Path to the benchmark project directory.
            data: The mapping to serialise, already in its on-disk shape.
            trailing_newline: Whether to end the file with a newline.
            newline: Line terminator to write, preserved from the existing file.
        """
        _write_json_atomic(
            Path(project_dir) / "global_criteria.json", data, trailing_newline=trailing_newline, newline=newline,
        )


def _settings_from_dict(cls: type, data: dict):
    """Populate a settings dataclass from a dict, using its own field defaults for missing keys.

    Filters to known fields and leaves the rest to cls's own constructor,
    rather than reading f.default for every field: that used to assume every
    field had a plain literal default, and would have silently passed
    dataclasses.MISSING as the value for a future default_factory field
    instead of calling the factory. None of the current call sites
    (TestJudgeSettings, SimilarityJudgeSettings, VerdictJudgeSettings,
    ReasoningJudgeSettings, FinalVerdictJudgeSettings, GlobalCriteria) has one yet, but nothing here
    should assume it.

    Args:
        cls: The settings dataclass to construct.
        data: Raw dict (e.g. one sub-section of judge_config.json).

    Returns:
        A populated instance of cls.
    """
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in known})


def _parse_candidate_role(value, name) -> str:
    """Read a candidate's role: any non-empty text, kept exactly as written.

    The role is a free label, so there is no vocabulary to check against. What
    is announced rather than passed through is a value that cannot be a label
    at all (not a string, or blank), which degrades to the default. That is
    safe because the role only decides which frontier a point joins; the editor
    and projectio.validate reject the same values before they reach a run.

    Args:
        value: Raw value from candidates.json.
        name: The candidate's name, for the warning.

    Returns:
        The role, or CANDIDATE_ROLE_CANDIDATE.
    """
    if isinstance(value, str) and value.strip():
        return value
    logger.log_warning(
        f"candidates.json: candidate '{name}' has an invalid role {value!r}: it must be "
        f"non-empty text. Treating it as '{CANDIDATE_ROLE_CANDIDATE}'."
    )
    return CANDIDATE_ROLE_CANDIDATE


def _parse_reasoning_scope(value) -> str:
    """Read the reasoning_analysis setting, rejecting values that are not scopes.

    An unknown string must not fall through to a truthiness test: "none" is a
    truthy string, so a silent pass-through would switch the phase on exactly
    where the author meant to switch it off. Booleans are rejected the same way
    as any other non-scope: nothing on disk has ever used that spelling, so
    silently reading `true` as "all" would only hide a typo.

    Args:
        value: Raw value from judge_config.json.

    Returns:
        One of REASONING_SCOPES.
    """
    if isinstance(value, str) and value.lower() in REASONING_SCOPES:
        return value.lower()
    logger.log_warning(
        f"judge_config.json: unknown reasoning_analysis '{value}'. "
        f"Expected one of {', '.join(REASONING_SCOPES)}. Disabling reasoning analysis."
    )
    return REASONING_SCOPE_NONE


@dataclass
class JudgeConfig:
    """Top-level configuration for a benchmark project's judge settings."""

    repetitions: int = 5
    repetition_delay_seconds: float = 2.0
    evaluation_delay_seconds: float = 2.0
    max_response_timeout_seconds: float = 240.0
    pass_media_to_judge: bool = False
    group_verdicts: bool = False
    # False reports charts and tables alone and never calls the verdict judges.
    write_verdict: bool = True
    reasoning_analysis: str = REASONING_SCOPE_NONE
    global_criteria: GlobalCriteria = field(default_factory=GlobalCriteria)
    test_judge: TestJudgeSettings = field(default_factory=TestJudgeSettings)
    similarity_judge: SimilarityJudgeSettings = field(default_factory=SimilarityJudgeSettings)
    verdict_judge: VerdictJudgeSettings = field(default_factory=VerdictJudgeSettings)
    reasoning_judge: ReasoningJudgeSettings = field(default_factory=ReasoningJudgeSettings)
    global_verdict_judge: FinalVerdictJudgeSettings | None = None

    @property
    def separate_final_judge(self) -> FinalVerdictJudgeSettings | None:
        """The final verdict's own judge, None when the verdict judge writes it too.

        Without group verdicts there is a single verdict and the block is unused.
        """
        return self.global_verdict_judge if self.group_verdicts else None

    @property
    def reasoning_enabled(self) -> bool:
        """Whether the reasoning-analysis phase should run at all.

        Every caller must go through this rather than testing the field
        directly: reasoning_analysis is a string now, and "none" is truthy.
        """
        return self.reasoning_analysis != REASONING_SCOPE_NONE

    @classmethod
    def from_dict(cls, data: dict) -> JudgeConfig:
        """Construct a JudgeConfig from a raw JSON dict.

        Args:
            data: Dictionary loaded from judge_config.json.

        Returns:
            Populated JudgeConfig instance.
        """
        tj_data = data.get("test_judge", {})
        sj_data = data.get("similarity_judge", {})
        vj_data = data.get("verdict_judge", {})
        rj_data = data.get("reasoning_judge", {})
        gvj_data = data.get("global_verdict_judge")

        test_judge = _settings_from_dict(TestJudgeSettings, tj_data)
        similarity_judge = _settings_from_dict(SimilarityJudgeSettings, sj_data)
        verdict_judge = _settings_from_dict(VerdictJudgeSettings, vj_data)

        reasoning_judge = _settings_from_dict(ReasoningJudgeSettings, rj_data)

        gc_data = data.get("global_criteria", {})
        if isinstance(gc_data, dict):
            global_criteria = _settings_from_dict(GlobalCriteria, gc_data)
        elif isinstance(gc_data, GlobalCriteria):
            global_criteria = gc_data
        else:
            global_criteria = GlobalCriteria(
                mode=JUDGE_TYPE_LLM if gc_data else GLOBAL_MODE_NONE,
                llm_judge_criteria=str(gc_data),
            )

        return cls(
            repetitions=data.get("repetitions", 5),
            repetition_delay_seconds=data.get("repetition_delay_seconds", 2.0),
            evaluation_delay_seconds=data.get("evaluation_delay_seconds", 2.0),
            max_response_timeout_seconds=data.get("max_response_timeout_seconds", 240.0),
            pass_media_to_judge=data.get("pass_media_to_judge", False),
            group_verdicts=data.get("group_verdicts", False),
            write_verdict=data.get("write_verdict", True),
            reasoning_analysis=_parse_reasoning_scope(
                data.get("reasoning_analysis", REASONING_SCOPE_NONE)
            ),
            global_criteria=global_criteria,
            test_judge=test_judge,
            similarity_judge=similarity_judge,
            verdict_judge=verdict_judge,
            reasoning_judge=reasoning_judge,
            global_verdict_judge=(
                None if gvj_data is None
                else _settings_from_dict(FinalVerdictJudgeSettings, gvj_data)
            ),
        )

    @classmethod
    def load(cls, project_dir: str | Path) -> JudgeConfig:
        """Load judge configuration from a project directory.

        Args:
            project_dir: Path to the benchmark project directory.

        Returns:
            Populated JudgeConfig instance.

        Raises:
            FileNotFoundError: If judge_config.json does not exist in project_dir.
        """
        path = Path(project_dir) / "judge_config.json"
        if not path.exists():
            raise FileNotFoundError(f"judge_config.json not found in {project_dir}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    @staticmethod
    def save(
        project_dir: str | Path, data: dict, *,
        trailing_newline: bool = True, newline: str = "\n",
    ) -> None:
        """Write judge_config.json from a raw dict.

        Takes a plain dict for the same fidelity reason as Candidate.save_all():
        from_dict() drops unknown keys inside every judge block (see
        _settings_from_dict) and fills in every omitted default, so a round-trip
        through the dataclass would rewrite far more of the file than the author
        changed.

        Args:
            project_dir: Path to the benchmark project directory.
            data: The mapping to serialise, already in its on-disk shape.
            trailing_newline: Whether to end the file with a newline.
            newline: Line terminator to write, preserved from the existing file.
        """
        _write_json_atomic(
            Path(project_dir) / "judge_config.json", data, trailing_newline=trailing_newline, newline=newline,
        )

