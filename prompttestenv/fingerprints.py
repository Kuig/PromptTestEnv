"""What each stored step depends on, and what an edited project makes outdated.

Every ``gen``, ``eval`` and ``verdict`` line of progress.jsonl carries an
``inputs`` mapping: one short fingerprint per component of the configuration
that shaped that step. ``compare`` sets the stored fingerprints against the
current configuration and reports, step by step, what no longer matches. A
candidate added to a finished project therefore invalidates nothing, and an
edited criterion only the scores of its own test.

The fingerprints are taken from the loaded dataclasses rather than from the
files, so reindenting a JSON file or spelling out a default is not a change.

Two things are left out on purpose:

- Settings that shape no single step: repetitions, delays, the timeout, a
  test's ``group``, a candidate's ``role``. Repetitions and groups are part of
  the verdict's ``scope``, since it is written about all of them together.
- The contents of ``system_prompts/`` and ``test_files/``: only their names
  count (see projectio.ASSETS_NOT_TRACKED for the warning both editors show).

A field added to a fingerprinted dataclass later must be left out of its
component while it holds its default value. Otherwise the release adding it
would mark every stored step as outdated with nothing having changed.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from prompttestenv.models import (
    DEFAULT_GROUP,
    JUDGE_TYPE_ASSERT,
    JUDGE_TYPE_LLM,
    JUDGE_TYPE_SIMILARITY,
    Candidate,
    FinalVerdictJudgeSettings,
    GlobalCriteria,
    JudgeConfig,
    TestCase,
    TestCaseResult,
    TestJudgeSettings,
    VerdictJudgeSettings,
    uses_similarity,
)
from prompttestenv.progress import ProgressState, RunKey

# What run_project does when a stored step no longer matches the configuration.
ON_CHANGE_STOP = "stop"
ON_CHANGE_REDO = "redo"
ON_CHANGE_KEEP = "keep"
ON_CHANGE_MODES = (ON_CHANGE_STOP, ON_CHANGE_REDO, ON_CHANGE_KEEP)

# Above this many entries of one kind, describe() counts them instead of
# listing them.
_MAX_LISTED = 5


def _digest(*parts: object) -> str:
    """A short, stable fingerprint of JSON-serialisable values."""
    text = json.dumps(parts, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _call_settings(
    settings: Candidate | TestJudgeSettings | VerdictJudgeSettings | FinalVerdictJudgeSettings,
) -> list:
    """The call parameters every LLM block shares, with equal spellings made equal.

    A JSON ``1`` and ``1.0`` are the same temperature, and ``true`` and
    ``"true"`` the same thinking mode (api.py reads them alike).
    """
    temperature = settings.temperature
    return [
        settings.provider,
        settings.model,
        float(temperature) if isinstance(temperature, (int, float)) else temperature,
        bool(settings.disable_safety),
        str(settings.thinking).lower(),
    ]


def _global_criterion(criteria: GlobalCriteria) -> str:
    """The one global criterion its mode puts to use; empty for "none"."""
    return {
        JUDGE_TYPE_LLM: criteria.llm_judge_criteria,
        JUDGE_TYPE_SIMILARITY: criteria.similarity_criteria,
        JUDGE_TYPE_ASSERT: criteria.assert_criteria,
    }.get(criteria.mode, "")


def _embeds(mode: str, criterion: str) -> bool:
    """Whether scoring one side computes embeddings."""
    return mode == JUDGE_TYPE_SIMILARITY or (
        mode == JUDGE_TYPE_ASSERT and uses_similarity(criterion)
    )


def gen_inputs(candidate: Candidate, test: TestCase | TestCaseResult) -> dict[str, str]:
    """Fingerprint what a generated response depends on.

    Args:
        candidate: The candidate that answers.
        test: The test case, as loaded or as the phases carry it.

    Returns:
        The ``inputs`` of a ``gen`` event.
    """
    return {
        "candidate": _digest(_call_settings(candidate), candidate.system_prompt_file or None),
        "test": _digest(test.prompt, test.attachments(), bool(test.json_output)),
    }


def eval_inputs(test: TestCase | TestCaseResult, judge_config: JudgeConfig) -> dict[str, str]:
    """Fingerprint what a score depends on, beyond the response it was given to.

    A judge appears only when scoring this test calls it, so changing the test
    judge leaves the scores of an ``assert`` test valid.

    Args:
        test: The test case, as loaded or as the phases carry it.
        judge_config: The judge configuration, global criteria attached.

    Returns:
        The ``inputs`` of an ``eval`` event.
    """
    criteria = judge_config.global_criteria
    global_criterion = _global_criterion(criteria)
    inputs = {
        "criteria": _digest(test.judge_type, test.criteria),
        "global": _digest(criteria.mode, global_criterion),
    }
    if JUDGE_TYPE_LLM in (test.judge_type, criteria.mode):
        judge = judge_config.test_judge
        inputs["test_judge"] = _digest(
            _call_settings(judge), judge.evaluation_system_prompt, judge.evaluation_template,
            bool(judge_config.pass_media_to_judge and test.attachments()),
        )
    if _embeds(test.judge_type, test.criteria) or _embeds(criteria.mode, global_criterion):
        judge = judge_config.similarity_judge
        inputs["similarity_judge"] = _digest(judge.provider, judge.model)
    return inputs


def verdict_inputs(
    candidates: list[Candidate], groups: Mapping[str, str], judge_config: JudgeConfig,
) -> dict[str, str]:
    """Fingerprint what a verdict depends on, beyond the results it describes.

    Args:
        candidates: The configured candidates.
        groups: The group of every configured test case, by test id.
        judge_config: The judge configuration.

    Returns:
        The ``inputs`` of a ``verdict`` event. ``final`` covers the synthesis
        call alone, so it is there only for a grouped verdict.
    """
    judge = judge_config.verdict_judge
    inputs = {
        "judge": _digest(
            [_call_settings(judge), judge.verdict_system_prompt], judge.verdict_template,
        ),
        "scope": _digest(
            sorted(c.name for c in candidates),
            {test_id: group or DEFAULT_GROUP for test_id, group in groups.items()},
            judge_config.repetitions,
            bool(judge_config.group_verdicts),
        ),
    }
    if judge_config.group_verdicts:
        final_judge = judge_config.separate_final_judge or judge
        inputs["final"] = _digest(
            [_call_settings(final_judge), judge.verdict_system_prompt],
            judge.global_verdict_template,
        )
    return inputs


def configured_keys(
    candidate_names: Iterable[str], test_ids: Iterable[str], repetitions: int,
) -> frozenset[RunKey]:
    """Every (candidate, test, repetition) the configuration asks for."""
    test_ids = list(test_ids)
    return frozenset(
        RunKey(name, test_id, rep)
        for name in candidate_names for test_id in test_ids for rep in range(repetitions)
    )


@dataclass(frozen=True)
class Change:
    """One component whose fingerprint differs, and the stored steps it touches.

    ``stored`` is None for a component the event does not record. ``recorded``
    is False when the event has no ``inputs`` at all, so that nothing can be
    said about what it depended on.
    """

    component: str
    id: str | None
    stored: str | None
    current: str
    responses: frozenset[RunKey] = frozenset()
    scores: frozenset[RunKey] = frozenset()
    recorded: bool = True


@dataclass(frozen=True)
class ChangeSet:
    """How a stored log and the current configuration differ.

    ``changes`` are about responses and scores already paid for. A verdict that
    no longer matches is kept apart, because it is never worth stopping for:
    it is written again from the same results.
    """

    changes: tuple[Change, ...] = ()
    verdict_changes: tuple[Change, ...] = ()
    new_responses: frozenset[RunKey] = frozenset()
    # Candidates and tests the log holds no response for at all.
    new_candidates: tuple[str, ...] = ()
    new_tests: tuple[str, ...] = ()

    @property
    def outdated_responses(self) -> frozenset[RunKey]:
        """Stored responses that were generated from something else."""
        return frozenset().union(*(c.responses for c in self.changes))

    @property
    def outdated_scores(self) -> frozenset[RunKey]:
        """Stored scores that no longer hold, those of outdated responses included."""
        return frozenset().union(*(c.scores for c in self.changes))

    @property
    def verdict_components(self) -> frozenset[str]:
        """Which components of the stored verdict differ."""
        return frozenset(c.component for c in self.verdict_changes)

    def acceptance_event(self) -> dict | None:
        """The ``accepted`` event that declares every stored step still valid.

        Each entry equates one stored fingerprint with the current one, so the
        decision holds for later runs and stays readable in the log. A changed
        verdict scope is left out: the results it covers are not the same ones.

        Returns:
            The event, or None when there is nothing to accept.
        """
        accepted = [
            *self.changes,
            *(c for c in self.verdict_changes if c.component != "scope" or c.stored is None),
        ]
        pairs = {(c.component, c.id, c.stored, c.current) for c in accepted}
        if not pairs:
            return None
        return {
            "type": "accepted",
            "pairs": [
                {"component": component, "id": id_, "from": stored, "to": current}
                for component, id_, stored, current in sorted(pairs, key=lambda p: [x or "" for x in p])
            ],
        }

    def describe(self) -> str:
        """Tell a person what changed and what is new, one line per entry."""
        lines = []
        if self.changes:
            lines.append("Changed since the stored results:")
            entries = _change_lines(self.changes)
            lines += [f"  {entry}" for entry in entries]
            if len(entries) > 1:
                lines.append(
                    f"  in all: {_counts(self.outdated_responses, self.outdated_scores)}"
                )
        new = _new_line(self)
        if new:
            lines.append(f"New: {new}")
        return "\n".join(lines)

    def describe_verdict(self) -> str:
        """Say in one sentence why the stored verdict no longer matches."""
        if any(not change.recorded for change in self.verdict_changes):
            return "The stored verdict carries no record of what it was written from."
        # "final" repeats "judge" whenever the settings the two share moved.
        components = self.verdict_components
        if "judge" in components:
            components -= {"final"}
        what = " and ".join(_VERDICT_LABELS[c] for c in _VERDICT_LABELS if c in components)
        return f"Changed since the stored verdict: {what}."

    def describe_impact(self) -> str:
        """Tell whoever is editing the project what the next run will make of it.

        Returns:
            The message, or an empty string when the next run has nothing to do.
        """
        lines = []
        if self.changes:
            lines.append(
                "Some stored results no longer match this configuration: the next run "
                "will stop and ask whether to redo them or keep them."
            )
        description = self.describe()
        if description:
            lines.append(description)
        if self.verdict_changes and not self.changes:
            lines.append(f"{self.describe_verdict()} The next run will write it again.")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """The size of the difference as plain JSON-serialisable data."""
        return {
            "outdated_responses": len(self.outdated_responses),
            "outdated_scores": len(self.outdated_scores),
            "new_responses": len(self.new_responses),
            "verdict_outdated": bool(self.verdict_changes),
            "message": self.describe_impact(),
        }


_VERDICT_LABELS = {
    "judge": "the verdict judge or its prompts",
    "final": "the final verdict's judge or prompt",
    "scope": "the candidates, tests, groups or repetitions it covers",
}

_LABELS = {
    "candidate": ("candidate '{}'", "candidates"),
    "test": ("prompt, attachments or JSON mode of test '{}'", "prompt, attachments or JSON mode"),
    "criteria": ("criteria of test '{}'", "criteria"),
    "global": ("global criteria", ""),
    "test_judge": ("test judge", ""),
    "similarity_judge": ("similarity judge", ""),
}


def _plural(count: int, noun: str) -> str:
    """``3 responses``, ``1 response``."""
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _counts(responses: frozenset, scores: frozenset) -> str:
    """The non-zero counts of the steps something touches."""
    parts = [_plural(len(keys), noun)
             for keys, noun in ((responses, "response"), (scores, "score")) if keys]
    return ", ".join(parts)


def _change_lines(changes: tuple[Change, ...]) -> list[str]:
    """One line per changed entry, or per kind when there are too many."""
    by_entry: dict[tuple[str, str | None], list[Change]] = {}
    for change in changes:
        if change.recorded:
            by_entry.setdefault((change.component, change.id), []).append(change)

    def counts(group: list[Change]) -> str:
        return _counts(frozenset().union(*(c.responses for c in group)),
                       frozenset().union(*(c.scores for c in group)))

    lines = []
    for component, (label, plural) in _LABELS.items():
        entries = {id_: group for (name, id_), group in by_entry.items() if name == component}
        if len(entries) > _MAX_LISTED:
            merged = [change for group in entries.values() for change in group]
            what = f"{len(entries)} {plural}" if component == "candidate" else f"{plural} of {len(entries)} tests"
            lines.append(f"{what}: {counts(merged)}")
        else:
            lines += [f"{label.format(id_)}: {counts(group)}" for id_, group in entries.items()]

    unrecorded = [change for change in changes if not change.recorded]
    if unrecorded:
        lines.append(f"stored without a record of what they depend on: {counts(unrecorded)}")
    return lines


def _new_line(change_set: ChangeSet) -> str:
    """What the log has no response for yet, or an empty string."""
    parts = []
    left = change_set.new_responses
    for names, label, field_name in (
        (change_set.new_candidates, "candidate", "candidate"),
        (change_set.new_tests, "test", "test_id"),
    ):
        keys = frozenset(k for k in left if getattr(k, field_name) in names)
        left -= keys
        if len(names) > _MAX_LISTED:
            parts.append(f"{len(names)} {label}s ({_plural(len(keys), 'response')})")
        else:
            for name in names:
                own = [k for k in keys if getattr(k, field_name) == name]
                if own:
                    parts.append(f"{label} '{name}' ({_plural(len(own), 'response')})")
    if left:
        parts.append(_plural(len(left), "missing response"))
    return ", ".join(parts)


def _differences(
    event: dict, current: Mapping[str, str], ids: Mapping[str, str | None],
    accepted: frozenset[tuple],
) -> list[tuple[str, str | None, str | None, str, bool]]:
    """The components of one event that differ from the current configuration.

    Only the components in use now are compared: one the event records and the
    project no longer uses had no part in what is asked today.

    Returns:
        ``(component, id, stored, current, recorded)`` for each difference that
        no ``accepted`` event covers.
    """
    inputs = event.get("inputs")
    recorded = isinstance(inputs, dict)
    stored = inputs if recorded else {}
    return [
        (component, ids.get(component), stored.get(component), value, recorded)
        for component, value in current.items()
        if stored.get(component) != value
        and (component, ids.get(component), stored.get(component), value) not in accepted
    ]


def compare(
    state: ProgressState,
    candidates: list[Candidate],
    test_cases: list[TestCase],
    judge_config: JudgeConfig,
) -> ChangeSet:
    """Set a stored log against the current configuration.

    Steps of a candidate, a test or a repetition that is no longer configured
    are ignored: they stay in the log and take no part in the run.

    Args:
        state: The resume state read from progress.jsonl.
        candidates: The configured candidates.
        test_cases: The configured test cases.
        judge_config: The judge configuration, global criteria attached.

    Returns:
        What differs. Empty when every stored step still holds.
    """
    by_name = {c.name: c for c in candidates}
    by_id = {t.id: t for t in test_cases}
    keys = configured_keys(by_name, by_id, judge_config.repetitions)
    current_gen = {(c, t): gen_inputs(by_name[c], by_id[t]) for c in by_name for t in by_id}
    current_eval = {t: eval_inputs(by_id[t], judge_config) for t in by_id}

    # Every step touched by the same difference ends up on one Change.
    touched: dict[tuple, tuple[set[RunKey], set[RunKey]]] = {}
    for key, event in state.gen_events.items():
        if key not in keys:
            continue
        ids = {"candidate": key.candidate, "test": key.test_id}
        for difference in _differences(
            event, current_gen[key.candidate, key.test_id], ids, state.accepted
        ):
            responses, scores = touched.setdefault(difference, (set(), set()))
            responses.add(key)
            # A score describes the response it was given to, so it goes with it.
            if key in state.eval_events:
                scores.add(key)
    for key, event in state.eval_events.items():
        if key not in keys:
            continue
        for difference in _differences(
            event, current_eval[key.test_id], {"criteria": key.test_id}, state.accepted
        ):
            touched.setdefault(difference, (set(), set()))[1].add(key)

    verdict_changes: tuple[Change, ...] = ()
    # An outdated verdict only matters to a project that wants one.
    if state.verdict is not None and judge_config.write_verdict:
        current = verdict_inputs(candidates, {t.id: t.group for t in test_cases}, judge_config)
        verdict_changes = tuple(
            Change(component, id_, stored, value, recorded=recorded)
            for component, id_, stored, value, recorded
            in _differences({"inputs": state.verdict_inputs}, current, {}, state.accepted)
        )

    stored_keys = [key for key in state.gen_events if key in keys]
    with_candidate = {key.candidate for key in stored_keys}
    with_test = {key.test_id for key in stored_keys}
    return ChangeSet(
        changes=tuple(
            Change(component, id_, stored, value, frozenset(responses), frozenset(scores), recorded)
            for (component, id_, stored, value, recorded), (responses, scores) in touched.items()
        ),
        verdict_changes=verdict_changes,
        new_responses=keys - set(stored_keys),
        new_candidates=tuple(name for name in by_name if name not in with_candidate),
        new_tests=tuple(test_id for test_id in by_id if test_id not in with_test),
    )
