from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prompttestenv.progress import (
    GEN_TIMEOUT_TEXT,
    JUDGE_TIMEOUT_TEXT,
    ProgressLogError,
    ProgressState,
    RunKey,
    append_event,
    client_version,
    failed_eval_keys,
    failed_gen_keys,
    is_failed_eval,
    is_failed_gen,
    start_log,
    warn_on_client_change,
)
from testutils import LoggerResetTestCase


class TestAppendEvent(unittest.TestCase):
    def setUp(self):
        self.project_dir = tempfile.mkdtemp(prefix="prompttestenv_test_")
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)

    def test_appends_one_json_line_per_call(self):
        append_event(self.project_dir, {"type": "gen", "cand_id": "A"})
        append_event(self.project_dir, {"type": "eval", "cand_id": "A"})

        progress_file = Path(self.project_dir) / "progress.jsonl"
        lines = progress_file.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(json.loads(lines[0])["type"], "gen")
        self.assertEqual(json.loads(lines[1])["type"], "eval")

    def test_a_line_torn_by_a_killed_run_does_not_swallow_the_next_event(self):
        progress_file = Path(self.project_dir) / "progress.jsonl"
        progress_file.write_bytes(b'{"type": "meta"}\n{"type": "gen", "cand_')
        start_log(self.project_dir)
        append_event(self.project_dir, {"type": "eval", "cand_id": "A"})
        lines = progress_file.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 3)
        self.assertEqual(json.loads(lines[2])["cand_id"], "A")


def _gen(output):
    return {"type": "gen", "cand_id": "A", "test_id": "t1", "rep": 0, "output": output}


def _eval(score=8, reason="fine", global_score=-1, g_reason="N/A"):
    return {
        "type": "eval", "cand_id": "A", "test_id": "t1", "rep": 0,
        "score": score, "reason": reason,
        "global_score": global_score, "g_reason": g_reason,
    }


class TestIsFailedGen(unittest.TestCase):
    def test_timeout_placeholder_is_failed(self):
        self.assertTrue(is_failed_gen(_gen(GEN_TIMEOUT_TEXT)))

    def test_a_real_answer_is_not_failed(self):
        self.assertFalse(is_failed_gen(_gen("Dear customer, ...")))

    def test_an_empty_answer_is_not_failed(self):
        """An empty response is a real measurement, not a failure to obtain one."""
        self.assertFalse(is_failed_gen(_gen("")))

    def test_an_event_without_output_is_not_failed(self):
        self.assertFalse(is_failed_gen({"type": "gen", "cand_id": "A"}))


class TestIsFailedEval(unittest.TestCase):
    def test_judge_timeout_is_failed(self):
        self.assertTrue(is_failed_eval(
            _eval(score=-1, reason=JUDGE_TIMEOUT_TEXT, global_score=-1, g_reason=JUDGE_TIMEOUT_TEXT)
        ))

    def test_error_prefix_is_failed(self):
        self.assertTrue(is_failed_eval(_eval(score=-1, reason="Error: boom")))

    def test_bare_error_from_the_dispatcher_is_failed(self):
        """The dispatcher's global_reasoning is the word 'Error', with no colon."""
        self.assertTrue(is_failed_eval(
            _eval(score=-1, reason="Error: boom", global_score=-1, g_reason="Error")
        ))

    def test_llm_evaluation_failed_is_failed(self):
        self.assertTrue(is_failed_eval(_eval(score=-1, reason="LLM evaluation failed: 429")))

    def test_template_error_is_failed(self):
        """'Error in evaluation template: ...' is why the prefix carries no colon."""
        self.assertTrue(is_failed_eval(
            _eval(score=-1, reason="Error in evaluation template: missing field 'criteria'")
        ))

    def test_global_mode_none_is_not_failed(self):
        """global_criteria.mode 'none' stores -1/'N/A' forever, by design."""
        self.assertFalse(is_failed_eval(_eval(score=8, reason="good", global_score=-1, g_reason="N/A")))

    def test_deliberate_assert_minus_one_is_not_failed(self):
        """An assert lambda may return -1 to mean 'not applicable'. That is the author's call."""
        self.assertFalse(is_failed_eval(
            _eval(score=-1, reason="Not applicable to this response.")
        ))

    def test_a_real_score_mentioning_errors_is_not_failed(self):
        """The score == -1 conjunct is what stops a judge's prose triggering a retry."""
        self.assertFalse(is_failed_eval(_eval(score=8, reason="Errors were found in the answer.")))

    def test_a_failed_global_side_alone_is_failed(self):
        self.assertTrue(is_failed_eval(
            _eval(score=8, reason="good", global_score=-1, g_reason="Error: judge down")
        ))


class TestFailedKeySets(unittest.TestCase):
    def test_selects_only_the_failed_gen_keys(self):
        events = {
            ("A", "t1", 0): _gen(GEN_TIMEOUT_TEXT),
            ("A", "t1", 1): _gen("a real answer"),
            ("B", "t2", 0): _gen(GEN_TIMEOUT_TEXT),
        }
        self.assertEqual(failed_gen_keys(events), {("A", "t1", 0), ("B", "t2", 0)})

    def test_selects_only_the_failed_eval_keys(self):
        events = {
            ("A", "t1", 0): _eval(score=-1, reason="Error: boom"),
            ("A", "t1", 1): _eval(score=7, reason="fine"),
            ("B", "t2", 0): _eval(score=-1, reason="Author says not applicable"),
        }
        self.assertEqual(failed_eval_keys(events), {("A", "t1", 0)})

    def test_empty_log_selects_nothing(self):
        self.assertEqual(failed_gen_keys({}), set())
        self.assertEqual(failed_eval_keys({}), set())


class TestRunKey(unittest.TestCase):
    """A NamedTuple standing in for the plain 3-tuple it replaced: every use
    as a dict key, set member, and unpacking target must keep working
    against code that still builds or expects a literal (a, b, c)."""

    def test_equal_to_the_literal_tuple_it_replaces(self):
        self.assertEqual(RunKey("gpt", "t1", 0), ("gpt", "t1", 0))

    def test_hashes_the_same_as_the_literal_tuple(self):
        self.assertEqual(hash(RunKey("gpt", "t1", 0)), hash(("gpt", "t1", 0)))

    def test_a_literal_tuple_looks_up_a_dict_keyed_by_runkey(self):
        events = {RunKey("gpt", "t1", 0): {"score": 7}}
        self.assertEqual(events[("gpt", "t1", 0)], {"score": 7})

    def test_a_runkey_looks_up_a_dict_keyed_by_the_literal_tuple(self):
        events = {("gpt", "t1", 0): {"score": 7}}
        self.assertEqual(events[RunKey("gpt", "t1", 0)], {"score": 7})

    def test_positional_unpacking(self):
        cand, test_id, rep = RunKey("gpt", "t1", 2)
        self.assertEqual((cand, test_id, rep), ("gpt", "t1", 2))

    def test_field_access(self):
        key = RunKey("gpt", "t1", 2)
        self.assertEqual(key.candidate, "gpt")
        self.assertEqual(key.test_id, "t1")
        self.assertEqual(key.repetition, 2)

    def test_membership_in_a_set_of_literal_tuples(self):
        completed = {("gpt", "t1", 0), ("gpt", "t1", 1)}
        self.assertIn(RunKey("gpt", "t1", 0), completed)


class TestProgressStateLoad(LoggerResetTestCase):
    def setUp(self):
        self.project_dir = tempfile.mkdtemp(prefix="prompttestenv_test_")
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)
        self.log = Path(self.project_dir) / "progress.jsonl"

    def test_loading_never_creates_the_log(self):
        state = ProgressState.load(self.project_dir)
        self.assertEqual(state.events, [])
        self.assertFalse(self.log.exists())

    def test_start_log_writes_the_meta_line_once(self):
        start_log(self.project_dir)
        meta = json.loads(self.log.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(meta["type"], "meta")
        self.assertEqual(meta["client_version"], client_version())
        before = self.log.read_bytes()
        start_log(self.project_dir)
        self.assertEqual(self.log.read_bytes(), before)
        self.assertEqual(ProgressState.load(self.project_dir).client_version, client_version())

    def test_start_log_treats_an_empty_file_as_absent(self):
        """Without its meta line, the first event appended would be lost."""
        self.log.touch()
        start_log(self.project_dir)
        self.assertEqual(ProgressState.load(self.project_dir).events, [])
        self.assertIn('"meta"', self.log.read_text(encoding="utf-8"))

    def test_another_client_version_is_announced(self):
        with patch("prompttestenv.logger.log_warning") as mock_warn:
            warn_on_client_change("0.0.1")
        mock_warn.assert_called_once()
        self.assertIn("0.0.1", mock_warn.call_args.args[0])

    def test_same_or_unrecorded_client_version_is_silent(self):
        for stored in (client_version(), None):
            with self.subTest(stored=stored), \
                    patch("prompttestenv.logger.log_warning") as mock_warn:
                warn_on_client_change(stored)
                mock_warn.assert_not_called()

    def test_an_unreadable_first_line_is_an_error_and_the_file_is_untouched(self):
        for first in ("{broken", json.dumps({"type": "gen"}), json.dumps(["meta"])):
            with self.subTest(first=first):
                self.log.write_text(first + "\n", encoding="utf-8")
                before = self.log.read_bytes()
                with self.assertRaisesRegex(ProgressLogError, "--force-restart"):
                    ProgressState.load(self.project_dir)
                self.assertEqual(self.log.read_bytes(), before)

    def test_accepted_pairs_and_verdict_inputs_are_read_back(self):
        start_log(self.project_dir)
        append_event(self.project_dir, {"type": "accepted", "pairs": [
            {"component": "candidate", "id": "A", "from": None, "to": "x"}]})
        append_event(self.project_dir, {"type": "accepted", "pairs": [{"component": "test"}]})
        append_event(self.project_dir, {"type": "verdict", "content": "V", "inputs": {"judge": "j"}})
        state = ProgressState.load(self.project_dir)
        self.assertEqual(state.accepted, {("candidate", "A", None, "x")})
        self.assertEqual(state.verdict_inputs, {"judge": "j"})

    def test_restricted_to_hides_every_other_key(self):
        start_log(self.project_dir)
        for cand in ("A", "B"):
            append_event(self.project_dir, {"type": "gen", "cand_id": cand, "test_id": "t", "rep": 0})
            append_event(self.project_dir, {"type": "eval", "cand_id": cand, "test_id": "t", "rep": 0})
            append_event(self.project_dir, {"type": "reasoning", "cand_id": cand, "test_id": "t", "rep": 0})
            append_event(self.project_dir, {"type": "gen", "cand_id": cand, "test_id": "t", "rep": 0})
        kept = RunKey("A", "t", 0)
        state = ProgressState.load(self.project_dir).restricted_to(frozenset({kept}))
        for keys in (state.completed_gen, state.completed_eval, state.gen_events, state.eval_events,
                     state.reasoning_events, state.stale_eval_keys, state.stale_reasoning_keys):
            self.assertEqual(set(keys), {kept})
        self.assertEqual(len(state.events), 8)

    def test_a_line_of_the_wrong_shape_is_skipped_not_fatal(self):
        """One odd line must not cost the whole log.

        The reader caught JSONDecodeError but then indexed event["type"], so a
        line that is valid JSON of the wrong shape raised TypeError out of
        load() - and since run, analyze and render all go through here, that
        made the project unreadable by every command, render included.
        """
        start_log(self.project_dir)
        good = {"type": "gen", "cand_id": "C", "test_id": "t", "rep": 0,
                "output": "real answer", "tokens": 5, "reasoning_tokens": 0,
                "reasoning_text": "", "elapsed": 1.0}
        with open(Path(self.project_dir) / "progress.jsonl", "a", encoding="utf-8") as f:
            print(json.dumps("a bare string line"), file=f)
            print(json.dumps({"no_type": "at all"}), file=f)
            print(json.dumps([1, 2, 3]), file=f)
            print(json.dumps(good), file=f)

        state = ProgressState.load(self.project_dir)

        self.assertIn(("C", "t", 0), state.completed_gen)
        self.assertEqual(state.gen_events[("C", "t", 0)]["output"], "real answer")

    def test_an_event_missing_a_key_the_reader_needs_is_skipped(self):
        start_log(self.project_dir)
        with open(Path(self.project_dir) / "progress.jsonl", "a", encoding="utf-8") as f:
            print(json.dumps({"type": "gen", "cand_id": "C"}), file=f)

        state = ProgressState.load(self.project_dir)

        self.assertEqual(state.completed_gen, set())

    def test_force_restart_discards_existing_progress(self):
        start_log(self.project_dir)
        progress_file = Path(self.project_dir) / "progress.jsonl"
        with open(progress_file, "a", encoding="utf-8") as f:
            f.write(json.dumps({"type": "gen", "cand_id": "A", "test_id": "t1", "rep": 0, "output": "x", "tokens": 1, "reasoning_tokens": 0, "elapsed": 0.1}) + "\n")

        start_log(self.project_dir, force_restart=True)
        self.assertEqual(ProgressState.load(self.project_dir).events, [])

    def test_completed_gen_and_eval_sets_populated(self):
        progress_file = Path(self.project_dir) / "progress.jsonl"
        lines = [
            json.dumps({"type": "meta"}),
            json.dumps({"type": "gen", "cand_id": "A", "test_id": "t1", "rep": 0, "output": "x", "tokens": 1, "reasoning_tokens": 0, "elapsed": 0.1}),
            json.dumps({"type": "eval", "cand_id": "A", "test_id": "t1", "rep": 0, "score": 8, "global_score": -1, "reason": "ok", "g_reason": "N/A"}),
        ]
        progress_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        state = ProgressState.load(self.project_dir)
        self.assertIn(("A", "t1", 0), state.completed_gen)
        self.assertIn(("A", "t1", 0), state.completed_eval)
        self.assertEqual(len(state.events), 2)

    def test_trailing_corrupted_line_is_ignored(self):
        progress_file = Path(self.project_dir) / "progress.jsonl"
        progress_file.write_text(
            json.dumps({"type": "meta"}) + "\n" + "{not valid json\n",
            encoding="utf-8",
        )
        state = ProgressState.load(self.project_dir)
        self.assertEqual(state.events, [])


class TestProgressStateStaleness(LoggerResetTestCase):
    """The log's line ORDER is what records an interrupted retry.

    An append-only log supersedes a failed step by adding a corrected event, so
    an eval (or reasoning, or verdict) with newer results after it was computed
    against text that is no longer stored. Nothing else in the state can see
    that: the failure predicates read the surviving values, not their position.
    """

    KEY = ("A", "t1", 0)

    def setUp(self):
        self.project_dir = tempfile.mkdtemp(prefix="prompttestenv_test_")
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)

    def _load(self, *events):
        lines = [json.dumps({"type": "meta"})]
        lines += [json.dumps(event) for event in events]
        (Path(self.project_dir) / "progress.jsonl").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        return ProgressState.load(self.project_dir)

    def _gen(self, output="answer"):
        return {"type": "gen", "cand_id": "A", "test_id": "t1", "rep": 0,
                "output": output, "tokens": 1, "reasoning_tokens": 0,
                "reasoning_text": "a trace", "elapsed": 0.1}

    def _eval(self, score=8):
        return {"type": "eval", "cand_id": "A", "test_id": "t1", "rep": 0,
                "score": score, "global_score": -1, "reason": "ok", "g_reason": "N/A"}

    def _reasoning(self):
        return {"type": "reasoning", "cand_id": "A", "test_id": "t1", "rep": 0}

    def test_a_gen_after_its_eval_makes_the_eval_stale(self):
        state = self._load(self._gen(), self._eval(), self._gen("regenerated"))
        self.assertEqual(state.stale_eval_keys, frozenset({self.KEY}))

    def test_the_normal_order_is_not_stale(self):
        state = self._load(self._gen(), self._eval())
        self.assertEqual(state.stale_eval_keys, frozenset())

    def test_a_gen_with_no_eval_is_not_stale(self):
        """Unjudged, not stale: the evaluation phase already picks it up."""
        state = self._load(self._gen())
        self.assertEqual(state.stale_eval_keys, frozenset())

    def test_staleness_is_self_healing(self):
        """Once the eval is re-appended it follows the gen again, by itself."""
        state = self._load(self._gen(), self._eval(), self._gen("regenerated"), self._eval(9))
        self.assertEqual(state.stale_eval_keys, frozenset())

    def test_a_gen_after_its_reasoning_makes_the_analysis_stale(self):
        state = self._load(self._gen(), self._reasoning(), self._gen("regenerated"))
        self.assertEqual(state.stale_reasoning_keys, frozenset({self.KEY}))

    def test_results_after_the_verdict_make_it_stale(self):
        state = self._load(
            self._gen(), self._eval(), {"type": "verdict", "content": "V"},
            self._gen("regenerated"), self._eval(9),
        )
        self.assertTrue(state.stale_verdict)

    def test_a_verdict_written_last_is_not_stale(self):
        state = self._load(self._gen(), self._eval(), {"type": "verdict", "content": "V"})
        self.assertFalse(state.stale_verdict)

    def test_no_verdict_at_all_is_not_stale(self):
        state = self._load(self._gen(), self._eval())
        self.assertFalse(state.stale_verdict)

    def test_a_later_reasoning_event_does_not_stale_the_verdict(self):
        """`analyze` is meant to be re-run over a finished project whenever the
        schema is retuned, so it must not cost a verdict call every time."""
        state = self._load(
            self._gen(), self._eval(), {"type": "verdict", "content": "V"}, self._reasoning(),
        )
        self.assertFalse(state.stale_verdict)


class TestGroupVerdictEvents(unittest.TestCase):
    def setUp(self):
        self.project_dir = tempfile.mkdtemp(prefix="prompttestenv_test_")
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)

    def test_indexed_by_request_hash_and_neutral_to_the_verdicts_staleness(self):
        for event in (
            {"type": "meta"},
            _gen("answer"), _eval(),
            {"type": "verdict", "content": "V"},
            {"type": "group_verdict", "group": "G", "payload_hash": "h1", "content": "text"},
            {"type": "group_verdict", "group": "G"},  # a broken line costs only itself
        ):
            append_event(self.project_dir, event)
        state = ProgressState.load(self.project_dir)
        self.assertEqual(state.group_verdicts, {"h1": "text"})
        self.assertFalse(state.stale_verdict)


if __name__ == "__main__":
    unittest.main()
