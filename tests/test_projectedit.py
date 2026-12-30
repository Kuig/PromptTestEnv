"""Tests for the headless project-editing API.

The headline case is `test_an_empty_patch_writes_nothing_at_all`: the whole
point of a patch language over "read it, edit it, write it back" is that the
byte-fidelity invariant the Streamlit editor keeps survives the trip through a
CLI or an LLM. Everything else here exists to keep that true, plus the two
guards that keep an agent from damaging work it cannot see: the account of what
an edit costs in stored results, and the referential check on asset deletion.

No LLM call is made anywhere in this module. This layer makes none.
"""
from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

from prompttestenv import projectedit as pe
from prompttestenv import projectio as pio

from testutils import make_temp_project, run_events, write_log


class ProjectEditTestCase(unittest.TestCase):
    """A throwaway copy of the smoke fixture, with byte snapshots to compare."""

    def setUp(self):
        self.project_dir = make_temp_project()
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)

    def _bytes(self) -> dict[str, bytes | None]:
        base = Path(self.project_dir)
        return {
            name: (base / name).read_bytes() if (base / name).exists() else None
            for name in pio.EDITABLE_FILENAMES
        }

    def _json(self, name: str):
        return json.loads((Path(self.project_dir) / name).read_text(encoding="utf-8"))

    def _finished_run(self) -> bytes:
        """Give the project a progress.jsonl matching its current config."""
        return write_log(self.project_dir, *run_events(self.project_dir)).read_bytes()


class TestReadProject(ProjectEditTestCase):
    def test_reports_the_files_verbatim_and_the_assets_asymmetrically(self):
        data = pe.read_project(self.project_dir)
        self.assertTrue(data["exists"])
        self.assertEqual(data["candidates"], self._json("candidates.json"))
        self.assertEqual(data["judge_config"], self._json("judge_config.json"))
        # system prompts carry their text, attachments only their size
        self.assertTrue(all(isinstance(v, str) for v in data["system_prompts"].values()))
        for entry in data["test_files"]:
            self.assertEqual(set(entry), {"name", "path", "bytes"})

    def test_a_project_with_no_log_has_no_impact(self):
        self.assertIsNone(pe.read_project(self.project_dir)["impact"])

    def test_the_impact_of_an_earlier_edit_is_reported(self):
        self._finished_run()
        self.assertEqual(pe.read_project(self.project_dir)["impact"], {
            "outdated_responses": 0, "outdated_scores": 0, "new_responses": 0,
            "verdict_outdated": False, "message": "",
        })
        name = self._json("candidates.json")[0]["name"]
        pe.edit_project(self.project_dir, {"candidates": [{"name": name, "temperature": 0.123}]})
        impact = pe.read_project(self.project_dir)["impact"]
        self.assertGreater(impact["outdated_responses"], 0)
        self.assertEqual(impact["outdated_scores"], impact["outdated_responses"])
        self.assertIn(name, impact["message"])

    def test_a_missing_directory_reads_as_empty_rather_than_raising(self):
        data = pe.read_project(str(Path(self.project_dir) / "nope"))
        self.assertFalse(data["exists"])
        self.assertEqual(data["candidates"], [])


class TestNoOpPatch(ProjectEditTestCase):
    def test_an_empty_patch_writes_nothing_at_all(self):
        before = self._bytes()
        result = pe.edit_project(self.project_dir, {})
        self.assertTrue(result.ok)
        self.assertEqual(result.written, [])
        self.assertEqual(self._bytes(), before)

    def test_resending_a_value_a_file_already_holds_writes_nothing(self):
        current = self._json("candidates.json")[0]
        before = self._bytes()
        result = pe.edit_project(self.project_dir, {"candidates": [dict(current)]})
        self.assertTrue(result.ok)
        self.assertEqual(result.written, [])
        self.assertEqual(self._bytes(), before)

    def test_only_the_file_the_patch_touches_is_rewritten(self):
        before = self._bytes()
        result = pe.edit_project(
            self.project_dir,
            {"candidates": [{"name": self._json("candidates.json")[0]["name"],
                             "temperature": 0.123}]},
        )
        self.assertEqual(result.written, ["candidates.json"])
        after = self._bytes()
        for name in before:
            if name != "candidates.json":
                self.assertEqual(after[name], before[name], name)


class TestUpsertSemantics(ProjectEditTestCase):
    def test_an_existing_candidate_keeps_its_other_keys_and_their_order(self):
        original = self._json("candidates.json")[0]
        pe.edit_project(
            self.project_dir,
            {"candidates": [{"name": original["name"], "temperature": 0.42}]},
        )
        updated = self._json("candidates.json")[0]
        self.assertEqual(updated["temperature"], 0.42)
        self.assertEqual(list(updated), list(original))
        for key, value in original.items():
            if key != "temperature":
                self.assertEqual(updated[key], value, key)

    def test_a_new_candidate_is_appended_with_its_required_keys(self):
        count = len(self._json("candidates.json"))
        result = pe.edit_project(
            self.project_dir,
            {"candidates": [{"name": "Fresh", "model": "gemini-3-flash"}]},
        )
        self.assertTrue(result.ok, result.errors)
        candidates = self._json("candidates.json")
        self.assertEqual(len(candidates), count + 1)
        self.assertEqual(candidates[-1],
                         {"name": "Fresh", "provider": "google", "model": "gemini-3-flash"})

    def test_an_entry_with_no_identity_key_is_rejected(self):
        result = pe.edit_project(self.project_dir, {"candidates": [{"model": "m"}]})
        self.assertFalse(result.ok)
        self.assertIn("identifies it", result.errors[0])

    def test_a_test_case_attachment_accepts_a_string_a_list_and_null(self):
        pe.edit_project(self.project_dir, {"test_files": {"a.txt": "a", "b.txt": "b"}})
        tid = self._json("test_cases.json")[0]["id"]

        pe.edit_project(self.project_dir,
                        {"test_cases": [{"id": tid, "file": ["test_files/a.txt"]}]})
        self.assertEqual(self._json("test_cases.json")[0]["file"], "test_files/a.txt")

        pe.edit_project(
            self.project_dir,
            {"test_cases": [{"id": tid,
                             "file": ["test_files/a.txt", "test_files/b.txt"]}]},
        )
        self.assertEqual(self._json("test_cases.json")[0]["file"],
                         ["test_files/a.txt", "test_files/b.txt"])

        pe.edit_project(self.project_dir, {"test_cases": [{"id": tid, "file": None}]})
        self.assertNotIn("file", self._json("test_cases.json")[0])

    def test_backslashes_in_an_attachment_path_are_normalised(self):
        pe.edit_project(self.project_dir, {"test_files": {"a.txt": "a"}})
        tid = self._json("test_cases.json")[0]["id"]
        pe.edit_project(self.project_dir,
                        {"test_cases": [{"id": tid, "file": "test_files\\a.txt"}]})
        self.assertEqual(self._json("test_cases.json")[0]["file"], "test_files/a.txt")


class TestJudgeAndCriteria(ProjectEditTestCase):
    def test_a_nested_block_merges_without_disturbing_its_siblings(self):
        before = self._json("judge_config.json")
        pe.edit_project(self.project_dir,
                        {"judge_config": {"test_judge": {"temperature": 0.55}}})
        after = self._json("judge_config.json")
        self.assertEqual(after["test_judge"]["temperature"], 0.55)
        self.assertEqual(after["verdict_judge"], before["verdict_judge"])
        self.assertEqual(list(after), list(before))

    def test_global_criteria_merges_in_place(self):
        before = self._json("global_criteria.json")
        pe.edit_project(self.project_dir, {"global_criteria": {"mode": "none"}})
        after = self._json("global_criteria.json")
        self.assertEqual(after["mode"], "none")
        self.assertEqual(list(after), list(before))

    def test_a_section_of_the_wrong_shape_is_rejected(self):
        for patch in ({"judge_config": []}, {"global_criteria": "x"}, {"candidates": {}}):
            with self.subTest(patch=patch):
                self.assertFalse(pe.edit_project(self.project_dir, patch).ok)


class TestUnknownKeys(ProjectEditTestCase):
    def test_an_unknown_top_level_key_is_an_error_not_a_no_op(self):
        """A typo in a machine-written patch must never pass silently."""
        result = pe.edit_project(self.project_dir, {"candidate": [{"name": "X"}]})
        self.assertFalse(result.ok)
        self.assertIn("Unknown patch key 'candidate'", result.errors[0])

    def test_an_unknown_delete_key_is_rejected(self):
        result = pe.edit_project(self.project_dir, {"delete": {"reports": ["x"]}})
        self.assertFalse(result.ok)

    def test_a_patch_that_is_not_an_object_is_rejected(self):
        self.assertFalse(pe.edit_project(self.project_dir, [1, 2]).ok)


class TestGroupClusters(ProjectEditTestCase):
    """group_clusters.json through a patch: merged by name, outdating no result."""

    FILE = pio.GROUP_CLUSTERS_FILE

    def _seed(self):
        result = pe.edit_project(self.project_dir, {"group_clusters": {
            "defaults": {"x_axis": "time", "threshold": 6},
            "clusters": [
                {"name": "A", "groups": ["Default group"], "front": "lower"},
                {"name": "B", "groups": ["Default group"]},
            ],
        }})
        self.assertTrue(result.ok, result.errors)
        return result

    def test_creating_it_writes_only_that_file(self):
        self.assertEqual(self._seed().written, [self.FILE])
        self.assertEqual(pe.read_project(self.project_dir)["group_clusters"]["defaults"],
                         {"x_axis": "time", "threshold": 6})

    def test_read_project_reports_an_absent_file_as_empty(self):
        self.assertEqual(pe.read_project(self.project_dir)["group_clusters"], {})

    def test_it_outdates_nothing(self):
        self._finished_run()
        self.assertEqual(self._seed().impact["message"], "")

    def test_clusters_merge_by_name_and_null_takes_an_override_back(self):
        self._seed()
        result = pe.edit_project(self.project_dir, {"group_clusters": {
            "defaults": {"threshold": None},
            "clusters": [{"name": "A", "front": None, "x_axis": "out_tokens"},
                         {"name": "C", "groups": ["Default group"]}],
        }})
        self.assertTrue(result.ok, result.errors)
        data = self._json(self.FILE)
        self.assertEqual(data["defaults"], {"x_axis": "time"})
        self.assertEqual([c["name"] for c in data["clusters"]], ["A", "B", "C"])
        self.assertEqual(data["clusters"][0],
                         {"name": "A", "groups": ["Default group"], "x_axis": "out_tokens"})

    def test_delete_by_cluster_name(self):
        self._seed()
        result = pe.edit_project(self.project_dir, {"delete": {"group_clusters": ["A"]}})
        self.assertTrue(result.ok, result.errors)
        self.assertEqual([c["name"] for c in self._json(self.FILE)["clusters"]], ["B"])

    def test_deleting_an_absent_cluster_is_an_error(self):
        result = pe.edit_project(self.project_dir, {"delete": {"group_clusters": ["Ghost"]}})
        self.assertFalse(result.ok)
        self.assertIn("no cluster named 'Ghost'", result.errors[0])

    def test_a_typo_in_a_key_is_an_error(self):
        result = pe.edit_project(self.project_dir, {"group_clusters": {"cluster": []}})
        self.assertFalse(result.ok)
        self.assertTrue(any("unknown key 'cluster'" in e for e in result.errors))
        self.assertFalse((Path(self.project_dir) / self.FILE).exists())

    def test_a_cluster_without_a_name_is_an_error(self):
        result = pe.edit_project(self.project_dir, {"group_clusters": {"clusters": [{"groups": []}]}})
        self.assertFalse(result.ok)
        self.assertIn("needs a 'name'", result.errors[0])


class TestDelete(ProjectEditTestCase):
    def test_deleting_a_candidate_removes_only_that_entry(self):
        names = [c["name"] for c in self._json("candidates.json")]
        result = pe.edit_project(self.project_dir, {"delete": {"candidates": [names[0]]}})
        self.assertTrue(result.ok, result.errors)
        self.assertEqual([c["name"] for c in self._json("candidates.json")], names[1:])

    def test_deleting_something_absent_is_an_error(self):
        result = pe.edit_project(self.project_dir, {"delete": {"candidates": ["ghost"]}})
        self.assertFalse(result.ok)
        self.assertIn("no entry with name", result.errors[0])

    def test_an_asset_still_referenced_cannot_be_deleted(self):
        pe.edit_project(self.project_dir, {"system_prompts": {"terse.txt": "Be terse."}})
        pe.edit_project(
            self.project_dir,
            {"candidates": [{"name": "T", "model": "m", "system_prompt_file": "terse.txt"}]},
        )
        result = pe.edit_project(self.project_dir,
                                 {"delete": {"system_prompts": ["terse.txt"]}})
        self.assertFalse(result.ok)
        self.assertIn("still used by", result.errors[0])
        self.assertTrue((Path(self.project_dir) / "system_prompts" / "terse.txt").exists())

    def test_dropping_the_asset_and_its_only_user_in_one_patch_is_allowed(self):
        """The check runs against the post-patch draft, not what is on disk."""
        pe.edit_project(self.project_dir, {"system_prompts": {"terse.txt": "Be terse."}})
        pe.edit_project(
            self.project_dir,
            {"candidates": [{"name": "T", "model": "m", "system_prompt_file": "terse.txt"}]},
        )
        result = pe.edit_project(
            self.project_dir,
            {"delete": {"candidates": ["T"], "system_prompts": ["terse.txt"]}},
        )
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(result.deleted, ["system_prompts/terse.txt"])
        self.assertFalse((Path(self.project_dir) / "system_prompts" / "terse.txt").exists())


class TestAssetPathTraversal(ProjectEditTestCase):
    """A delete name is a bare filename, never a path.

    The write side was guarded from the start; the delete side reached unlink()
    unchecked, so a patch could remove a file outside the project directory.
    This path is the one an LLM or a script drives through MCP, so its caller
    is not the project owner and cannot be trusted with a path.
    """

    BAD_NAMES = ["..", "sub/x.txt", "/etc/passwd", "C:/Windows/x.txt"]

    def test_a_traversal_in_delete_reaches_nothing_and_is_refused(self):
        """The depths matter: from <project>/system_prompts/, '../x' lands in
        the project directory and '../../x' lands outside it entirely. Both
        escape the asset directory, and both files must survive.

        Each target is made to EXIST, or the pre-fix code would refuse it as
        'does not exist' and the test would pass for the wrong reason.
        """
        in_project = Path(self.project_dir) / "sentinel.txt"
        outside = Path(self.project_dir).parent / "sentinel_outside.txt"
        for sentinel in (in_project, outside):
            sentinel.write_text("do not delete me", encoding="utf-8")
            self.addCleanup(sentinel.unlink, missing_ok=True)

        traversals = ["../sentinel.txt", "../../sentinel_outside.txt"]
        for kind in ("system_prompts", "test_files"):
            for name in traversals + self.BAD_NAMES:
                with self.subTest(kind=kind, name=name):
                    result = pe.edit_project(self.project_dir, {"delete": {kind: [name]}})
                    self.assertFalse(result.ok)
                    self.assertTrue(
                        any("Cannot delete" in e for e in result.errors), result.errors,
                    )
                    self.assertTrue(in_project.exists(), f"{name} deleted a file in the project")
                    self.assertTrue(outside.exists(), f"{name} deleted a file outside the project")

    def test_delete_goes_through_projectio_delete_asset(self):
        """The direct unlink() must not come back: delete_asset is where the
        filename, existence and 'still used by' guards live."""
        pe.edit_project(self.project_dir, {"system_prompts": {"gone.txt": "bye"}})
        with patch("prompttestenv.projectedit.pio.delete_asset") as mock_delete:
            result = pe.edit_project(
                self.project_dir, {"delete": {"system_prompts": ["gone.txt"]}},
            )
        self.assertTrue(result.ok, result.errors)
        mock_delete.assert_called_once()
        self.assertEqual(mock_delete.call_args.args[1:], ("system_prompts", "gone.txt"))

    def test_a_traversal_is_refused_on_a_dry_run_too(self):
        """The check sits in _asset_plan, which runs before the dry_run branch."""
        result = pe.edit_project(
            self.project_dir, {"delete": {"test_files": ["../x.txt"]}}, dry_run=True,
        )
        self.assertFalse(result.ok)


class TestOrder(ProjectEditTestCase):
    def test_reordering_moves_the_whole_entry(self):
        names = [c["name"] for c in self._json("candidates.json")]
        result = pe.edit_project(self.project_dir,
                                 {"order": {"candidates": list(reversed(names))}})
        self.assertTrue(result.ok, result.errors)
        self.assertEqual([c["name"] for c in self._json("candidates.json")],
                         list(reversed(names)))

    def test_a_partial_order_is_rejected_rather_than_dropping_entries(self):
        names = [c["name"] for c in self._json("candidates.json")]
        result = pe.edit_project(self.project_dir, {"order": {"candidates": names[:1]}})
        self.assertFalse(result.ok)
        self.assertIn("every entry exactly once", result.errors[0])


class TestImpact(ProjectEditTestCase):
    def test_an_edit_that_outdates_results_is_written_with_a_warning(self):
        log = self._finished_run()
        test_id = self._json("test_cases.json")[0]["id"]
        result = pe.edit_project(self.project_dir,
                                 {"test_cases": [{"id": test_id, "criteria": "Something else"}]})
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(result.written, ["test_cases.json"])
        self.assertEqual(result.impact["outdated_responses"], 0)
        self.assertGreater(result.impact["outdated_scores"], 0)
        self.assertIn(result.impact["message"], result.warnings)
        self.assertEqual((Path(self.project_dir) / "progress.jsonl").read_bytes(), log)

    def test_an_addition_is_counted_without_a_warning(self):
        self._finished_run()
        result = pe.edit_project(self.project_dir, {"judge_config": {"repetitions": 9}})
        self.assertTrue(result.ok, result.errors)
        self.assertGreater(result.impact["new_responses"], 0)
        self.assertEqual(result.impact["outdated_scores"], 0)
        self.assertNotIn(result.impact["message"], result.warnings)

    def test_a_reasoning_only_edit_outdates_nothing(self):
        self._finished_run()
        result = pe.edit_project(self.project_dir,
                                 {"judge_config": {"reasoning_analysis": "best"}})
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(result.impact["message"], "")
        self.assertEqual(self._json("judge_config.json")["reasoning_analysis"], "best")

    def test_a_project_with_no_log_has_no_impact(self):
        result = pe.edit_project(self.project_dir, {"judge_config": {"repetitions": 9}})
        self.assertTrue(result.ok, result.errors)
        self.assertIsNone(result.impact)


class TestDryRun(ProjectEditTestCase):
    def test_it_reports_what_would_change_and_writes_nothing(self):
        before = self._bytes()
        result = pe.edit_project(self.project_dir,
                                 {"judge_config": {"repetitions": 9}}, dry_run=True)
        self.assertTrue(result.ok)
        self.assertEqual(result.written, ["judge_config.json"])
        self.assertEqual(self._bytes(), before)

    def test_it_reports_the_impact_without_writing(self):
        self._finished_run()
        before = self._bytes()
        name = self._json("candidates.json")[0]["name"]
        result = pe.edit_project(
            self.project_dir, {"candidates": [{"name": name, "temperature": 0.123}]}, dry_run=True,
        )
        self.assertTrue(result.ok)
        self.assertGreater(result.impact["outdated_responses"], 0)
        self.assertEqual(self._bytes(), before)

    def test_a_staged_asset_is_not_written(self):
        result = pe.edit_project(self.project_dir,
                                 {"system_prompts": {"x.txt": "body"}}, dry_run=True)
        self.assertEqual(result.written, ["system_prompts/x.txt"])
        self.assertFalse((Path(self.project_dir) / "system_prompts" / "x.txt").exists())


class TestAssetsThroughAPatch(ProjectEditTestCase):
    def test_a_system_prompt_is_written_and_flagged_as_untracked(self):
        result = pe.edit_project(self.project_dir,
                                 {"system_prompts": {"terse.txt": "Be terse."}})
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(result.written, ["system_prompts/terse.txt"])
        path = Path(self.project_dir) / "system_prompts" / "terse.txt"
        self.assertEqual(path.read_text(encoding="utf-8"), "Be terse.")
        self.assertTrue(any("does not notice changes" in w for w in result.warnings))

    def test_writing_an_asset_alone_never_touches_a_config_file(self):
        before = self._bytes()
        pe.edit_project(self.project_dir, {"test_files": {"notes.md": "hello"}})
        self.assertEqual(self._bytes(), before)

    def test_a_prompt_and_the_candidate_using_it_land_in_one_patch(self):
        result = pe.edit_project(self.project_dir, {
            "system_prompts": {"terse.txt": "Be terse."},
            "candidates": [{"name": "Terse", "model": "m",
                            "system_prompt_file": "terse.txt"}],
        })
        self.assertTrue(result.ok, result.errors)
        # The prompt is staged, not yet on disk, when validate() runs. It must
        # still count as present, or every such patch would warn about a file it
        # is creating in the same call.
        self.assertFalse(any("terse.txt" in w and "missing" in w for w in result.warnings))

    def test_a_bad_filename_and_a_wrong_suffix_are_refused(self):
        for spec in ({"sub/x.txt": "b"}, {"x.md": "b"}, {"..": "b"}):
            with self.subTest(spec=spec):
                self.assertFalse(
                    pe.edit_project(self.project_dir, {"system_prompts": spec}).ok
                )

    def test_binary_content_is_refused_with_an_explanation(self):
        result = pe.edit_project(self.project_dir, {"test_files": {"x.bin": [0, 1]}})
        self.assertFalse(result.ok)
        self.assertIn("must be text", result.errors[0])

    def test_a_null_value_points_at_the_delete_key(self):
        result = pe.edit_project(self.project_dir, {"system_prompts": {"x.txt": None}})
        self.assertFalse(result.ok)
        self.assertIn("delete.system_prompts", result.errors[0])


class TestValidationGate(ProjectEditTestCase):
    def test_a_project_already_holding_a_duplicate_name_cannot_be_edited(self):
        """upsert cannot create a duplicate, but a hand-edited file can hold one.

        The gate then blocks every later patch until it is fixed, exactly as the
        editor's Save button does.
        """
        existing = self._json("candidates.json")[0]["name"]
        draft = pio.load_project(self.project_dir)
        draft.candidates.append({"name": existing, "provider": "google", "model": "m"})
        pio.save_project(draft)
        before = self._bytes()

        result = pe.edit_project(self.project_dir, {"judge_config": {"repetitions": 4}})
        self.assertFalse(result.ok)
        self.assertTrue(any("used more than once" in e for e in result.errors))
        self.assertEqual(self._bytes(), before)

    def test_an_unparseable_assert_lambda_blocks_the_write(self):
        tid = self._json("test_cases.json")[0]["id"]
        before = self._bytes()
        result = pe.edit_project(self.project_dir, {
            "test_cases": [{"id": tid, "judge_type": "assert", "criteria": "s: ("}],
        })
        self.assertFalse(result.ok)
        self.assertEqual(self._bytes(), before)

    def test_a_missing_attachment_only_warns(self):
        tid = self._json("test_cases.json")[0]["id"]
        result = pe.edit_project(
            self.project_dir,
            {"test_cases": [{"id": tid, "file": "test_files/ghost.csv"}]},
        )
        self.assertTrue(result.ok, result.errors)
        self.assertTrue(any("ghost.csv" in w for w in result.warnings))


class TestFailureModes(ProjectEditTestCase):
    def test_a_missing_project_points_at_init(self):
        result = pe.edit_project(str(Path(self.project_dir) / "nope"), {})
        self.assertFalse(result.ok)
        self.assertIn("Use 'init' first", result.errors[0])

    def test_summary_prefixes_a_failure_the_way_the_runner_does(self):
        result = pe.edit_project(str(Path(self.project_dir) / "nope"), {})
        self.assertTrue(result.summary().startswith("Error:"))

    def test_to_dict_is_json_serialisable(self):
        result = pe.edit_project(self.project_dir, {})
        json.dumps(result.to_dict())  # must not raise
        self.assertIn("impact", result.to_dict())


class TestParsePatch(unittest.TestCase):
    def test_valid_object(self):
        self.assertEqual(pe.parse_patch('{"candidates": []}'), {"candidates": []})

    def test_broken_json_and_non_objects_are_rejected(self):
        for text in ("{{{", "[1, 2]", '"x"'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                pe.parse_patch(text)


if __name__ == "__main__":
    unittest.main()
