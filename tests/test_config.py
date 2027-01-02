from __future__ import annotations

import importlib.resources
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import prompttestenv.config as config
from prompttestenv.models import REASONING_DIMENSIONS
from testutils import LoggerResetTestCase

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestInitProject(LoggerResetTestCase):
    def setUp(self):
        # Two separate temp dirs: one stands in for the working directory that
        # init_project scaffolds secrets.json into (so it never touches the
        # actual repo), one is the project_dir under test.
        self.fake_cwd = Path(tempfile.mkdtemp(prefix="prompttestenv_test_root_"))
        self.project_dir = tempfile.mkdtemp(prefix="prompttestenv_test_project_")
        self.addCleanup(shutil.rmtree, str(self.fake_cwd), ignore_errors=True)
        self.addCleanup(shutil.rmtree, self.project_dir, ignore_errors=True)
        real_cwd = os.getcwd()
        os.chdir(self.fake_cwd)
        self.addCleanup(os.chdir, real_cwd)

    def test_creates_all_expected_files(self):
        config.init_project(self.project_dir)

        p = Path(self.project_dir)
        self.assertTrue((p / "candidates.json").exists())
        self.assertTrue((p / "judge_config.json").exists())
        self.assertTrue((p / "test_cases.json").exists())
        self.assertTrue((p / "global_criteria.json").exists())
        self.assertTrue((p / "system_prompts" / "pirate_prompt.txt").exists())
        self.assertTrue((p / "test_files" / "sample.txt").exists())
        self.assertTrue((self.fake_cwd / "secrets.json").exists())

        # Regression guard for the templates/default_*.json resource-file
        # loading path: confirm actual prompt content was written, not just
        # that the file exists.
        judge_data = json.loads((p / "judge_config.json").read_text(encoding="utf-8"))
        self.assertTrue(judge_data["test_judge"]["evaluation_template"].strip())

    def test_default_candidates_have_expected_shape(self):
        config.init_project(self.project_dir)
        data = json.loads((Path(self.project_dir) / "candidates.json").read_text(encoding="utf-8"))
        self.assertEqual(len(data), 4)
        self.assertEqual(data[0]["name"], "Baseline")

    def test_does_not_touch_the_real_repo_secrets(self):
        # Sanity check that the chdir actually redirected the scaffold away
        # from the real repository, whose secrets.json holds live credentials.
        real_root = Path(__file__).resolve().parent.parent
        before = (real_root / "secrets.json").read_bytes() if (real_root / "secrets.json").exists() else None

        config.init_project(self.project_dir)

        self.assertNotEqual(Path.cwd().resolve(), real_root)
        self.assertTrue((self.fake_cwd / "secrets.json").exists())
        after = (real_root / "secrets.json").read_bytes() if (real_root / "secrets.json").exists() else None
        self.assertEqual(before, after, "init_project wrote into the real repository")

    def test_second_call_does_not_overwrite_existing_files(self):
        config.init_project(self.project_dir)
        cand_file = Path(self.project_dir) / "candidates.json"
        cand_file.write_text('[{"name": "custom"}]', encoding="utf-8")

        config.init_project(self.project_dir)

        data = json.loads(cand_file.read_text(encoding="utf-8"))
        self.assertEqual(data, [{"name": "custom"}])

    def test_custom_candidates_with_system_prompt_text_are_saved_to_file(self):
        config.init_project(
            self.project_dir,
            custom_candidates=[{"name": "X", "model": "m", "system_prompt_text": "Be nice."}],
        )
        data = json.loads((Path(self.project_dir) / "candidates.json").read_text(encoding="utf-8"))
        self.assertEqual(data[0]["system_prompt_file"], "custom_prompt_0.txt")
        self.assertNotIn("system_prompt_text", data[0])
        prompt_path = Path(self.project_dir) / "system_prompts" / "custom_prompt_0.txt"
        self.assertEqual(prompt_path.read_text(encoding="utf-8"), "Be nice.")


class TestInitProjectLineEndings(unittest.TestCase):
    """Every scaffolded file is LF, on every platform.

    The eight open(..., "w") here had no newline= argument, so Python turned
    each "
" into CRLF on Windows while projectio.seed_project wrote the same
    templates with newline="
". The two scaffolds therefore produced different
    bytes for the same project, and three of these files are hashed as raw
    bytes to decide whether a run may resume.
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="prompttestenv_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.project_dir = os.path.join(self.tmp, "proj")
        cwd = os.getcwd()
        os.chdir(self.tmp)          # secrets.json is written into the CWD
        self.addCleanup(os.chdir, cwd)
        config.init_project(self.project_dir)

    def test_no_scaffolded_file_holds_crlf(self):
        found = []
        for root, _dirs, files in os.walk(self.project_dir):
            for name in files:
                path = os.path.join(root, name)
                if b"\r\n" in open(path, "rb").read():
                    found.append(os.path.relpath(path, self.project_dir))
        self.assertEqual(found, [], f"CRLF in {found}")


class TestSecretsScaffold(LoggerResetTestCase):
    """Credentials are UnifiedAiClient's job; this project only scaffolds the file.

    It has to scaffold it in the directory UnifiedAiClient actually reads
    (the CWD), otherwise a non-editable install writes it into site-packages
    where nothing will ever look.
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="prompttestenv_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_example_file_matches_the_scaffold_template(self):
        """The two drift apart silently otherwise, and only one of them is tested."""
        example = json.loads((PROJECT_ROOT / "secrets.json.example").read_text(encoding="utf-8"))
        self.assertEqual(example, config.SECRETS_TEMPLATE)

    def test_template_covers_every_credential_the_client_looks_for(self):
        from unified_ai_client.config import _ENV_VAR_MAP

        self.assertEqual(set(config.SECRETS_TEMPLATE), set(_ENV_VAR_MAP.values()))

    def test_keys_are_scaffolded_empty_not_with_a_placeholder(self):
        """A placeholder string would reach the provider as a real key."""
        self.assertTrue(all(v == "" for v in config.SECRETS_TEMPLATE.values()))

    def test_created_in_the_working_directory_that_the_client_reads(self):
        cwd = os.getcwd()
        os.chdir(self.tmp)
        self.addCleanup(os.chdir, cwd)
        config.init_project(os.path.join(self.tmp, "Proj"))
        written = Path(self.tmp) / "secrets.json"
        self.assertTrue(written.exists())
        self.assertEqual(json.loads(written.read_text(encoding="utf-8")), config.SECRETS_TEMPLATE)

    def test_existing_secrets_file_is_never_overwritten(self):
        cwd = os.getcwd()
        os.chdir(self.tmp)
        self.addCleanup(os.chdir, cwd)
        existing = Path(self.tmp) / "secrets.json"
        existing.write_text('{"google_api_key": "real-key"}', encoding="utf-8")
        config.init_project(os.path.join(self.tmp, "Proj"))
        self.assertEqual(json.loads(existing.read_text(encoding="utf-8")), {"google_api_key": "real-key"})


class TestAppConfig(LoggerResetTestCase):
    """config.json holds the measurement instrument, so its resolution is part of the contract."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="prompttestenv_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.addCleanup(os.chdir, os.getcwd())

    def _write(self, directory, payload):
        path = Path(directory) / "config.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_explicit_path_is_read(self):
        path = self._write(self.tmp, {"local_providers": ["from-file"]})
        self.assertEqual(config.AppConfig.load(path).local_providers, ["from-file"])

    def test_working_directory_takes_precedence_over_the_repo_root(self):
        self._write(self.tmp, {"local_providers": ["from-cwd"]})
        os.chdir(self.tmp)
        self.assertEqual(config.AppConfig.load().local_providers, ["from-cwd"])

    def test_falls_back_to_the_repo_root_when_the_cwd_has_none(self):
        empty = tempfile.mkdtemp(prefix="prompttestenv_test_")
        self.addCleanup(shutil.rmtree, empty, ignore_errors=True)
        os.chdir(empty)
        loaded = config.AppConfig.load()
        self.assertEqual(loaded.reasoning_schema.dimension_names, list(REASONING_DIMENSIONS))

    def test_falls_back_to_the_packaged_default_when_no_file_exists(self):
        """An install from requirements_prod.txt has no config.json anywhere near the cwd."""
        loaded = config.AppConfig.load(Path(self.tmp) / "absent.json")
        self.assertEqual(loaded.reasoning_schema.dimension_names, list(REASONING_DIMENSIONS))
        self.assertTrue(loaded.reasoning_schema.dimension_template)

    def test_unreadable_file_degrades_instead_of_raising(self):
        path = Path(self.tmp) / "config.json"
        path.write_text("{ not json", encoding="utf-8")
        with patch("prompttestenv.logger.log_warning"):
            loaded = config.AppConfig.load(path)
        self.assertEqual(loaded.reasoning_schema.dimension_names, list(REASONING_DIMENSIONS))

    def test_missing_keys_come_from_the_packaged_copy(self):
        loaded = config.AppConfig.load(self._write(self.tmp, {}))
        self.assertEqual(loaded.reasoning_defaults.dimension_mode, "split")
        self.assertEqual(loaded.unit_splitting.min_unit_chars, 15)
        self.assertEqual(loaded.reasoning_schema.dimension_names, list(REASONING_DIMENSIONS))

    def test_a_partial_section_keeps_the_packaged_rest(self):
        """A prompt or a metadata text the user did not write is not an empty one."""
        loaded = config.AppConfig.load(self._write(
            self.tmp, {"reasoning_schema": {"coverage_threshold": 3}}))
        packaged = config.AppConfig.load(str(Path(self.tmp) / "missing.json"))
        self.assertEqual(loaded.reasoning_schema.coverage_threshold, 3)
        self.assertEqual(loaded.reasoning_schema.dimension_template,
                         packaged.reasoning_schema.dimension_template)
        self.assertEqual(loaded.verdict_metadata, packaged.verdict_metadata)

    def test_another_tools_config_is_skipped_with_a_warning(self):
        foreign = self._write(self.tmp, {"theme": "dark"})
        with patch("prompttestenv.logger.log_warning") as warn:
            loaded = config.AppConfig.load(foreign)
        self.assertIn("not a PromptTestEnv configuration", warn.call_args.args[0])
        self.assertEqual(loaded.reasoning_schema.dimension_names, list(REASONING_DIMENSIONS))

    def test_warmup_is_read_from_the_file(self):
        path = self._write(self.tmp, {"warmup": {"enabled": False}})
        self.assertFalse(config.AppConfig.load(path).warmup.enabled)

    def test_warmup_defaults_to_on_when_the_section_is_absent(self):
        """A config.json predating this section must still warm up."""
        self.assertTrue(config.AppConfig.load(self._write(self.tmp, {})).warmup.enabled)

    def test_shipped_config_enables_warmup(self):
        self.assertTrue(config.AppConfig.load().warmup.enabled)

    def test_logging_level_is_read_from_the_file(self):
        path = self._write(self.tmp, {"logging": {"level": "debug"}})
        self.assertEqual(config.AppConfig.load(path).logging.level, "debug")

    def test_logging_defaults_to_silent_when_the_section_is_absent(self):
        """A config.json predating this section must not turn UAC logging on."""
        self.assertEqual(config.AppConfig.load(self._write(self.tmp, {})).logging.level, "silent")

    def test_shipped_config_silences_the_client(self):
        self.assertEqual(config.AppConfig.load().logging.level, "silent")

    def test_unknown_keys_are_ignored(self):
        path = self._write(self.tmp, {"unit_splitting": {"min_unit_chars": 9, "future_knob": 1}})
        self.assertEqual(config.AppConfig.load(path).unit_splitting.min_unit_chars, 9)

    def test_schema_stamp_tracks_meaning_not_presentation(self):
        base = config.AppConfig.load().reasoning_schema

        recoloured = config.AppConfig.load().reasoning_schema
        recoloured.dimensions[0].color = "#000000"
        self.assertEqual(base.stamp, recoloured.stamp, "a colour is presentation, not measurement")

        reworded = config.AppConfig.load().reasoning_schema
        reworded.dimensions[0].definition += " (reworded)"
        self.assertNotEqual(base.stamp, reworded.stamp)

    def test_get_app_config_caches_until_asked_to_reload(self):
        first = config.get_app_config()
        self.assertIs(config.get_app_config(), first)
        self.assertIsNot(config.get_app_config(reload=True), first)

    def test_shipped_default_matches_the_repo_root_config(self):
        """Two copies exist so a prod install still resolves one; they must not drift apart."""
        root = json.loads((PROJECT_ROOT / "config.json").read_text(encoding="utf-8"))
        packaged = json.loads(
            importlib.resources.files("prompttestenv")
            .joinpath("templates/default_config.json")
            .read_text(encoding="utf-8")
        )
        self.assertEqual(root, packaged)


if __name__ == "__main__":
    unittest.main()
