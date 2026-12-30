"""Shared test helpers — not a test file itself (no Test* classes here).

Deliberately no ``tests/__init__.py`` in this directory: ``unittest discover``
run as ``python -m unittest discover -s tests`` (no ``-t``) defaults the
top-level directory to ``tests`` itself, which puts ``tests/`` on ``sys.path``
and lets every file in it import this module as a bare top-level module
(``from testutils import ...``). Adding an ``__init__.py`` would instead make
unittest climb to the project root as the top-level directory and require
``from tests.testutils import ...`` everywhere — pick one convention and this
file assumes the no-``__init__.py`` one throughout the suite.

Provides:
- LoggerResetTestCase: resets prompttestenv.logger's module-global backend
  to "console" after every test, so a test that flips it to "streamlit"
  (or imports prompttestenv.gui.app, which does so as an import-time side
  effect) never leaks state into unrelated tests run afterward.
- ResidencyResetTestCase: clears prompttestenv.api's record of which local
  model is currently pinned resident, so no test can make another one release
  a model it never loaded.
- stamped()/write_log(): progress.jsonl events carrying the ``inputs`` a run
  would have written under the project's current configuration, so that a
  seeded log counts as up to date.
- run_events(): the gen and eval events of a finished run over a project.
- make_temp_project(): copies the read-only tests/fixtures/smoke_project/
  fixture into a fresh temp directory and returns its path. Callers must
  never write into fixtures/smoke_project/ directly, since generation,
  evaluation and progress-tracking code all write into the project
  directory they're given (progress.jsonl, and Report/ with its verdict_prompt_debug*.txt).
"""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import prompttestenv.api as api
import prompttestenv.logger as logger
from prompttestenv.fingerprints import eval_inputs, gen_inputs, verdict_inputs
from prompttestenv.models import Candidate, GlobalCriteria, JudgeConfig, TestCase
from prompttestenv.projectio import ProjectDraft, load_project

FIXTURES_DIR = Path(__file__).parent / "fixtures"
SMOKE_PROJECT_FIXTURE = FIXTURES_DIR / "smoke_project"


class LoggerResetTestCase(unittest.TestCase):
    """Base TestCase that resets the logger backend to 'console' after each test."""

    def tearDown(self) -> None:
        logger.set_backend("console")
        super().tearDown()


class ResidencyResetTestCase(unittest.TestCase):
    """Base TestCase that forgets which local model api.py thinks is resident.

    The slot is module state, so a key left behind by one test would make a
    later one release a model it never loaded, and in a test that does not patch
    the client that means a real request.
    """

    def setUp(self) -> None:
        super().setUp()
        api._reset_residency_state()
        self.addCleanup(api._reset_residency_state)


def make_temp_project() -> str:
    """Copy the smoke_project fixture into a new temp directory.

    Returns:
        Path (str) to the temp directory containing a fresh copy of the
        fixture's config files. The caller owns cleanup, e.g.:

            project_dir = make_temp_project()
            self.addCleanup(shutil.rmtree, project_dir, ignore_errors=True)
    """
    tmp_dir = tempfile.mkdtemp(prefix="prompttestenv_test_")
    shutil.copytree(SMOKE_PROJECT_FIXTURE, tmp_dir, dirs_exist_ok=True)
    return tmp_dir


def stamped(project_dir: str, event: dict) -> dict:
    """Add to an event the ``inputs`` a run would write under the current config.

    Events about a candidate or a test the project does not configure, and the
    kinds that carry no ``inputs``, come back as they are.
    """
    candidates = {c.name: c for c in Candidate.load_all(project_dir)}
    tests = {t.id: t for t in TestCase.load_all(project_dir)}
    judge_config = JudgeConfig.load(project_dir)
    judge_config.global_criteria = GlobalCriteria.load(project_dir)
    test = tests.get(event.get("test_id"))
    if event["type"] == "gen" and test and event["cand_id"] in candidates:
        return {**event, "inputs": gen_inputs(candidates[event["cand_id"]], test)}
    if event["type"] == "eval" and test:
        return {**event, "inputs": eval_inputs(test, judge_config)}
    if event["type"] == "verdict":
        groups = {t.id: t.group for t in tests.values()}
        return {**event, "inputs": verdict_inputs(list(candidates.values()), groups, judge_config)}
    return event


def run_events(project: ProjectDraft | str) -> list[dict]:
    """The events of a finished run over a project: every response and its score."""
    draft = load_project(project) if isinstance(project, str) else project
    return [
        {"type": kind, "cand_id": c["name"], "test_id": t["id"], "rep": rep, **values}
        for kind, values in (("gen", {"output": "x"}), ("eval", {"score": 5, "global_score": -1}))
        for c in draft.candidates for t in draft.tests
        for rep in range(JudgeConfig.from_dict(draft.judge).repetitions)
    ]


def write_log(project_dir: str, *events: dict) -> Path:
    """Write a progress.jsonl holding these events, each one stamped()."""
    path = Path(project_dir) / "progress.jsonl"
    lines = [{"type": "meta"}, *(stamped(project_dir, event) for event in events)]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return path
