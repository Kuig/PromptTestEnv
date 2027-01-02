# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0] - 2027-01-02

### Added

- `Examples/`, a versioned folder of ready-to-run sample projects. The first is
  `ModelsBenchmark`, a reduced multi-benchmark comparison of candidate models
  (24 tests in 12 groups: reasoning, coding, instruction following, factual
  calibration, long context, bias, emotional and moral judgement, safety,
  vision and trick questions). Its providers and models are placeholders to
  replace with your own. The files a run produces inside an example are
  git-ignored.
- `Examples/PaperReviewer`, a sample project that uses the framework as a
  review pipeline instead of a benchmark: seven reviewer personas review two
  published CC BY papers (PDF attachments, from PeerJ Computer Science and
  eLife, both with public peer review), and the verdict judge merges their
  reports into one consolidated review per paper plus an index. Its providers
  and models are placeholders, as in every example.
- `Examples/JudgesBenchmark`, a sample project that tests the candidates as
  judges: 30 tests in 5 groups, each one call of the test judge, the verdict
  judge or the reasoning judge, scored against a known good answer. It is a
  starting point for choosing a local model for each role, and its `README.md`
  says how to add your own items.
- `Examples/QuickComparison`, the smallest useful project: two system prompts,
  three tests, a two-key `judge_config.json` and no judge call. The README has a
  new Quick start section built on it.
- `Examples/SystemPromptEffect`, a sample project that measures what a system
  prompt does to a model rather than which model is best: two sizes of one
  model family, each run without a system prompt and with a terse-style one
  (adapted from the MIT-licensed `caveman` skill), on 10 technical and
  judgment items. It shows `role` splitting the report by condition, a Global
  score measuring conciseness, partial-credit `assert` lambdas and a local
  reasoning judge.
- `docs/shipped-examples.md`, a guide to the examples: how to run one, how to
  adapt one in the project editor, and which file or test shows which feature.
- `docs/writing-judges.md`, a guide to writing rubrics, `assert` lambdas and
  verdict prompts, with a checklist.
- Computed score tables in the HTML report. Beside each group's frontier (or
  the overall one, without `group_verdicts`), one row per candidate with task
  score and SD, global score, time, output and thinking tokens; under the final
  verdict, the mean task score of every candidate in every group.
- `include_score_tables` in `group_clusters.json` (default `true`). `false`
  removes those tables and the final verdict's overall ranking, for projects
  whose candidates are not competing. Editable in the project editor.
- `group_aggregate` and `ranking` in the JSON report (`schema_version` 1.2).
- Group verdicts are saved to `progress.jsonl` as they are written, so a run
  whose verdict failed halfway buys only the missing ones.
- `global_verdict_judge` in `judge_config.json`, an optional judge for the final
  verdict alone when `group_verdicts` is on. Changing it costs one call. Both
  judges are shown in the HTML and JSON reports (`schema_version` 1.3).
  Editable in the project editor.
- Reports without a verdict: `write_verdict: false` in `judge_config.json`, or
  `--no-verdict` on `run` and `render` (`verdict=False` in the library and in the
  MCP tools, a menu in the GUI, a checkbox in the project editor). The HTML has
  its plots and score tables and the JSON a `null` verdict, and no verdict judge
  is called. `render --no-verdict` also works on `winner_only` and interrupted
  runs.
- `--redo-changed` and `--keep-changed` on `run` (`on_change` in the library and
  in `prompttest_run_project`, a menu in the GUI), for stored results whose
  settings changed: redo only those, or declare them still valid.
- The worst response beside the best one, in the HTML and JSON reports. It is
  the lowest-scoring repetition, leaving out timeouts and provider errors, and
  each of the two now has its own scores, reasons, response and reasoning trace.
  `render` adds it to existing runs without any LLM call.
- `"worst"` and `"best+worst"` for `reasoning_analysis`. The second reports two
  profiles per candidate, to compare how a model reasons when it does best and
  when it does worst. Also in the project editor.
- `--retry-scores` on `run` (`retry_scores` in the library and in
  `prompttest_run_project`, a checkbox in the GUI): judges again the responses
  whose judge failed, and generates nothing that is already stored.
- Partial coverage. A candidate with no valid score on some tests carries a note
  such as "3/4 tests" in the score matrix, the tables, the frontiers, the JSON
  report and the verdict payload. Means and order are unchanged.
- Counts of timeouts, model malfunctions, unanswered calls and responses cut off
  by the output limit, per candidate, in the HTML and JSON reports and at the end
  of a run (`schema_version` 2.1).

### Changed

- **Breaking:** in the JSON report, `reasoning_profile` is now
  `reasoning_profiles`, with one entry per profile (`best`, `worst` or `all`).
  `worst` is new, and `best` also carries `rep`, `score` and `global_score`
  (`schema_version` 2.0).
- Reasoning profiles average only the repetitions the current
  `reasoning_analysis` covers. Going from `"all"` to `"best"` used to keep
  averaging every analysis in the log, under a label that said otherwise.
- Resuming is decided step by step instead of by one hash of the whole project.
  Every stored response, score and verdict records what it depends on, so:
  - a new candidate, test or repetition runs without touching the rest;
  - an edit outdates only the steps that depend on it. `run` stops, lists them
    and asks what to do;
  - a new verdict judge or prompt costs only the verdict calls;
  - delays, the timeout, `group`, `role` and formatting outdate nothing.
- The HTML report names the test judge only when some score uses it.
- The score badges of the HTML report use the same thresholds as the frontier
  plots: blue from 9 (new), green from 8, yellow from 6, red below. Yellow used
  to start at 5, and there was no blue.
- A local model still loaded from the previous phase is released before a
  verdict call that uses another one.
- Editing a project that has been run is no longer refused or confirmed. The
  editor, `show`, `edit` and their MCP and library equivalents report how many
  stored responses and scores the edit outdates (`impact`), and `run` stops
  before redoing them.
- `run` no longer renames `progress.jsonl` to `progress.jsonl.bak`. A log whose
  first line is unreadable is reported and left as it is.
- `run`, `render` and `analyze` ignore the stored results of candidates, tests
  and repetitions the project no longer has, without deleting them.
- Logs written by earlier versions do not record what their results depend on.
  The first `run` lists them all: use `--keep-changed` if the project has not
  been edited since. `render` and `analyze` are unaffected.
- New default verdict prompts in `judge_config.json`, also used by
  `Examples/ModelsBenchmark`. They ask for the conclusion, tiers and what the
  numbers do not show, instead of a description of every candidate and tables
  the report already has. They recommend a length without imposing one. Existing
  projects keep their own prompts.
- The final verdict receives an `# OVERALL RANKING (computed)` table (rank, task
  and global score, time, and whether the candidate is on the "All tests"
  frontier) in place of the "All tests" and cluster `# EFFICIENCY FRONTIER`
  sections. Group verdicts still receive their own frontier.
- Verdict calls on `anthropic` ask for up to 32000 output tokens instead of the
  client's default of 8192, which counts thinking too.
- The verdict debug files (`verdict_prompt_debug*.txt`, the exact payload each
  verdict call received) are written under the project's `Report/` folder
  instead of the project root. They keep their fixed names, so each run still
  overwrites the previous one's. Files left in the project root by earlier
  runs are not moved or deleted.
- The reasoning analysis depends less on which strong judge reads the trace.
  Reasoning profiles are not comparable with older ones (the schema stamp
  changes): rerun `prompttestenv analyze --force-reanalyze` to update them.
  - Checking whether a draft respects a rule about form, such as a word count,
    counts as `presentation` as well as `solving`. The old definition left it
    open, and strong judges scored the same sentences very differently in
    `split` and `joint` mode.
  - The top of the 0-3 scale means "central to the sentence" instead of
    "entirely about" it, which no sentence could be on two dimensions at once.
  - A coverage is the share of the trace whose sentences score at least 2
    (`coverage_threshold` in `config.json`), not the average score, which
    depended on how severe the judge was.
  - The judge sees the candidate's system prompt, when it has one.
- **Breaking:** the framework scores an answer that never came, and no judge is
  called for it. A timeout or a malfunction of the model scores 1 (a global
  `assert` criterion still decides its own score); an error that is not the
  model's, such as a rate limit or an unsupported input, is `-1` on both scores.
  A log that breaks the rule is corrected by the next `run`, at no cost.
- **Breaking:** requires UnifiedAiClient 0.13, `mcp` 2 and Python 3.11. Local
  servers are now reached without the two-second delay some Windows systems add
  to every call, so times are not comparable with those of earlier runs.
- **Breaking:** every command exits with code 1 when it fails, not only `edit`.
- On `anthropic`, candidates and the other judges get the same 32000-token output
  limit as the verdict, instead of 8192. A model with a lower maximum refuses it.
- The client's own log is silent by default (`logging` in `config.json`).
- `winner_only` names the same winner as the report, and every candidate tied
  for first. Without a measured score it names none.
- Candidates with the same score and the same cost are all on the frontier.
- In `Examples/ModelsBenchmark` an evasive, malformed or empty answer scores 1
  instead of being left out of the average.

### Fixed

- An empty verdict, group or final, is a failure and is no longer stored as a
  valid one. `run` completes a stored verdict that has an empty part, reusing
  its group verdicts, and `render` warns about it.
- A verdict that reaches the output limit logs a warning naming its group
  instead of being cut short silently.
- The error shown when the verdict fails says to run the project again. It
  suggested `render`, which never calls the verdict judge.
- Project editor: a `judge_config.json` without `max_response_timeout_seconds`
  no longer gets one of 300 seconds added. The default is 240.
- A failed generation could be judged as if it were an answer, and had scored up
  to 8 out of 10.
- `prompttestenv mcp` did not start with version 2 of the `mcp` library.
- A test judge's score of 8.9 became 8, and one written as text was lost. Scores
  are now rounded, and read either way.
- A reasoning judge's answer without any score counted as a coverage of 0%. It is
  now not measured, like the metrics an answer leaves out.
- A `config.json` with some keys missing emptied the prompts it did not mention,
  and one belonging to another program was used as if it were this one's.
- Times and token counts nobody measured were shown as 0, and a candidate without
  data had a red 0.00.
- Names such as `qwen_3_32b` lost their underscores in the HTML verdict, and the
  columns of an indented table were shifted.
- A group listed twice in a cluster counted twice in its means.
- A run killed while writing to `progress.jsonl` could make the next one lose its
  first result.
- A broken Unicode character in a response no longer stops the report.
- `edit --patch -` reads UTF-8 whatever the console's encoding, and a missing
  patch file is an error message instead of a traceback.
- The package can be imported by a program without a console.

## [0.3.0] - 2026-12-04

### Added

- Efficiency frontiers. Every report draws, per group, per cluster and for all
  tests together, a scatter of mean task score against a mean cost (`time`,
  `out_tokens` or `think_tokens`) with its Pareto frontier, in the HTML report
  as plots and in the JSON report as data. The verdict judge receives the same
  frontiers as `# EFFICIENCY FRONTIER` sections.
- `group_clusters.json`, an optional per-project file that groups test groups
  into clusters and sets the frontier options (`defaults`, per-cluster
  overrides, `exclude_candidates`, `include_in_verdict`). It only decides how
  results are read, so it is not part of the run hash and `render` redraws it
  at no cost. It can be edited through `show`/`edit`, the MCP tools, and a new
  **Group clusters** tab in the project editor.
- A free-text `role` per candidate (`"candidate"` when absent). Each role gets
  its own Pareto frontier, so a baseline is never ranked against the
  candidates it is a baseline for. Editable in the project editor.
- Provider and model catalog: `prompttestenv models [provider]`, the MCP tool
  `prompttest_list_models`, and the library export `list_catalog` list the
  usable providers and each one's models live from UnifiedAiClient.
- Offline capability checks before any LLM call: a run is refused when a judge
  it will actually call cannot take the project's attachments or embeddings,
  and warns when a candidate cannot (that test is then skipped for it). The
  project editor adds online checks and fills its provider and model menus
  from the live catalog.
- `json_output` per test case, asking the candidate for JSON output on that
  test only.
- `split_sentences(text)` in the namespace of `assert` criteria, returning the
  same sentence spans the reasoning analysis uses.
- Model refusals are recorded as a measured outcome (`refused: true`, counted
  per candidate in the HTML and JSON reports), and attachments a provider
  cannot read are recorded as a non-retryable "unsupported" outcome instead of
  failing the run.
- `progress.jsonl` records the UnifiedAiClient version it was started with, and
  resuming under a different one prints a warning.

### Changed

- A `temperature` left out of a candidate or a judge block is no longer filled
  with `0.7` (candidates) or `0.2` (judges): no temperature is sent and the
  model runs at its provider's own default. Reports show it as `default`, and
  `report.schema.json` allows `null` for it. `init` still writes `0.2` for
  every judge.
- Requires UnifiedAiClient 0.12.1 (`requirements_prod.txt`), whose provider
  capabilities the new checks read.
- Requires `streamlit>=1.66`.
- The shipped logging level is `warning` instead of `debug`.

### Fixed

- Reasoning judge calls that raise no longer abort the whole analysis phase on
  the first trace; the analysis is recorded as not measured and the phase goes
  on.
- Embedding calls (`similarity`, `assert` lambdas using `similarity()`, and the
  reasoning analysis) are bounded by the project's response deadline and by the
  judge retry budget, instead of retrying for tens of seconds against a server
  that is down.
- An Ollama `context_size` registered for the reasoning judge no longer leaks
  into every later Ollama load in the same process, such as the next run in a
  long-lived MCP server.
- Project editor: the judge, global-criteria and asset widgets no longer carry
  the previous project's values into a newly loaded or discarded draft; opening
  a project without a `reasoning_judge` block no longer adds one; and the
  system-prompt and attachment pickers no longer lag one run behind the edit.

## [0.2.8] - 2026-09-12

### Changed

- `RunKey` and `ProgressState` moved out of `models.py` into `progress.py`, which
  has zero dependency on the rest of the package; every other module now imports
  both from there instead of from `models.py`.
- `run_project`, `analyze_project`, and `render_from_progress` now share one
  `_load_project_config` helper for the project-directory-exists and
  config-file-loading checks, instead of three independently drifting copies
  (one of which caught a narrower set of exceptions than the others). As a side
  effect, `render_from_progress`'s configuration check now runs before its log
  check, so a project with both a missing `progress.jsonl` and a malformed
  `judge_config.json` reports the more specific error.
- Every "not measured" figure in the report and the verdict payload (cost per
  point, score cells, the OVERALL AGGREGATE table) is now spelled the same way,
  decided in one place (`models.render_measured`) instead of by each formatter
  independently, which previously produced a mix of `"N/A"`, `"n/a"`, and
  `"not measured"` across different parts of the same report.
- The verdict payload's metadata assembly (repetition count, metric semantics,
  the judge-type legend) moved out of `verdict.py` into a new, deliberately
  lightweight `verdict_payload.py` module that imports neither `api` nor
  `reasoning`, leaving `verdict.py` with rendering, the payload/rendering glue,
  and LLM-call orchestration. `parse_grouped_verdict` moved further, into
  `models.py`, since it is pure JSON parsing with no LLM call; `reporting.py`
  and `json_report.py` no longer import anything from `verdict.py` at all.
- `models.GenerationOutcome` replaces an ad hoc dict passed from the generation
  phase to the evaluation phase; `models.apply_gen_event`/`apply_eval_event`
  centralize the per-repetition bookkeeping (tokens, times, scores) that
  `generation.py`, `evaluator.py`, and `render_from_progress` used to each
  duplicate by hand.

### Fixed

- The report could show a reasoning trace from a different, lower-scoring
  repetition than the response displayed beside it, whenever the actual winning
  repetition had no trace of its own. `analysis.attach_best` is now the single
  computation of which repetition wins (previously tracked incrementally and
  independently in `generation.py`, `evaluator.py`, and
  `render_from_progress`, sometimes disagreeing), and `attach_reasoning` now
  checks whether that same winner has a trace instead of picking its own,
  possibly different, winner over a narrower key set.
- A reasoning dimension whose judge call failed across every scoring window of
  a trace no longer leaves that dimension's per-unit intensities at their
  dataclass default of `0.0`, indistinguishable from a real "scored zero":
  every affected unit is now marked with the `-1.0` "not measured" sentinel,
  and the trace view renders it uncoloured instead of tinting it as a genuine
  zero. `density` (the sum of the three reasoning coverages) is now `-1.0`
  whenever any one of the three could not be measured for a repetition,
  instead of silently summing whichever coverages did succeed into a partial,
  non-comparable figure.
- `generate_verdict`'s failure log now includes the full traceback alongside
  the exception message, so a recurrence of the exact bug class that once let
  a stale test mock's `TypeError` go unnoticed for a full development cycle
  (a swallowed `except Exception` around an LLM-call type mismatch) surfaces
  immediately in the logs instead of only through a failing regression test.

### Added

- Windows convenience launchers (`Windows Integration/launch_gui.bat`,
  `launch_editor.bat`) that activate the virtual environment and start the two
  Streamlit GUIs from a repo checkout.

## [0.2.7] - 2026-09-09

### Changed

- Judge JSON-reply parsing (code-fence stripping, single-element list unwrapping) unified
  into one `api.parse_json_object`, used by the task judge, the reasoning judge, and the
  verdict parser instead of three independent implementations.
- The `(candidate, test_id, repetition)` key used throughout resume and progress tracking
  is now a named `RunKey`, and a judge's `(score, reasoning)` result is a named `JudgeScore`,
  in place of bare tuples. No change to `progress.jsonl`'s on-disk format.
- Deduplicated Streamlit GUI code: the folder picker button, the row action bar
  (move/duplicate/delete), and the `thinking` widget are now defined once in
  `gui/common.py` / `gui/editor.py` and shared between the two GUIs instead of being
  copied.
- `GlobalCriteria` is now built from a raw dict in one place instead of two.
- `save_all`/`save` on the four config dataclasses now accept `str | Path`, matching
  their `load*` counterparts.
- Corrected several docstrings and one stale line-number reference to match current
  behavior (a couple of missing type annotations, `generate_html_report`'s signature and
  return type, the MCP tools' description of what `run_project`/`render_from_progress`
  actually return).
- The abandoned-call buffer between PromptTestEnv's own response deadline and the
  provider's is now zero: a provider exception raised after the deadline is caught and
  stored as a placeholder result instead of racing the next call.
- The evaluation judge now retries once instead of the client's default of five, so an
  abandoned judge call does not keep spending retries in the background after the run has
  moved on.
- The local-model preload used by the reasoning judge now runs only when a call will
  actually reach it (not for `similarity`/`assert`-only evaluation), and the
  sequential/parallel gate for task and global evaluation now looks at the provider each
  side actually uses instead of only the task judge's.
- `output_mode` is now validated at every entry point (library, MCP, both GUIs), not just
  the CLI, and `render_from_progress` now runs the same pre-flight checks as `run_project`.
- Removed a `sys.path` insertion that exposed the package's internal module names
  (`config`, `api`, `models`, ...) globally.
- `init_project` now writes every scaffolded config file with consistent `\n` line
  endings, and no longer overwrites an existing `candidates.json` when a custom seed is
  provided.
- Test suite mocks of the LLM-client response boundary now use `MagicMock(spec=AiResponse)`
  instead of an unconstrained mock, so a renamed or removed field on the real response type
  fails the suite instead of passing silently.

### Fixed

- Fixed a latent bug in a config-loading helper that would have silently passed
  `dataclasses.MISSING` instead of a real default for any dataclass field using
  `default_factory`. No field does today, but the helper no longer assumes it never will.
- A provider exception during generation (e.g. a rate limit) no longer crashes the whole
  benchmark run; it is stored as a placeholder result and picked up by `--retry-errors`,
  the same as a timeout.
- A malformed or non-dict line in `progress.jsonl` no longer makes the whole log
  unreadable; the offending line is skipped instead.
- A failure on one side of an evaluation (task or global) no longer discards a score
  already computed on the other side.
- Fixed HTML-escaping gaps in the report (group verdict names) and in the Streamlit log
  view.
- `verdict._source_cell` now reports "mixed" for a pool of traces with an unknown flag
  beside a known one, instead of misreporting it as "raw".

### Added

- `api.warm_up_for_run`/model residency tracking: a local model preload now releases
  whatever the process last pinned before loading, and records what it loaded, instead of
  leaving two local models resident at once.

## [0.2.6] - 2026-09-08

### Fixed

- Removed the model-unloading behavior on timeout introduced in 0.2.5: it was unnecessary
  and harmful, evicting a model that was never actually orphaned by the timeout.

## [0.2.5] - 2026-09-08

### Fixed

- Fixed a timeout handling issue that was ending in an incorrect local model unload.

## [0.2.4] - 2026-09-06

### Fixed

- Generation events no longer receive an unwanted automatic retry from the underlying AI
  client.

## [0.2.3] - 2026-09-05

### Added

- `--retry-errors`: resume a run and also redo the steps whose stored result is a
  timeout or judge-failure placeholder, instead of only the steps missing from the log.

### Fixed

- Aligned the underlying AI client's own call timeout with PromptTestEnv's response
  timeout.

## [0.2.2] - 2026-09-03

### Added

- A duplicate button for candidate and test case rows in the project editor.

### Fixed

- Fixed a bug in the project editor GUI.
- The `assert` judge type's evaluation lambda now runs against a fixed, explicit set of
  allowed namespaces instead of an unrestricted one.

## [0.2.1] - 2026-08-31

### Fixed

- Logging now goes to stderr instead of stdout when the tool runs as an MCP server, so it
  no longer corrupts the MCP protocol stream on stdout.

## [0.2.0] - 2026-08-30

Initial tagged release.

### Added

- Core benchmarking pipeline: generation, evaluation, and optional reasoning-analysis
  phases over a project directory, resumable via `progress.jsonl`.
- CLI, MCP server, and two Streamlit GUIs (benchmark runner and project editor) as the
  four interfaces to the tool.
- Headless project editing (`show`/`edit`) through the CLI, the MCP server, and the
  library API, with the same patch-based validation across all three.
- `json` output mode alongside `html`, `md`, and `winner_only`, described by
  `report.schema.json`.
- A warm-up phase run before each candidate's timed block, so one-off costs (SDK import,
  client construction, attachment upload) are not charged to whichever candidate happens
  to run first.
- Multi-file test case attachments.
- Bundled example/fixture projects.

### Changed

- Redesigned the reasoning-analysis taxonomy and scoring, and reworked how the resulting
  statistics are computed and aggregated.
- Refined the verdict judge's payload, the default project, the trace analysis output,
  the prompt templates, and the rendered report's formatting.
- Enforced score ranges and the `-1` "not measured" sentinel consistently across
  evaluators.
- Aligned the codebase with the project's internal development conventions and removed
  several code smells identified during that pass.
- Expanded the unit test suite and the documentation.

### Fixed

- Fixed assorted GUI issues in the benchmark runner.

[Unreleased]: https://github.com/Kuig/PromptTestEnv/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/Kuig/PromptTestEnv/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Kuig/PromptTestEnv/compare/v0.2.8...v0.3.0
[0.2.8]: https://github.com/Kuig/PromptTestEnv/compare/v0.2.7...v0.2.8
[0.2.7]: https://github.com/Kuig/PromptTestEnv/compare/v0.2.6...v0.2.7
[0.2.6]: https://github.com/Kuig/PromptTestEnv/compare/v0.2.5...v0.2.6
[0.2.5]: https://github.com/Kuig/PromptTestEnv/compare/v0.2.4...v0.2.5
[0.2.4]: https://github.com/Kuig/PromptTestEnv/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/Kuig/PromptTestEnv/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/Kuig/PromptTestEnv/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/Kuig/PromptTestEnv/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/Kuig/PromptTestEnv/releases/tag/v0.2.0
