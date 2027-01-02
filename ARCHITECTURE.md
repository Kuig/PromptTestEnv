# Architecture

Internal design of PromptTestEnv, for whoever edits the code. If you only want
to *use* the tool, `README.md` and `HOWTO.md` are the documents you want.

## The problem

Comparing LLM configurations is easy to do badly. A single response proves
nothing, so every configuration has to run every task several times; scoring the
results by hand does not scale, so the scoring itself has to be automated and
consistent; and a run that calls a dozen models a few hundred times is long and
expensive enough that losing it to a crash, a rate limit or a closed laptop is
unacceptable.

PromptTestEnv answers those three pressures with one shape: a **project
directory** describes the whole benchmark, an **append-only log** records every
call the moment it returns, and **every phase is resumable** from that log.
Nothing in the pipeline is allowed to be the only copy of a result.

A second, quieter goal shapes as much of the code: two reports must be
comparable. That is why the reasoning taxonomy and the warm-up switch live in a
root `config.json` that no project can override, why candidates are warmed up
outside the timed block, and why a summarised thinking trace is flagged as such
wherever it is shown.

## The project directory

Everything describing one benchmark lives in one folder, and everything a run
produces lands back in it:

```
Projects/<benchmark>/
├── candidates.json           ← LLM candidates to compare
├── judge_config.json         ← judge LLM configuration and templates
├── test_cases.json           ← prompts, evaluation criteria and evaluation modes
├── global_criteria.json      ← global criteria, with a mode selector
├── group_clusters.json       ← optional: efficiency-frontier settings and clusters
├── system_prompts/           ← optional system prompt files
├── test_files/               ← attachments (images, audio, PDFs, text files)
├── progress.jsonl            ← resume-safe run log: every response, score and analysis
└── Report/                   ← generated reports, one file per run (.html / .md / .json),
                                 plus verdict_prompt_debug*.txt: the exact payload each
                                 verdict call received, overwritten on every run
```

The folder is self-contained on purpose: it can be moved, archived or handed to
someone else, and it will still run and still render.

## Codemap

### The pipeline

`runner.py` is the only orchestrator. `run_project` walks three resumable phases
and then produces output; `analyze_project` runs the third phase alone;
`render_from_progress` runs none of them and only renders what the log holds.

1. **Generation** (`generation.py`). For every candidate x test case x
   repetition, calls the candidate model and records the response, its token
   counts, its thinking trace and the elapsed time as a `gen` event. Runs inside
   an abandonable daemon thread to enforce `max_response_timeout_seconds`: at the
   deadline the call is given up on and left to finish on its own, rather than
   waited for.
2. **Evaluation** (`evaluator.py`). For every generated response, produces two
   independent scores: the task score, dispatched by the test case's
   `judge_type`, and the global score, dispatched by `global_criteria.json`'s
   `mode`. The two are computed in parallel against a remote judge and
   sequentially against a local one, since a local backend serves one model at a
   time. Each result is an `eval` event.
3. **Reasoning analysis** (`analysis.py`, unless `reasoning_analysis` is
   `"none"`). Reads the traces phase 1 already stored, so it makes no
   generation and no judging calls of its own and can be re-run alone. Each
   result is a `reasoning` event. `"best"` and `"worst"` analyse only the highest-
   or the lowest-scoring repetition of each candidate x test case, the two the
   report shows, so each costs `repetitions` times less than `"all"`.
   `"best+worst"` does both and keeps two profiles. Both the report and the
   verdict payload record which scope produced the figures, since figures from
   different scopes are not comparable.

Then `runner.py` computes the efficiency frontiers once (`frontier.py`, from the
results and the optional `group_clusters.json`), `verdict.py` has a judge LLM
write the report body with those frontiers, and the overall ranking computed
beside them, in its payload, and `reporting.py` or
`json_report.py` renders it with the same frontiers. The verdict step is optional:
with `write_verdict` off the renderers receive no text and the report is made of
the computed parts alone.

### Modules

- `runner.py`: `run_project`, `analyze_project`, `render_from_progress`. The
  three public entry points, and the only place phases are sequenced.
- `generation.py`: phase 1, including the per-candidate warm-up.
- `evaluator.py`: phase 2, judge orchestration and its concurrency policy.
- `analysis.py`: phase 3, plus `keys_to_analyze`, `attach_best_and_worst` and
  `attach_reasoning`. `_best_key` and `_worst_key` are the single definitions of
  which repetitions count as "best" and "worst"; `attach_best_and_worst` is the
  one place that answer is written onto a `CandidatePerformance`, called by both
  `run_project` and `render_from_progress` right before `attach_reasoning`, which
  adds the traces of those same repetitions. `_scope_keys` is the one place a
  reasoning scope is applied, to choose what to analyse and what to average.
- `test_judge.py`: judge dispatch for one response. Three evaluators, one score.
  The `assert` evaluator's lambda runs against an explicit namespace (its
  argument, the full builtins, `re`, `math`, `json`, `statistics`, `datetime`,
  `string`, a `similarity(a, b)` embedding helper, and `split_sentences(text)`,
  the reasoning analysis's own sentence splitter), not this module's
  globals.
- `reasoning.py`: trace segmentation into units, the per-dimension judge calls,
  and the metrics computed without a judge.
- `verdict.py`: the verdict payload, per-group verdicts and the global verdict.
- `reporting.py`: the Jinja2 HTML report and its presentation helpers (badges,
  trace colouring, a small Markdown to HTML converter).
- `json_report.py`: the JSON export.
- `frontier.py`: the efficiency frontiers. Reads `group_clusters.json`
  (`GroupClusters`, plus `check_group_clusters`, the one definition of a valid
  file) and computes every panel (`build_panels`): one per group, one per
  cluster, and "All tests", each with its Pareto frontier. Computation only.
- `frontier_plot.py`: draws a panel as inline SVG for the HTML report, with no
  plotting dependency.
- `models.py`: every domain dataclass, each owning its own file I/O, plus
  `pool_by_candidate`, the one per-candidate aggregation.
- `config.py`: `AppConfig` over the root `config.json`, and `init_project`.
- `projectio.py`: byte-faithful load and serialise of the four project config
  files and the optional `group_clusters.json`, their validation, and the guards
  on the two asset directories. Shared by every interface that edits a project.
- `projectedit.py`: `read_project` and `edit_project`, the interface-agnostic
  editing API. Applies a partial patch on top of `projectio`.
- `catalog.py`: what the client can reach (`list_catalog`, the live provider and
  model listing behind `models`) and what a project asks of it
  (`offline_findings`, the capability check `run_project` makes before the
  first call, from the client's registry and with no network). Its counterpart
  `online_findings` checks against live listings the editor already holds, and
  only warns.
- `fingerprints.py`: what each stored step depends on (`gen_inputs`,
  `eval_inputs`, `verdict_inputs`) and `compare`, which sets a log against the
  current project and returns a `ChangeSet`.
- `progress.py`: the low-level `progress.jsonl` primitives, reading the log and
  appending events, plus the failure placeholders a run stores in place of a
  model answer, the predicates that recognise them again and the rule that scores
  them.
- `api.py`: the single door to `UnifiedAiClient`.
- `logger.py`: the four-backend logger (console, MCP, silent, Streamlit).
- `mcp_tools.py`: MCP tool registration.
- `__main__.py`: the CLI, and the only entry point.
- `gui/`: two Streamlit apps, `app.py` (runs benchmarks) and `editor.py`
  (creates and modifies projects), over `common.py` (shared helpers). Nothing in
  the core may import this package, which is why `projectio.py` sits above.

## Invariants

These are the rules that are invisible in the code and are the first thing an
editor breaks.

**No module talks to a provider API.** Every AI call goes through `api.py`, which
calls `UnifiedAiClient`. There is no provider dispatch, no key handling and no
attachment encoding anywhere else in this project: a test case's `file` is
resolved to a path and handed over, and the client alone decides whether it
becomes an upload, a base64 block, or text inlined ahead of the prompt.

**`-1` means "not measured", everywhere.** Every evaluator, every metric and
every aggregate uses the same sentinel for "we could not produce this figure",
and `calculate_stats` filters it out rather than averaging it in. In the
coverages and rates, `0.0` is a real measurement instead, and the two must never
be conflated. The one place the framework does not impose the range is an
`assert` criterion's return value, which is the author's own Python and is left
alone.

**A save rewrites only what was edited.** The project files are written by hand
and kept under version control, which is why `projectio.py` edits raw dicts and
never dataclass instances: the loaders drop unknown keys and materialise every
omitted default, so a round trip through the dataclasses would rewrite far more
of a file than its author changed. Key order,
numeric form, trailing newline and line endings are all preserved, and identical
bytes are not written at all.

**Nothing imports `gui.app` or `gui.editor`.** Importing either executes a
Streamlit script at import time and rebinds the logging backend in the importing
process. `gui/__init__.py` exists only so the package ships in a wheel.

**`reporting.py` and `json_report.py` share no code.** They are two renderers of
one aggregation, `pool_by_candidate` in `models.py`, which is what stops the HTML
and the JSON from reporting a candidate differently. A helper both sides want
belongs in `models.py`, `reasoning.py` or `frontier.py`, never in a cross-import
between them. The frontiers follow the same rule one step further: `runner.py`
builds the panels once and hands the same objects to the verdict payload, the
HTML and the JSON, so the three cannot disagree about who is on a frontier.

**What reads the results is not what was measured.** `group_clusters.json`
decides only how a report reads the results, so no fingerprint covers it, and
nothing in it may stop a run: an invalid part is dropped with a warning, while
the two editing paths refuse to save it. The same goes for a candidate's `role`,
which groups the candidates into one frontier per role. A role never removes a
candidate from a panel; only `exclude_candidates` does.

**The measurement instrument is not per project.** The reasoning dimensions,
their definitions and prompts, the sentence-splitting parameters, the
provider-locality table and the warm-up switch live in the root `config.json`
and are not reachable from `judge_config.json`. If each benchmark could redefine
them, no two reports would be comparable.

**Reasoning units are offsets, never text.** A trace is split procedurally in
Python and the judge only ever returns numbers against unit ids, so full coverage
and zero overlap are structural properties rather than instructions a judge may
ignore, and the report can colour the real trace in place.

**A summarised trace is never silently treated as a raw one.** Some providers do
not expose a model's raw chain of thought: Google returns a summary the model
writes about its own reasoning, typically about half the length its billed
thinking tokens imply, and so does Anthropic from Claude 4 on, while Ollama and
the OpenAI-compatible providers return the raw transcript. `AiResponse.reasoning_is_summary` carries
which one arrived, it is stored on every `gen` event, and it gates absolute token
attribution and is flagged in the report. Trace length, composition and
self-correction counts partly reflect the summariser, so those figures must never
be compared across the two kinds. Traces recorded before providers reported the
flag carry `None` and read as `unknown`, never as `raw`.

## Boundaries

**Between the phases**: only `progress.jsonl`. Phase 3 reads what phase 1 wrote
rather than receiving it in memory, which is exactly why `analyze` can run alone
months later. The same boundary is why `render` needs no LLM.

**Between the run and the measurement**: the fingerprints. Every `gen`, `eval`
and `verdict` event stores one per component it depends on, under `inputs`, so
an edit outdates the steps it affects and no others. The `reasoning_analysis`
scope, the `reasoning_judge` block and the root `config.json` are in none of
them, so that iterating on the *measurement* never costs a re-run of the
*measured*. Each reasoning event instead carries a short stamp of the schema that
produced it, which is what lets a report notice that it mixes schema versions.

**Between reading and writing the log**: `ProgressState.load` only ever reads,
and says nothing about whether the results still match the project. `start_log`,
which creates or discards a log, is called by `run_project` alone, and
`fingerprints.compare` answers the other question. Deciding what to do about its
answer is `run_project`'s job: `render` and `analyze` use the results as they are.

**Between the library and its interfaces**: the interfaces are thin. The CLI, the
MCP server, the library and both GUIs all call the same three functions in
`runner.py`, which never raise and always return a descriptive string. Editing a
project is the same arrangement one layer over: every interface, the Streamlit
editor included, reaches the config files only through `projectio.py`, so no one
of them can hold a rule the others lack. `projectedit.py` adds the patch language
and reports what an edit means for a finished run. It refuses nothing on that
account, since `run_project` is what stops before a paid result is redone.

`projectio.validate` is the pre-flight all three share, editing and running
alike, so a project cannot be accepted by one surface and silently mishandled by
the other. The asymmetry is deliberate: the editors block on errors and show
warnings, while `run_project` blocks on errors and only logs the warnings.
`catalog.offline_findings` follows the same split one step later, once the
project has loaded: a judge that could not work blocks, a candidate that will
skip a test is only announced. Being
total is therefore part of its contract, since `load_project` is total too and a
check that crashes on a malformed file is useless on exactly the file it exists
to describe.

## Cross-cutting concerns

**Resume.** `progress.jsonl` is append-only, one JSON object per line. Line 1 is
a `meta` record; every later line is a `gen`, `eval`, `reasoning`,
`group_verdict`, `verdict` or `accepted` event. All three phases key their completed work by
`(candidate, test, repetition)` and skip anything already present, restoring its
data from the log instead of re-calling the model. Keys the project no longer
configures are left in the log and ignored.

A stored step whose fingerprints differ from the current ones is outdated.
`run_project` then runs nothing and describes the differences, unless
`on_change` says to redo those steps, which joins them to the ones a retry
selects, or to keep them. Keeping appends an `accepted` event listing which
stored fingerprint stands for which current one, so the log records the decision
and no result is rewritten. An outdated verdict never stops a run: it is written
again from the same results, reusing the group verdicts whose request has not
changed.

`--retry-errors` narrows that skip: a key whose stored result is a placeholder
the framework wrote, rather than a real model answer, is run again. There are
three such placeholders and each says something different: a response timeout, a
generation that failed with an error, and a judge timeout. They are kept distinct
rather than collapsed into one, because the log would otherwise report a timeout
for a rate limit. The exception behind a refused generation is recorded in its
own field, so the payload stays comparable by equality, and its elapsed time is
the not-measured sentinel rather than the milliseconds it took to fail. Two other
generation outcomes are deliberately not placeholders in this sense, since asking
again gets the same answer: a refusal, which is a measured result judged on
whatever text came before it, and an attachment the provider cannot take, stored
as its own placeholder that no judge sees and no retry selects. It needs no
rewriting of the log, because `ProgressState.load` builds its lookup dicts by
overwriting as it reads, so the last line for a key is the one that counts and a
corrected event simply supersedes the failed one. The corollary is a rule for
readers: anything aggregating the log must go through those dicts, never through
the raw event list, or every superseded attempt gets counted again.

**A missing answer is scored by who is at fault.** `progress.generation_fault`
reads a stored generation and says whether the model failed to answer (a timeout,
a malfunction) or something else did. The evaluator then writes the score itself,
1 or not measured, and no judge ever reads a placeholder as if it were an answer.
The one exception is a global `assert` criterion, which sees the model's own
failures because measuring completion is a common use of it. The rule is derived
from the event rather than stored in it, so `run` can apply it to older logs too:
that costs no call, which is why it needs no option.

The line order carries one more thing, and it is what survives a run that dies
halfway. An evaluation whose key has a newer generation line after it was
computed against a response that is no longer stored, and a verdict with results
after it describes a state that has been replaced. `ProgressState` derives both
answers while reading, so the repair no longer depends on a flag living in the
memory of the process that was interrupted. The property is self-healing: once
the phase re-appends its event, the ordering is restored and the key stops being
stale by itself, which is what makes a second repair run a no-op. Repairing is a
job for `run`; `render` only says so, because it must not spend a call. A last
line cut in half by the same interruption is closed before anything is appended,
or the next event would be lost with it.

**Warm-up.** Only candidates are timed, so only candidates are warmed. Before
each one's timed block, and outside it, `api.warm_up_for_run` hands
`UnifiedAiClient` that candidate's model plus the attachments of the test cases
it still has pending. Without it, every per-process one-off cost (SDK import,
client construction, DNS and TLS, attachment upload) is charged to whichever
candidate happens to run first. The rule is "warm what is still pending or being
retried", never "skip because events exist": a resumed run always starts with a
cold upload cache, and a key being retried counts as pending however complete the
log looks, but a candidate with nothing left to do is skipped entirely.

**Model residency.** A local model is pinned in memory for as long as it is being
measured, then released explicitly at the candidate boundary and again at
teardown. It is not left to expire on a timer, and in particular not on one
derived from the response deadline: those measure different things, and a
benchmark must never time a candidate while an earlier candidate's model is
still competing for the same VRAM. A candidate that reuses the previous model
releases nothing, so candidates differing only by prompt or temperature do not
pay a reload between them. A response timeout does not release anything either:
the model belongs to the candidate still running, and evicting it there would
put its reload inside the next repetition's own measured time. This holds after
the deadline too, and it is the reason abandoning the call is safe: the worker
left behind touches only process-lifetime caches, so the model stays pinned
exactly as long as `LOCAL_KEEP_ALIVE` says.

The rule is "whoever loads a model records it, and the boundary releases it",
and it holds for every loader without exception. A judge preload is a load like
any other: it goes through the same release-then-record sequence, or the slot
would not know about the judge's model and nothing could free it, while the last
candidate's model sat beside it for the whole of phase 3. The preload is also
conditional, since only the LLM judge reaches the judge model at all: a project
scoring everything by similarity or by assertion loads nothing for it.

**Logging.** One logger with four backends. The business logic calls the same
functions whatever the interface, and only the entry point selects a backend:
console for the CLI, stderr for MCP (stdout carries the JSON-RPC framing, and a
log line there corrupts it), Streamlit widgets for the GUIs.

**Failure.** Core logic fails fast with typed exceptions, `FileNotFoundError` for
the three mandatory config files above all. AI calls degrade instead: a failed
judge call returns the `-1` sentinel rather than raising, so one bad response
never costs the run. The entry points catch everything and return a readable
`"Error: ..."` string. Around the config loaders that catch is a typed tuple
rather than a bare `except`, and it is deliberately wider than the two exceptions
the loaders document: `validate` cannot enumerate every malformed shape a
hand-written file can take, and an entry point owes its caller a string, not a
traceback. It stays confined to the loaders, since the phases below are meant to
propagate.

The report format is checked the same way, in the core rather than at one
interface. Validating it in the CLI's argument parser alone left the library,
the MCP tools and both GUIs accepting any string and falling through to HTML, so
a caller asking for a format that does not exist got a full report and no
warning. The check now runs first thing in the two entry points that take it,
before any file is read or any call is paid for, and returns the usual error
string.
