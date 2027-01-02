# PromptTestEnv

LLM prompt benchmarking tool.

## Overview

Given a **project directory** containing candidate configurations and test cases,
PromptTestEnv runs each prompt candidate against one or more LLM models (with
optional multimodal attachments), evaluates responses with a judge LLM, and
generates a comparative report: a full HTML page, a short Markdown summary, a
structured JSON export, or a single winner line (see
[Output modes](#output-modes)). Resume is supported via `progress.jsonl`.

## Documentation

| Document | What it covers |
|---|---|
| [HOWTO.md](HOWTO.md) | Authoring a benchmark: every option of the four project config files and of the optional `group_clusters.json` (the efficiency frontiers), the reasoning analysis, and how to repurpose the framework for bulk document processing. |
| [docs/writing-judges.md](docs/writing-judges.md) | How to write good rubrics, `assert` lambdas and verdict prompts, with a checklist. |
| [docs/configuration.md](docs/configuration.md) | Key-by-key reference for the root `config.json` and `secrets.json`. |
| [docs/shipped-examples.md](docs/shipped-examples.md) | The ready-to-run sample projects in `Examples/`, and how to run or adapt one. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Internal design: the pipeline, the module map, and the invariants. |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Development install, the test suite, and the fixtures. |
| [report.schema.json](report.schema.json) | JSON Schema of the `--output-mode json` export. |

---

## Installation

From a clone of this repository, with Python 3.11 or later:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # Linux, macOS: source .venv/bin/activate
pip install -r requirements_prod.txt
```

That installs the `prompttestenv` console script plus its four dependencies:
`unified-ai-client` (every AI call), `mcp`, `streamlit` (the two web UIs) and
`jinja2` (the report). Use that file, not `pip install .`: the first of them is
not on PyPI. To work on the code, see [CONTRIBUTING.md](CONTRIBUTING.md).

Configure your API keys in `secrets.json`, in the directory you run
`prompttestenv` from (copy `secrets.json.example` to get started). Fill in only
the providers you actually use, and leave the rest empty:

```json
{
    "google_api_key": "YOUR_KEY_HERE",
    "anthropic_api_key": "",
    "openai_api_key": ""
}
```

Credentials are read by `unified_ai_client`, not by this project, so the file
also accepts `mistral_api_key`, `cohere_api_key`, `meta_api_key`, `groq_api_key`
and `xai_api_key`. Each can be given as an environment variable instead
(`GOOGLE_API_KEY` and so on), which takes priority; local providers such as
Ollama need no key. Full table in [docs/configuration.md](docs/configuration.md).

---

## Quick start

PromptTestEnv has many options, but two prompts, three tests and a page of plots
and tables need very little. This is
[`Examples/QuickComparison`](Examples/QuickComparison/README.md), a project
folder with two system prompts for the same model:

```json
[
    {"name": "Plain",  "provider": "google", "model": "gemini-3.1-flash-lite", "system_prompt_file": "plain.txt"},
    {"name": "Strict", "provider": "google", "model": "gemini-3.1-flash-lite", "system_prompt_file": "strict.txt"}
]
```

three entries like this one (shortened) in `test_cases.json`, each checked by one line of Python:

```json
{"id": "double_charge", "prompt": "I was charged twice for my March subscription. [...]",
 "judge_type": "assert", "criteria": "s: (10, 'ok') if s.strip() == 'billing' else (1, 'no')"}
```

and `{"repetitions": 3, "write_verdict": false}` as the whole `judge_config.json`.
No judge LLM is involved. Put your own model in `candidates.json` and run it:

```powershell
prompttestenv run Examples/QuickComparison
```

---

## Configuration

| File | Purpose |
|---|---|
| `secrets.json` | Provider API keys, read by `unified_ai_client` from the working directory. Copy `secrets.json.example` to get started. |
| `config.json` | Cross-project settings: the reasoning-analysis taxonomy and its judge prompts, the sentence-splitting parameters, the defaults for the reasoning judge, the list of locally served providers, whether candidates are warmed up before being timed, and the metadata block appended to the verdict judge's system prompt. |
| `report.schema.json` | JSON Schema (draft 2020-12) of the `--output-mode json` export. Reference documentation, not something the tool reads: nothing loads it at runtime. A copy ships inside the package as `prompttestenv/templates/report.schema.json` so a wheel install has it too, and a unit test keeps the two identical. |

Everything that describes a single benchmark lives in `Projects/<name>/` and
nothing else needs to. `config.json` holds the opposite kind of setting, the
definition of the *measurement instrument*: the reasoning dimensions and the
prompts that apply them, the warm-up switch that makes reported times comparable,
and the self-describing header of the verdict payload. All of it has to be
identical everywhere, otherwise two reports are not comparable, so it is
deliberately not per-project and not editable from `judge_config.json`.

`candidates.json`, `judge_config.json` and `test_cases.json` are mandatory: a
`run` or `render` fails with a clear error if any is missing.
`global_criteria.json` is the one exception. If it is missing or unreadable,
PromptTestEnv logs a warning and falls back to `mode: "none"` (global scoring
disabled), since `"none"` is itself a valid, explicit way to opt out and a
missing file is treated the same as that explicit choice.

### Resume Policy

Each run writes an append-only `progress.jsonl` inside the project directory,
and every stored response, score and verdict carries a fingerprint of the
settings it depends on. The next `run` compares them with the project, step by
step (`candidate x test x repetition`):

- **Unchanged**: restored from the log. `--retry-errors` redoes just the steps
  that failed, `--retry-scores` only the failed judgements (see
  [HOWTO](HOWTO.md#6-rerunning-a-project)).
- **New** (a candidate, a test or a repetition you added): run without asking.
- **Changed** (a temperature, a prompt, a criterion, a judge): nothing runs. The
  command lists what changed and how many responses and scores it touches, and
  you choose `--redo-changed`, `--keep-changed` or `--force-restart`.
- **Verdict**: written again, without asking, whenever its judge, its prompts or
  the results it covers have changed.

Reformatting a file, delays, the timeout, `group`, `role` and the reasoning
analysis settings touch no stored response or score. The **contents** of
`system_prompts/` and `test_files/` are not fingerprinted either, only their
names: after editing one, use `--force-restart` or give the file a new name.

`render` and `show` never write to the log, and `analyze` only adds its own
records to it: they use the stored results as they are, whatever has changed.

---

## Usage

### CLI

```powershell
prompttestenv init Projects/MyBenchmark                        # scaffold a new project
prompttestenv run Projects/MyBenchmark --output-mode html      # run the benchmark
prompttestenv run Projects/MyBenchmark --no-verdict            # charts and tables, no verdict call
prompttestenv run Projects/MyBenchmark --force-restart         # re-run, ignoring progress
prompttestenv run Projects/MyBenchmark --retry-errors          # redo only the failed steps (or --retry-scores)
prompttestenv run Projects/MyBenchmark --redo-changed          # redo only what an edit outdated
prompttestenv analyze Projects/MyBenchmark                     # reasoning traces only
prompttestenv analyze Projects/MyBenchmark --force-reanalyze   # redo existing analyses
prompttestenv render Projects/MyBenchmark --output-mode json   # re-render, no LLM call
prompttestenv show Projects/MyBenchmark                        # print the project as JSON
prompttestenv edit Projects/MyBenchmark --patch patch.json     # apply a config patch
prompttestenv models [ollama] [--no-probe]                     # usable providers, or one's models
prompttestenv mcp                                              # MCP server on stdio
prompttestenv gui                                              # Streamlit GUI (runs benchmarks)
prompttestenv editor                                           # Streamlit project editor
```

### Output modes

`run` and `render` take the same `--output-mode`. Every response, score, trace
and analysis is written to `progress.jsonl` as it is produced, whichever mode you
pick, so a later `render` rebuilds the other formats from the same run **without
a single LLM call**.

| Mode | Writes | What it is |
|---|---|---|
| `html` (default) | `Report/<timestamp>_<N>C_<M>T.html` | The full report, for a human. Verdict, efficiency-frontier plots (score against time or tokens) per group, per cluster and overall, per-test-case scores with mean and sd, best and worst response per candidate, and their thinking traces colour-coded in place by the reasoning analysis. |
| `md` | `Report/<timestamp>_<N>C_<M>T.md` | The verdict text alone, as a readable summary. Deliberately just that: it is meant for someone who wants the conclusion without the apparatus, or for an LLM driving PromptTestEnv as a tool, which needs the outcome without spending its context on four hundred rows of statistics. The detail is not gone, it is in `progress.jsonl`. |
| `json` | `Report/<timestamp>_<N>C_<M>T.json` | The same content the HTML carries, structured for a program instead of a page, **plus** the per-repetition raw values the page reduces to mean and sd. Described field by field in [`report.schema.json`](report.schema.json). |
| `winner_only` | nothing | One line naming the highest average task score, or every candidate tied for it. The cheapest mode: it skips the verdict judge entirely, so it is the one to use for a smoke run. |

`--no-verdict` (or `"write_verdict": false` in `judge_config.json`) writes the
`html` or `json` report without its verdict and calls no verdict judge. It also
renders a log that holds none, such as a `winner_only` or an interrupted run;
otherwise `render` only reports the progress it found, and another `run` buys
just what is missing.

Before reading a JSON export, know that **`-1` means "not measured"** and never a
low score, while `0.0` in a coverage or a rate is a real measurement. See
[HOWTO.md](HOWTO.md#reading-a-json-export) and, per field,
[`report.schema.json`](report.schema.json).

### MCP (Claude Desktop / AI agents)

Tools exposed:

| Tool | Description |
|---|---|
| `prompttest_init_project` | Initialize a new benchmark project directory |
| `prompttest_list_models` | List the usable providers, or the models one of them offers |
| `prompttest_read_project` | Read a project's whole configuration, plus its validation findings |
| `prompttest_edit_project` | Apply a JSON patch to a project's configuration |
| `prompttest_run_project` | Run a benchmark project |
| `prompttest_analyze_reasoning` | Analyze the reasoning traces stored in a project's progress log |
| `prompttest_get_results` | Regenerate report from existing progress, in any output mode, with no LLM call |

### As a Library

```python
from prompttestenv import init_project, run_project, edit_project, Candidate

init_project("Projects/MyBenchmark")
candidates = Candidate.load_all("Projects/MyBenchmark")
result = run_project("Projects/MyBenchmark", output_mode="html")
print(result)
```

#### API Reference

Public surface exposed by `from prompttestenv import ...`:

| Name | Kind | Signature | Description |
|---|---|---|---|
| `init_project` | function | `init_project(project_dir: str) -> None` | Scaffold a new benchmark project directory with default config files. |
| `run_project` | function | `run_project(project_dir: str, output_mode: str = "html", force_restart: bool = False, retry_errors: bool = False, on_change: str = "stop", verdict: bool \| None = None, retry_scores: bool = False) -> str` | Run the full benchmark and return a status string naming the report file (or an error string, never raises). `output_mode` is one of `html`, `md`, `json`, `winner_only`, see [Output modes](#output-modes). `retry_errors` also redoes the steps whose stored result is a timeout or judge-failure placeholder, `retry_scores` only the failed judgements. `on_change` (`stop`, `redo`, `keep`) decides about stored results whose settings changed, see [Resume Policy](#resume-policy). `verdict` overrides the project's `write_verdict`. |
| `analyze_project` | function | `analyze_project(project_dir: str, force_reanalyze: bool = False) -> str` | Run only the reasoning-analysis phase over the traces already in `progress.jsonl`. No generation and no judging calls. |
| `render_from_progress` | function | `render_from_progress(project_dir: str, output_mode: str = "html", verdict: bool \| None = None) -> str` | Regenerate the report from an existing `progress.jsonl`, in any output mode, with no LLM calls. Returns a progress summary instead when the log holds no verdict, unless `verdict` is `False`. |
| `read_project` | function | `read_project(project_dir: str) -> dict` | The project's whole configuration as plain data, plus its validation findings and what the next run would redo or add (`impact`). |
| `edit_project` | function | `edit_project(project_dir: str, patch: dict, *, dry_run: bool = False) -> EditResult` | Apply a partial patch to the config files, and report which stored results it outdates. Never raises. See [Editing a project](HOWTO.md#5-editing-a-project-without-a-file-editor). |
| `list_catalog` | function | `list_catalog(provider: str \| None = None, *, probe_local: bool = True, timeout: float = 15.0) -> dict` | The usable providers, or one provider's models with the capabilities it reports (`null` means unknown). Never raises: a failure is in `error`. |
| `Candidate` | dataclass | `Candidate.load_all(project_dir) -> list[Candidate]` | Loads and resolves `candidates.json` (including `system_prompt_file` content). Raises `FileNotFoundError` if the file is missing. |
| `TestCase` | dataclass | `TestCase.load_all(project_dir) -> list[TestCase]` | Loads `test_cases.json`. Raises `FileNotFoundError` if the file is missing. |
| `JudgeConfig` | dataclass | `JudgeConfig.load(project_dir) -> JudgeConfig` | Loads `judge_config.json`. Raises `FileNotFoundError` if the file is missing. |
| `GlobalCriteria` | dataclass | `GlobalCriteria.load(project_dir) -> GlobalCriteria` | Loads `global_criteria.json`. Falls back to `mode="none"` if the file is missing or unreadable, does not raise. |

Each of the four dataclasses also has a writer, used by the project editor
(`Candidate.save_all`, `TestCase.save_all`, `JudgeConfig.save`,
`GlobalCriteria.save`). They take **raw dicts, not instances**, write atomically,
and let a caller reproduce the file's existing formatting exactly through
`trailing_newline=` and `newline=`. [ARCHITECTURE.md](ARCHITECTURE.md) explains
why byte fidelity is not optional here.

All names are re-exported lazily, so `import prompttestenv` alone stays lightweight.

### Streamlit GUI

```powershell
prompttestenv gui
```

Sidebar for the project path and run options, four actions in the main area
(Initialize / Run / Analyze Reasoning / Render), and the module log streamed
inline. It runs benchmarks; it does not edit them.

### Streamlit project editor

```powershell
prompttestenv editor
```

A second Streamlit app for **creating and modifying** projects: typed forms over
the four config files, with provider and model menus filled from what each
provider reports, plus editing `system_prompts/*.txt` and uploading attachments
into `test_files/`. **New** scaffolds a project from the packaged templates. It
never runs a benchmark, which is what `gui` is for.

Running a benchmark and authoring one are disjoint jobs, hence two apps: folding the
editor's six tabs into the run GUI would make the common case markedly heavier.

Saving is byte-faithful and never touches `progress.jsonl`. The sidebar says how
many stored results an edit outdates before you save it, and `edit` and
`prompttest_edit_project` report the same, since all three go through one shared
layer. See [Editing a project](HOWTO.md#5-editing-a-project-without-a-file-editor).

## License

MIT, see [LICENSE](LICENSE). Each example lists the licences of its own material.
