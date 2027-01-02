# How to Create and Customize Tests in PromptTestEnv

This guide explains how to configure a benchmark project from scratch. It covers all the available options in the configuration files and shows how you can creatively "hack" the framework for tasks beyond simple benchmarking, such as creating a bulk **Paper Reviewer**.

## 1. Project Initialization

To create a new test project, use the CLI initialization command:
```powershell
prompttestenv init Projects/MyNewTest
```
This command scaffolds a new directory (`Projects/MyNewTest`) with the default configuration files. You will mainly interact with these four files:

---

## 2. Configuration Files & Options

### A. `candidates.json`
This file defines the LLM configurations (the "candidates") you want to compare or run. It is a JSON array of objects.

**Available properties per candidate:**
- `name` *(string, required)*: The display name of the candidate in the reports.
- `provider` *(string, required)*: The AI provider (e.g., `"google"`, `"ollama"`, `"openai"`, `"anthropic"` depending on your `UnifiedAiClient` support).
- `model` *(string, required)*: The specific model ID (e.g., `"gemini-2.5-flash"`, `"gemma4:e2b"`).
- `temperature` *(float, optional)*: Sampling temperature. When omitted none is sent, and the model runs at its provider's own default. This holds for every judge block below too.
- `disable_safety` *(boolean, optional)*: Disables safety filters if supported by the provider (default: `False`).
- `thinking` *(boolean | string, optional)*: Controls the "Thinking" or reasoning mode. Can be `true`, `false`, or `"default"`.
- `system_prompt_file` *(string, optional)*: A relative path to a text file inside the `system_prompts/` folder. This allows you to assign different personas to different candidates.
- `role` *(string, optional)*: a free-text label that groups candidates in the [efficiency frontiers](#f-efficiency-frontiers-group_clustersjson), `"candidate"` when absent. Each role gets a frontier of its own, computed among its own candidates only, with its own marker shape and its own table; nothing else in the run reads it, so a candidate is generated, judged and reported the same whatever its role. Typical use: one known model marked `"baseline"` (re-run in several projects, so their results can be compared through it) and the rest left at the default; the baseline then sits on a one-point frontier of its own beside the others'. A project with a single role shows no roles at all. Setting or changing a role costs nothing in a project that has already run: `prompttestenv render` redraws the frontiers.

### B. `test_cases.json`
This file contains the actual prompts (the tasks) that the candidates will execute. It is a JSON array of objects.

This section lists the options. For advice on writing the criteria themselves, and the verdict prompts of `judge_config.json`, see [docs/writing-judges.md](docs/writing-judges.md).

**Available properties per test case:**
- `id` *(string, required)*: A unique identifier for the test case (no spaces recommended).
- `prompt` *(string, required)*: The user prompt or instruction to send to the candidate.
- `criteria` *(string, required)*: The criteria text used for evaluation. Depending on the `judge_type`, this represents:
  - For `llm-judge`: The guidelines text given to the judge.
  - For `similarity`: The expected target text to compare the response against using cosine similarity.
  - For `assert`: A single-line vanilla Python lambda expression that receives the raw candidate response string and returns a `(score, reasoning)` tuple (e.g. `s: (10, 'OK') if s.count(',') == 2 else (1, 'Failed')`). The lambda runs against a fixed namespace: its single argument, every Python builtin, the standard-library modules `re`, `math`, `json`, `statistics`, `datetime` and `string`, and a helper `similarity(a, b)` that returns the raw cosine similarity (about -1.0 to 1.0, not rescaled to 1-10) between the embeddings of two strings, computed with the `similarity_judge` provider/model from `judge_config.json` (it performs a real embedding call), and a helper `split_sentences(text)` that returns `text` as a list of sentence strings, split exactly as the reasoning analysis splits a trace (fenced code blocks and heading lines stay whole, fragments shorter than `min_unit_chars` merge into a neighbour, parameters from `unit_splitting` in the root `config.json`). Project internals are not visible. The score is used as returned (`int()` truncates a float, nothing is clamped), and returning `-1` marks that one response "not measured". Three examples:
    - `s: (10, 'has answer') if re.search(r'FINAL:\s*(\w+)', s) else (1, 'no FINAL token')` uses `re` to check for an answer token.
    - `s: (10, 'on topic') if similarity(s, 'the expected answer text') > 0.8 else (3, 'drifted')` scores by semantic closeness to a reference string.
    - `s: (10, 'every sentence on topic') if min(similarity(x, 'the topic') for x in split_sentences(s)) > 0.6 else (2, 'a sentence drifted')` applies `similarity` sentence by sentence (one embedding call per sentence plus one per reference, so it costs more on long responses).
- `judge_type` *(string, optional)*: The mode used to judge the candidate response. Can be:
  - `"llm-judge"` *(default)*: Sends the response and criteria to the judge LLM.
  - `"similarity"`: Calculates the embedding cosine similarity between the response and the target criteria, scaled 1 to 10.
  - `"assert"`: Evaluates the criteria expression directly in Python.
- `file` *(string or array of strings, optional)*: A relative path to a file inside the `test_files/` folder (e.g., `"test_files/report.pdf"`), or an array of them (e.g., `["test_files/report.pdf", "test_files/data.csv"]`) to attach several files to the same prompt, in the order written. Text files work everywhere (their content is inlined ahead of the prompt); images, audio, video and PDFs only where the provider takes that kind natively, see [section 7](#7-providers-models-and-the-pre-run-checks). The encoding each provider needs (upload, base64, or inlining) is handled for you. Write the path with `/` or `\` as you prefer: separators are normalised, so a project authored on Windows runs on Linux too. **A path that does not exist aborts the run before any LLM call is made**, listing every missing attachment.

Every evaluator normally returns a score of 1-10, or the shared `-1` "not measured" sentinel when it failed to produce one at all (excluded from every average, never counted as a zero): a judge LLM call that errored, or a `similarity`/`assert` evaluation that raised an exception. `assert` is the one place the framework does **not** clamp the score for you: your lambda is your own arbitrary Python, so keeping its return value in the range you intend is your job, and you may return `-1` yourself to mark a specific response "not applicable/not measured". `similarity`'s score, by contrast, is computed by the framework, so it is always clamped to 1-10 on your behalf.
- `group` *(string, optional)*: Assigns the test case to a specific category (e.g., `"Coding"`, `"Creative Writing"`). Used in combination with `group_verdicts` (default: `"Default group"`).
- `json_output` *(boolean, optional)*: If `true`, the candidate is asked for its response in the provider's JSON mode for this test (default: `false`, which is also what an absent key means). It constrains the format only: say in the `prompt` which JSON shape you want, and check it with an `assert` lambda (e.g. `json.loads(s)`) if the shape matters. `anthropic` has no JSON mode without a schema yet, so an `anthropic` candidate fails such a test with a generation error; the pre-run checks warn about it (see [section 7](#7-providers-models-and-the-pre-run-checks)).

### C. `judge_config.json`
This is the core engine configuration file. It dictates how the framework behaves, how many times tests are repeated, and defines the LLMs used for judging and summarizing.

**Root Options:**
- `repetitions` *(int)*: How many times each candidate should execute each test case (default: `5`). Useful for checking consistency.
- `repetition_delay_seconds` *(float)*: Delay between generation requests (default: `2.0`).
- `evaluation_delay_seconds` *(float)*: Delay between judge evaluation requests (default: `2.0`).
- `max_response_timeout_seconds` *(float)*: Maximum wait for any single LLM call: candidate generation, the test judge and the reasoning judge alike (default: `240.0` when the key is absent, though a scaffolded `judge_config.json` writes `300`). Overrunning it never aborts the run. A candidate that times out scores 1 (see [How a missing answer is scored](#how-a-missing-answer-is-scored)); a *judge* that times out yields the `-1` "not measured" sentinel instead, which is excluded from the averages.
- `pass_media_to_judge` *(boolean)*: If `true`, every file attached in the test case is also sent to the judge as "ground truth" context, preceded by a system note naming them. It is a project-wide switch, and it only reaches the `llm-judge` evaluators: `similarity` and `assert` score the response text alone by design.
- `group_verdicts` *(boolean)*: If `true`, the framework will generate specific verdicts for each `group` defined in `test_cases.json`, plus a global overview.
- `write_verdict` *(boolean)*: If `false`, reports carry charts and tables only and no verdict judge is called (default: `true`). `--verdict` and `--no-verdict` override it for one command, see [section 3](#reports-without-a-verdict). Changing it outdates nothing.
- `reasoning_analysis` *(string)*: How much of the run the reasoning-analysis phase covers: `"none"`, `"best"`, `"worst"`, `"best+worst"` or `"all"`. See section E below.

**`test_judge` Options:**
*Configures the LLM that scores individual responses.*
- `provider`, `model`, `temperature`, `disable_safety`, `thinking`: Standard LLM parameters (typically a smart model with a low temperature, e.g. `0.2`, which `init` writes for every judge). `anthropic` cannot serve as test judge or reasoning judge yet: both ask for JSON, and the Messages API has no JSON mode without a schema, so every call is refused and every score is -1.
- `evaluation_system_prompt`: The system persona for the judge (e.g., "You are an impartial AI judge...").
- `evaluation_template`: The template defining how the candidate's response, the original prompt, and the criteria are presented to the judge. **Must** expect a JSON output with `score` (1-10) and `reasoning`. **Must include the variables:** `{user_prompt}`, `{candidate_response}`, and `{criteria}`.

**`similarity_judge` Options:**
*Configures the local embedding model used for similarity score calculations.*
- `provider` *(string)*: The AI provider supporting embeddings (e.g. `"ollama"`).
- `model` *(string)*: The name of the embedding model (e.g. `"bge-m3"`).

**`verdict_judge` Options:**
*Configures the LLM that writes the final markdown/HTML report.*
- `provider`, `model`, `temperature`, `disable_safety`, `thinking`: Standard LLM parameters.
- `verdict_system_prompt`: The system persona for the analyst writing the report.
- `verdict_template`: The template used to generate a single global verdict (if `group_verdicts` is false) or the individual group verdicts. **No placeholders at all**, it is plain trailer text (typically ANALYSIS INSTRUCTIONS), used verbatim, with no `.format()` call and no need to escape literal `{`/`}` (e.g. a JSON example). The framework builds the rest of the payload around it automatically: the user prompt is `{data}\n\n---\n\n{your template}`, where `{data}` opens directly with the `# OVERALL AGGREGATE` table, then the `# EFFICIENCY FRONTIER` table of what the call covers (the group's own, or "All tests" without `group_verdicts`, see [section F](#f-efficiency-frontiers-group_clustersjson)), then the per-test-case results; the system prompt gets a BENCHMARK METADATA block appended (repetition count, metric semantics, the judge-type legend, and a "How the global score was produced" section with the criteria text itself), and there is nothing to do in either template for that to happen.
- `global_verdict_template`: The template used to generate the final overarching conclusion when `group_verdicts` is true. Same deal, one level up: **no placeholders**, just the trailer text after `# GROUP VERDICTS:\n{the group verdicts}`, an `# OVERALL RANKING (computed)` table, and `\n\n---\n\n`, which the framework builds for you. The table has one row per candidate, ordered by task score: Rank, Candidate, Task, Global, Time, and Frontier (whether the candidate is on the "All tests" frontier, see [section F](#f-efficiency-frontiers-group_clustersjson)). Its figures are the mean of the per-group means, and equal scores share a rank. A Role column appears when candidates have different roles, and a token column when the default `x_axis` counts tokens. The judge never sees the per-test results here, so have it quote this table rather than work out averages from the group verdicts. The system prompt gets only the frontier caveat as a metadata tail, and only when the Frontier column is there.

**`global_verdict_judge` Options** *(optional, only with `group_verdicts`)*:
*Gives the final verdict a model of its own, for example a stronger one for the single call that reads every group verdict.*
- `provider`, `model` *(required)*, `temperature`, `disable_safety`, `thinking`: Standard LLM parameters. The prompts stay in `verdict_judge`. The block applies whole: nothing is inherited from `verdict_judge`, so a temperature chosen for one model never reaches another that refuses it.
- Without the block, `verdict_judge` writes the final verdict too. Adding, changing or removing it rewrites only the final verdict, one call: the stored group verdicts are reused.

```json
"global_verdict_judge": {"provider": "google", "model": "gemini-3-pro-preview"}
```

On `anthropic`, every call, candidates included, is capped at 32000 output tokens, thinking included, since the client would otherwise send a much lower limit of its own. A model whose own maximum is below 32000 refuses the request, so it cannot be used. No other provider is sent a cap. A verdict that reaches the limit logs a warning that names the group, because the text is probably cut short. An empty reply is a failure: no verdict is stored, and the next `run` tries again, reusing the group verdicts already written. A long verdict also needs time: if the calls time out, raise `max_response_timeout_seconds`.

### D. `global_criteria.json`
A structured JSON file that defines the global rules applied to all test cases, with support for the different evaluation modes.

**Required JSON fields:**
- `mode` *(string)*: The active global evaluation mode. Can be `"llm-judge"`, `"similarity"`, `"assert"`, or `"none"` (to disable global criteria scoring entirely).
- `llm_judge_criteria` *(string)*: The text description of the rules for the LLM judge (e.g., "1. Courtesy: The language must always be polite.").
- `similarity_criteria` *(string)*: The target reference text for similarity-based global evaluation.
- `assert_criteria` *(string)*: The python lambda expression for assertion-based global evaluation (e.g. `s: (10, 'OK') if len(s) > 10 else (1, 'Too short')`).

---

### E. Reasoning Analysis (`judge_config.json` + root `config.json`)

This optional feature analyses the internal reasoning trace (the "thinking" output) of models that support it. When enabled, it gives insight not just into *what* a model answers, but *how* it works its way there.

**Enable it** by adding to `judge_config.json`:
```json
"reasoning_analysis": "best"
```

The setting chooses how much of the run gets measured, because the cost scales with `repetitions`:

| Value | What gets analysed | Cost |
|---|---|---|
| `"none"` | nothing. The phase does not run. | zero |
| `"best"` | the highest-scoring repetition of each candidate x test case | 1 trace per test case |
| `"worst"` | the lowest-scoring repetition of each candidate x test case | 1 trace per test case |
| `"best+worst"` | both of them, reported as two separate profiles | up to 2 traces per test case |
| `"all"` | every repetition of every test case | `repetitions` traces per test case |

`"best"` is the recommended starting point once you want the profile at all: it measures one of the two repetitions the report shows, at a fifth of the calls under the default `repetitions: 5`. A scaffolded project starts with `"none"`, since not every benchmark involves thinking-enabled candidates, so switch it on explicitly when it does.

Be aware of what `"best"` changes, though: the profile then describes how a model reasons **when it succeeds**, not how it reasons on a typical run. That is a legitimate question to ask, but it is a different one, so the report and the verdict payload both state which scope produced the figures, and figures from different scopes must not be compared. `"worst"` is the opposite question, and `"best+worst"` asks both, to see whether a model reasons differently when it fails. Use `"all"` when you want the unfiltered picture, or when repetitions disagree with each other and you want to know why.

The worst repetition is chosen by the same rules as the [worst response](#reading-the-report), among the repetitions that have a trace. A test case where no repetition scored lower than the others, or with a single repetition, counts the same trace in both profiles and pays for it once. The two profiles therefore cover the same test cases, and a gap between them is about the reasoning, not about which test cases had uneven results.

Switching scope is free and never wastes work. Analyses already in `progress.jsonl` are kept, so narrowing from `"all"` to `"best"` throws nothing away, and widening later analyses only the repetitions that are missing. The profiles average only the repetitions the current scope covers, whatever else the log holds.

Analysis is silently skipped for candidates that produce no reasoning output.

#### How it works

1. The trace is split into sentence-sized **units** procedurally, in Python. No LLM is involved, so the text never gets rewritten: units are character offsets into the stored trace, which makes full coverage and zero overlap structural guarantees rather than instructions a judge may ignore.
2. A judge scores **every unit on every dimension**, on a 0 to 3 scale, and is given the task the candidate was asked to perform, with its system prompt when it has one, so it can tell restating the request apart from reasoning about it. Attachments are not passed: the judge only knows what the prompt and the trace say about them.
3. One further call extracts the metrics, citing unit ids as evidence.
4. Two more metrics are computed with no LLM call at all.

#### The three dimensions

| Dimension | What it asks of each sentence |
|---|---|
| `framing` | Is it about understanding the problem: restating the request, weighing constraints, choosing an approach? |
| `solving` | Does it advance the answer: recalling a fact, deducing, computing, drafting, verifying a result? |
| `presentation` | Is it about the form of the answer: format, structure, length, tone, staying in an assigned persona? Checking that a draft respects a rule about form, such as a word count, counts here and as `solving`. |

These are **not** a partition, and this is the whole point. A sentence such as *"So it is: Paris, Berlin, Rome, though I should say it in character"* genuinely does two things at once, and forcing a single label made the old four-category scheme assign it almost arbitrarily. Each dimension therefore gets its own independent coverage in the 0 to 100% range, and the three do not add up to 100%.

A **coverage** is the share of the trace, by length, whose sentences score at least 2 ("clearly present") on that dimension. It is not the average score: two judges can agree that a sentence is about form and still disagree on whether it deserves a 2 or a 3, and that should not move the figure. The 0 to 3 scores are kept, and they shade the trace in the report.

Their sum is reported separately as **density**: how many concerns the trace carries per unit of text. A density near 1.0 means the model does one thing at a time; well above 1.0 means it interleaves them. Density is `-1` ("not measured") whenever even one of the three dimensions could not be measured for that repetition, rather than the sum of whichever two succeeded: a partial sum is not the same measurement as a complete one and would not be comparable across repetitions.

The dimensions, their definitions, their colours and the prompts that apply them live in the **root `config.json`**, not in `judge_config.json`. They are the measurement instrument: if each benchmark could redefine them, no two reports would be comparable. Change them there and every project changes together, and re-run `analyze` to recompute.

#### `reasoning_judge` options (`judge_config.json`)

*Only the call parameters. What the judge is asked comes from `config.json`.*

- `provider`, `model`, `temperature`, `thinking`: standard LLM parameters. A fast model with `thinking: false` is the right choice.
- `context_size` *(int, optional)*: context window to allocate. **Set this for a local judge.** Ollama sizes its context at load time, and a raw thinking trace from a local model easily exceeds the default, in which case it is truncated silently and the analysis looks plausible but is wrong.
- `dimension_mode` *("split" | "joint", optional)*: `split` (the default) asks one single-concept question per dimension, so it makes three calls per window. `joint` asks for all three in a single call, sending the trace only once. With a strong remote judge the two give nearly the same profile (in our tests, coverages about 5 points apart on average), so `joint` is the cheaper choice there. A local judge can differ more between the two, so use the same mode in every project you want to compare. For which to choose with a local judge, see [A local reasoning judge](docs/writing-judges.md#a-local-reasoning-judge).
- `reliability_k` *(int, optional)*: repeat the scoring k times and average. Off by default. Only meaningful with `temperature` above 0, since at low temperature the passes are near-identical and you pay k times for the same answer.
- `max_units_per_call` *(int, optional)*: window size for long traces. Above this, units are scored in successive windows, each carrying the two preceding units as unscored context. For a local judge, set it well below the default: see [A local reasoning judge](docs/writing-judges.md#a-local-reasoning-judge).

#### The metrics

Counts are derived from the sentence ids the judge cites, so every one of them is traceable to a sentence in the report rather than being an unverifiable number.

- `alt_path` *(int)*: distinct alternatives to the path in progress: a different approach or a different version of the answer. In an up-front enumeration the first option is the baseline, so N options count as N−1.
- `autocorrect` *(int)*: explicit retractions or revisions.
- `alignment_score` *(int, 1-10)*: how faithfully the final response follows the conclusions the trace reached. Below 8, the judge must cite the sentences the response failed to honour, and those are flagged in the trace view.
- `repetition_rate` *(float)*: share of repeated word trigrams, computed without an LLM. Catches the rumination that raw local traces are prone to.
- `trace_response_drift` *(float)*: cosine similarity between trace and response embeddings, via the `similarity_judge` settings. An objective companion to `alignment_score`, which tends to saturate near 10.

A value of `-1` means **not measured** (a judge call failed), and it is excluded from every average rather than counted as a zero. `0` is a real measurement.

#### Cost per point (not part of the reasoning analysis)

Every candidate carries a reasoning-token cost figure regardless of whether `reasoning_analysis` runs at all, since it needs only the thinking-token count and the task score, both recorded for every repetition no matter what. It shows up in two places, computed two different ways:

- **Per test case**, on the token line right under that test's response: the **mean of each repetition's own ratio** (that repetition's own thinking tokens divided by its own score), with a standard deviation across the repetitions of that one test.
- **Per candidate**, in the header STATS row, next to the pooled token counts: the **ratio of the pooled means** (mean thinking tokens divided by mean task score), a single figure.

The two are different statistics and will not generally agree. They coincide only when every repetition scores the same; the more the score varies, the more a repetition that failed cheaply pulls the pooled figure up without pulling the per-test-case mean up nearly as much, since that repetition's own ratio (thinking tokens over a low score) is large on its own. Both answer the question the raw token count does not, which is whether a candidate got anything back for the thinking it was billed for; **lower is cheaper** on both.

> [!WARNING]
> Read either figure as a diagnostic, never as a ranking. The task score floors at 1 rather than 0 and spans only 10x, while thinking tokens span far more, so the figure is largely a token count in disguise: **a candidate that thinks little and fails scores well on it.** A model spending 69 tokens to earn a 1 prices at 69 per point, which looks better than one spending 1051 to earn a 10. Rank on the scores, and use this to explain what the thinking cost.

#### Cost

Per trace analysed: 3 scoring calls plus 1 metrics call in `split` mode, or 2 calls in `joint` mode. The judge only ever returns a short list of numbers, never a copy of the trace, so the expensive output tokens stay near zero however long the trace is.

How many traces that is comes from the scope above: one per candidate x test case under `"best"` or `"worst"`, up to two under `"best+worst"`, or one per candidate x test case x repetition under `"all"`.

Because it reads traces that generation already stored, this phase is **re-runnable on its own**:

```powershell
prompttestenv analyze Projects/MyBenchmark --force-reanalyze
```

Retuning the schema costs only these calls, never a re-run of the candidates: no stored response or score depends on the reasoning settings.

#### Reading the report

Each test case shows two repetitions of every candidate, each with its scores, the judge's reasons, the response and its trace: the **best response**, the one with the highest task score, and the **worst response**, the one with the lowest. The earliest repetition wins a tie. The worst one follows a few more rules:

- It must score below the best one. When every repetition has the same score, a note says so instead.
- A timeout, a provider error or a repetition with no score is never the worst: none of them is an answer to look at.
- An empty response counts like any other when the model returned a reasoning trace, which is what running out of context while thinking looks like. Without a trace it is shown only when nothing else scored below the best.

Under each candidate's name the report also counts, when there are any, its refusals, its timeouts, the responses the model broke off or the provider lost, and the ones cut off by the output limit (only in runs made with UnifiedAiClient 0.13 or later).

The verdict judge does not receive the worst responses: it reads the scores and the notes on the best one.

With the reasoning analysis on, each candidate gets one horizontal bar per dimension, plus the density figure, the cost in thinking tokens per point of score, and the scope the figures were measured under with the number of traces behind them. With `"best+worst"` there are two such blocks, one per profile. Inside each shown repetition whose trace was analysed, the **full trace is shown colour-coded in place**: every sentence is tinted by its dominant dimension, shaded by intensity, with all three scores on hover. Sentences cited as evidence carry a marker for an alternative, a self-correction, or a conclusion the response contradicted. Because the units are offsets, what you see is the trace itself, and you can check the analysis against the actual words.

> [!WARNING]
> **Some providers do not give you the raw chain of thought.** Google returns a *summary* the model writes about its own thinking, typically around half the length its billed thinking tokens imply, and so does Anthropic from Claude 4 on, while Ollama and the OpenAI-compatible providers return the raw transcript. The report flags a summarised trace and withholds absolute token attribution for it. Trace length, composition and self-correction counts partly reflect the summariser, so do not rank a summarised trace against a raw one on those figures.

---

### F. Efficiency frontiers (`group_clusters.json`)

Every report shows which candidates give the best score for what they cost. A panel plots one point per candidate, its mean task score against a mean cost, and marks the **Pareto frontier**: the candidates for which no other candidate is both cheaper and better. Three kinds of panel exist:

- **One per group**, under that group's verdict (folded away when `group_verdicts` is off).
- **"All tests"**, under the final verdict, covering every group.
- **One per cluster**, in a section of their own, when `group_clusters.json` declares clusters: a cluster is a set of groups you want read together, such as several benchmarks that probe the same skill.

The same panels reach the JSON export (`frontiers`) and the verdict judge: each group's verdict gets its own frontier as a table it does not have to work out for itself, a verdict without groups gets "All tests", and the final verdict gets the "All tests" frontier as a column of its overall ranking. Under each plot, a table lists the frontier candidates.

Beside the plots, the HTML report shows the scores themselves, computed rather than written by the judge: next to each group's frontier, one row per candidate with task score and SD, global score, time, output tokens and thinking tokens; under the final verdict, the mean task score of every candidate in every group, with the overall mean. Without `group_verdicts` there is one such table, pooled over all the test cases.

Candidates are grouped by their `role` (see [`candidates.json`](#a-candidatesjson)): each role gets its own frontier, drawn with its own marker shape (circle, square, triangle, diamond, in the order the roles first appear in `candidates.json`) and its own dashed line, and its own table under the plot and section in a group's verdict payload. A point is only ever compared with the points of its own role. With a single role, which is every project that does not set one, all of this collapses to one frontier and no role is mentioned anywhere.

`group_clusters.json` is **optional**, sits in the project directory beside the other config files, and only decides how the results are read, never what was measured, so editing it never outdates a stored result and `prompttestenv render` redraws everything at no cost. Without it, the group and "All tests" panels are still drawn, with the built-in settings. Write it by hand, in the **Group clusters** tab of `prompttestenv editor`, or through a patch ([section 5](#5-editing-a-project-without-a-file-editor)).

```json
{
    "defaults": {"x_axis": "time", "front": "upper", "threshold": null},
    "include_in_verdict": true,
    "include_score_tables": true,
    "exclude_candidates": ["Draft persona"],
    "clusters": [
        {"name": "Formal reasoning", "groups": ["GPQA Diamond", "AIME 2025 I", "BBEH"], "threshold": 6},
        {"name": "Safety", "groups": ["HarmBench"], "front": "lower", "threshold": 6}
    ]
}
```

Every key is optional.

- `defaults` *(object)*: the options of every per-group panel and of "All tests", inherited by each cluster that does not set its own. Its three keys:
  - `x_axis`: the cost on the horizontal axis. `"time"` (mean seconds per response, the default), `"out_tokens"` (mean output tokens) or `"think_tokens"` (mean thinking tokens). The axis is logarithmic; a thinking count of 0 is a real measurement, so those points sit on a separate "0" band at the left instead of disappearing.
  - `front`: `"upper"` (the default) keeps the candidates no one beats on a cheaper *and higher* score. `"lower"` keeps those no one beats on a cheaper *and lower* score, for a cluster where the low end is the interesting one.
  - `threshold` *(number or null)*: filters only the **listed** frontier, in the table and in the verdict payload: above it on an upper frontier, below it on a lower one. The plot always shows the whole frontier. `null` or absent lists everything.
- `clusters` *(array)*: each entry has a unique `name`, the `groups` it covers (the `group` values of your test cases), and optionally its own `x_axis`, `front` and `threshold`. A cluster's options apply to its own panel only, never to the panels of the groups it contains.
- `exclude_candidates` *(array of names)*: left out of every panel entirely. This is the only way to remove a candidate from the frontiers: a role groups candidates, it never filters them. An excluded candidate keeps its row in the score tables and in the overall ranking.
- `include_in_verdict` *(boolean, default `true`)*: `false` keeps the frontiers out of the verdict payload, and leaves the report as it is. The final verdict's overall ranking stays, with Time but without the Frontier, Role and token columns.
- `include_score_tables` *(boolean, default `true`)*: `false` removes the computed score tables from the HTML report and the overall ranking from the final verdict's payload. Meant for projects whose candidates are not competing, such as the [Paper Reviewer](#4-hacking-the-framework-alternative-use-cases). The plots, the per-test-case table and the JSON export are unaffected.

How the figures are built:

- A **group** point is the candidate's mean over that group's repetitions, `-1` "not measured" values excluded. A candidate with no valid score, or no valid value on the cost axis, has no point in that group.
- A **cluster** or **"All tests"** point is the **mean of the per-group means**, so every group weighs the same however many test cases it holds. A candidate with no valid score on some of the panel's tests says so in its label, e.g. `(3/4 tests)`: its mean leaves those tests out, so it is not comparable with the others. The score matrix, the tables and the ranking carry the same note.
- A timed-out response counts at the deadline it hit, so a slow candidate is not made to look faster by its timeouts.

A cluster that names a group no test case uses, or an excluded name that is not a candidate, is a warning, and the panel covers whatever exists. A malformed file never stops a run: its invalid parts are dropped with a warning, while the editor and `prompttestenv edit` refuse to save them.

---

## 3. Choosing an Output Mode

When you run a benchmark you pick what it writes:

```powershell
prompttestenv run Projects/MyNewTest --output-mode html
```

The choice is **not** a choice about what gets measured. Every response, score,
thinking trace and analysis is appended to `progress.jsonl` the moment it is
produced, whatever mode you picked. The mode only decides what is rendered out
of it, and you can usually render the others later, from the same run, for free:

```powershell
prompttestenv render Projects/MyNewTest --output-mode json
```

`render` never makes an LLM call, so changing your mind about the format costs
nothing. It needs a verdict in the log, though, and a `winner_only` or
interrupted run has none: `render` then reports the progress it found. Either run
the project again with another mode, which pays only for what is missing, or
render [without a verdict](#reports-without-a-verdict).

| Mode | Pick it when |
|---|---|
| `html` | You are going to read the results yourself. This is the only view with the colour-coded traces and the per-test-case detail. The default. |
| `md` | You want the conclusion and nothing else: to paste into a message, hand to someone who will not read a statistics table, or feed to an LLM that is orchestrating PromptTestEnv and must not spend its whole context on the report. It contains the verdict text alone, by design. |
| `json` | Something other than a person consumes the result: a script, a dashboard, a spreadsheet. Same content as the HTML, plus the individual per-repetition values the page averages away. The format is documented in `report.schema.json` at the repo root. |
| `winner_only` | You just want to know whether the run worked. It prints one line and skips the verdict judge entirely, so it is the cheapest way to smoke-test a change. |

### Reports without a verdict

The verdict is the only part of a report an LLM writes. When the plots and the
score tables are enough, leave it out:

```powershell
prompttestenv run Projects/MyNewTest --no-verdict      # no verdict judge is called
prompttestenv render Projects/MyNewTest --no-verdict   # works on any log with results
```

To make it the project's default, set `"write_verdict": false` in
`judge_config.json`; `--verdict` then asks for one just this time. A run with the
verdict after one without it buys only the verdict calls.

The HTML keeps the structure of a grouped report: the score matrix and the "All
tests" frontier first, then the plot and the table of each group. In the JSON,
`verdict` is `null`. A verdict already in the log stays there and is not shown.
`md` is the verdict alone, so it refuses to run without one, and `winner_only`
never had one.

### Reading a JSON export

Two conventions will bite you if you do not know them:

- **`-1` means "not measured"**, never "scored badly". It appears where a judge
  call failed, where a metric was switched off, or where there was nothing to
  compute a figure from. It is excluded from the means rather than averaged in,
  so a `values` array can be longer than the sample its `mean` describes.
- **`0.0` is a real measurement** in the coverages and rates: a trace really can
  spend none of itself on a dimension. Do not fold it in with `-1`.

The export carries the `best` and the `worst` repetition, the same ones the HTML
report shows, with response, scores and trace. `worst` is `null` when there is
none (see [Reading the report](#reading-the-report)). `reasoning_profiles` holds
one profile per set of repetitions the scope covers, `best`, `worst` or `all`,
and is empty when nothing was analysed. The other repetitions' texts stay in
`progress.jsonl`; their scores, token counts and timings are all in the export.

`frontiers` carries every efficiency-frontier panel the HTML draws (see
[section F](#f-efficiency-frontiers-group_clustersjson)), with every point, so a
script can redraw them or merge several projects' panels: `overall`, then
`groups` and `clusters`, each with its options, its `points`, and the candidate
names on the `frontier` and in the thresholded `listed`.

`group_aggregate` holds every candidate's figures in each group, and `ranking`
the overall ranking. `ranking` averages the per-group means, while `aggregate`
pools every repetition, so the two differ when groups differ in size.

---

## 4. Hacking the Framework (Alternative Use Cases)

While PromptTestEnv is designed for benchmarking, its architecture (Parallel Generation ➔ Judge Evaluation ➔ Aggregated Report) makes it an excellent engine for **bulk processing and analysis tasks**.

### Example: The "Paper Reviewer" Hack

Imagine you have several research papers (PDFs) and you want a comprehensive, multi-faceted review for each one. Instead of having models compete, you use the framework to build a **panel of experts**. A complete, ready-to-run version of this project ships as [`Examples/PaperReviewer`](Examples/PaperReviewer/README.md), with two published papers to review; read it alongside the steps below.

1. **Candidates as "Experts"**: In `candidates.json`, define multiple candidates that act as different specialized reviewers. For example, one candidate focuses on "Methodology", another on "Novelty", and another on "Grammar/Clarity". You can assign different `system_prompt_file`s to give each candidate its specific persona. Ask every persona to end its review with the same fixed closing lines (for example `RECOMMENDATION: <reject | ... | accept>`), so the reviews can be compared and scored the same way.
2. **One Group per Paper**: In `test_cases.json`, create a single test case for each paper and assign each to a **unique `group`** (e.g., `"group": "Paper_1_AttentionIsAllYouNeed"`). This is crucial: it ensures the final judge only focuses on one paper at a time, preventing cognitive overload.
3. **The Test Judge as a Transcriber**: The verdict judge never sees a candidate's raw response, only the test judge's `reasoning` for it. So use the `criteria` to make the test judge copy the review into `reasoning` (dropping greetings and filler, keeping every criticism) and turn its closing recommendation into a `score` on a fixed scale (for example reject 2, weak reject 4, borderline 5, weak accept 7, accept 9). A test judge asked to grade the review instead would hand the editor its own comment, and the review itself would be lost.
4. **The Verdict Judge as the "Editor in Chief"**: Enable `group_verdicts: true`. The `verdict_judge` will now receive the reviews from *all* your expert candidates for a *single* paper. Change the `verdict_template` to instruct the LLM to stitch these different perspectives together into one cohesive, comprehensive final review for that specific paper, with a fixed layout so that every paper's review reads the same.
5. **The Global Verdict**: Since the heavy lifting is done in the group verdicts, the `global_verdict_template` simply acts as a high-level summary or an index of all the reviewed papers.
6. **Switch off what does not apply**: set `global_criteria.json` to `"mode": "none"`, and both `"include_in_verdict": false` and `"include_score_tables": false` in `group_clusters.json`, since response times and token counts say nothing about a paper.

**By running the project:**
- The framework will pass each paper to all your "expert" candidates in parallel.
- The verdict judge will synthesize the diverse perspectives into a single, highly detailed review per paper.
- You obtain a massive amount of analytical work fully automated and structured!

Keep `repetitions` at `1`. With more, the verdict judge receives each candidate's highest-scoring repetition, which here means its most favourable review, so the final reviews would lean towards acceptance. To gauge how stable a review is, run the project again and compare instead.

---

## 5. Editing a Project Without a File Editor

Everything above assumes you are editing the four JSON files yourself, by hand or
through `prompttestenv editor`. There is a third way, meant for scripts and for
an LLM driving PromptTestEnv as a tool: send a **patch** and let PromptTestEnv
write the files.

| Interface | How |
|---|---|
| CLI | `prompttestenv show <project>` to read, `prompttestenv edit <project> --patch p.json` to write (`--patch -` reads stdin) |
| MCP | `prompttest_read_project`, `prompttest_edit_project` |
| Library | `from prompttestenv import read_project, edit_project` |

All three go through one shared layer, so an edit made from any of them obeys the
same rules the Streamlit editor obeys.

### The patch document

Every key is optional. Send only what changes.

```json
{
  "candidates":      [{"name": "Baseline", "temperature": 0.9}],
  "test_cases":      [{"id": "t1", "prompt": "...", "criteria": "...", "judge_type": "assert"}],
  "judge_config":    {"repetitions": 3, "test_judge": {"model": "gemini-3-flash"}},
  "global_criteria": {"mode": "none"},
  "group_clusters":  {"defaults": {"x_axis": "time"},
                      "clusters": [{"name": "Reasoning", "groups": ["GPQA", "AIME"]}]},
  "system_prompts":  {"terse.txt": "Answer in one sentence."},
  "test_files":      {"notes.md": "Q3 revenue was 150,000 euros."},
  "delete": {"candidates": ["Old"], "test_cases": ["t9"], "group_clusters": ["Reasoning"],
             "system_prompts": ["old.txt"], "test_files": ["old.csv"]},
  "order":  {"candidates": ["Baseline", "Challenger"]}
}
```

- **Identity.** A candidate is matched by `name`, a test case by `id`. A match is
  merged into; anything else is appended. An entry without its identity key is an
  error, since there would be no way to tell an edit from an insertion.
- **Everything unmentioned survives.** Keys you do not send keep their value,
  their position in the file, and their numeric form. Extra keys the loaders do
  not know about are preserved too.
- **`judge_config` and `global_criteria` merge in depth.** Naming a judge block
  edits only the keys you list inside it. Sending `null` for one of
  `reasoning_judge`'s optional settings (`context_size`, `reliability_k`,
  `max_units_per_call`, `dimension_mode`) means "fall back to the root
  `config.json`", the same as omitting the key. Sending `null` for
  `global_verdict_judge` removes the block; no other judge block can be removed.
- **A test case's `file`** accepts a string, a list, or `null` to detach every
  attachment. Separators are normalised to `/`.
- **`group_clusters`** edits the optional `group_clusters.json` (see
  [Efficiency frontiers](#f-efficiency-frontiers-group_clustersjson)).
  `defaults` merges key by key, a cluster is matched by `name` and merged the
  same way, and any other key is replaced whole. `null` removes an option, so
  it is inherited again. `delete.group_clusters` takes cluster names. A patch
  that leaves the file empty never creates it.
- **An unknown top level key is an error, not a no-op.** A patch is usually
  written by a machine, and a typo that silently does nothing is worse than one
  that says so.
- **Attachments in a patch must be text.** A PDF or an image has to be placed in
  `test_files/` directly. That content is the data under test, not something a
  caller synthesises.
- **Asset names are bare filenames, never paths**, under `system_prompts` and
  `test_files` alike, and in `delete` just as much as when writing. `"notes.md"`
  is accepted; `"sub/notes.md"`, `"../notes.md"` and any absolute path are
  refused. A patch can only reach the project's own two asset directories.

### What can block a write

`edit` validates the result before writing anything, exactly as the editor's Save
button does, and writes nothing at all if something is wrong. Duplicate names,
a missing `model`, an unparseable `assert` lambda or a broken
`evaluation_template` are errors and block the write. A missing attachment, an
unused system prompt or an empty `verdict_template` are warnings: they come back
in the result and the write proceeds.

### What an edit does to stored results

Nothing, by itself: an edit never touches `progress.jsonl`, and the next `run`
stops before redoing a result you already paid for. What the edit will cost is
reported in advance. `show` and `edit` return it as `impact` (`null` when the
project was never run), and the editor shows the same message in its sidebar:

| Key | Meaning |
|---|---|
| `outdated_responses`, `outdated_scores` | Stored results that no longer match the configuration. If either is not 0, the next `run` stops and asks what to do with them. |
| `new_responses` | Responses the log does not have yet. The next `run` generates them without asking. |
| `verdict_outdated` | The stored verdict will be written again. |
| `message` | The same in words, naming what changed. |

`impact` describes the whole project, so it also counts an earlier edit that no
run has dealt with yet. Outdated results come back as a warning too, and
`--dry-run` reports all of this without writing. See
[Rerunning a project](#6-rerunning-a-project) for the choices `run` offers.

One edit escapes this: changing the **contents** of a file in `system_prompts/`
or `test_files/`. No run notices it, so old and new responses would be mixed in
one report. A patch that writes there always comes back with a warning. Give the
new version a new file name, or use `--force-restart`.

### Building a project from nothing

```powershell
prompttestenv init Projects/MyBenchmark
prompttestenv edit Projects/MyBenchmark --patch patch.json
prompttestenv show Projects/MyBenchmark
```

`init` scaffolds the directory from the packaged templates, so the first patch
edits a working project rather than an empty one. Delete the template candidates
and test cases you do not want in the same patch that adds yours.

## 6. Rerunning a Project

The ways to run a project that already has a `progress.jsonl`, from cheapest to
most expensive:

| Command | What it repeats |
|---|---|
| `prompttestenv run <dir>` | Only the steps missing from the log. Stops if settings behind stored results changed. |
| `prompttestenv run <dir> --keep-changed` | The same, declaring those results still valid. |
| `prompttestenv run <dir> --retry-scores` | The missing steps, plus the scores whose judge failed. No stored response is generated again. |
| `prompttestenv run <dir> --retry-errors` | The missing steps, plus every response and score that failed. Like `--retry-scores`, it combines with the two about changes. |
| `prompttestenv run <dir> --redo-changed` | The missing steps, plus the ones whose settings changed. |
| `prompttestenv run <dir> --force-restart` | Everything. The log is deleted first. |

Every command exits with code 1 when it fails, for scripts that drive it.

### After an edit

What you add is run without asking. What you change stops the run before any
call, with a list like this one:

```text
Error: the project is not the one the stored results come from.
Changed since the stored results:
  candidate 'Baseline': 15 responses, 15 scores
  criteria of test 't3': 10 scores
  in all: 15 responses, 20 scores
New: candidate 'Challenger' (15 responses)

Nothing was run. Choose one:
  --redo-changed (on_change="redo"): redo only those steps
  --keep-changed (on_change="keep"): keep them as valid
  --force-restart (force_restart=True): start over
```

What each stored step depends on:

| Stored step | Settings that outdate it |
|---|---|
| Response | The candidate's `provider`, `model`, `temperature`, `disable_safety`, `thinking` and `system_prompt_file`; the test's `prompt`, `file` and `json_output`. |
| Score | Its response; the test's `criteria` and `judge_type`; the global mode and the criterion that mode uses; `test_judge` and `pass_media_to_judge` when an LLM judges that test; `similarity_judge` when scoring it compares embeddings. |
| Verdict | Any new or redone result; the `verdict_judge` settings and prompts; `global_verdict_judge`, for the final verdict alone; which candidates, tests, groups and repetitions the project has. |

- **`--keep-changed`** is for an edit that does not alter what was measured, such
  as a provider renaming a model. The decision is written to the log, so later
  runs do not ask again, but a further change to the same setting does.
- **Nothing is lost by removing.** A candidate, a test or a repetition you take
  out is ignored, not deleted: put it back and its results are used again. Only
  the verdict is written anew.
- **Only file names count for `system_prompts/` and `test_files/`.** Editing the
  text of a prompt a finished run has used is not noticed. Save the new version
  under a new name and point the candidate at it.
- **A log from version 0.3 or earlier** does not say what its results depend on,
  so the first `run` stops and lists all of them. If you have not edited the
  project since, `--keep-changed` adopts them. `render` works either way.

### After a failure

`--retry-errors` exists for the run that finished but left some cells broken: a
model that timed out, a judge that returned a transient error. Without it the
only way to repair those cells is `--force-restart`, which means paying for
every response in the benchmark again. `--retry-scores` is its cheaper half: it
judges again where the judge failed, and leaves timed-out responses alone.

### How a missing answer is scored

The framework scores it, whatever the `judge_type`, and calls no judge:

| What happened | Task score | Global score |
|---|---|---|
| The model ran out of time | `1` | `1`, or what the project's `assert` criterion says |
| The model malfunctioned (it got stuck repeating itself) | `1` | the same |
| Any other error: a rate limit, a dropped connection, an input or an option the model does not support | `-1` | `-1` |
| The provider cannot take the attachment | `-1` | `-1` |

The first two are failures of the model, so they weigh on its average. The others
say nothing about it, so they are left out, and the candidate is marked as scored
on only some of the tests. A global score of `mode: "none"` stays `-1` throughout.
A log written before this rule is corrected by the next `run`, at no cost.

### What counts as a failed step

Exactly these, all written by the framework itself rather than by a model:

- A response stored as `[TIMEOUT EXCEEDED]`, which is what a generation timeout
  records in place of an answer that never arrived.
- A response stored as `[GENERATION FAILED]`, which is what a provider error
  (a rate limit, a dropped connection) records instead. The error message is
  kept in the log entry's `error` field.
- A score of `-1` whose reasoning is a framework error message, which covers the
  judge timeout and every internal failure of the evaluators.

### Two outcomes that are not failures

Both are recorded on the first run and never retried, because asking again
would get the same answer:

- **A refusal.** The model declined to answer on policy grounds. Whatever it
  wrote before declining (often nothing) is its response and is judged like any
  other, its time is real, and its token counts are `-1`, since none come back.
  The log entry carries `refused: true` and the provider's reason in `error`,
  and the report shows a refusal count per candidate. The verdict does not
  mention it.
- **A skipped test.** The candidate's provider cannot take one of the test's
  attachments (a video sent to a text-only local model, say), and the client
  refuses before sending anything. The response is stored as
  `[ATTACHMENT NOT SUPPORTED]`, no judge is called, and both scores are `-1`
  with a reason saying why, so the test simply does not count for that
  candidate.

Everything else in the log is a real result and is never touched. Two cases are
worth calling out because they also store `-1`:

- An `assert` lambda that deliberately returns `-1` to mean "not applicable to
  this response". That is your verdict, not a failure, so it stands. The one
  way to have it retried by mistake is to write a reasoning string starting
  with the word `Error`, which is how the framework labels its own failures.
- A project with `global_criteria.mode: "none"`, which stores `-1` and `N/A`
  for the global score of every response, permanently and by design.

### Two consequences to expect

A retried response is judged again, necessarily: the score in the log was
computed on the placeholder text, so it describes nothing. The same applies one
level up, so the verdict is written again whenever anything was retried, rather
than being resumed from the log as it is on a plain rerun.

A failure on the global side alone still retries the whole step, because the
task judge and the global judge run together and cannot be asked for separately.
An already-good task score can therefore come back different. Nothing is lost
when it does: `progress.jsonl` is append-only, so the earlier value stays on its
own line and only stops being the one the report reads.

### If a rerun is interrupted

A run that dies partway through leaves the log consistent, not broken, because
every result is written the moment it is produced. The one state worth knowing
about is a rerun that repaired a response but stopped before rejudging it: the
log then holds a good answer next to the score of the placeholder it replaced.

You do not have to spot that yourself, and it does not need `--retry-errors`.
Any `run` notices it, says how many evaluations are affected, and judges them
again, because the alternative is a report whose response and score describe
different text. The same applies to the verdict, which is written again whenever
the results underneath it have moved. `render` reports the situation and renders
what it has, since it never spends an LLM call.

A verdict that failed halfway, or an older log whose final verdict is empty, is
completed the same way. Each group verdict is saved as soon as it is written, so
the next `run` buys only the missing ones, plus those of the groups whose
results have changed. A verdict that was cut short but is not empty cannot be
recognised in an older log: to have it rewritten, delete the last `"verdict"`
line of `progress.jsonl` and run the project again.

Repairing is idempotent. Once a rerun completes, running it again does nothing:
the placeholder stays in the log's history, but only the most recent line for
each step counts, and that one is now a real result.

## 7. Providers, Models and the Pre-run Checks

### Finding valid values

`prompttestenv models` lists the providers you can use right now: a cloud one
once its API key is in `secrets.json` (or the environment), a local one while its
server is running. `prompttestenv models <provider>` lists that provider's models
with what it reports about each: reasoning, tool use, embeddings, context length,
attachment kinds. A `?` means the provider does not say, never that the model
cannot. `--no-probe` skips asking the local servers, and leaves them out. The MCP
tool `prompttest_list_models` and the library's `list_catalog` return the same
thing as JSON.

The project editor fills its provider and model menus from the same listings,
fetched once per session (**Refresh model lists** asks again). A model's label
shows what it can do, the similarity judge's menu offers only embedding models,
and any name the list lacks can still be typed in. A provider with no key or no
running server is marked as not available. Against those listings the editor
also warns, without ever blocking a save, about a model its provider does not
list, an embedding model used for chat or the other way round, thinking asked of
a model that does not reason, and a reasoning judge `context_size` larger than
the model's. None of this happens in `run`, whose checks are all offline.

### Which attachments each provider takes

As declared by UnifiedAiClient 0.13.0. Text files are accepted by all of them and
are not listed. `script` declares nothing and is never checked: the script alone
knows what it can open.

| Provider | Native attachments | Embeddings |
|---|---|---|
| `google` | image, audio, video, PDF | yes |
| `openai` | image, audio, PDF | yes |
| `anthropic` | image, PDF | no |
| `ollama` | image, audio (`.flac`, `.mp3`, `.wav` only) | yes |
| `llamacpp` | image, audio, video | yes |
| `lmstudio`, `mistral`, `cohere` | image | yes |
| `groq`, `xai`, `meta` | image | no |

A provider's own model may take less than this, which only the live listing of
`prompttestenv models <provider>` can tell.

### What `run` checks before the first call

Using only the table above, with no network, and only for what the project will
actually call:

- **Blocking, for the judges.** A judge that cannot do its job would turn every
  score into `-1` after the candidates have been paid for, so the run refuses to
  start when: a judge names an unknown provider; the similarity judge has no
  embeddings while something embeds (a `similarity` score, an `assert` lambda
  calling `similarity()`, or the reasoning analysis); `pass_media_to_judge` is on
  and the test judge cannot take an attachment it would be sent; or `anthropic`
  is the test judge or the reasoning judge (see the known limit in section 2C).
  The verdict judges are not checked under `winner_only` or without a verdict,
  since they are never called.
- **Warnings, for the candidates.** A candidate whose provider cannot take a
  test's attachment will skip that test (see
  [section 6](#two-outcomes-that-are-not-failures)), an unknown candidate
  provider will fail every generation, and an `anthropic` candidate will fail
  every test that sets `json_output`. All are announced and the run proceeds.

A model missing from its provider is not checked here, since only a live listing
knows: a missing local judge model is fixed with `ollama pull` and then
`--retry-errors`, without touching the config.
