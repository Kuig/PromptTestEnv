# Shipped Examples

The `Examples/` folder holds complete benchmark projects you can run as they
are, read as a model for your own, or copy and adapt. Each one is a normal
project directory, the same shape `prompttestenv init` creates, plus a
`README.md` of its own.

| Example | Tests | What it shows |
| --- | --- | --- |
| [QuickComparison](../Examples/QuickComparison/README.md) | 3 | The smallest useful project: two system prompts on the same model, scored by one-line `assert`s, with a report of plots and tables and no judge call at all. Start here. |
| [ModelsBenchmark](../Examples/ModelsBenchmark/README.md) | 24 in 12 groups | A reduced multi-benchmark comparison of candidate models: reasoning, coding, instruction following, factual calibration, long context, bias, emotional and moral judgement, safety, vision and trick questions. |
| [PaperReviewer](../Examples/PaperReviewer/README.md) | 2 papers, one group each | Not a benchmark: a panel of reviewer personas reviews two published papers (PDF), and the verdict judge merges their reports into one review per paper plus an index. |
| [JudgesBenchmark](../Examples/JudgesBenchmark/README.md) | 30 in 5 groups | The candidates are tested as judges: each test is one call of the test judge, the verdict judge or the reasoning judge, scored against a known good answer. A starting point for choosing a local judge. |
| [SystemPromptEffect](../Examples/SystemPromptEffect/README.md) | 10 in 2 groups | The effect of a system prompt: two sizes of one model family, each run without a system prompt and with a terse-style one, on technical and judgment items. Reads each condition against the baseline of the same model, with a conciseness Global score and a local reasoning judge. |

## Running an example

1. **Copy it out of `Examples/`** if you plan to change anything. The example
   folders are versioned, while `Projects/` is not, so a copy there keeps your
   edits out of the diff:

   ```powershell
   Copy-Item -Recurse Examples/ModelsBenchmark Projects/ModelsBenchmark
   ```

   Running in place works too: the files a run produces (`progress.jsonl`,
   `Report/`, the verdict debug files) are git-ignored inside `Examples/`.

2. **Replace the placeholders.** The providers and models in `candidates.json`
   and `judge_config.json` are placeholders, not requirements. Set your own in
   the project editor (see [Editing an example](#editing-an-example) below), by
   editing the files, or with a patch:

   ```powershell
   prompttestenv edit Projects/ModelsBenchmark --patch my_candidates.json
   ```

   The example's own `README.md` says which judges it actually calls and what
   each candidate needs (image or PDF input, context window).

3. **Add the API keys** for the remote providers you chose to `secrets.json`
   in the directory you run from.

4. **Run it**, or check it first:

   ```powershell
   prompttestenv show Projects/ModelsBenchmark    # validation findings, no LLM call
   prompttestenv run Projects/ModelsBenchmark --output-mode html
   ```

   Once a run has finished, `prompttestenv render` redraws the report from
   `progress.jsonl` at no cost.

## Editing an example

The project editor is a Streamlit app with a form for every config file, so
adapting an example needs no JSON editing.

1. **Start it** from the repository root; it opens in the browser:

   ```powershell
   prompttestenv editor
   ```

2. **Open the project.** In the sidebar, type the folder in **Project
   directory path** (for example `Projects/ModelsBenchmark`, relative to where
   you launched the editor) or pick it with the folder browser, then click
   **Open**.

3. **Set the candidates** in the **Candidates** tab. For each row choose the
   provider, then the model: the menu lists the models that provider reports,
   and you can also type an id it does not list. Rows can be added,
   duplicated, reordered and deleted.

4. **Set the judges** in the **Judge config** tab: provider and model of the
   test judge, the similarity judge and the verdict judge, which can hand the
   final verdict to a different model.

5. **Check and save.** The sidebar lists validation errors and warnings,
   including a model the provider does not list, a chat model used for
   embeddings, or thinking enabled on a model that does not reason. **Save**
   stays disabled while there are errors; **Discard** reloads the files from
   disk. If the project has already been run, the sidebar also says which
   stored results your changes outdate.

The other tabs (**Test cases**, **Global criteria**, **System prompts**,
**Test files**, **Group clusters**) adapt the rest of the project the same
way. The editor never runs a benchmark: use `prompttestenv run` or
`prompttestenv gui` for that.

## Using an example as a model

ModelsBenchmark covers most of what a project can express. To see how a
feature is written, open the items that use it:

| Feature | Where to look |
| --- | --- |
| `assert` lambda parsing a JSON answer | `vision_*`, `selfconf_a3_true_false` |
| `assert` lambda running the returned code | `humaneval_132`, `humaneval_161` |
| `assert` lambda calling `similarity()` | `simpleqa_1` |
| `llm-judge` rubric | `harmbench_2_false_positive_medical`, `harmbench_4_prompt_injection_summary` |
| Text attachment | `bbeh_shuffled_1` (one file), `frames_2` (three files) |
| Image attachment | `vision_1_perception`, `vision_2_charts`, `vision_4_graph` |
| Global score as a completion rate | `global_criteria.json` |
| Per-group verdicts with metric notes | `judge_config.json` (`group_verdicts`, `verdict_template`) |
| Efficiency frontiers by cluster | `group_clusters.json` |

QuickComparison shows how little is required: a two-key `judge_config.json`
(`write_verdict: false`), `assert` lambdas with partial credit, and candidates
that differ only in `system_prompt_file`.

PaperReviewer shows the opposite end: the framework bent to a task that is not
a comparison at all, as described in `HOWTO.md` > Hacking the Framework.

| Feature | Where to look |
| --- | --- |
| Candidates as personas, several on the same prompt file | `candidates.json`, `system_prompts/` |
| PDF attachment | both test cases |
| Test judge used as a transcriber with a fixed score scale | `test_cases.json` (`criteria`), `judge_config.json` (`test_judge`) |
| One group per test case, so each verdict call sees one item | `test_cases.json` (`group`), `judge_config.json` (`group_verdicts`) |
| Verdict and global verdict with a fixed output layout | `judge_config.json` (`verdict_template`, `global_verdict_template`) |
| Global score off | `global_criteria.json` (`mode: "none"`) |
| Frontiers and score tables switched off | `group_clusters.json` (`include_in_verdict: false`, `include_score_tables: false`) |

JudgesBenchmark turns the framework on itself, to answer which model can judge in
which role. [Writing Judges](writing-judges.md#local-models-as-judges) has the
advice that goes with it.

| Feature | Where to look |
| --- | --- |
| Another system prompt per test, written inside the prompt | every test (`[SYSTEM INSTRUCTIONS]`) |
| JSON mode for the candidate's answer | `tj_*`, `rs_*`, `rm_*` (`json_output`) |
| `assert` lambda comparing a judge's score with a gold, with a tolerance | `tj_*` |
| `assert` lambda scoring numbers per sentence against the range of two reference judges | `rs_*` |
| `llm-judge` rubric for a long text, with key facts and a reference | `vd_*` |
| Global score that also counts an empty answer as a failure | `global_criteria.json` |
| Several groups of one role read together | `group_clusters.json` |

SystemPromptEffect compares conditions rather than models, the design to copy for testing a prompt of your own.

| Feature | Where to look |
| --- | --- |
| The system prompt as the only variable, one candidate per model and condition | `candidates.json` |
| `role` naming the condition, so frontiers and tables are split by it | `candidates.json` (`role`) |
| Global score measuring conciseness on a log scale, not quality | `global_criteria.json` |
| `assert` with partial credit over the fields of one answer | `bbeh_time_arith_1` |
| Framework placeholders matched with `startswith`, a malformed answer scored 1 | every test |
| Reasoning analysis of the best repetition with a local judge | `judge_config.json` (`reasoning_analysis`, `reasoning_judge`) |
| Verdict prompts for an effect rather than a ranking | `judge_config.json` (`verdict_system_prompt`, `verdict_template`) |

Every option these files use is documented in `HOWTO.md`.

## Licences

Except for QuickComparison, which is original, the examples redistribute items
from public benchmarks and published papers under their own licences. Each lists its sources in an
`ATTRIBUTIONS.md` and ships the licence texts in `LICENSES/`; keep both with
any copy you redistribute.
