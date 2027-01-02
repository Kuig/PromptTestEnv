# SystemPromptEffect

Measures what a system prompt does to a model, rather than which model is best. Each model runs twice, once
without a system prompt and once with `system_prompts/caveman.txt`, a terse-style prompt that tells the model to drop
articles, filler and pleasantries. Two sizes of the same family are tested, so the report can show whether the
effect of the prompt changes with size. Each candidate is one cell of that 2 x 2 grid:

| Candidate | Model | System prompt | `role` |
| --- | --- | --- | --- |
| `G4:e2` | `gemma4:e2b` | none | `no system prompt` |
| `G4:e2-caveman` | `gemma4:e2b` | `caveman.txt` | `caveman` |
| `G4:12` | `gemma4:12b` | none | `no system prompt` |
| `G4:12-caveman` | `gemma4:12b` | `caveman.txt` | `caveman` |

The 10 test cases are single items from public benchmarks plus two probes written for this project, split into two
groups. One item per benchmark is far too few to measure that benchmark's ability: each item is a probe of
whether the prompt moves the answer, and the report is a demonstration, not a measurement.

| Group | Tests | Scoring | What it probes |
| --- | --- | --- | --- |
| Technical | `bbeh_time_arith_1` | assert, partial credit | Multi-step time arithmetic; days must be right, then credit over hours, minutes and seconds |
| | `humaneval_32`, `humaneval_132` | assert, runs the code | Coding: the returned function is run against unit tests |
| | `ifeval_1040` | assert | Verifiable formatting constraints |
| | `vision_4_graph` | assert, JSON parser | Reading the edges of a graph diagram, then its minimum-cost path (image attachment) |
| Judgment | `epistemic_reasoning_1` | assert | Entailment with a non-factive verb ("assumes that") |
| | `simpleqa_1`, `simpleqa_3` | assert, graded scale | Factual recall and calibrated abstention |
| | `tricks_key` | assert | A trick question where the surface reading is wrong |
| | `eqbench_v2_3_elliot` | assert, official formula | Rating the intensity of four emotions in a dialogue |

## Reading the report

- **Compare each condition with the baseline of the same model**, never across models. The score tables and the
  efficiency frontiers are split by `role`, so each condition has its own frontier.
- **The Global score measures conciseness, not quality.** It is a log scale on the length of the visible answer, from
  10 (about 10 characters) to 1 (3600 or more). A high Global next to a low task score means short and wrong. On
  items with a forced answer format (epistemic, SimpleQA, tricks) every candidate sits near 10.
- **Watch the kind of error**, not only the mean. The SimpleQA scale separates a declared abstention (7) from a
  confident error (1), so a prompt that turns abstentions into confident errors shows up even when the mean barely
  moves. The Notes under each score say what went wrong.
- **The reasoning profile** (`reasoning_analysis: "best"`) describes the trace of the best repetition of each test.
  Compare it only between the conditions of the same model: a larger model thinks differently whatever the prompt.

## Configuring it

The providers and models in the config files are placeholders: set your own before running.

- **Candidates** (`candidates.json`): keep the grid shape. Each model appears once with no `system_prompt_file` and
  once per condition, with a `role` naming the condition. `vision_4_graph` needs a model that accepts images; one
  that does not scores -1 (not measured) on it.
- **Judges** (`judge_config.json`). Every score comes from an `assert`, so no test judge is ever called.
  - `similarity_judge` provides the embeddings for the `similarity()` helper in `simpleqa_1` and for the reasoning
    analysis. The 0.90 threshold in `simpleqa_1` was tuned on the placeholder model; re-tune it if you change it.
  - `reasoning_judge` scores the traces. The placeholder is a local `gemma4:12b`, with `max_units_per_call: 40` and
    `context_size: 65536`. [Writing Judges](../../docs/writing-judges.md) explains the choice.
  - `verdict_judge` writes the report.
- **API keys** for the remote providers you choose go in `secrets.json`.
- **Context window.** Reasoning models think at length on `bbeh_time_arith_1` and `vision_4_graph`. On Ollama the
  default window cuts the reasoning off before the answer arrives: raise it for the server (for example
  `OLLAMA_CONTEXT_LENGTH=32768`) or with a Modelfile `num_ctx`.
- **Timeout.** `max_response_timeout_seconds` is 450. Raise it for a slower machine or a larger model, since a
  timed-out generation scores 1.

## Running it

```powershell
prompttestenv run Examples/SystemPromptEffect --output-mode html
```

**Generated code is executed.** The two HumanEval tests run the Python function the model returned on your computer,
with your permissions and no isolation. Use a virtual machine or a container with models you do not trust, or delete
those two tests.

A run makes 200 generations (4 candidates, 10 tests, 5 repetitions). Then the reasoning judge reads up to 40 traces,
one per candidate and test, in windows of 40 sentences. With a local reasoning judge that phase usually takes longer
than the generations. Finally the verdict judge makes three calls, one per group plus the final verdict. Running it
creates `progress.jsonl` and `Report/` in this folder.

## Adding your own condition

1. Put your prompt in `system_prompts/`, for example `system_prompts/formal.txt`.
2. Add one candidate per model with `"system_prompt_file": "formal.txt"` and `"role": "formal"`, named like the
   others (`G4:e2-formal`, `G4:12-formal`).
3. Run again: only the new candidates' responses are generated. The report gets a third frontier, and the verdict
   prompts already treat any number of conditions alike.

The text of a system prompt is not tracked, only its file name: if you edit a prompt after a run, give it a new name,
or the next run keeps the responses written under the old text.

## Licences

The benchmark items and `caveman.txt` are redistributed under their own licences, listed in
[ATTRIBUTIONS.md](ATTRIBUTIONS.md) with the licence texts in [LICENSES/](LICENSES/). `vision_4_graph` and
`tricks_key` are original items written for this project.
