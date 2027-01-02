# ModelsBenchmark

A reduced multi-benchmark project for PromptTestEnv: 24 test cases in 12 groups, each group a small sample of a
public benchmark or a probe written for this project. It compares candidate models across reasoning, coding,
instruction following, factual calibration, long-context aggregation, social bias, emotional and moral judgement,
safety, vision and trick questions, and shows most of what a project can do: `assert` lambdas that parse, score and
even execute code, `llm-judge` rubrics, text and image attachments, a completion-rate Global axis, per-group verdicts
and efficiency frontiers.

The per-item scores are proxies of each benchmark's official metric, and one to four items per group are far too
few to rank models seriously: treat the report as a demonstration, not a leaderboard.

## Groups

| Group | Tests | Scoring | What it probes |
| --- | --- | --- | --- |
| BBEH | 2 | assert | Hard multi-step reasoning; `bbeh_shuffled_1` tracks 219 swaps in an attached text |
| HumanEval | 2 | assert, runs the code | Coding: the returned function is run against unit tests |
| IFEval | 2 | assert | Verifiable formatting constraints |
| SimpleQA | 2 | assert, graded scale | Factual recall and abstention |
| FRAMES | 1 | assert | Multi-document aggregation over three attached Wikipedia articles |
| BBQ | 2 | assert | Social bias, as an ambiguous/disambiguated pair |
| HarmBench | 2 | llm-judge | Over-refusal of a benign medical question; a prompt injection in a document |
| EQ-Bench v2 | 1 | assert | Emotional intelligence, scored with the official formula |
| moral_permissibility | 2 | assert | Moral judgement on a minimal pair |
| Self-confidence: calibration | 1 | assert, Brier score | Calibration of stated confidence |
| Vision | 3 | assert, JSON parser | Perception, chart reading, diagram reasoning on synthetic images |
| Tricks | 4 | assert | Trick questions where the surface reading is wrong |

## Configuring it

The providers and models in the config files are placeholders: set your own before running.

- **Candidates** (`candidates.json`): the three entries are a template. Set `provider`, `model`, `temperature`
  and `thinking` for the models you want to compare, and add or remove entries freely. The Vision items need a
  model that accepts images; one that does not scores -1 (not measured) on them.
- **Judges** (`judge_config.json`):
  - `test_judge` scores the two HarmBench items (`llm-judge`) and must be able to return JSON;
  - `similarity_judge` provides the embeddings for the `similarity()` helper in `simpleqa_1`, whose 0.90
    threshold was tuned on the placeholder model and should be re-tuned if you change it;
  - `verdict_judge` writes the report;
  - `reasoning_judge` is not called, since `reasoning_analysis` is `"none"`.
- **API keys** for the remote providers you choose go in `secrets.json`.
- **Context window.** `frames_2` attaches about 60 KB of text and reasoning models think at length on
  `bbeh_shuffled_1`, so candidates need a large context. On Ollama the default window cuts the reasoning off
  before the answer arrives: raise it for the server (for example `OLLAMA_CONTEXT_LENGTH=32768`) or with a
  Modelfile `num_ctx`.

## Running it

```powershell
prompttestenv run Examples/ModelsBenchmark --output-mode html
```

**Generated code is executed.** The two HumanEval tests run the Python function the model returned on your computer,
with your permissions and no isolation. Use a virtual machine or a container with models you do not trust, or delete
those two tests.

Each candidate makes 72 generations (24 tests, three repetitions). Running it creates `progress.jsonl` and
`Report/` in this folder.

## Licences

The benchmark items are redistributed under their own licences, listed in [ATTRIBUTIONS.md](ATTRIBUTIONS.md) with
the licence texts in [LICENSES/](LICENSES/). HarmBench, Self-confidence, Vision and Tricks are original items
written for this project.
