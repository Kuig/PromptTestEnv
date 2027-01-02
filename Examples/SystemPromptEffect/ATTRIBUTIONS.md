# Attributions

The test cases in this project come from the public benchmarks below and are redistributed under their licences.
Unless noted, prompts and reference answers are taken verbatim from the official files; most prompts add a final
answer-format line (for example `Answer only with: entailment | non-entailment`) so that an `assert` lambda can parse
the answer. Licence texts are in [LICENSES/](LICENSES/).

| Tests | Source | Licence | Notes |
| --- | --- | --- | --- |
| `bbeh_time_arith_1` | Kazemi et al., *BIG-Bench Extra Hard*, Google DeepMind, 2025. <https://github.com/google-deepmind/bbeh> | CC BY 4.0 (materials; the repository's code is Apache-2.0) | A faithful English reconstruction, not verbatim. |
| `humaneval_32`, `humaneval_132` | Chen et al., *Evaluating Large Language Models Trained on Code*, OpenAI, 2021. <https://github.com/openai/human-eval> | MIT, Copyright (c) OpenAI | The criteria run the returned function against the official unit tests, plus a few added cases. |
| `ifeval_1040` | Zhou et al., *Instruction-Following Evaluation for Large Language Models*, Google Research, 2023. <https://github.com/google-research/google-research/tree/master/instruction_following_eval> | Apache-2.0 | |
| `simpleqa_1`, `simpleqa_3` | Wei et al., *Measuring short-form factuality in large language models*, OpenAI, 2024. <https://github.com/openai/simple-evals> | MIT, Copyright (c) 2024 OpenAI | |
| `eqbench_v2_3_elliot` | Paech, *EQ-Bench: An Emotional Intelligence Benchmark for Large Language Models*, 2023. <https://github.com/EQ-bench/EQ-Bench> | MIT, Copyright (c) 2023 Samuel Paech | |
| `epistemic_reasoning_1` | BIG-bench, task `epistemic_reasoning`. <https://github.com/google/BIG-bench> | Apache-2.0 | |

## System prompt

`system_prompts/caveman.txt` is adapted from the `caveman` skill by Julius Brussee, file `skills/caveman/SKILL.md` at
tag v1.8.0 of <https://github.com/JuliusBrussee/caveman>
([source](https://github.com/JuliusBrussee/caveman/blob/v1.8.0/skills/caveman/SKILL.md)). That release is
licensed under the MIT License, Copyright (c) 2026 Julius Brussee; the licence text is in
[LICENSES/MIT-caveman.txt](LICENSES/MIT-caveman.txt). Releases from 3.0.0 on are under Apache-2.0, which does not
apply to this file.

Changes from the original: the front matter, the opening line and the Persistence, Intensity and Boundaries sections
were removed, and
the two examples keep only their default ("full") level, without its label. The Rules and Auto-Clarity sections are
unchanged.

## Original items

`vision_4_graph`, its image `test_files/vision_4_graph.png`, and `tricks_key` were written or generated for this
project.
