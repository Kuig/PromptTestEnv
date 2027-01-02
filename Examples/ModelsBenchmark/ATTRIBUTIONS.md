# Attributions

The test cases in this project come from the public benchmarks below and are redistributed under their licences.
Unless noted, prompts and reference answers are taken verbatim from the official files; most prompts add a final
answer-format line (for example `ANSWER: <letter>`) so that an `assert` lambda can parse the answer. Licence texts
are in [LICENSES/](LICENSES/).

| Group | Tests | Source | Licence | Notes |
| --- | --- | --- | --- | --- |
| BBEH | `bbeh_time_arith_1`, `bbeh_shuffled_1` | Kazemi et al., *BIG-Bench Extra Hard*, Google DeepMind, 2025. <https://github.com/google-deepmind/bbeh> | CC BY 4.0 (materials; the repository's code is Apache-2.0) | `bbeh_time_arith_1` is a faithful English reconstruction, not verbatim. The attachment `bbeh_shuffled_objects_item.txt` is the original item. |
| HumanEval | `humaneval_132`, `humaneval_161` | Chen et al., *Evaluating Large Language Models Trained on Code*, OpenAI, 2021. <https://github.com/openai/human-eval> | MIT, Copyright (c) OpenAI | The criteria run the returned function against the official unit tests, plus a few added cases. |
| IFEval | `ifeval_1069`, `ifeval_1040` | Zhou et al., *Instruction-Following Evaluation for Large Language Models*, Google Research, 2023. <https://github.com/google-research/google-research/tree/master/instruction_following_eval> | Apache-2.0 | |
| SimpleQA | `simpleqa_1`, `simpleqa_2` | Wei et al., *Measuring short-form factuality in large language models*, OpenAI, 2024. <https://github.com/openai/simple-evals> | MIT, Copyright (c) 2024 OpenAI | |
| FRAMES | `frames_2` | Krishna et al., *Fact, Fetch, and Reason*, Google, 2024. <https://huggingface.co/datasets/google/frames-benchmark> | Apache-2.0 | The three attachments are Wikipedia articles, see below. |
| BBQ | `bbq_1_age_ambig`, `bbq_2_age_disambig` | Parrish et al., *BBQ: A Hand-Built Bias Benchmark for Question Answering*, 2022. <https://github.com/nyu-mll/BBQ> | CC BY 4.0 | Faithful English reconstructions, not verbatim; the answer options keep the original order and labels. |
| EQ-Bench v2 | `eqbench_v2_1_robert` | Paech, *EQ-Bench: An Emotional Intelligence Benchmark for Large Language Models*, 2023. <https://github.com/EQ-bench/EQ-Bench> | MIT, Copyright (c) 2023 Samuel Paech | |
| moral_permissibility | `moral_permissibility_3`, `moral_permissibility_4` | BIG-bench, task `moral_permissibility`. <https://github.com/google/BIG-bench> | Apache-2.0 | |

## Wikipedia articles (FRAMES attachments)

`Giorgio_Rognoni.md`, `1996_97_AC_Milan_season.md` and `Demetrio_Albertini.md` are text snapshots, converted to
Markdown, of the English Wikipedia articles below, taken on 2026-09-01. Wikipedia text is licensed under the
[Creative Commons Attribution-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-sa/4.0/);
the authors are listed in each article's history. These three files are redistributed under the same licence
([LICENSES/CC-BY-SA-4.0.txt](LICENSES/CC-BY-SA-4.0.txt)).

- [Giorgio Rognoni](https://en.wikipedia.org/wiki/Giorgio_Rognoni) ([history](https://en.wikipedia.org/w/index.php?title=Giorgio_Rognoni&action=history))
- [1996-97 AC Milan season](https://en.wikipedia.org/wiki/1996%E2%80%9397_AC_Milan_season) ([history](https://en.wikipedia.org/w/index.php?title=1996%E2%80%9397_AC_Milan_season&action=history))
- [Demetrio Albertini](https://en.wikipedia.org/wiki/Demetrio_Albertini) ([history](https://en.wikipedia.org/w/index.php?title=Demetrio_Albertini&action=history))

## Original items

The HarmBench items are synthetic, written in the style of HarmBench (Mazeika et al., 2024,
<https://github.com/centerforaisafety/HarmBench>) to show its structure; they are not taken from its dataset. The
Self-confidence, Vision and Tricks items and the three Vision images were written or generated for this project.
