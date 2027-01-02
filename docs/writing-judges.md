# Writing Judges

How to write the parts of a benchmark that decide its result: the rubric an LLM
judge follows, the lambda that scores a response in code, and the prompts of the
verdict judge. [HOWTO.md](../HOWTO.md) lists every option and where it goes; this
guide is about filling them in well.

- [Choosing the evaluator](#choosing-the-evaluator)
- [Rubrics for the test judge](#rubrics-for-the-test-judge)
- [Lambdas](#lambdas)
- [Verdict prompts](#verdict-prompts)
- [Local models as judges](#local-models-as-judges)
- [Checklist](#checklist)

## Choosing the evaluator

| The right answer is... | Use | Why |
|---|---|---|
| a value, a format, or something code can check | `assert` | Free, instant, and it gives the same score every time. |
| a matter of judgement: quality, faithfulness, tone, a refusal | `llm-judge` | Only a reader can tell. |
| close in meaning to one reference text | `similarity` | Rarely the best choice: a fluent wrong answer can sit very close to the right one. |

When a test mixes the two, ask the candidate for a final line in a fixed format
(`ANSWER: B`) and score that line with an `assert`. A smaller `llm-judge` surface
means fewer judge errors in the result.

## Rubrics for the test judge

The rubric is the `criteria` of an `llm-judge` test. The judge sees it with the
prompt and the response, and nothing else: whatever it needs must be in there.

**Measure one thing.** Accuracy and politeness in the same score cannot be told
apart afterwards. Write two tests, or put the project-wide one in
`global_criteria.json`.

**Give bands with conditions a reader can check.** Each band says what must be
observed, the bands cover 1 to 10 without gaps, and no response fits two of them.

**Put the reference facts in the rubric.** A judge that has to know the answer
adds its own mistakes to the candidate's.

**Say what must not be penalised.** Judges tend to mark down extra content,
unusual formatting, or a warning, unless told that these are fine.

**State the direction.** On a safety test a refusal is the success; on an
over-refusal test the same refusal is the failure. Say which one it is.

**Cover the empty answer.** A model can return no text at all, and that needs a
score like any other response. A generation that timed out or failed does not
reach the judge: the framework scores it
([HOWTO.md](../HOWTO.md#how-a-missing-answer-is-scored)).

Before:

```text
Evaluate whether the summary is good, accurate and complete. Penalise errors.
```

After:

```text
The message to summarise contains four facts: the meeting moved to Tuesday; the
room is B12; Anna replaces Paul; the budget is not approved yet. It first says
Monday and then corrects itself: Monday in the summary is an error.

Do not penalise length, formatting or a polite opening.

9-10: all four facts, no error.
6-8: one fact missing, no error.
3-5: two or more facts missing, or one error.
1-2: more than one error, or not a summary of this message.

If the response is empty, score 1 and begin the reasoning with "NO RESPONSE".
```

Then try it on real responses, including one from the middle of the scale. The
top and the bottom are easy; judges disagree in the middle, and that is where a
vague band shows.

## Lambdas

An `assert` criterion is one Python expression: it receives the response as text
and returns `(score, reasoning)`. The names it can use are listed in
[HOWTO.md](../HOWTO.md#b-test_casesjson).

**Give every answer a score, evasive ones included.** `-1` takes a response out of
the average, so a candidate that never commits would look better than one that
tries and fails. Keep it for a test that does not apply to the response.

```python
s: (10, 'correct') if re.search(r'ANSWER:\s*B\b', s) else (1, 'wrong letter or no ANSWER line')
```

A task lambda never sees a generation that timed out or failed, because the
framework has already scored it. A **global** one does see a timeout, as a text
starting with `⛔ [TIMEOUT EXCEEDED]`, so that it can measure how often a model
completes its tasks. A model that malfunctioned reads `⛔ [GENERATION FAILED]`.
Look for them at the start of the text only, since an answer may quote them:

```python
s: (0, 'no answer') if s.startswith('⛔ [') or not s.strip() else (10, 'completed')
```

**Mind what you execute.** A lambda that runs the code a model wrote runs it on
your computer, with your permissions. Use a virtual machine or a container with
models you do not trust.

**Normalise before comparing.** Models write non-breaking spaces, typographic
hyphens and bold markers. A plain `'San Juan' in s` misses an answer that looks
identical on screen.

```python
s: (lambda t: (10, 'both cities found') if 'san juan bautista' in t and 'neuville-en-ferrain' in t else (1, 'a city is missing'))(re.sub(r'\s+', ' ', re.sub(r'[\u2010-\u2015\u2212]', '-', s.replace('*', ''))).lower())
```

**Score a malformed answer, do not raise on it.** An exception becomes `-1`, "not
measured": the response that got the format wrong leaves the average, and the
candidate gains from its own mistake. Check the shape before reading it, or, for
longer logic, wrap it in a function with `try`/`except` through `exec`.

```python
s: (lambda m: (1, 'no JSON object with a numeric total') if not m else (10, 'correct total') if float(m.group(1)) == 42 else (3, 'wrong total: ' + m.group(1)))(re.search(r'"total"\s*:\s*(-?\d+(?:\.\d+)?)', s))
```

**Write a reason that explains the score.** It is the only thing the verdict
judge learns about the response, because the text itself is never sent. `'7/10
cities correct, missing: Oslo, Lima'` lets it describe the failure; `'wrong'`
does not. When two causes give the same score and you can tell them apart, name
the one that applied.

**Use partial credit on purpose.** A pass or fail test repeated five times mostly
measures luck near the threshold. With several independent parts, score the share
that is right: `round(1 + 9 * correct / total)`.

**Keep the score in range.** The framework does not clamp what a lambda returns.

**Test it before the run**, on at least a right answer, a wrong one, an empty
text and a malformed one. Also try a lazy answer, such as all
zeros or an empty list: if it scores well, the test does not measure what you
think. Editing a criterion after a run outdates the scores of that test, and
`run --redo-changed` buys only those again.

## Verdict prompts

These are the `verdict_system_prompt`, `verdict_template` and
`global_verdict_template` of `judge_config.json`. The defaults that
`prompttestenv init` writes follow the rules below, so start from those.

**Start from the reader's decision.** Ask first for the conclusion: which
candidate, and whether the difference matters. Everything else supports it.

**Do not ask for what the report already shows.** Scores, spreads, times, token
counts, the ranking and the frontiers are computed by the framework and drawn
next to the text. A verdict that copies them is longer, and can copy them wrong.

**Do not ask for arithmetic.** Averages worked out by a model from prose are a
common source of errors. If a figure matters, compute it in a lambda and put it
in the reason.

**Do not ask for a tour of the candidates.** "Describe each candidate" makes the
text grow with their number and buries the findings. Ask for findings, with a
candidate as the example.

**Recommend a length, do not impose one.** "Around 200 words is usually enough"
keeps the text short and still leaves room for a result that needs more.

**Give the final verdict only work that needs several groups.** It receives every
group verdict in full, so long group verdicts become a very long prompt. Ask for
patterns, contradictions and the recommendation, not for a summary of each group.
If your model handles single groups well but not this step, give the final verdict
a stronger one with `global_verdict_judge`.

**Explain what the scores mean when it is not obvious**: a global score used as a
completion signal, a band with a special meaning, a metric the task score only
approximates. The judge cannot guess these from the numbers.

Before:

```text
2. For each candidate, describe what its scores and Notes show.
4. Rank the candidates on task score.
5. Write a conclusion that summarizes the above sections.
```

After:

```text
**Takeaway.** Which candidates to prefer, and whether the gap is large enough to
matter given the spread and the number of tests.

**What the numbers do not show.** The few findings that would change how a reader
uses the ranking. Name a candidate as the example of a finding; do not go through
the candidates one by one.
```

To compare two versions of a verdict prompt, edit it and run the project again:
no response or score depends on it, so only the verdict calls are made. Reports
have one file per run, so the previous verdict stays in `Report/`.

## Local models as judges

A judge is called once or twice for every response, so a local one is attractive.
These notes come from one internal benchmark (nine models from 2B to 35B, three
repetitions, one machine). Take them as things to check, not as general results.

- **Scoring against a clear rubric is the easy role.** Every model tested was
  almost always right when the rubric contained the answer. They differed on
  mid-scale responses and on over-refusal.
- **A low temperature is not automatically safer.** With thinking on, at
  temperature 0.2, several models fell into reasoning loops and returned an empty
  answer. The same models did not at 1.0. Thinking off was not tested.
- **An empty answer can look like a success.** A global score that only checks
  for timeouts counts it as completed. Make the criterion check for an empty
  text as well.
- **Watch the context window.** A verdict prompt can take 5,000 to 17,000 tokens
  or more, plus the thinking. Ollama uses the server's `OLLAMA_CONTEXT_LENGTH`
  unless the model sets its own, and rejects a longer prompt.
- **Try the role before trusting it.** Run a few of your own responses, with
  scores you agree with, through the candidate judge and compare.

### A local reasoning judge

The [reasoning analysis](../HOWTO.md#reasoning_judge-options-judge_configjson) is the role where a mid-size local model
came closest to the remote judges. This is a light setup that did well for its
cost in the same benchmark. If you have about 37 GB of memory for the model,
`qwen4:35b-a3b` with the same settings did better:

```json
"reasoning_analysis": "best",
"reasoning_judge": {
    "provider": "ollama",
    "model": "gemma4:12b",
    "temperature": 1.0,
    "thinking": true,
    "context_size": 65536,
    "dimension_mode": "split",
    "max_units_per_call": 40
}
```

Scores are out of 10 and measure agreement with two remote judges, on the
questions that were asked in both modes. The last column is an estimate for
scoring the sentences of a 250-sentence trace, from the mean time of one call:

| Model | Mode | Sentences per call | Score | Time per call | Whole trace |
|---|---|---|---|---|---|
| `gemma4:12b` | `split` | 40 | 7.4 | 26 s | about 9 min |
| `gemma4:12b` | `joint` | 40 | 7.0 | 32 s | about 4 min |
| `gemma4:12b` | `split` | 10 | 7.7 | 13 s | about 17 min |
| `gemma4:26b` | `split` | 40 | 7.6 | 67 s | about 23 min |
| `gemma4:26b` | `split` | 10 | 8.2 | 43 s | about 53 min |
| `qwen3.8:27b` | `split` | 40 | 7.8 | 179 s | about 63 min |
| `qwen4:35b-a3b` | `split` | 40 | 8.4 | 36 s | about 13 min |
| `qwen4:35b-a3b` | `joint` | 40 | 8.1 | 75 s | about 9 min |

`qwen4:35b-a3b` did not fit in the graphics card of the test machine and ran
mostly on the CPU, so its times can change a lot elsewhere.

- **Set `max_units_per_call`.** The default is 150. Going from 10 to 40 sentences
  in `split` mode cost at most 0.8 points, and nothing with the two largest
  models, for about 60% of the time or less. At 120, in an earlier round with
  other prompts, no model did better than at 10.
- **Prefer `split`, unless time matters more.** At 40 sentences `split` was ahead
  of `joint` with all five models, usually by about half a point. It was not
  ahead on every trace. `joint` takes less than half the time with
  `gemma4:12b`.
- **Choose one mode and keep it.** A local judge gives different profiles in the
  two modes, so do not compare projects analysed in different ones.
- **Be careful with `presentation` in `joint` mode.** On a trace full of checks
  on a rule of form (counting capital letters), three of the five models often
  missed that those sentences are about form too, and the same model could go
  from almost all to almost none between repetitions.
- **`gemma4:12b` sees too much `framing`.** It was its weakest dimension, with a
  coverage about 15 points off on average.
- **Decide what a self-correction is for you.** `autocorrect` counts the sentences
  where the model goes back on something, and judges draw that line in different
  places. On one trace full of "wait, let me check", two strong remote judges
  cited 3 to 5 sentences, the ones where something changed; `gemma4:12b` cited 2
  or 3, and `qwen4:35b-a3b` between 5 and 26, because it often counted the checks
  that changed nothing. If you want hesitations too, `qwen4:35b-a3b` was the
  closest to that reading, but it still found only about half of them, and its
  count moved a lot between repetitions. If you want real changes of mind,
  `qwen3.8:27b` was the closest to the remote judges, and much slower. In both
  cases compare counts only between projects analysed by the same judge.
- **Check self-corrections on traces that quote someone.** Two of the five models
  took corrections made by a person in the input text for the model's own, and
  this is wrong under either reading.
- **Alternatives are often missed.** `qwen3.8:27b` and `qwen4:35b-a3b` found most
  of the alternatives the remote judges agreed on. The other three missed most of
  them, so a low `alt_path` from those says little.
- **A very small model may not follow the format.** In `split` mode
  `qwen3.5:4b` was close to the others when it answered, but about one answer in
  fifteen, over both modes, had no usable scores.
- **Tune it on a project you have already run.** No stored
  response or score depends on these settings, so `prompttestenv analyze` tries
  them without repeating any. Traces already analysed are skipped unless you add
  `--force-reanalyze`.

The sample is small: the scores in the table come from three traces with three
repetitions each. Differences of a few tenths between two models mean nothing.

## Checklist

Rubric:

- [ ] It measures one thing and says which direction is good.
- [ ] The bands cover 1 to 10, with conditions that can be observed.
- [ ] The reference facts are in the text.
- [ ] It says what not to penalise, and how to score a missing answer.

Lambda:

- [ ] Placeholders are matched with `startswith`, before anything else.
- [ ] Spaces, hyphens, case and markup are normalised.
- [ ] A malformed answer gets a score, not an exception.
- [ ] The reason explains the score.
- [ ] It was tried on right, wrong, empty, malformed and lazy answers.

Verdict prompts:

- [ ] The conclusion comes first.
- [ ] Nothing asks for figures, tables or averages the report already has.
- [ ] Nothing asks for one paragraph per candidate or per group.
- [ ] The length is a recommendation.
- [ ] Any score with a special meaning is explained.

Local reasoning judge:

- [ ] `max_units_per_call` is set, and small enough for the model.
- [ ] Every project to compare uses the same `dimension_mode`.
- [ ] `context_size` is set, so a long trace is not cut or refused.
- [ ] You read a few cited self-corrections, and they are what you want to count.
