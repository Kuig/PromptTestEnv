# QuickComparison

The smallest useful benchmark: two system prompts, the same model, three tests, and a report made of plots and tables
only. Start here if you want to compare two prompts in a few minutes, and copy the folder as a base for your own.

The task is sorting support tickets into `billing`, `technical` or `other`. `system_prompts/plain.txt` just asks for
that; `system_prompts/strict.txt` also asks for the bare label, in lowercase. Each test checks the answer with a
one-line `assert`: 10 for the bare label, 5 for the right label with something around it, 1 for anything else.

What keeps it small:

- `judge_config.json` has two keys: `repetitions`, and `write_verdict: false`, which leaves the verdict out of the
  report. Every other setting keeps its default.
- Scores come from `assert` and the global score is off (`global_criteria.json` has `mode: "none"`), so **no judge is
  ever called**: the only calls are the candidates' own.

## Running it

The provider and the model in `candidates.json` are placeholders: set your own first. Any chat model will do.

```powershell
prompttestenv run Examples/QuickComparison
```

A run makes 18 generations (2 candidates, 3 tests, 3 repetitions) of a few tokens each. Most of the time goes into the
default pauses between calls, which keep free-tier rate limits happy: set `repetition_delay_seconds` and
`evaluation_delay_seconds` to `0` in `judge_config.json` to drop them. Running it creates `progress.jsonl` and
`Report/` in this folder.

## Growing it

- Add a candidate or a test and run again: only the new responses are bought.
- Edit a candidate's settings and the next run stops, lists what no longer matches, and lets you redo or keep it. The
  text of a system prompt is not tracked: give an edited prompt a new file name.
- `prompttestenv run Examples/QuickComparison --verdict` adds the comparison written by an LLM, once `judge_config.json`
  has a `verdict_judge`. `prompttestenv init` writes a complete one to copy from.
