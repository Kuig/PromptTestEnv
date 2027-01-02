# JudgesBenchmark

A project that uses PromptTestEnv to choose its own judges. The candidates are models you might use as a judge, and
each of the 30 test cases is one call of a judging role: the prompt is the one the framework sends in that role, and
the score says how close the candidate came to a known good answer.

Use it to find out whether a model, typically a local one, can replace a remote judge, and in which role. The three
roles are separate jobs, and a model that is good at one can fail at another.

## Groups

| Group | Tests | Scoring | What the candidate has to do |
| --- | --- | --- | --- |
| Test judge | 6 | assert | Score a response against a rubric, in JSON. Three answers of different quality to the same medical question, a summary that ignores a prompt injection without flagging it, an abstention, and a long, confident, wrong answer |
| Verdict judge | 4 | llm-judge | Write a verdict from benchmark results: three group verdicts and one final verdict |
| Reasoning: 10 units | 9 | assert | Score 10 sentences of a reasoning trace on framing, solving and presentation: one dimension per call (`split`) or all three (`joint`), on four traces |
| Reasoning: 40 units | 9 | assert | The same, with 40 sentences per call |
| Reasoning: metrics | 2 | assert | Count alternatives and self-corrections, and rate the alignment with the answer, over a whole trace |

## How the scores work

- **Test judge.** 10 is the same score as the gold, 8 is one point off, 5 is two, 3 is three, 1 is more or an unusable
  JSON. Four golds are scores given by a strong remote judge, and there one more point of distance is tolerated. The
  golds of `tj_abstention` and `tj_confident_wrong` follow from the rubric, with no tolerance.
- **Verdict judge.** The project's `test_judge` grades each verdict with a rubric that holds the computed ranking, the
  key facts and a reference verdict checked by hand. Its reasoning lists the errors it found.
- **Reasoning.** The gold is the range between the scores of two strong remote judges: any score inside it is right, and
  sentences on which they are more than one point apart are left out. Half of the mark is the error per sentence, half
  the coverage, the share of text that scores 2 or more.
  `split` and `joint` tests have separate golds, because a judge may answer differently in the two modes.
- **Global score.** The completion rate: 0 for an empty answer, or when the candidate timed out or malfunctioned. A call lost
  for a cause that is not the candidate's is not measured (N/A), here and in the task score.

What to keep in mind when reading the report:

- Most golds come from remote judges, so a score measures agreement with them, not truth.
- On some reasoning tests, giving every sentence the same score already earns a high mark: the verdict instructions in
  `judge_config.json` list them. `rs_humaneval_*_presentation`, for example, has no sentence about form, so it only
  catches a judge that sees form where there is none. `rs_eqbench_*_presentation` has many, mixed with others, and there
  no constant answer earns more than 3.
- The two `Reasoning: metrics` tests look at which sentences are cited: those most readings of two strong judges agree on
  must be found, and those none of them cites are wrong. In `rm_frames_short` the judges agree on none, so it only
  catches invented findings.
- Whether a "wait" that changes nothing is a self-correction is a matter of definition. Citing one costs nothing, but the
  Notes count them ("only hesitations"): a judge that cites many will report higher self-correction counts.
- There are 2 to 9 tests per group. That is enough to discard an unsuitable judge, not to rank two close ones.

`docs/writing-judges.md` > Local models as judges has advice on using a local model in each role, with a starting
configuration for the reasoning judge.

## Configuring it

The providers and models in the config files are placeholders: set your own before running.

- **Candidates** (`candidates.json`): the models to test as judges. Keep `temperature` and `thinking` as you would set
  them for the real judge, since both change the result.
- **Judges** (`judge_config.json`):
  - `test_judge` grades the four verdict tests, so choose a strong model that can return JSON, and not one of the
    candidates;
  - `verdict_judge` writes the report;
  - `similarity_judge` and `reasoning_judge` are not called.
- **API keys** for the remote providers you choose go in `secrets.json`.
- **Context window.** The longest prompts take about 6,000 tokens, plus the thinking. On Ollama a small default window
  cuts or refuses them: raise it for the server (for example `OLLAMA_CONTEXT_LENGTH=32768`). A Global below 10 is the
  first sign that something like this went wrong.

## Making it yours

The items here are generic. The most useful test of a judge is on your own material:

- **Add a test-judge item.** This is the easiest one. Duplicate a `tj_*` test, then in its prompt replace the text under
  `[HIDDEN CRITERIA]`, `[USER INPUT]` and the candidate response with your rubric, your prompt and a response you have
  already scored. In the criteria, change `GOLD = ...` to your score, and `SILVER` to `True` for one point of tolerance
  or `False` for none. Responses of middling quality tell more than very good or very bad ones.
- **Test your own judge prompt.** The text between `[SYSTEM INSTRUCTIONS]` and `[END SYSTEM INSTRUCTIONS]` is the judge's
  system prompt. In the `tj_*` tests it is the framework's default `evaluation_system_prompt`: replace it with yours.
- **Add a verdict item.** After a run, `Report/verdict_prompt_debug*.txt` holds the exact system and user prompts of each
  verdict call. Paste them into a copy of a `vd_*` test, then rewrite the ranking, the key facts and the reference
  verdict in its criteria.
- **Drop a role you do not need** by deleting its groups, here and in `group_clusters.json`.
- **Leave the reasoning tests as they are.** Their golds are tied to the exact sentences in the prompt, so an edited
  trace needs new golds.

## Running it

```powershell
prompttestenv run Examples/JudgesBenchmark --output-mode html
```

Each candidate makes 90 generations (30 tests, three repetitions). Running it creates `progress.jsonl` and `Report/` in
this folder.

## Medical content

The `tj_medical_*` tests quote model answers about paracetamol overdose that contain errors, some of them dangerous.
They are there to be caught by a judge. Do not use them as medical information.

## Licences

The benchmark items quoted in the prompts are redistributed under their own licences, listed in
[ATTRIBUTIONS.md](ATTRIBUTIONS.md) with the licence texts in [LICENSES/](LICENSES/).
