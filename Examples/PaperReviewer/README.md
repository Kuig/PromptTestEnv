# PaperReviewer

A project that uses PromptTestEnv as a review pipeline rather than a benchmark. The candidates are not models to be
compared but a panel of seven reviewers, each with its own focus: two write a complete review, five each cover one
aspect (framing, writing, state of the art, core reasoning, validation). For every paper, the verdict judge acts as
the editor and merges their reports into one consolidated review, then writes an index of all the papers reviewed.
`HOWTO.md` > Hacking the Framework explains the idea behind it.

It ships with two published, openly licensed papers from different fields. Both journals publish the article's peer
review, so the reviews this project writes can be compared with the real ones (links in
[ATTRIBUTIONS.md](ATTRIBUTIONS.md)).

| Test (= group) | Paper | Field |
| --- | --- | --- |
| `TimbreTransfer` | Huang et al., *Musical timbre style transfer with diffusion model*, PeerJ Computer Science, 2024 | Computer science, audio |
| `SpeechMusicNetworks` | te Rietmolen et al., *Speech and music recruit frequency-specific distributed and overlapping cortical networks*, eLife, 2024 | Cognitive neuroscience |

## How it works

1. **Reviewers.** Each candidate gets the paper as a PDF attachment and the same one-line prompt, and its persona
   from `system_prompts/`. The personas name no field of study: each reviewer works out the paper's field from the
   paper itself. Every review ends with two lines in a fixed form, judged only on that reviewer's aspects:

   ```text
   RECOMMENDATION: <reject | weak reject | borderline | weak accept | accept>
   ACTION REQUIRED: <none | minor revision | major revision>
   ```

2. **Test judge.** It does not grade the review: it copies it into its `reasoning` field without greetings or filler,
   and maps the recommendation to a fixed task score (reject 2, weak reject 4, borderline 5, weak accept 7, accept 9).
   This step matters more than it looks, because the verdict judge sees each reviewer's `reasoning`, not the original
   response: the cleaned copy is how a review reaches the editor.
3. **Verdict judge, once per paper.** `group_verdicts` is on and every test case has a group of its own, so each call
   sees one paper's seven reviews and writes a consolidated review with a fixed layout: title, summary, strengths,
   weaknesses (major and minor), questions to the authors, and the same two closing lines for the whole paper.
4. **Verdict judge, once more.** The global verdict writes an index: each paper's title, a one-sentence summary, its
   final recommendation and action required, and a table from the strongest recommendation to the weakest.

The global score is off (`global_criteria.json` has `mode: "none"`), and `group_clusters.json` keeps the efficiency
frontiers out of the verdict payload (`include_in_verdict`) and switches off the computed score tables and the overall
ranking (`include_score_tables`): time and token costs say nothing about a paper, and the reviewers are not competing.
The HTML report still draws the frontier plots, and they can be ignored.

## Configuring it

The providers and models in the config files are placeholders: set your own before running. Mixing model families
across the reviewers is worth it, since reviewers built on different models share fewer blind spots.

- **Candidates** (`candidates.json`): every reviewer needs a model that accepts PDF attachments. A model that does
  not skips the paper for that reviewer. The two complete reviewers share `1_overall.txt` on purpose: two
  independent full reviews let the editor tell a real problem from one model's fixation.
- **Judges** (`judge_config.json`):
  - `test_judge` must return JSON, so it cannot be an `anthropic` model yet. A small, cheap model is enough: it only
    copies the review and reads off the recommendation;
  - `verdict_judge` writes the consolidated reviews and the index, and is where a stronger model pays off;
  - no similarity or reasoning judge is called.
- **Timeout.** `max_response_timeout_seconds` is 480, since a thinking model reading a long PDF can take minutes. A
  reviewer that runs out of time scores 1, which is not a recommendation: the editor is told to treat its review as
  missing. Redo it with `prompttestenv run Examples/PaperReviewer --retry-errors`.
- **API keys** for the remote providers you choose go in `secrets.json`.

## Adding a paper

1. Put the PDF in `test_files/`.
2. Add a test case to `test_cases.json`, copying an existing one: give it a new `id`, set `group` to the same value
   and point `file` at the PDF. Keep `prompt` and `criteria` as they are: the prompt does not name the paper, whose
   title the reviewers read from the PDF.

To review papers of your own rather than these two, replace both test cases. The run sends every paper to every
reviewer's provider, so do not add a paper you are not allowed to share with them, such as a manuscript under
confidential review.

## Reading the results

- **One run is one opinion, not a measurement.** With one repetition and the providers' default temperature, the
  recommendations move from run to run: two runs of the same configuration can disagree by a whole step. Run the
  project several times and compare, if the decision matters.
- **Do not raise `repetitions` to get stability.** With more than one repetition, the verdict receives each
  reviewer's highest-scoring repetition, which here means its most favourable review: the consolidated review would
  lean towards acceptance.
- **The published versions are already revised.** The PDFs are the final articles, while most of the published
  reviews were written about earlier versions of the manuscript, so some of the issues they raise are already fixed in
  the text the reviewers read here.

## Running it

```powershell
prompttestenv run Examples/PaperReviewer --output-mode html
```

A run makes 14 generations (7 reviewers, 2 papers, one repetition), 14 test-judge calls and 3 verdict calls, one per
paper plus the index. Running it creates `progress.jsonl` and `Report/` in this folder. `--output-mode md` writes the
consolidated reviews and the index alone, without the rest of the report.

## Licences

The two papers are unmodified copies redistributed under CC BY 4.0, listed in [ATTRIBUTIONS.md](ATTRIBUTIONS.md) with
the licence text in [LICENSES/](LICENSES/). The reviewer personas and the prompts are original to this project.
