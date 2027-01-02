from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mcp.server import MCPServer


def register_tools(mcp: "MCPServer") -> None:
    """Register all PromptTestEnv MCP tools with the given server.

    Args:
        mcp: The MCP server instance.
    """

    @mcp.tool()
    def prompttest_init_project(project_dir: str) -> str:
        """Initialize a new prompt testing project directory.

        Args:
            project_dir: Path to the project directory to initialize.

        Returns:
            Confirmation message.
        """
        try:
            from prompttestenv.config import init_project
            init_project(project_dir)
            return f"Project '{project_dir}' has been successfully initialized."
        except Exception as exc:
            return f"Error: {exc}"

    @mcp.tool()
    def prompttest_list_models(provider: str = "", probe_local: bool = True) -> str:
        """List the AI providers usable right now, or the models one offers.

        Use it to pick valid `provider` and `model` values before writing them
        into a project with prompttest_edit_project. Providers are listed only
        when usable: a cloud one needs its API key, a local one its server.

        Args:
            provider: Provider to list the models of (e.g. "ollama"). Empty
                lists the providers instead.
            probe_local: Whether to ask the local servers if they are running.
                False skips the network and leaves them out.

        Returns:
            A JSON object. Model capabilities are null where the provider does
            not report them, which means unknown, never unsupported. A failure
            is in its "error" field.
        """
        import json
        from prompttestenv.catalog import list_catalog
        return json.dumps(
            list_catalog(provider or None, probe_local=probe_local),
            indent=2, ensure_ascii=False,
        )

    @mcp.tool()
    def prompttest_read_project(project_dir: str) -> str:
        """Read a benchmark project's whole configuration, as JSON.

        Returns the four config files exactly as they sit on disk, unknown keys
        included, which is what a patch for prompttest_edit_project has to be
        written against, plus `group_clusters` (the optional
        group_clusters.json, `{}` when absent). System prompts come back with their text; attachments
        come back as names and sizes only, since one can be a large binary.

        Also reports `errors` and `warnings` from the same validation the editor
        runs, and `impact`: how many responses and scores already in
        progress.jsonl no longer match the config on disk
        (`outdated_responses`, `outdated_scores`, `verdict_outdated`), how many
        responses are still to be generated (`new_responses`), and a readable
        `message`. It is null when the project was never run.

        Args:
            project_dir: Path to the project directory.

        Returns:
            A JSON object, or an error description.
        """
        try:
            import json
            from prompttestenv.projectedit import read_project
            return json.dumps(read_project(project_dir), indent=2, ensure_ascii=False)
        except Exception as exc:
            return f"Error: {exc}"

    @mcp.tool()
    def prompttest_edit_project(
        project_dir: str,
        patch: dict,
        dry_run: bool = False,
    ) -> str:
        """Create or modify a benchmark project's configuration, without writing files.

        Send only what changes. Candidates are matched by `name` and test cases
        by `id`: a matching entry is merged into, a new one is appended, and
        everything the patch does not mention is left byte for byte alone. Run
        prompttest_init_project first; this tool edits an existing directory.

        Patch keys, all optional:

            {
              "candidates":      [{"name": "Baseline", "temperature": 0.9}],
              "test_cases":      [{"id": "t1", "prompt": "...", "criteria": "..."}],
              "judge_config":    {"repetitions": 3,
                                  "test_judge": {"model": "gemini-3-flash"}},
              "global_criteria": {"mode": "none"},
              "group_clusters":  {"defaults": {"x_axis": "time"},
                                  "clusters": [{"name": "Reasoning",
                                                "groups": ["GPQA", "AIME"]}]},
              "system_prompts":  {"terse.txt": "Be terse."},
              "test_files":      {"notes.md": "text content"},
              "delete": {"candidates": ["Old"], "test_cases": ["t9"],
                         "group_clusters": ["Reasoning"],
                         "system_prompts": ["old.txt"], "test_files": ["old.csv"]},
              "order":  {"candidates": ["Baseline", "Challenger"]}
            }

        In `judge_config`, the optional block `global_verdict_judge` (provider,
        model, temperature, disable_safety, thinking) gives the final verdict a
        model of its own when `group_verdicts` is on; null removes it.

        `group_clusters` edits the optional group_clusters.json, which configures
        the report's efficiency frontiers and score tables: clusters are matched by `name`, and a
        null value removes an option so it is inherited again.

        An unknown key is an error, not a no-op, so a typo is never silent.
        Attachments must be text here; a binary one has to be placed in
        test_files/ directly.

        IMPORTANT: editing never deletes stored results, but it can outdate
        them, and redoing them costs LLM calls. Read `impact` (use dry_run to
        see it before writing): when `outdated_responses` or `outdated_scores`
        is not 0, the next prompttest_run_project stops until you choose its
        on_change. Additions outdate nothing. The one change no run notices is
        to the content of an existing file in system_prompts/ or test_files/:
        old and new responses would be mixed, so give the new version a new name.

        Args:
            project_dir: Path to an existing project directory.
            patch: The patch document described above.
            dry_run: Report what would change, `impact` included, and write
                nothing.

        Returns:
            A JSON object with `ok`, `written`, `deleted`, `errors`, `warnings`
            and `impact` (as in prompttest_read_project).
        """
        try:
            import json
            from prompttestenv.projectedit import edit_project
            result = edit_project(project_dir, patch, dry_run=dry_run)
            return json.dumps(result.to_dict(), indent=2, ensure_ascii=False)
        except Exception as exc:
            return f"Error: {exc}"

    @mcp.tool()
    def prompttest_run_project(
        project_dir: str,
        output_mode: str = "html",
        force_restart: bool = False,
        retry_errors: bool = False,
        on_change: str = "stop",
        verdict: bool | None = None,
        retry_scores: bool = False,
    ) -> str:
        """Run a prompt testing benchmark project.

        Resumable: results already in the project's progress.jsonl are reused,
        and only what is missing (a new candidate, test or repetition, or an
        interrupted run's remainder) is bought.

        Args:
            project_dir: Path to the project directory.
            output_mode: Report format, one of:
                'html' — full human-readable report under Report/: verdict,
                    per-test-case scores, best and worst responses and
                    reasoning traces.
                'md' — the verdict text alone, as a compact readable summary.
                    Nothing is lost by choosing it: every detail stays in
                    progress.jsonl and a later render can rebuild the HTML
                    without any LLM call. Prefer this when you need to read the
                    outcome yourself without filling your context.
                'json' — the same content as 'html' in machine-readable form,
                    plus the per-repetition raw values the page reduces to
                    mean/std. Described by report.schema.json. Prefer this when
                    a program, not a person, consumes the result.
                'winner_only' — writes no file; returns one line naming the
                    highest average task score. Cheapest: skips the verdict LLM
                    call entirely.
            force_restart: If True, ignores previous progress and restarts from scratch.
            retry_errors: If True, resumes as usual but also redoes the steps
                whose stored result is a failure placeholder rather than a real
                model answer: a '[TIMEOUT EXCEEDED]' response, or a -1 score
                whose reasoning is a framework error. Use this to repair a run
                that finished with some cells failed, instead of paying for
                every response again with force_restart. A deliberate -1 from
                an assert lambda is never retried.
            on_change: What to do when settings behind stored results have
                changed (a candidate's temperature, a test's criteria, a judge):
                'stop' runs nothing and returns the list of what changed, with
                how many responses and scores each change touches; 'redo'
                redoes only those; 'keep' declares them still valid, for this
                and later runs. Leave it at 'stop' and show the user the list
                before choosing: 'redo' costs calls, 'keep' mixes results from
                different settings.
            verdict: False writes the 'html' or 'json' report with its charts
                and tables but no verdict, and calls no verdict judge ('md' is
                the verdict alone, so it refuses). A later call with True buys
                only the verdict. Unset follows the project's `write_verdict`.
            retry_scores: If True, judges again only the responses whose judge
                failed. Cheaper than retry_errors, which also generates again
                every response that timed out or failed.

        Returns:
            A status string, never the raw report content or a bare path: a
            confirmation naming the report file (e.g. `Full process complete.
            HTML Report: <path>`), or `Error: ...` on failure.
        """
        try:
            from prompttestenv.runner import run_project
            return run_project(
                project_dir, output_mode, force_restart, retry_errors, on_change, verdict,
                retry_scores,
            )
        except Exception as exc:
            return f"Error: {exc}"

    @mcp.tool()
    def prompttest_analyze_reasoning(project_dir: str, force_reanalyze: bool = False) -> str:
        """Analyze the reasoning traces stored in a project's progress log.

        Makes no generation or judging calls: it reads the thinking traces the
        benchmark already recorded, so it is safe and cheap to re-run. Which
        traces is judge_config.json's reasoning_analysis: "best", "worst",
        "best+worst" or "all" ("none" is refused).

        Args:
            project_dir: Path to the project directory.
            force_reanalyze: If True, recompute analyses that already exist.

        Returns:
            Summary of how many traces were analyzed, or an error description.
        """
        try:
            from prompttestenv.runner import analyze_project
            return analyze_project(project_dir, force_reanalyze)
        except Exception as exc:
            return f"Error: {exc}"

    @mcp.tool()
    def prompttest_get_results(
        project_dir: str, output_mode: str = "html", verdict: bool | None = None,
    ) -> str:
        """Regenerate and return the benchmark report from an existing progress.jsonl.

        Makes no LLM call of any kind, so re-rendering the same run in another
        format is free.

        Args:
            project_dir: Path to the project directory.
            output_mode: Report format, one of:
                'html' — full human-readable report under Report/: verdict,
                    per-test-case scores, best and worst responses and
                    reasoning traces.
                'md' — the verdict text alone, as a compact readable summary.
                    Nothing is lost by choosing it: every detail stays in
                    progress.jsonl and a later render can rebuild the HTML
                    without any LLM call. Prefer this when you need to read the
                    outcome yourself without filling your context.
                'json' — the same content as 'html' in machine-readable form,
                    plus the per-repetition raw values the page reduces to
                    mean/std. Described by report.schema.json. Prefer this when
                    a program, not a person, consumes the result.
                'winner_only' — writes no file; returns one line naming the
                    highest average task score. Cheapest: skips the verdict LLM
                    call entirely.
            verdict: False leaves the verdict out of 'html' or 'json', which
                also renders a log that has none, an interrupted run included.
                Unset follows the project's `write_verdict`.

        Returns:
            A one-line status string, never the raw report content: a
            confirmation naming the report file (same shape as
            prompttest_run_project's), `Error: ...` on failure, or `Partial
            progress: ...` when a verdict is wanted and the log holds none.
        """
        try:
            from prompttestenv.runner import render_from_progress
            return render_from_progress(project_dir, output_mode, verdict)
        except Exception as exc:
            return f"Error: {exc}"
