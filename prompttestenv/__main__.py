"""PromptTestEnv — CLI entry point.

Usage examples:
    prompttestenv init Projects/MyBenchmark
    prompttestenv run Projects/MyBenchmark --output-mode html
    prompttestenv run Projects/MyBenchmark --force-restart
    prompttestenv run Projects/MyBenchmark --retry-errors
    prompttestenv run Projects/MyBenchmark --retry-scores
    prompttestenv run Projects/MyBenchmark --redo-changed
    prompttestenv analyze Projects/MyBenchmark
    prompttestenv render Projects/MyBenchmark --output-mode json
    prompttestenv show Projects/MyBenchmark
    prompttestenv edit Projects/MyBenchmark --patch patch.json
    prompttestenv models
    prompttestenv models ollama
    prompttestenv mcp
    prompttestenv gui
    prompttestenv editor
"""

from __future__ import annotations

import argparse
import io
import subprocess
import sys
from pathlib import Path

# UTF-8 console setup is handled once by prompttestenv/__init__.py, which
# always runs first when this module is imported as part of the package.
#
# There is deliberately no sys.path manipulation here. This module is only ever
# reached as prompttestenv.__main__, so the package is importable by
# construction; inserting its own directory at the front of sys.path only
# published modules with names as generic as config, api, models and logger to
# every dependency imported afterwards, streamlit and the provider SDKs
# included.
from unified_ai_client import silence_sdks

from prompttestenv.api import configure_ai_logging
from prompttestenv.fingerprints import ON_CHANGE_KEEP, ON_CHANGE_REDO, ON_CHANGE_STOP
from prompttestenv.models import OUTPUT_MODES


def _report(result: str) -> None:
    """Print what an entry point returned, and exit with 1 unless it succeeded."""
    import prompttestenv.logger as logger
    from prompttestenv.runner import status_of
    if status_of(result) == "success":
        logger.log_info(result)
        return
    logger.log_error(result)
    sys.exit(1)


def cmd_init(args: argparse.Namespace) -> None:
    """Handle the ``init`` subcommand."""
    from prompttestenv.config import init_project
    import prompttestenv.logger as logger
    init_project(args.project_dir)
    logger.log_success(f"Initialized project at: {args.project_dir}")
    logger.log_warning("Edit candidates.json, judge_config.json and test_cases.json before running.")


def cmd_run(args: argparse.Namespace) -> None:
    """Handle the ``run`` subcommand."""
    from prompttestenv.runner import run_project
    if args.force_restart and (args.retry_errors or args.retry_scores):
        # Not an argparse group, since the two do combine with the options
        # --force-restart excludes.
        args.usage_error(
            "--force-restart discards the log that --retry-errors and --retry-scores repair: "
            "use one of them"
        )
    _report(run_project(
        args.project_dir, args.output_mode, args.force_restart, args.retry_errors,
        args.on_change, args.verdict, args.retry_scores,
    ))


def cmd_analyze(args: argparse.Namespace) -> None:
    """Handle the ``analyze`` subcommand."""
    from prompttestenv.runner import analyze_project
    _report(analyze_project(args.project_dir, args.force_reanalyze))


def cmd_render(args: argparse.Namespace) -> None:
    """Handle the ``render`` subcommand."""
    from prompttestenv.runner import render_from_progress
    _report(render_from_progress(args.project_dir, args.output_mode, args.verdict))


def cmd_show(args: argparse.Namespace) -> None:
    """Handle the ``show`` subcommand — print the project as JSON."""
    import json
    import prompttestenv.logger as logger
    from prompttestenv.projectedit import read_project
    # Anything logged goes to stderr: stdout carries the JSON and nothing else.
    logger.set_backend("mcp")
    project = read_project(args.project_dir)
    print(json.dumps(project, indent=2, ensure_ascii=False))
    if not project["exists"]:
        sys.exit(1)


def cmd_edit(args: argparse.Namespace) -> None:
    """Handle the ``edit`` subcommand — apply a patch to a project."""
    import prompttestenv.logger as logger
    from prompttestenv.projectedit import edit_project, parse_patch

    # utf-8-sig, since PowerShell may put a BOM in front of what it writes.
    try:
        if args.patch == "-":
            if isinstance(sys.stdin, io.TextIOWrapper):
                sys.stdin.reconfigure(encoding="utf-8-sig")
            source = sys.stdin.read()
        else:
            source = Path(args.patch).read_text(encoding="utf-8-sig")
        patch = parse_patch(source)
    except (OSError, ValueError) as exc:
        logger.log_error(f"Error: {exc}")
        sys.exit(1)

    result = edit_project(
        args.project_dir, patch, dry_run=args.dry_run
    )
    for message in result.warnings:
        logger.log_warning(message)
    if result.ok:
        logger.log_success(result.summary())
    else:
        for message in result.errors:
            logger.log_error(message)
        sys.exit(1)


def _flag(value) -> str:
    """A capability as shown by ``models``: None is unknown, not no."""
    return "?" if value is None else ("yes" if value else "no")


def cmd_models(args: argparse.Namespace) -> None:
    """Handle the ``models`` subcommand: list providers, or one provider's models."""
    import prompttestenv.logger as logger
    from prompttestenv.catalog import list_catalog

    catalog = list_catalog(args.provider, probe_local=not args.no_probe)
    if catalog["error"]:
        logger.log_error(f"Error: {catalog['error']}")
        sys.exit(1)
    if args.provider is None:
        for p in catalog["providers"]:
            extras = [label for label, on in (("embeddings", p["supports_embeddings"]),
                                              ("unload", p["supports_unload"])) if on]
            print(f"{p['name']:<10} {'local' if p['local'] else 'cloud':<6} "
                  f"files: {', '.join(p['file_types']) or '-':<30} {', '.join(extras)}")
        if args.no_probe:
            logger.log_info("Local servers were not probed, so they are not listed.")
        return
    if not catalog["models"]:
        logger.log_info(f"'{catalog['provider']}' lists no models.")
    for m in catalog["models"]:
        files = "?" if m["file_types"] is None else (", ".join(m["file_types"]) or "-")
        ctx = "?" if m["context_length"] is None else m["context_length"]
        print(f"{m['id']}  reasoning={_flag(m['reasoning'])} tools={_flag(m['tool_use'])} "
              f"embeddings={_flag(m['embeddings'])} context={ctx} files={files}")


def cmd_mcp(args: argparse.Namespace) -> None:
    """Handle the ``mcp`` subcommand — start the MCP server on stdio."""
    import prompttestenv.logger as logger

    # Before anything can log: stdio transport carries the JSON-RPC frames on
    # stdout, so every log line has to go to stderr instead.
    logger.set_backend("mcp")
    try:
        from mcp.server import MCPServer
    except ImportError as exc:
        logger.log_error(f"Error: version 2 of the 'mcp' library is needed ({exc}). "
                         'Run: pip install "mcp>=2"')
        sys.exit(1)
    from prompttestenv.mcp_tools import register_tools
    server = MCPServer("PromptTestEnv")
    register_tools(server)
    server.run()


def cmd_gui(args: argparse.Namespace) -> None:
    """Handle the ``gui`` subcommand — launch the Streamlit web interface."""
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(Path(__file__).parent / "gui" / "app.py")])


def cmd_editor(args: argparse.Namespace) -> None:
    """Handle the ``editor`` subcommand — launch the Streamlit project editor."""
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(Path(__file__).parent / "gui" / "editor.py")])


def _add_verdict_option(parser: argparse.ArgumentParser) -> None:
    """Add ``--verdict`` / ``--no-verdict``, shared by ``run`` and ``render``."""
    parser.add_argument(
        "--verdict", action=argparse.BooleanOptionalAction, default=None,
        help="Report with the judge-written verdict, or with charts and tables alone "
             "and no verdict call (default: the project's write_verdict).",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="prompttestenv",
        description="PromptTestEnv — LLM prompt benchmarking tool.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_init = subparsers.add_parser("init", help="Initialize a new benchmark project.")
    p_init.add_argument("project_dir", help="Path to the project directory.")
    p_init.set_defaults(func=cmd_init)

    p_run = subparsers.add_parser("run", help="Run the benchmark on an existing project.")
    p_run.add_argument("project_dir", help="Path to the project directory.")
    p_run.add_argument(
        "--output-mode",
        choices=OUTPUT_MODES,
        default="html",
        help="Report format (default: html).",
    )
    _add_verdict_option(p_run)
    p_run.add_argument(
        "--retry-errors",
        action="store_true",
        help="Resume as usual, but also redo the steps whose stored result is a "
             "timeout or judge-failure placeholder.",
    )
    p_run.add_argument(
        "--retry-scores",
        action="store_true",
        help="Resume as usual, but also judge again the responses whose judge failed. "
             "Generates nothing that is already stored, timeouts included.",
    )
    # What to do with stored results the project no longer matches. Without one
    # of these the run stops and lists them.
    p_run_changed = p_run.add_mutually_exclusive_group()
    p_run_changed.add_argument(
        "--force-restart",
        action="store_true",
        help="Ignore previous progress.jsonl and restart from scratch.",
    )
    p_run_changed.add_argument(
        "--redo-changed",
        dest="on_change", action="store_const", const=ON_CHANGE_REDO,
        help="Redo only the stored responses and scores whose settings changed.",
    )
    p_run_changed.add_argument(
        "--keep-changed",
        dest="on_change", action="store_const", const=ON_CHANGE_KEEP,
        help="Keep those responses and scores as valid, now and in later runs.",
    )
    p_run.set_defaults(func=cmd_run, on_change=ON_CHANGE_STOP, usage_error=p_run.error)

    p_analyze = subparsers.add_parser(
        "analyze",
        help="Run only the reasoning analysis on an existing progress.jsonl.",
    )
    p_analyze.add_argument("project_dir", help="Path to the project directory.")
    p_analyze.add_argument(
        "--force-reanalyze",
        action="store_true",
        help="Recompute reasoning analyses that already exist.",
    )
    p_analyze.set_defaults(func=cmd_analyze)

    p_render = subparsers.add_parser(
        "render",
        help="Regenerate reports from an existing progress.jsonl without re-running.",
    )
    p_render.add_argument("project_dir", help="Path to the project directory.")
    p_render.add_argument(
        "--output-mode",
        choices=OUTPUT_MODES,
        default="html",
        help="Report format (default: html).",
    )
    _add_verdict_option(p_render)
    p_render.set_defaults(func=cmd_render)

    p_show = subparsers.add_parser(
        "show",
        help="Print a project's configuration as JSON, with its validation findings.",
    )
    p_show.add_argument("project_dir", help="Path to the project directory.")
    p_show.set_defaults(func=cmd_show)

    p_edit = subparsers.add_parser(
        "edit",
        help="Apply a JSON patch to a project's configuration.",
    )
    p_edit.add_argument("project_dir", help="Path to the project directory.")
    p_edit.add_argument(
        "--patch",
        required=True,
        metavar="FILE",
        help="Patch document to apply. Use '-' to read it from stdin.",
    )
    p_edit.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would change, stored results included, without writing anything.",
    )
    p_edit.set_defaults(func=cmd_edit)

    p_models = subparsers.add_parser(
        "models",
        help="List the usable providers, or the models one of them offers.",
    )
    p_models.add_argument(
        "provider", nargs="?", default=None,
        help="Provider to list the models of. Omit to list the providers.",
    )
    p_models.add_argument(
        "--no-probe",
        action="store_true",
        help="Do not ask the local servers whether they are running (they are then left out).",
    )
    p_models.set_defaults(func=cmd_models)

    p_mcp = subparsers.add_parser("mcp", help="Start the MCP server on stdio.")
    p_mcp.set_defaults(func=cmd_mcp)

    p_gui = subparsers.add_parser("gui", help="Launch Streamlit web interface.")
    p_gui.set_defaults(func=cmd_gui)

    p_editor = subparsers.add_parser(
        "editor", help="Launch the Streamlit project editor (create/modify projects)."
    )
    p_editor.set_defaults(func=cmd_editor)

    return parser


def main() -> None:
    """Main entry point for the PromptTestEnv CLI."""
    silence_sdks()
    configure_ai_logging()
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
