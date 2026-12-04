"""Command line entry point."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .pipeline import DEFAULT_DATA_DIR, ask, ingest, list_sources


def _common(parser: argparse.ArgumentParser, *, include_models: bool = True) -> None:
    configured_data_dir = os.environ.get("CASEFILES_DATA_DIR")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(configured_data_dir) if configured_data_dir else None,
        help="Override the inferred index directory",
    )
    if include_models:
        parser.add_argument(
            "--ollama-url",
            default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
            help="Ollama API base URL",
        )
        parser.add_argument(
            "--embedding-model", default=os.environ.get("CASEFILES_EMBED_MODEL", "embeddinggemma"),
            help="Ollama embedding model",
        )


def _resolved_data_dir(args: argparse.Namespace) -> Path:
    """Resolve an explicit index path or infer it beside the source PDFs."""
    if args.data_dir is not None:
        return args.data_dir
    return args.source_dir.expanduser().resolve() / DEFAULT_DATA_DIR


def main() -> None:
    """Parse command-line arguments and dispatch to the requested operation."""
    parser = argparse.ArgumentParser(
        prog="casefiles", description="Local search over PDF case files"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    ingest_parser = commands.add_parser("ingest", help="Index PDFs from a directory")
    ingest_parser.add_argument("source_dir", type=Path, help="Directory containing source PDFs")
    ingest_parser.add_argument(
        "--verify-hashes", action="store_true",
        help="Hash every PDF, including files whose timestamp and size are unchanged",
    )
    _common(ingest_parser)

    list_parser = commands.add_parser("list", help="List case files tracked by the index")
    list_parser.add_argument("source_dir", type=Path, help="Directory containing the source PDFs")
    _common(list_parser, include_models=False)

    ask_parser = commands.add_parser("ask", help="Ask one question about indexed PDFs")
    ask_parser.add_argument("source_dir", type=Path, help="Directory containing the source PDFs")
    ask_parser.add_argument("question", help="Question to answer")
    ask_parser.add_argument(
        "--chat-model", default=os.environ.get("CASEFILES_CHAT_MODEL", "gemma3:4b")
    )
    ask_parser.add_argument("--limit", type=int, default=8, help="Maximum retrieved passages")
    _common(ask_parser)

    chat_parser = commands.add_parser(
        "chat", help="Ask multiple questions in an interactive session"
    )
    chat_parser.add_argument("source_dir", type=Path, help="Directory containing the source PDFs")
    chat_parser.add_argument(
        "--chat-model", default=os.environ.get("CASEFILES_CHAT_MODEL", "gemma3:4b")
    )
    chat_parser.add_argument("--limit", type=int, default=8, help="Maximum retrieved passages")
    _common(chat_parser)

    args = parser.parse_args()
    try:
        if args.command == "ingest":
            data_dir = _resolved_data_dir(args)
            summary = ingest(
                args.source_dir,
                data_dir,
                args.embedding_model,
                args.ollama_url,
                args.verify_hashes,
            )
            print(
                f"Done: processed {summary['scanned']}/{summary['scanned']}; "
                f"0 remaining. "
                f"Indexed {summary['indexed']}, unchanged {summary['skipped']}, "
                f"no searchable text {summary['no_text']}, errors {summary['failed']}."
            )
            if summary["failed"] or summary["no_text"]:
                raise SystemExit(1)
            return
        if args.command == "list":
            print(list_sources(_resolved_data_dir(args)))
            return
        if args.command == "ask":
            print(ask(
                args.question, _resolved_data_dir(args), args.embedding_model, args.chat_model,
                args.ollama_url, args.limit,
            ))
            return
        print("Ask questions about your indexed PDFs. Type 'exit' or Ctrl-D to quit.")
        while True:
            try:
                question = input("\nYou> ").strip()
            except EOFError:
                print()
                return
            if question.lower() in {"exit", "quit"}:
                return
            if not question:
                continue
            print("\nAssistant> ")
            print(ask(
                question, _resolved_data_dir(args), args.embedding_model, args.chat_model,
                args.ollama_url, args.limit,
            ))
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
