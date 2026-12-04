# Case-file search

A local command-line tool for indexing PDF case files and asking questions with citations back to the source filename and page. PDFs are processed with Docling, embeddings and answers are generated through Ollama, and vectors are stored in a local Chroma database. A SQLite FTS index complements vector retrieval for exact names and legal terms.

This code was generated with OpenAI Codex, powered by GPT-6.

## Setup

Requires `uv` and a running Ollama installation. Install `uv` using the [official instructions](https://docs.astral.sh/uv/getting-started/installation/). The project pins Python 3.12 in `.python-version`; `uv` installs it if needed and creates the project environment.

```sh
uv python install 3.12
uv sync
ollama pull embeddinggemma
ollama pull gemma3:4b
```

To include Pylint for optional static checks, sync with the `lint` extra:

```sh
uv sync --extra lint
uv run pylint casefiles
```

On first use, Docling may download its layout/OCR models and the chunker may download tokenizer assets. These are then used locally. Scanned-page OCR is included so those pages can be searched; OCR can misread text, so inspect the extracted Markdown and verify answers against the PDF. The index and extracted text are stored in a `casefile-data/` directory inside the source folder, alongside the PDFs, so the whole folder can be moved together.

## Index PDFs

Put your PDFs in a source directory, for example `~/Documents/case-files`, then run:

```sh
uv run casefiles ingest ~/Documents/case-files
```

By default this creates `~/Documents/case-files/casefile-data/` alongside the PDFs.

If you have an older index in the repository-level `.casefiles-data/`, it is left untouched. Re-ingest the source folder once to build the new co-located index; the source PDFs are the input of record.

Or point at a directory on the external drive:

```sh
uv run casefiles ingest /Volumes/Archive/case-files
```

For each processed PDF, the tool keeps reviewable Markdown and Docling JSON artifacts under `casefile-data/extracted/`. The database and citations store PDF paths relative to the source directory, not absolute machine-specific paths. Each PDF is tracked by relative path, modification time, size, and SHA-256. An unchanged timestamp and size skip hashing; if the timestamp or size changes, the file is hashed and reprocessed only when its content hash differs. PDFs removed from a non-empty source directory are removed from the index and their extracted artifacts are deleted on the next ingest. An empty source directory is a no-op, so it leaves the existing index intact. Renaming or moving a PDF within the source directory is treated as removing the old path and adding a new source.

Run `ingest` again after adding files or when you want to check for updates. The CLI reports the PDF count, per-file progress and remaining count, extraction/chunking/embedding/indexing steps, and final indexed/unchanged/no-text/error totals. Routine dependency warnings during Docling conversion are hidden; errors remain visible. If Docling produces no searchable text for a PDF, the CLI names the file, saves its extraction artifacts for review, and exits with a failure status. The source directory must be available while ingesting. An empty source directory is treated as a no-op and leaves the existing index intact.

If files may have been replaced while preserving their timestamp and size, run `uv run casefiles ingest ~/Documents/case-files --verify-hashes`. This hashes every PDF and reprocesses existing entries only when their SHA-256 changed.

## Ask questions

Ask one question:

```sh
uv run casefiles ask ~/Documents/case-files "What permissions do the donor agreements give us for redistributing their materials?"
```

Start an interactive session:

```sh
uv run casefiles chat ~/Documents/case-files
```

Corpus inventory questions such as “list the case files loaded” are answered directly from the index manifest, so the list is complete rather than based on retrieved passages. You can also list them explicitly:

```sh
uv run casefiles list ~/Documents/case-files
```

Questions that name a filename prefix, such as “report on each file prefixed with UA,” filter case-insensitively by each PDF's basename and produce a separate cited report for each matching file. Each report uses up to six retrieved passages, so it may not cover every clause in a long agreement.

Grouping questions such as “group the case files based on types of restrictions donors required” trigger a corpus-wide analysis. The same workflow works for other topics, for example “group the case files by event type” or “group the files by geographic region.” The tool searches each file separately, asks the local model to extract information relevant to the requested topic with exact supporting quotes, verifies those quotes against the retrieved text, then organizes the findings to answer the question. It uses up to five retrieved passages per file, not every page. A compact in-place progress bar tracks file analysis without printing each filename. Files without verified relevant information in the retrieved passages are listed separately; the passages may not cover the whole file. This takes longer than a regular question because it analyzes files one at a time.

Answers are grounded in retrieved passages and cite the source PDF's relative path and page number. Each command takes the source directory as its first positional path and infers the co-located `casefile-data/` index. `--data-dir` remains available to override that location. Confirm important contractual conclusions against the cited PDF, including definitions, exceptions, and amendments.

## Models and storage

Defaults are `embeddinggemma` for embeddings and `gemma3:4b` for answers. Override them with flags or environment variables:

```sh
uv run casefiles ask ~/Documents/case-files "Who may publish the images?" --embedding-model embeddinggemma --chat-model gemma3:4b
```

Environment variables: `CASEFILES_DATA_DIR`, `CASEFILES_EMBED_MODEL`, `CASEFILES_CHAT_MODEL`, and `OLLAMA_HOST`.

The default data directory is `casefile-data/` inside the indexed source directory. Back it up or move it with the PDFs to preserve the extracted artifacts and index. Recreate the index with the same embedding model used to build it; changing embedding models requires re-ingestion.
