# Workflow 2 — Categorizing & Renaming Gebrauchsliteratur

Automated categorization and renaming of the historical German texts under
`dta_corpus/Gebrauchsliteratur/<author>/` using the FAU inference API
(`fau-llm-api.py`) with a German-Wikipedia genre lookup for extra context.

## Goal

For every author sub-folder under `dta_corpus/Gebrauchsliteratur/`:

1. Generate the single most appropriate **one-word German category** for each
   distinct work (based on its first 500 characters), keeping a globally
   consistent category set (merge near-duplicates to the more generic term).
2. **Prepend** the category to each text file's name (`<category>_<original>.txt`).
3. **Rename the author sub-folder** to `<folder_category>_<author>`, where
   `folder_category` is the most frequent category among that folder's files.

## Heuristics

- Each author folder holds one author → texts share the same genre.
- Filenames follow `author_title[NN]_YYYY.txt`. Files that share the same
  `author_title` key (ignoring trailing part numbers and the year) belong to the
  same work, so the LLM is called **once per unique `author_title` group**; the
  resulting category is applied to every file in that group.

## Tools & configuration

- **LLM**: all calls go through `FauLlmApi.chat_completions_api(...)` in
  `fau-llm-api.py`. A single module-level `MODEL` variable controls the model
  (default `mistralai/Mistral-Medium-3.5-128B`).
- **Web lookup**: German Wikipedia HTTP API (`urllib`, no browser / no Playwright)
  to fetch the author's literary genre/Gattung for the relevant century. Failures
  degrade gracefully (empty context).
- **Logging**: Python `logging` with a console handler and a rotating file
  handler under `logs/`. Per-file progress lines:
  `[i/total] <author>/<filename> -> <category>`. `--verbose` enables DEBUG.

## Pipeline (per representative file of each group)

1. Read first 500 chars.
2. **LLM call 1** (structured Pydantic): extract `full_author_name`, `year`,
   `title_context`.
3. **Wikipedia genre lookup**: query German Wikipedia for the author + century;
   return a short genre summary (or empty on miss).
4. **LLM call 2** (system = German historic expert): produce ONE lowercase
   German word category. User prompt = 500 chars + extracted metadata + scraped
   genre + the list of already-used categories.
5. **Consistency merge**: if the new category is semantically close to an
   existing one, keep the more generic word; if an existing category is renamed,
   retroactively update all already-mapped files.

## Phases

- **classify** — build `{relative_path -> category}` for all groups, consulting
  the growing category set and merging duplicates. Checkpoints to
  `category_mapping_partial.json`; final result to `category_mapping.json` plus a
  human-readable `category_summary.txt`.
- **rename**
  - **Files**: prepend `<category>_` to each file (in place).
  - **Folders**: rename each author folder to `<folder_category>_<author>`
    (most frequent category; tie broken by an LLM "pick the more generic" call).
  - Writes `rename_log.json` (files) and `folder_rename_log.json` (folders), plus
    a `rollback_rename.py` that reverses **folders first, then files**.

## CLI

```
python data-processing/categorize_gebrauchsliteratur.py \
    --dir dta_corpus/Gebrauchsliteratur \
    --model mistralai/Mistral-Medium-3.5-128B \
    --phase all            # classify | rename | all
    [--dry-run] [--resume] [--chars 500] [--limit N] [--verbose]
```

## Artifacts (written inside `--dir`)

| File | Purpose |
| --- | --- |
| `category_mapping_partial.json` | checkpoint during classification |
| `category_mapping.json` | final relative-path → category map |
| `category_summary.txt` | category → file counts summary |
| `rename_log.json` | new file name → old file name |
| `folder_rename_log.json` | new folder name → old folder name |
| `rollback_rename.py` | reverts all renames (folders then files) |

## Verification

1. `--phase classify --dry-run --limit 5` — inspect categories + log output.
2. Confirm one LLM call per `author_title` group (e.g. `campe_theophron01/02` → one).
3. Confirm Wikipedia lookup logs a hit/miss gracefully.
4. `--phase rename --dry-run` — verify file and folder renames.
5. Run `rollback_rename.py` to confirm full reversibility.
