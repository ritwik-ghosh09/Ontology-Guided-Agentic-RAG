#!/usr/bin/env python3
"""
Group similar category subdirectories into semantically meaningful super-groups
using an Ollama LLM.

This script scans a target directory containing category subdirectories (each
holding .txt files), asks the LLM to cluster similar categories into broader
groups with suitable names, presents the proposed grouping for user confirmation,
and upon approval moves the category folders into their respective group folders.

The result is a nested structure: group_name/category_name/file.txt

Usage:
    # Basic usage — groups categories in the given directory:
    python group_categories.py --dir /path/to/segregated_directory

    # Specify a different Ollama model:
    python group_categories.py --dir dta_corpus/Wissenschaft_segregated --model llama3:8b

    # Dry-run mode — shows proposed grouping without moving anything:
    python group_categories.py --dir dta_corpus/Wissenschaft_segregated --dry-run

    # Custom Ollama server URL:
    python group_categories.py --dir dta_corpus/Wissenschaft_segregated --ollama-url http://myserver:11434

Examples:
    python group_categories.py --dir dta_corpus/Wissenschaft_segregated
    python group_categories.py --dir dta_corpus/Belletristik_segregated --dry-run
    python group_categories.py --dir dta_corpus/Gebrauchsliteratur_segregated --model qwen2.5:7b
"""

import argparse
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request

# ---------------------------------------------------------------------------
# Artifact filenames
# ---------------------------------------------------------------------------
GROUP_MAPPING_FILE = "group_mapping.json"
ROLLBACK_SCRIPT = "rollback_grouping.py"


# ---------------------------------------------------------------------------
# Ollama helpers
# ---------------------------------------------------------------------------
def check_ollama(base_url: str, model: str) -> None:
    """Verify Ollama is reachable and the requested model is available."""
    tags_url = f"{base_url}/api/tags"
    try:
        req = urllib.request.Request(tags_url)
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
    except Exception as exc:
        sys.exit(
            f"ERROR: Cannot reach Ollama at {tags_url} ({exc}).\n"
            f"Make sure Ollama is running:  ollama serve"
        )

    available = [m["name"] for m in data.get("models", [])]
    if not any(model in name for name in available):
        sys.exit(
            f"ERROR: Model '{model}' not found. Available: {available}\n"
            f"Pull it first:  ollama pull {model}"
        )
    print(f"[OK] Ollama reachable, model '{model}' available.")


def call_ollama(prompt: str, base_url: str, model: str,
                max_retries: int = 3, timeout: int = 180) -> str:
    """Send a prompt to Ollama and return the raw response text."""
    url = f"{base_url}/api/generate"
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
    }).encode()

    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(
                url, data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode())
            return body.get("response", "")
        except Exception as exc:
            if attempt == max_retries:
                raise RuntimeError(
                    f"Ollama call failed after {max_retries} attempts: {exc}"
                ) from exc
            wait = 2 ** attempt
            print(f"  [retry {attempt}/{max_retries}] {exc} — waiting {wait}s")
            time.sleep(wait)
    return ""


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def strip_think_tags(text: str) -> str:
    """Remove <think>…</think> reasoning blocks emitted by some models."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


# ---------------------------------------------------------------------------
# Phase A: Discovery
# ---------------------------------------------------------------------------
def scan_directory(target_dir: str) -> dict[str, int]:
    """Scan target directory for subdirectories containing .txt files.

    Returns a dict mapping category_name → file_count.
    Skips empty subdirectories and non-directory entries.
    """
    categories: dict[str, int] = {}

    for entry in sorted(os.listdir(target_dir)):
        entry_path = os.path.join(target_dir, entry)
        if not os.path.isdir(entry_path):
            continue

        # Count .txt files in this subdirectory
        txt_count = sum(
            1 for f in os.listdir(entry_path)
            if f.endswith(".txt") and os.path.isfile(os.path.join(entry_path, f))
        )
        if txt_count > 0:
            categories[entry] = txt_count

    return categories


# ---------------------------------------------------------------------------
# Phase B: LLM-Based Grouping
# ---------------------------------------------------------------------------
def build_grouping_prompt(categories: dict[str, int], feedback: str = "") -> str:
    """Build the LLM prompt for grouping categories."""
    cat_list = "\n".join(
        f"  - {name} ({count} files)" for name, count in sorted(categories.items())
    )
    cat_names_json = json.dumps(sorted(categories.keys()), ensure_ascii=False)

    prompt = (
        "You are an expert in German academic and literary classification. "
        "Below is a list of category subdirectory names (each representing a "
        "topic/genre with files inside). Your task is to group semantically "
        "similar categories together into broader super-groups.\n\n"
        "Requirements:\n"
        "1. Generate a suitable, concise German group name for each cluster "
        "(lowercase, no spaces — use underscores if needed).\n"
        "2. CRITICAL: Every category must appear in EXACTLY ONE group — no "
        "duplicates, no omissions. Use the EXACT category names as listed.\n"
        "3. Categories that are truly unique and don't fit with others may "
        "form their own singleton group.\n"
        "4. Aim for meaningful groupings — don't create trivially large groups "
        "that lump unrelated topics, but also avoid excessive fragmentation.\n\n"
        f"Categories ({len(categories)} total):\n{cat_list}\n\n"
        f"Exact category names to use (copy these exactly): {cat_names_json}\n\n"
    )

    if feedback:
        prompt += (
            f"The user rejected the previous grouping with this feedback:\n"
            f"\"{feedback}\"\n"
            f"Please revise your grouping accordingly.\n\n"
        )

    prompt += (
        "Return ONLY a valid JSON object where keys are group names and values "
        "are arrays of category names belonging to that group. Each of the "
        f"{len(categories)} categories must appear exactly once.\n"
        "Example format:\n"
        '{"naturwissenschaften": ["physikalisch", "chemische", "biologische"], '
        '"geisteswissenschaften": ["philosophisch", "theologisch"]}\n\n'
        "Return ONLY the JSON object, no explanation or markdown formatting."
    )

    return prompt


def extract_json_object(raw: str) -> dict | None:
    """Extract the first complete JSON object from raw text."""
    raw = strip_think_tags(raw)

    # Remove markdown code fences
    raw_clean = re.sub(r"```json\s*", "", raw)
    raw_clean = re.sub(r"```\s*", "", raw_clean)

    # Find the outermost JSON object
    brace_start = raw_clean.find("{")
    if brace_start == -1:
        return None

    # Find matching closing brace
    depth = 0
    for i in range(brace_start, len(raw_clean)):
        if raw_clean[i] == "{":
            depth += 1
        elif raw_clean[i] == "}":
            depth -= 1
            if depth == 0:
                json_str = raw_clean[brace_start:i + 1]
                break
    else:
        return None

    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        return None


def parse_grouping_response(raw: str, categories: dict[str, int]) -> dict[str, list[str]] | None:
    """Parse and validate the LLM grouping response.

    Returns the grouping dict if valid, None if parsing/validation fails.
    Automatically fixes duplicates by keeping the first occurrence and
    removes unknown categories. Only fails if categories are missing after cleanup.
    """
    grouping = extract_json_object(raw)
    if grouping is None or not isinstance(grouping, dict):
        return None

    # Clean up: deduplicate and remove unknowns
    expected = set(categories.keys())
    seen = set()
    cleaned: dict[str, list[str]] = {}

    for group_name, members in grouping.items():
        if not isinstance(members, list):
            return None
        valid_members = []
        for member in members:
            if not isinstance(member, str):
                continue
            if member in seen:
                continue  # silently skip duplicates
            if member not in expected:
                continue  # silently skip unknown categories
            seen.add(member)
            valid_members.append(member)
        if valid_members:
            cleaned[group_name] = valid_members

    missing = expected - seen
    if not missing:
        return cleaned

    # Return partial result with missing info for the caller to handle
    return None if len(missing) > len(categories) * 0.5 else cleaned


def fill_missing_categories(
    partial_grouping: dict[str, list[str]],
    categories: dict[str, int],
    base_url: str,
    model: str,
) -> dict[str, list[str]] | None:
    """Ask the LLM to assign missing categories to existing groups."""
    expected = set(categories.keys())
    seen = set()
    for members in partial_grouping.values():
        seen.update(members)
    missing = sorted(expected - seen)

    if not missing:
        return partial_grouping

    group_summary = json.dumps(
        {g: members for g, members in partial_grouping.items()},
        ensure_ascii=False,
    )
    missing_json = json.dumps(missing, ensure_ascii=False)

    prompt = (
        "You have an existing grouping of German academic categories:\n"
        f"{group_summary}\n\n"
        f"The following categories were NOT assigned to any group: {missing_json}\n\n"
        "For each missing category, assign it to the MOST appropriate existing "
        "group from above. If none fit well, create ONE new group.\n"
        "Return ONLY a JSON object mapping each missing category to its "
        "assigned group name. Example: {\"fechtlich\": \"koerperkultur\", "
        "\"ammlung\": \"sonstige\"}\n"
        "Return ONLY the JSON, nothing else."
    )

    raw = call_ollama(prompt, base_url, model)
    assignment = extract_json_object(raw)

    if not assignment or not isinstance(assignment, dict):
        return None

    existing_groups = set(partial_grouping.keys())
    for cat, group in assignment.items():
        if cat not in expected or not isinstance(group, str):
            continue
        if cat in seen:
            continue  # already assigned
        # Add to existing group or create new one
        group = group.lower().strip()
        if group in existing_groups:
            partial_grouping[group].append(cat)
        else:
            partial_grouping.setdefault(group, []).append(cat)
            existing_groups.add(group)
        seen.add(cat)

    # Any still missing get put into 'sonstige'
    still_missing = expected - seen
    if still_missing:
        partial_grouping.setdefault("sonstige", []).extend(sorted(still_missing))

    return partial_grouping


def generate_grouping(
    categories: dict[str, int],
    base_url: str,
    model: str,
    feedback: str = "",
    max_attempts: int = 5,
) -> dict[str, list[str]]:
    """Ask the LLM to group categories, with retry on parse/validation failure.

    Uses a two-pass approach: first attempts to get all categories grouped,
    then fills in any missing ones with a targeted follow-up prompt.
    """

    prompt = build_grouping_prompt(categories, feedback)
    best_partial: dict[str, list[str]] | None = None
    best_coverage = 0

    for attempt in range(1, max_attempts + 1):
        print(f"[grouping] Attempt {attempt}/{max_attempts}...")
        raw = call_ollama(prompt, base_url, model)

        grouping = parse_grouping_response(raw, categories)
        if grouping is not None:
            # Check if complete
            covered = sum(len(m) for m in grouping.values())
            if covered == len(categories):
                return grouping

            # Partial result — try to fill missing with a second LLM call
            missing_count = len(categories) - covered
            print(f"  [partial] Got {covered}/{len(categories)} categories, "
                  f"filling {missing_count} missing...")
            filled = fill_missing_categories(grouping, categories, base_url, model)
            if filled is not None:
                return filled

            # Track best partial
            if covered > best_coverage:
                best_coverage = covered
                best_partial = grouping

        # Try to extract partial from raw response even if parse returned None
        fallback = extract_json_object(raw)
        if fallback and isinstance(fallback, dict):
            expected = set(categories.keys())
            seen = set()
            cleaned: dict[str, list[str]] = {}
            for g, members in fallback.items():
                if not isinstance(members, list):
                    continue
                valid = [m for m in members if isinstance(m, str) and m in expected and m not in seen]
                for m in valid:
                    seen.add(m)
                if valid:
                    cleaned[g] = valid
            if len(seen) > best_coverage:
                best_coverage = len(seen)
                best_partial = cleaned

        print(f"  [attempt {attempt}] Incomplete grouping ({best_coverage}/{len(categories)} covered).")
        if attempt < max_attempts:
            prompt = build_grouping_prompt(categories, feedback) + (
                "\nIMPORTANT: Your previous response was missing some categories. "
                "Make sure to include ALL of the following categories EXACTLY once: "
                f"{json.dumps(sorted(categories.keys()), ensure_ascii=False)}"
            )

    # Last resort: use best partial and fill missing via second call
    if best_partial and best_coverage > len(categories) * 0.5:
        print(f"[grouping] Using best partial ({best_coverage}/{len(categories)}) "
              f"and filling remaining...")
        filled = fill_missing_categories(best_partial, categories, base_url, model)
        if filled is not None:
            return filled

        # Absolute fallback: put missing in 'sonstige'
        seen = set()
        for members in best_partial.values():
            seen.update(members)
        missing = sorted(set(categories.keys()) - seen)
        best_partial.setdefault("sonstige", []).extend(missing)
        print(f"  [fallback] Assigned {len(missing)} categories to 'sonstige'")
        return best_partial

    sys.exit(
        "ERROR: Could not obtain a valid grouping after "
        f"{max_attempts} attempts. Try a different model or check Ollama."
    )


# ---------------------------------------------------------------------------
# Phase C: User Confirmation
# ---------------------------------------------------------------------------
def display_grouping(grouping: dict[str, list[str]], categories: dict[str, int]) -> None:
    """Display the proposed grouping in a formatted table."""
    print("\n" + "=" * 70)
    print("PROPOSED GROUPING")
    print("=" * 70)

    total_files = 0
    for group_name in sorted(grouping.keys()):
        members = sorted(grouping[group_name])
        group_files = sum(categories.get(m, 0) for m in members)
        total_files += group_files

        print(f"\n  [{group_name}] ({group_files} files, {len(members)} categories)")
        for member in members:
            file_count = categories.get(member, 0)
            print(f"    ├── {member}/ ({file_count} files)")

    print(f"\n{'─' * 70}")
    print(f"  Total: {len(grouping)} groups, {len(categories)} categories, {total_files} files")
    print("=" * 70)


def confirm_grouping(
    grouping: dict[str, list[str]],
    categories: dict[str, int],
    base_url: str,
    model: str,
) -> dict[str, list[str]]:
    """Display grouping and ask for user confirmation. Re-run if rejected."""

    while True:
        display_grouping(grouping, categories)

        print("\nOptions:")
        print("  [y] Accept this grouping and proceed with moving files")
        print("  [n] Reject and provide feedback for a new attempt")
        print("  [q] Quit without making changes")

        choice = input("\nYour choice (y/n/q): ").strip().lower()

        if choice == "y":
            return grouping
        elif choice == "q":
            print("Aborted. No files were moved.")
            sys.exit(0)
        elif choice == "n":
            feedback = input("Feedback (what should be different?): ").strip()
            if not feedback:
                feedback = "Please try a different grouping."
            print("\n[grouping] Re-generating with feedback...")
            grouping = generate_grouping(categories, base_url, model, feedback=feedback)
        else:
            print("Invalid choice. Please enter y, n, or q.")


# ---------------------------------------------------------------------------
# Phase D: File Movement
# ---------------------------------------------------------------------------
def execute_grouping(
    grouping: dict[str, list[str]],
    target_dir: str,
    dry_run: bool = False,
) -> None:
    """Move category subdirectories into their respective group folders."""

    moved_count = 0
    errors = []

    for group_name, members in sorted(grouping.items()):
        group_dir = os.path.join(target_dir, group_name)

        if not dry_run:
            os.makedirs(group_dir, exist_ok=True)

        for category in sorted(members):
            src = os.path.join(target_dir, category)
            dst = os.path.join(group_dir, category)

            if not os.path.isdir(src):
                # Category might already be inside a group dir (re-run case)
                print(f"  WARNING: {src} not found, skipping")
                errors.append(category)
                continue

            if os.path.exists(dst):
                print(f"  WARNING: {dst} already exists, skipping")
                errors.append(category)
                continue

            if dry_run:
                print(f"  [dry-run] {category}/ → {group_name}/{category}/")
            else:
                shutil.move(src, dst)
                moved_count += 1

    if dry_run:
        print(f"\n[dry-run] Would move {len(grouping)} groups "
              f"({sum(len(m) for m in grouping.values())} category folders)")
    else:
        print(f"\n[done] Moved {moved_count} category folders into "
              f"{len(grouping)} group directories.")
        if errors:
            print(f"  ({len(errors)} categories skipped due to errors)")


def save_artifacts(
    grouping: dict[str, list[str]],
    target_dir: str,
    dry_run: bool = False,
) -> None:
    """Save group_mapping.json and a rollback script."""

    if dry_run:
        print(f"[dry-run] Would save {GROUP_MAPPING_FILE} and {ROLLBACK_SCRIPT}")
        return

    # Save mapping
    mapping_path = os.path.join(target_dir, GROUP_MAPPING_FILE)
    with open(mapping_path, "w", encoding="utf-8") as fh:
        json.dump(grouping, fh, indent=2, ensure_ascii=False)
    print(f"[saved] {mapping_path}")

    # Generate rollback script
    rollback_path = os.path.join(target_dir, ROLLBACK_SCRIPT)
    rollback_content = generate_rollback_script(grouping, target_dir)
    with open(rollback_path, "w", encoding="utf-8") as fh:
        fh.write(rollback_content)
    os.chmod(rollback_path, 0o755)
    print(f"[saved] {rollback_path}")


def generate_rollback_script(grouping: dict[str, list[str]], target_dir: str) -> str:
    """Generate a Python script that reverses the grouping operation."""
    return f'''#!/usr/bin/env python3
"""
Rollback script — reverses the grouping operation performed by group_categories.py.
Moves category subdirectories back to the parent directory and removes empty group folders.

Usage:
    python rollback_grouping.py
"""

import json
import os
import shutil
import sys

TARGET_DIR = os.path.dirname(os.path.abspath(__file__))
MAPPING_FILE = os.path.join(TARGET_DIR, "group_mapping.json")


def main():
    if not os.path.isfile(MAPPING_FILE):
        sys.exit(f"ERROR: {{MAPPING_FILE}} not found. Cannot rollback.")

    with open(MAPPING_FILE, encoding="utf-8") as fh:
        grouping = json.load(fh)

    moved = 0
    for group_name, members in grouping.items():
        for category in members:
            src = os.path.join(TARGET_DIR, group_name, category)
            dst = os.path.join(TARGET_DIR, category)

            if not os.path.isdir(src):
                print(f"  SKIP: {{src}} not found")
                continue
            if os.path.exists(dst):
                print(f"  SKIP: {{dst}} already exists")
                continue

            shutil.move(src, dst)
            moved += 1
            print(f"  {{group_name}}/{{category}}/ → {{category}}/")

        # Remove empty group directory
        group_dir = os.path.join(TARGET_DIR, group_name)
        if os.path.isdir(group_dir) and not os.listdir(group_dir):
            os.rmdir(group_dir)
            print(f"  [removed empty] {{group_name}}/")

    print(f"\\nRollback complete: {{moved}} category folders restored.")


if __name__ == "__main__":
    main()
'''


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Group similar category subdirectories into semantic super-groups using Ollama LLM.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python group_categories.py --dir dta_corpus/Wissenschaft_segregated\n"
            "  python group_categories.py --dir dta_corpus/Belletristik_segregated --dry-run\n"
            "  python group_categories.py --dir dta_corpus/Wissenschaft_segregated --model llama3:8b\n"
        ),
    )
    parser.add_argument("--dir", required=True,
                        help="Target directory containing category subdirectories")
    parser.add_argument("--model", default="qwen2.5:7b",
                        help="Ollama model to use (default: qwen2.5:7b)")
    parser.add_argument("--ollama-url", default="http://localhost:11434",
                        help="Ollama server URL (default: http://localhost:11434)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show proposed grouping without moving any files")

    args = parser.parse_args()
    target_dir = os.path.abspath(args.dir)

    # Validate target directory
    if not os.path.isdir(target_dir):
        sys.exit(f"ERROR: Directory not found: {target_dir}")

    # Phase A: Setup
    print(f"[target] {target_dir}")
    check_ollama(args.ollama_url, args.model)

    # Phase A: Discovery
    print("[scanning] Looking for category subdirectories...")
    categories = scan_directory(target_dir)

    if not categories:
        sys.exit("ERROR: No subdirectories with .txt files found in target directory.")

    total_files = sum(categories.values())
    print(f"[found] {len(categories)} categories, {total_files} total files\n")

    # Phase B: LLM Grouping
    grouping = generate_grouping(categories, args.ollama_url, args.model)

    # Phase C: Confirmation
    if args.dry_run:
        display_grouping(grouping, categories)
        print("\n[dry-run] No files were moved.")
        # Still save the mapping for inspection
        mapping_path = os.path.join(target_dir, GROUP_MAPPING_FILE)
        with open(mapping_path, "w", encoding="utf-8") as fh:
            json.dump(grouping, fh, indent=2, ensure_ascii=False)
        print(f"[saved] {mapping_path} (for inspection)")
        return

    grouping = confirm_grouping(grouping, categories, args.ollama_url, args.model)

    # Phase D: Execute
    print("\n[moving] Organizing category folders into groups...")
    execute_grouping(grouping, target_dir, dry_run=False)
    save_artifacts(grouping, target_dir, dry_run=False)

    print("\n[complete] Grouping finished successfully.")
    print(f"  To undo: python {os.path.join(target_dir, ROLLBACK_SCRIPT)}")


if __name__ == "__main__":
    main()
