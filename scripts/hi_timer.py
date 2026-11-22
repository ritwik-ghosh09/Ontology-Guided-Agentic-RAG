#!/usr/bin/env python3
"""Queue a greeting request to one Codex thread every four hours UTC."""

import argparse
import subprocess
import time
from datetime import datetime, timedelta, timezone


def next_tick(now: datetime, start: datetime) -> datetime:
    if now <= start:
        return start
    elapsed = (now - start).total_seconds()
    return start + timedelta(hours=4 * (int(elapsed // (4 * 3600)) + 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--thread", required=True)
    parser.add_argument("--start", required=True, help="UTC start, YYYY-MM-DDTHH:MM:SSZ")
    parser.add_argument("--once", action="store_true", help="Queue one greeting and exit")
    args = parser.parse_args()
    start = datetime.strptime(args.start, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)

    while True:
        if args.once:
            tick = datetime.now(timezone.utc)
        else:
            tick = next_tick(datetime.now(timezone.utc), start)
        print(f"Next greeting request: {tick.isoformat()}", flush=True)
        if not args.once:
            while (remaining := (tick - datetime.now(timezone.utc)).total_seconds()) > 0:
                time.sleep(min(remaining, 60))
        result = subprocess.run(
            ["/home/ubuntu/.local/bin/codex", "queue", "--thread", args.thread, "--message",
             "Please reply to the user with exactly: Hi!", "--resume"],
            capture_output=True, text=True,
        )
        print(f"{tick.isoformat()} queue exit={result.returncode}: "
              f"{result.stdout.strip()} {result.stderr.strip()}", flush=True)
        if args.once:
            break


if __name__ == "__main__":
    main()
