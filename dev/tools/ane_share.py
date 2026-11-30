#!/usr/bin/env python3
"""Print how much of a running server's expert routing the Neural Engine takes,
reading by reading.

    python -m dev.tools.ane_share [--url URL] [--interval SECONDS] [--count N]

Each reading is the server's /status `ane_moe` counters, which every prefill
adds to: the routes its blocks chose and those a split took. The first line is
the baseline, each later one the interval's routes, the interval's routes on
the engine and their share of them — the fraction of the expert work that left
the GPU — and the total since the server started. A share near none means the
kept experts hold little of what the prompt routes to; one near a half means
the split is doing what it is there for. The counters reset with the server,
which the script notices and reports as a new baseline (--url picks another
port, --count stops after that many readings, Ctrl-C stops it any time).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request


def reading(url: str, timeout: float = 5.0) -> dict:
    """The server's `ane_moe` object: its state, sizes and route counters."""
    with urllib.request.urlopen(url, timeout=timeout) as answer:
        return json.load(answer)["ane_moe"]


def share_line(
    previous: tuple[int, int] | None, split: dict, now: str
) -> tuple[str, tuple[int, int] | None]:
    """The line for one reading, and the counters the next one measures from:
    a baseline where there is no earlier reading, else what the interval added
    and its share. Counters that went backwards are a server that restarted."""
    routes, ane = int(split["routes"]), int(split["ane_routes"])
    state = split.get("state", "?")
    if previous is not None and routes < previous[0]:
        return f"{now} {state} counters reset: the server restarted", None
    total = 100.0 * ane / routes if routes else 0.0
    if previous is None:
        return f"{now} {state} baseline {total:.1f}% ({ane} of {routes} routes)", (
            routes,
            ane,
        )
    new_routes, new_ane = routes - previous[0], ane - previous[1]
    share = 100.0 * new_ane / new_routes if new_routes else 0.0
    return (
        f"{now} {state} +{new_routes} routes, +{new_ane} on the ANE,"
        f" {share:.1f}% of the last interval (total {total:.1f}%)",
        (routes, ane),
    )


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000/status",
        help="the server's status document",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=30.0,
        help="seconds between readings (default 30)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=0,
        help="readings to print before stopping, 0 for no end",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="seconds a reading waits for the server",
    )
    args = parser.parse_args(argv)
    if args.interval <= 0:
        parser.error("--interval takes seconds after zero")
    if args.count < 0:
        parser.error("--count takes a whole number of readings, 0 for no end")

    previous: tuple[int, int] | None = None
    printed = 0
    try:
        while not args.count or printed < args.count:
            now = time.strftime("%H:%M:%S")
            try:
                split = reading(args.url, args.timeout)
            except (OSError, ValueError, KeyError, TypeError) as error:
                print(f"{now} no server: {error}", file=sys.stderr, flush=True)
            else:
                text, previous = share_line(previous, split, now)
                print(text, flush=True)
            printed += 1
            if args.count and printed >= args.count:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
