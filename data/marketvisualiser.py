"""Step through a Betfair market-stream CSV (as produced by streamloaders.py) tick by tick.

Usage:
    `python visualize_market.py path/to/market.csv [--max-columns 3]`

## Notes:
    - `publish_time` in the market CSV must be in chronological (non-decreasing) order
"""

from __future__ import annotations

import argparse
import bisect
import os
import sys

import pandas as pd

GRAY = "\033[90m"
WHITE = "\033[97m"
PURPLE = "\033[35m"
BLUE = "\033[34m"
RED = "\033[31m"
GOLD = "\033[38;5;220m"
RESET = "\033[0m"

FIELD_WIDTH = 8
NAME_WIDTH = 20
MAX_DEPTH = 3


import msvcrt

def read_key() -> str:
    ch = msvcrt.getch()
    if ch in (b"\x00", b"\xe0"):
        ch2 = msvcrt.getch()
        return {b"M": "right", b"K": "left"}.get(ch2, "")
    if ch == b"\r":
        return "right"
    if ch == b" ":
        return "seek"
    if ch in (b"q", b"Q", b"\x1b"):
        return "quit"
    return ""


def clear_screen() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def depth_columns(depth: int) -> tuple[str, str, str, str]:
    if depth == 1:
        return "best_back_price", "best_back_size", "best_lay_price", "best_lay_size"
    return (
        f"{depth}_back_price",
        f"{depth}_back_size",
        f"{depth}_lay_price",
        f"{depth}_lay_size",
    )


def detect_max_depth(columns, max_columns: int = MAX_DEPTH) -> int:
    columns = set(columns)
    depth = 1
    for d in range(2, max_columns + 1):
        if any(c in columns for c in depth_columns(d)):
            depth = d
    return depth


def load_ticks(csv_path: str, max_columns: int = MAX_DEPTH) -> tuple[list[pd.DataFrame], list[pd.Timestamp], int, bool]:
    df = pd.read_csv(csv_path)
    df["publish_time"] = pd.to_datetime(df["publish_time"], utc=True, format="ISO8601")
    df = df.sort_values("publish_time")
    max_depth = detect_max_depth(df.columns, max_columns)
    has_runner_matched = "total_runner_matched" in df.columns
    ticks = [g for _, g in df.groupby("publish_time", sort=False)]
    tick_times = [pd.Timestamp(t["publish_time"].iat[0]) for t in ticks]
    return ticks, tick_times, max_depth, has_runner_matched


def apply_tick(state: dict, tick_df: pd.DataFrame, max_depth: int) -> None:
    """Mutate `state` in place with the rows of a single tick (one publish_time)."""
    for _, r in tick_df.iterrows():
        depths = {}
        for d in range(1, max_depth + 1):
            bp_col, bs_col, lp_col, ls_col = depth_columns(d)
            depths[d] = (
                r[bp_col] if bp_col in r else float("nan"),
                r[bs_col] if bs_col in r else float("nan"),
                r[lp_col] if lp_col in r else float("nan"),
                r[ls_col] if ls_col in r else float("nan"),
            )
        state[r["selection_name"]] = depths


def state_at(ticks: list[pd.DataFrame], idx: int, max_depth: int) -> dict:
    """Build state from scratch by replaying ticks[0..idx]. Only use this for jumps
    backward (or the very first render) -- for stepping forward, mutate the existing
    state with apply_tick() instead, since replaying from 0 every time is O(n) per
    step and O(n^2) overall for a full pass through the file.
    """
    state: dict = {}
    for i in range(idx + 1):
        apply_tick(state, ticks[i], max_depth)
    return state


def apply_runner_matched_tick(runner_matched: dict, tick_df: pd.DataFrame) -> None:
    """Mutate `runner_matched` in place with the total_runner_matched values of a
    single tick, if that column exists in the CSV."""
    if "total_runner_matched" not in tick_df.columns:
        return
    for _, r in tick_df.iterrows():
        trm = r["total_runner_matched"]
        if pd.notna(trm):
            runner_matched[r["selection_name"]] = trm


def runner_matched_at(ticks: list[pd.DataFrame], idx: int, has_runner_matched: bool) -> dict:
    runner_matched: dict = {}
    if not has_runner_matched:
        return runner_matched
    for i in range(idx + 1):
        apply_runner_matched_tick(runner_matched, ticks[i])
    return runner_matched


def trades_since(
    ticks: list[pd.DataFrame],
    prev_idx: int,
    idx: int,
    prev_state: dict,
    prev_runner_matched: dict,
    has_runner_matched: bool,
) -> dict:
    """Return {selection_name: 'back' | 'lay'} for runners that traded between the
    last-displayed tick and the tick about to be displayed.

    The traded price is matched against the *previous* best back/lay price (not the
    new one) because a full match at the best price typically moves that price away
    in the same update, so the new best price rarely equals the traded price.

    If `total_runner_matched` is available, a trade is only attributed to a runner
    when *that runner's own* matched volume grew -- this avoids false positives where
    the market's total_matched grew because a *different* runner traded, while this
    runner's last_price_traded just happened to still equal its previous price.
    Without that column, we fall back to a market-level check (any trade at all,
    based on total_matched increasing) which can misattribute in exactly that way.
    """
    if idx <= prev_idx:
        return {}

    trades: dict = {}

    if has_runner_matched:
        running = dict(prev_runner_matched)
        for i in range(prev_idx + 1, idx + 1):
            for _, r in ticks[i].iterrows():
                name = r["selection_name"]
                trm = r["total_runner_matched"]
                if pd.isna(trm):
                    continue
                prev_trm = running.get(name)
                if prev_trm is not None and trm > prev_trm:
                    price = r["last_price_traded"]
                    if pd.notna(price):
                        prev_back, _, prev_lay, _ = prev_state.get(name, {}).get(
                            1, (None, None, None, None)
                        )
                        if prev_back is not None and pd.notna(prev_back) and abs(prev_back - price) < 1e-6:
                            trades[name] = "back"
                        elif prev_lay is not None and pd.notna(prev_lay) and abs(prev_lay - price) < 1e-6:
                            trades[name] = "lay"
                running[name] = trm
        return trades

    prev_matched = ticks[prev_idx]["total_matched"].iat[0]
    curr_matched = ticks[idx]["total_matched"].iat[0]
    if not (pd.notna(curr_matched) and pd.notna(prev_matched) and curr_matched > prev_matched):
        return {}

    for i in range(prev_idx + 1, idx + 1):
        for _, r in ticks[i].iterrows():
            price = r["last_price_traded"]
            if pd.isna(price):
                continue
            name = r["selection_name"]
            prev_back, _, prev_lay, _ = prev_state.get(name, {}).get(1, (None, None, None, None))
            if prev_back is not None and pd.notna(prev_back) and abs(prev_back - price) < 1e-6:
                trades[name] = "back"
            elif prev_lay is not None and pd.notna(prev_lay) and abs(prev_lay - price) < 1e-6:
                trades[name] = "lay"
    return trades


def seek_index(tick_times: list[pd.Timestamp], query: str) -> int | None:
    """Resolve a user-typed query to a tick index.
    """
    query = query.strip()
    if not query:
        return None

    if query.isdigit():
        n = int(query)
        if 1 <= n <= len(tick_times):
            return n - 1
        return None

    ts0 = tick_times[0]
    text = query
    if "-" not in text and "/" not in text:
        text = f"{ts0.strftime('%Y-%m-%d')} {text}"

    try:
        target = pd.Timestamp(text)
    except (ValueError, TypeError):
        return None

    if ts0.tzinfo is not None:
        target = target.tz_localize(ts0.tzinfo) if target.tzinfo is None else target.tz_convert(ts0.tzinfo)

    j = bisect.bisect_left(tick_times, target)
    return min(j, len(tick_times) - 1)


def cell(value, color: str) -> str:
    s = f"{value:>{FIELD_WIDTH}.2f}" if pd.notna(value) else " " * FIELD_WIDTH
    return f"{color}{s}{RESET}"


def render(
    ticks: list[pd.DataFrame],
    tick_times: list[pd.Timestamp],
    idx: int,
    state: dict,
    max_depth: int,
    trades: dict | None = None,
    show_runner_matched_warning: bool = False,
) -> None:
    trades = trades or {}
    clear_screen()
    ts = tick_times[idx]
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    ts_str = ts.isoformat(sep=" ", timespec="milliseconds")
    print(f"{GRAY}{ts_str}\t(UTC){RESET}")

    info_fields = [
        ticks[idx][col].iat[0]
        for col in ("market_name", "venue", "status")
        if col in ticks[idx].columns
    ]
    if info_fields:
        print(f"{GRAY}" + "  |  ".join(str(f) for f in info_fields) + f"{RESET}")

    if show_runner_matched_warning:
        print(
            f"{RED}WARNING: The golden indicator may be inaccurate! "
            f"Please include total_runner_matched in the market CSV.{RESET}"
        )
    print(f"{GRAY}{'=' * 80}{RESET}")
    print()
    total_matched = ticks[idx]["total_matched"].iat[0]
    matched_s = f"{total_matched:,.2f}" if pd.notna(total_matched) else "0.00"
    print(f"{PURPLE}Matched: {matched_s}{RESET}")

    for name, depths in state.items():
        side = trades.get(name)
        gold_back = side == "back"
        gold_lay = side == "lay"

        # farthest depth on the outside, best (depth 1) in the middle
        back_price_cells = [
            cell(depths[d][0], GOLD if (gold_back) else BLUE)
            for d in range(max_depth, 0, -1)
        ]
        lay_price_cells = [
            cell(depths[d][2], GOLD if (gold_lay) else RED)
            for d in range(1, max_depth + 1)
        ]
        print(
            f"{RESET}{name[:NAME_WIDTH]:<{NAME_WIDTH}s} "
            + " ".join(back_price_cells)
            + " "
            + " ".join(lay_price_cells)
        )

        back_size_cells = [
            cell(depths[d][1], GOLD if (gold_back) else WHITE)
            for d in range(max_depth, 0, -1)
        ]
        lay_size_cells = [
            cell(depths[d][3], GOLD if (gold_lay) else WHITE)
            for d in range(1, max_depth + 1)
        ]
        print(
            f"{'':{NAME_WIDTH}s} "
            + " ".join(back_size_cells)
            + " "
            + " ".join(lay_size_cells)
        )
    print()
    print(f"{GRAY}{'=' * 80}{RESET}")
    print(f"{GRAY}[{idx + 1}/{len(ticks)}]  [←] prev   [→] next   [SPACE] seek   [q] quit{RESET}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="Path to a market CSV file")
    parser.add_argument(
        "--max-columns",
        type=int,
        choices=range(1, MAX_DEPTH + 1),
        default=MAX_DEPTH,
        help=f"Maximum depth of book to display, 1–{MAX_DEPTH} (default: {MAX_DEPTH})",
    )
    args = parser.parse_args()

    ticks, tick_times, max_depth, has_runner_matched = load_ticks(args.csv_path, args.max_columns)
    if not ticks:
        print("No rows found in CSV.")
        return

    idx = 0
    state = state_at(ticks, idx, max_depth)
    runner_matched = runner_matched_at(ticks, idx, has_runner_matched)
    state_cache: list[dict | None] = [None] * len(ticks)
    runner_matched_cache: list[dict | None] = [None] * len(ticks)
    state_cache[idx] = dict(state)
    runner_matched_cache[idx] = dict(runner_matched)
    render(ticks, tick_times, idx, state, max_depth, show_runner_matched_warning=not has_runner_matched)

    while True:
        key = read_key()
        if key == "quit":
            break

        if key == "right" and idx + 1 < len(ticks):
            trades = trades_since(ticks, idx, idx + 1, state, runner_matched, has_runner_matched)
            idx += 1
            apply_tick(state, ticks[idx], max_depth)
            apply_runner_matched_tick(runner_matched, ticks[idx])
            state_cache[idx] = dict(state)
            runner_matched_cache[idx] = dict(runner_matched)
            render(ticks, tick_times, idx, state, max_depth, trades)

        elif key == "left" and idx > 0:
            idx -= 1
            if state_cache[idx] is not None:
                state = dict(state_cache[idx])
                runner_matched = dict(runner_matched_cache[idx])
            else:
                state = state_at(ticks, idx, max_depth)
                runner_matched = runner_matched_at(ticks, idx, has_runner_matched)
                state_cache[idx] = dict(state)
                runner_matched_cache[idx] = dict(runner_matched)
            render(ticks, tick_times, idx, state, max_depth)

        elif key == "seek":
            print(f"{GRAY}Seek to (tick # or HH:MM:SS[.mmm]): {RESET}", end="", flush=True)
            query = input()
            new_idx = seek_index(tick_times, query)
            if new_idx is None or new_idx == idx:
                render(ticks, tick_times, idx, state, max_depth)
            elif new_idx > idx:
                trades = trades_since(ticks, idx, new_idx, state, runner_matched, has_runner_matched)
                for i in range(idx + 1, new_idx + 1):
                    apply_tick(state, ticks[i], max_depth)
                    apply_runner_matched_tick(runner_matched, ticks[i])
                    state_cache[i] = dict(state)
                    runner_matched_cache[i] = dict(runner_matched)
                idx = new_idx
                render(ticks, tick_times, idx, state, max_depth, trades)
            else:
                idx = new_idx
                if state_cache[idx] is not None:
                    state = dict(state_cache[idx])
                    runner_matched = dict(runner_matched_cache[idx])
                else:
                    state = state_at(ticks, idx, max_depth)
                    runner_matched = runner_matched_at(ticks, idx, has_runner_matched)
                    state_cache[idx] = dict(state)
                    runner_matched_cache[idx] = dict(runner_matched)
                render(ticks, tick_times, idx, state, max_depth)


if __name__ == "__main__":
    main()
