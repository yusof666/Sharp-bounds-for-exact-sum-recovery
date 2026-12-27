"""Prepare two figure tables from a closed form and an archived summary.

Run from any directory. With no argument the local research project is used.
For a separate copy supply the path to results/ins_followup/summary.json.
No simulation, network calls or third-party packages are required.
"""
from pathlib import Path
import csv
import json
import sys

HERE = Path(__file__).resolve().parent
SOURCE = (Path(sys.argv[1]) if len(sys.argv) > 1 else
          HERE.parents[2] / "results/ins_followup/summary.json")


def write(name, header, rows):
    with (HERE / name).open("w", newline="", encoding="ascii") as target:
        table = csv.writer(target, lineterminator="\n")
        table.writerow(header)
        table.writerows(rows)


def center(value, mod):
    return (value + mod // 2) % mod - mod // 2


def depth_table():
    # Proposition on the depth schedule, zero root-tree readings, K = 8.
    for k in range(1, 26):
        lifted = 16 * (k // 8) * 524288
        plus, minus = lifted % (2**24), (-lifted) % (2**24)
        assert plus == minus
        yield k, plus // (2**23), center(lifted, 2097143), center(-lifted, 2097143)


def radio_table():
    rows = json.loads(SOURCE.read_text(encoding="utf8"))["strides"]
    for k in (1, 2, 5, 10, 20):
        row = rows[str(k)]
        counts = [row["pooled"][m]["complete"] for m in ("whole", "flat", "tree")]
        assert counts[2] == 16
        fractions = [row["times"][m] for m in ("whole", "flat", "tree")]
        yield k, *counts, *fractions


if __name__ == "__main__":
    write("depth.csv", ("k", "binary", "positive", "negative"), depth_table())
    write("radio.csv", ("k", "whole_count", "flat_count", "tree_count",
                        "whole", "flat", "tree"), radio_table())
