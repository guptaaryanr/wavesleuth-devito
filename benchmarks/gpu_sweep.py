"""Interleave GPU variants in fixed random order. Save every warm trial."""

import argparse
import csv
import random
import subprocess
import sys

BLOCKS = [
    ("global", 16, 16), ("global", 32, 4), ("global", 32, 8), ("global", 64, 4),
    ("tile", 16, 16), ("tile", 32, 8), ("tile", 64, 4), ("transposed", 16, 16),
    ("fused", 32, 8),
]
SHAPES = [(64, 64, 120), (320, 320, 120), (1024, 1024, 48),
          (2048, 2048, 48), (2049, 2047, 48)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    blocks = [("global", 16, 16), ("selected", 32, 8)] if args.confirm else BLOCKS
    cases = [(bits, *shape, args.repeats, *block)
             for bits in (32, 64) for shape in SHAPES for block in blocks]
    rng = random.Random(193)
    writer = None
    norms = {}
    for sweep in range(args.passes):
        rng.shuffle(cases)
        for case in cases:
            command = [args.executable, *map(str, case)]
            rows = subprocess.check_output(command, text=True)
            data = list(csv.DictReader(rows.splitlines()))
            if len(data) != args.repeats:
                raise RuntimeError(f"Incomplete run {case}")
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=["sweep", *data[0]], lineterminator="\n")
                writer.writeheader()
            for row in data:
                if norms.setdefault(case[:4], row["trace_l2"]) != row["trace_l2"]:
                    raise RuntimeError(f"Trace norm changed for {case}")
                writer.writerow({"sweep": sweep, **row})
            sys.stdout.flush()


if __name__ == "__main__":
    main()
