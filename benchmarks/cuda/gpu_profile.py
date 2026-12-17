"""Collect CUDA kernel, copy and launch times from Nsight Systems SQLite exports."""

import argparse
import csv
import sqlite3
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path


def capture(directory, executable, bits, n, mode, bz, bx):
    root = directory / f"{mode}-{bits}-{n}"
    steps = 48
    command = ["nsys", "profile", "--sample=none", "--cpuctxsw=none", "--trace=cuda", "-o", str(root),
               executable, str(bits), str(n), str(n), str(steps), "3", mode, str(bz), str(bx)]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    path = root.with_suffix(".sqlite")
    subprocess.run(["nsys", "export", "--type=sqlite", "-o", path, root.with_suffix(".nsys-rep")],
                   check=True, stdout=subprocess.DEVNULL)
    db = sqlite3.connect(path)
    kernels = list(db.execute("""
        SELECT s.value, k.start, k.end, r.end-r.start
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
        JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON k.correlationId=r.correlationId
        ORDER BY k.start
    """))
    copies = list(db.execute("""
        SELECT copyKind, bytes, start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start
    """))
    db.close()
    # Every shot starts with one model copy, following setup-only geometry copies.
    starts = [t for kind, size, t, _ in copies if kind == 1 and size == n*n*bits//8][-5:]
    if len(starts) != 5:
        raise RuntimeError("Missing model transfers")
    starts.append(copies[-1][3] + 1)
    for i in range(2, 5):  # Discard two warm-ups, as in gpu.cpp.
        def span(t):
            return starts[i] <= t < starts[i+1]

        events = [(name.split("::")[-1], t, end, api) for name, t, end, api in kernels if span(t)]
        counts = Counter(name for name, *_ in events)
        expected = Counter(propagate=steps)
        if mode == "selected":
            expected.update(acquire=steps, material=1)
        else:
            expected.update(inject=steps, sample=steps)
        if counts != expected:
            raise RuntimeError(f"Unexpected kernel counts {counts}")
        times = Counter()
        for name, t, end, _ in events:
            times[name] += end - t
        shot = [e for e in events if e[0] != "material"]
        occupied = sum(end-t for _, t, end, _ in shot)
        gaps = shot[-1][2] - shot[0][1] - occupied
        api_ns = sum(api for _, _, _, api in shot) / len(shot)
        h2d, d2h = (sum(end-t for k, _, t, end in copies if span(t) and k == kind)
                    for kind in (1, 2))
        yield [mode, bits, n, steps, i-2, len(shot), round(api_ns),
               *(times[name] for name in ("material", "propagate", "inject", "sample", "acquire")),
               gaps, h2d, d2h]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["variant", "bits", "n", "steps", "repeat", "step_launches", "mean_api_ns",
                     "material_ns", "stencil_ns", "inject_ns", "sample_ns", "acquire_ns",
                     "step_gaps_ns", "h2d_ns", "d2h_ns"])
    with tempfile.TemporaryDirectory() as directory:
        for bits in (32, 64):
            for n in (64, 1024, 2048):
                for params in [("global", 16, 16), ("selected", 32, 8), ("tile", 32, 8)]:
                    writer.writerows(capture(Path(directory), args.executable, bits, n, *params))
                    sys.stdout.flush()


if __name__ == "__main__":
    main()
