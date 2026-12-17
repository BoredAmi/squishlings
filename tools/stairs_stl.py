#!/usr/bin/env python3
"""Export a job's irregular stairs (squishlings/terrain.py, ``stairs``) as STL for printing.

The simulated stairs are infinitely wide blocks, each from the ground up to its height. For the lab: one solid block
per step (``step_<k>.stl``: tread x width x height, mm, printable on its own and laid in a row, butted together),
the whole flight (``stairs.stl``), a table of the steps (``steps.csv``) and placement notes (``README.txt``).

    python3 tools/stairs_stl.py jobs/proto_cable.yaml --width 200 --out runs/stairs_seed1
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def box_triangles(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> list[tuple]:
    """The 12 outward-facing triangles of an axis-aligned box."""
    v = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]  # index = 4 z + 2 y + x
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    out = []
    for a, b, c, d in quads:
        out += [(v[a], v[b], v[c]), (v[a], v[c], v[d])]
    return out


def write_stl(path: Path, name: str, tris: list[tuple]) -> None:
    def normal(a, b, c):
        u = [b[i] - a[i] for i in range(3)]
        w = [c[i] - a[i] for i in range(3)]
        n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]
        m = sum(x * x for x in n) ** 0.5 or 1.0
        return [x / m for x in n]

    lines = [f"solid {name}"]
    for t in tris:
        lines.append("  facet normal {:.6g} {:.6g} {:.6g}".format(*normal(*t)))
        lines.append("    outer loop")
        lines += ["      vertex {:.4f} {:.4f} {:.4f}".format(*p) for p in t]
        lines += ["    endloop", "  endfacet"]
    lines.append(f"endsolid {name}")
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("job", help="job YAML with terrains.stairs (defaults are used for keys it leaves out)")
    ap.add_argument("--width", type=float, default=200.0, help="stair width across the climb, mm (default 200)")
    ap.add_argument("--out", required=True, help="output directory")
    args = ap.parse_args()

    import yaml

    from squishlings.terrain import parse, stair_steps

    spec = (yaml.safe_load(Path(args.job).read_text()).get("terrains") or {})
    if "stairs" not in spec:
        raise SystemExit(f"{args.job}: no terrains.stairs")
    p = parse({"stairs": spec["stairs"]})["stairs"]
    steps = [(1e3 * x, 1e3 * t, 1e3 * h) for x, t, h in stair_steps(p)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    w = args.width
    every = []
    with (out / "steps.csv").open("w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["step", "start_mm", "tread_mm", "height_mm", "rise_mm", "width_mm", "file"])
        prev = 0.0
        for k, (x, t, h) in enumerate(steps, 1):
            write_stl(out / f"step_{k}.stl", f"step_{k}", box_triangles(0, t, 0, w, 0, h))
            every += box_triangles(x, x + t, 0, w, 0, h)
            cw.writerow([k, f"{x:.1f}", f"{t:.1f}", f"{h:.1f}", f"{h - prev:.1f}", f"{w:.0f}", f"step_{k}.stl"])
            prev = h
    write_stl(out / "stairs.stl", "stairs", every)

    rows = "\n".join(f"  {k:>2}  {x:7.1f}  {t:6.1f}  {h:6.1f}" for k, (x, t, h) in enumerate(steps, 1))
    (out / "README.txt").write_text(f"""Irregular stairs from {args.job} (squishlings terrain "stairs"), in mm.
Rises {1e3 * p['rise'][0]:g}-{1e3 * p['rise'][1]:g} mm, treads {1e3 * p['tread'][0]:g}-{1e3 * p['tread'][1]:g} mm, seed {p['seed']}: the same steps every simulated creature
climbs. The simulation's stairs are as wide as the arena; here they are {w:g} mm wide.

Files: step_<k>.stl, one solid block per step ({w:g} mm wide, tread long, as tall as the step stands above the
table; print with low infill, flat side down); stairs.stl, the whole flight as laid out (for viewing);
steps.csv, the same numbers.

Lay the blocks on the table in order, butted together, step 1 first; each block stands on the table.

  step  start   tread  height   (start: from the edge of step 1)
{rows}

Placing the creature: in the simulation the edge of step 1 is (footprint + 5 mm) ahead of the creature's rest
centre of mass, where footprint is the largest horizontal distance from that centre to any point of the body at
rest, and the stairs climb in the creature's walking direction on flat ground. For a physical run: put the
creature down facing the stairs with its farthest-reaching point 5 mm from the edge of step 1.
""")
    print(f"{len(steps)} steps, {steps[-1][0] + steps[-1][1]:.0f} mm long, {steps[-1][2]:.1f} mm high -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
