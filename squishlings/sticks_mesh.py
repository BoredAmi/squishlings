"""Soft sticks → one tet mesh with named regions (gmsh, OpenCASCADE) → a softsim ``locomotion`` scenario.
Prototype.

Each segment is a cylinder with a sphere at both ends (rounded joints). Everything is fused into one solid and
the part below ``zmin + FLAT`` is cut off, so every creature stands on flat feet: round bodies otherwise roll
onto their side (spike, 2026-11-18). The solid is meshed as one volume, and each tet is then labelled by the
segment whose capsule its centroid is deepest in (smallest distance to the axis minus radius):

- ``a``, ``b``...: passive tissue;
- ``m<i>`` (axial muscle) or ``m<i>f`` / ``m<i>e`` (bend muscle: the halves below and above the bend plane):
  segment ``i``'s muscle.

Labelling tets instead of fragmenting the CAD keeps gmsh away from the slivers that overlapping capsules make
(fragmenting failed on 16 of 20 random creatures). The labelled mesh is written as one discrete volume entity
and 3D physical group per region, in millimetres; the scenario loads it with ``scale: 0.001``.

Cables (``StickSpace.actuation == "cable"``, the buildable creature). A muscle segment is then passive tissue of
its ``mat`` with a cable along it, pulled by its group's servo (stroke-controlled softsim ``type: cable``, tendon
``stiffness``), instead of an active stress:

- without ``bend``: one cable on the segment's lower side (``-up``, 0.55 r off the axis);
- with ``bend``: a second cable on the upper side. Both hang on the same servo pulley, so one is reeled in while
  the other pays out (slack): strokes ``amp * max(0, sin)`` and ``amp * max(0, -sin)``, sin = ``sin(2 pi freq
  (t - start) + phase_g)``; the lower one gets ``max(0, sin)`` without ``bend`` too;
- each cable runs from the segment's start (where a Bowden sheath ends: softsim's motor point, so the cable acts
  on this segment only) to a stiff **washer** at its far end (region ``w<i>``: the tets within a quarter of the
  length, at least 5 mm, of the end and 0.85 r of the axis; Young's modulus ``StickSpace.washer``). A cable
  anchored in soft silicone would pull its end point into the material.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np

from squishlings.sticks import Placed, StickGenome, place

FLAT = 1.5     # mm trimmed off the lowest point
JOINT = 1.1    # joint sphere radius / segment radius: 1.0 makes tangent seams (meshed 39 of 42 test creatures,
               # 1.1 all 42); main() retries with RETRY_JOINTS if gmsh still fails
RETRY_JOINTS = (1.05, 1.2)


class MeshError(RuntimeError):
    pass


def _rotvec(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(R).as_rotvec()


CABLE_OFFSET = 0.55   # cable distance from the segment axis / radius
WASHER_RADIUS = 0.85  # washer radius / segment radius


def washer_depth(length: float) -> float:
    """Axial depth [mm] of a cable segment's end washer."""
    return max(0.25 * length, 5.0)


def label_tets(centroids: np.ndarray, segs: list[Placed], cable: bool = False) -> list[str]:
    """Region of each tet centroid (see module docstring)."""
    score = np.empty((len(centroids), len(segs)))
    for j, s in enumerate(segs):
        v = centroids - s.start
        t = np.clip(v @ s.axis, 0.0, s.length)
        score[:, j] = np.linalg.norm(v - t[:, None] * s.axis, axis=1) - s.radius
    owner = np.argmin(score, axis=1)
    labels = []
    for c, j in zip(centroids, owner):
        s = segs[j]
        if cable:
            v = c - s.start
            t = float(v @ s.axis)
            near_end = s.length - washer_depth(s.length) <= t <= s.length
            inside = np.linalg.norm(v - t * s.axis) <= WASHER_RADIUS * s.radius
            labels.append(f"w{s.index}" if s.muscle and near_end and inside else s.mat)
        elif not s.muscle:
            labels.append(s.mat)
        elif s.bend:
            labels.append(f"m{s.index}" + ("e" if (c - s.start) @ s.R[:, 2] >= 0 else "f"))
        else:
            labels.append(f"m{s.index}")
    return labels


def build_mesh(g: StickGenome, path: Path, size: float = 3.0, cable: bool = False) -> dict[str, Any]:
    """Mesh the creature to ``path`` (.msh, mm). Returns the regions' tet counts, the placed segments and the
    mesh's bounding box (``lo``, ``hi``, mm). Raises :class:`MeshError` if gmsh cannot build or mesh it."""
    import gmsh

    segs = place(g)
    zmin = min(min(s.start[2], s.end[2]) - JOINT * s.radius for s in segs)
    gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        gmsh.model.add("creature")
        solids = []
        for s in segs:
            solids.append(occ.addCylinder(*s.start, *(s.length * s.axis), s.radius))
            solids += [occ.addSphere(*c, JOINT * s.radius) for c in (s.start, s.end)]
        body = [(3, solids[0])]
        if len(solids) > 1:
            body, _ = occ.fuse(body, [(3, t) for t in solids[1:]])
        lo = np.min([np.minimum(s.start, s.end) for s in segs], axis=0) - 50
        hi = np.max([np.maximum(s.start, s.end) for s in segs], axis=0) + 50
        ground = occ.addBox(lo[0], lo[1], lo[2], hi[0] - lo[0], hi[1] - lo[1], zmin + FLAT - lo[2])
        body, _ = occ.cut(body, [(3, ground)])
        occ.synchronize()
        vols = gmsh.model.getEntities(3)
        if len(vols) > 1:  # the ground cut can split off a sliver: keep the largest solid
            keep = max(vols, key=lambda v: occ.getMass(*v))
            occ.remove([v for v in vols if v != keep], recursive=True)
            occ.synchronize()
            vols = [keep]
        if not vols:
            raise MeshError("nothing left above the ground cut")
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.option.setNumber("Mesh.MeshSizeMin", size / 3)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
        gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.model.mesh.generate(3)
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        _, _, tet_nodes = gmsh.model.mesh.getElements(3, vols[0][1])
        if not tet_nodes or not len(tet_nodes[0]):
            raise MeshError("gmsh produced no tetrahedra")
        tet_nodes = tet_nodes[0].astype(np.int64).reshape(-1, 4)
        index = np.full(int(tags.max()) + 1, -1)
        index[tags.astype(np.int64)] = np.arange(len(tags))
        pts = xyz.reshape(-1, 3)
        labels = np.array(label_tets(pts[index[tet_nodes]].mean(axis=1), segs, cable))
        used = pts[index[np.unique(tet_nodes)]]
        box = {"lo": [float(v) for v in used.min(axis=0)], "hi": [float(v) for v in used.max(axis=0)]}

        gmsh.model.add("labelled")
        regions = sorted(set(labels))
        ents = {r: gmsh.model.addDiscreteEntity(3) for r in regions}
        gmsh.model.mesh.addNodes(3, ents[regions[0]], tags, xyz)
        tets = {}
        for r in regions:
            sel = tet_nodes[labels == r]
            gmsh.model.mesh.addElementsByType(ents[r], 4, [], sel.ravel())
            gmsh.model.setPhysicalName(3, gmsh.model.addPhysicalGroup(3, [ents[r]]), r)
            tets[r] = int(len(sel))
        path.parent.mkdir(parents=True, exist_ok=True)
        gmsh.write(str(path))
    except MeshError:
        raise
    except Exception as exc:  # gmsh raises bare Exceptions
        raise MeshError(str(exc)) from None
    finally:
        gmsh.finalize()
    return {"tets": tets, "segments": segs, **box}


CABLE_DT = 0.02  # s between a cable's stroke schedule points (gaits are at most a few Hz)
# m between a cable's via points: softsim's explicit-force check scales with tension / spacing, and at 6 mm (the
# default, the mesh size) a 100 N/m tendon is refused above ~15 mm of stroke; 12 mm allows 30 mm
CABLE_SPACING = 0.012


def cable_paths(s: Placed) -> list[tuple[str, float, np.ndarray]]:
    """A muscle segment's cables (mm, mesh frame): ``(suffix, side, path)``; side -1 is the lower (``-up``) cable,
    pulled while the group's sine is positive."""
    anchor = s.length - 0.5 * washer_depth(s.length)
    sides = [("f", -1.0), ("e", 1.0)] if s.bend else [("", -1.0)]
    return [(suf, side, np.array([s.start + side * CABLE_OFFSET * s.radius * s.R[:, 2],
                                  s.start + anchor * s.axis + side * CABLE_OFFSET * s.radius * s.R[:, 2]]))
            for suf, side in sides]


def stroke_schedule(amp_mm: float, freq: float, phase: float, sign: float, start: float, duration: float
                    ) -> list[list[float]]:
    """``[[t, stroke m], ...]``: ``amp * max(0, sign * sin(2 pi freq (t - start) + phase))`` from ``start`` on."""
    t = np.arange(0.0, duration + CABLE_DT / 2, CABLE_DT)
    s = 1e-3 * amp_mm * np.maximum(0.0, sign * np.sin(2 * math.pi * freq * (t - start) + phase))
    s[t < start] = 0.0
    return [[round(float(a), 4), round(float(b), 7)] for a, b in zip(t, s)]


def _cable_scenario(raw: dict[str, Any], g: StickGenome, segs: list[Placed], regions: set[str],
                    tissues: dict[str, Any], start: float, space: Any, box: dict[str, list[float]]) -> None:
    from softsim.config.units import parse_quantity

    lo, hi = np.asarray(box["lo"]), np.asarray(box["hi"])
    shift = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])  # what `center: base` subtracts
    duration = float(parse_quantity(raw.get("simulation", {}).get("duration", "3 s"), "time"))
    zones = [{"name": f"tissue_{lab}", "material": card, "region": lab}
             for lab, card in tissues.items() if lab != "a" and lab in regions]
    actuators = []
    for s in segs:
        if not s.muscle:
            continue
        if f"w{s.index}" in regions:
            zones.append({"name": f"washer_{s.index}", "region": f"w{s.index}",
                          "material": {"preset": tissues[s.mat], "elastic": {
                              "model": "stable_neo_hookean", "youngs_modulus": float(space.washer),
                              "poisson_ratio": 0.45}}})
        phase = g.phases[s.muscle - 1]
        for suf, side, path in cable_paths(s):
            actuators.append({"name": f"c{s.index}{suf}", "type": "cable", "control": "stroke",
                              "stiffness": float(space.stiffness), "spacing": CABLE_SPACING,
                              "path": [[float(v) for v in 1e-3 * (p - shift)] for p in path],
                              "schedule": stroke_schedule(g.amplitude, g.frequency, phase, -side, start, duration)})
    raw["body"]["zones"] = zones
    raw["actuators"] = actuators


def scenario(g: StickGenome, msh: Path, segs: list[Placed], regions: set[str], base: dict[str, Any],
             tissues: dict[str, Any], start: float, space: Any = None,
             box: dict[str, list[float]] | None = None) -> dict[str, Any]:
    """The locomotion scenario of a meshed creature: ``base`` with the creature's body, zones and muscles (or, with
    a cable ``space``, cables and washers; ``box`` is then the mesh's bounding box from :func:`build_mesh`)."""
    raw = copy.deepcopy(base)
    if space is not None and space.actuation == "cable":
        if box is None:
            raise ValueError("cable creature: the mesh's bounding box is needed to place the cables")
        raw["body"] = {**raw.get("body", {}), "name": "creature", "material": tissues["a"],
                       "geometry": {"type": "mesh_file", "path": str(msh), "scale": 0.001, "center": "base"}}
        _cable_scenario(raw, g, segs, regions, tissues, start, space, box)
        return raw
    zones, actuators = [], []
    for lab, card in tissues.items():
        if lab != "a" and lab in regions:
            zones.append({"name": f"tissue_{lab}", "material": card, "region": lab})
    osc = {"frequency": g.frequency, "amplitude": g.amplitude, "start": start}
    for s in segs:
        if not s.muscle:
            continue
        phase = g.phases[s.muscle - 1]
        parts = [(f"m{s.index}f", phase), (f"m{s.index}e", phase + math.pi)] if s.bend else [(f"m{s.index}", phase)]
        for region, ph in parts:
            if region not in regions:
                continue
            if s.mat != "a":
                zones.append({"name": f"tissue_{region}", "material": tissues[s.mat], "region": region})
            actuators.append({"name": region, "type": "muscle", "region": region,
                              "direction": [float(v) for v in s.axis],
                              "oscillator": {**osc, "phase": float(ph % (2 * math.pi))}})
    raw["body"] = {**raw.get("body", {}), "name": "creature", "material": tissues["a"],
                   "geometry": {"type": "mesh_file", "path": str(msh), "scale": 0.001, "center": "base"},
                   "zones": zones}
    raw["actuators"] = actuators
    return raw


def space_from_dict(d: dict) -> "StickSpace":
    from squishlings.sticks import StickSpace

    return StickSpace(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def run_sticks(task: dict[str, Any]) -> dict[str, Any]:
    """Worker of ``squishlings evolve`` for ``encoding: sticks``: mesh the creature in a child process (killed
    after ``task["timeout"]`` s: gmsh can hang on awkward overlaps; a mesh already on disk is reused), then
    simulate it. Returns the scenario summary plus ``tets``, or ``{"error": ...}``."""
    import json
    import subprocess
    import sys

    from squishlings._jobs import run_summary
    from squishlings.sticks import from_text

    space = space_from_dict(task["space"])
    g = from_text(task["text"], space)
    msh = Path(task["mesh"])
    msh.parent.mkdir(parents=True, exist_ok=True)
    regions = msh.with_suffix(".regions.json")
    boxfile = msh.with_suffix(".box.json")
    cable = space.actuation == "cable"
    if not (regions.is_file() and msh.is_file() and (boxfile.is_file() or not cable)):
        txt = msh.with_suffix(".txt")
        txt.write_text(g.text)
        try:
            p = subprocess.run([sys.executable, "-m", "squishlings.sticks_mesh", str(txt), str(msh),
                                str(task["mesh_size"]), "--space", json.dumps(task["space"])],
                               capture_output=True, text=True, timeout=task["timeout"])
        except subprocess.TimeoutExpired:
            return {"error": f"mesh: gmsh timed out after {task['timeout']:g} s"}
        lines = p.stdout.strip().splitlines()
        out = json.loads(lines[-1]) if lines and lines[-1].startswith("{") else {"error": p.stderr[-300:]}
        if "tets" not in out:
            return {"error": f"mesh: {out.get('error', 'unknown')}"}
        regions.write_text(json.dumps(out["tets"]))
        boxfile.write_text(json.dumps({"lo": out["lo"], "hi": out["hi"]}))
    tets = json.loads(regions.read_text())
    raw = scenario(g, msh, place(g), set(tets), task["base"], task["tissues"], task["start"], space,
                   json.loads(boxfile.read_text()) if cable else None)
    raw["name"] = task["name"]
    if task.get("terrains"):
        from squishlings.terrain import evaluate

        summary = evaluate(raw, task["base_dir"], task["terrains"])
    else:
        summary = run_summary((raw, task["base_dir"]))
    if "error" not in summary:
        summary["tets"] = float(sum(tets.values()))
    return summary


def main(argv: list[str] | None = None) -> int:
    """``python -m squishlings.sticks_mesh genome.txt out.msh [size] [--space JSON]``: mesh in a separate
    process, so the caller can kill a gmsh that hangs. Prints the regions' tet counts as JSON."""
    import argparse
    import json

    from squishlings.sticks import StickSpace, from_text

    ap = argparse.ArgumentParser()
    ap.add_argument("genome")
    ap.add_argument("msh")
    ap.add_argument("size", type=float, nargs="?", default=3.0)
    ap.add_argument("--space", help="the StickSpace as JSON (default: StickSpace())")
    a = ap.parse_args(argv)
    space = space_from_dict(json.loads(a.space)) if a.space else StickSpace()
    g = from_text(Path(a.genome).read_text(), space)
    global JOINT
    errors = []
    for joint in (JOINT, *RETRY_JOINTS):
        JOINT = joint
        try:
            out = build_mesh(g, Path(a.msh), a.size, cable=space.actuation == "cable")
        except MeshError as exc:
            errors.append(f"joint {joint}: {exc}")
            continue
        print(json.dumps({"tets": out["tets"], "joint": joint, "lo": out["lo"], "hi": out["hi"]}))
        return 0
    print(json.dumps({"error": "; ".join(errors)}))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
