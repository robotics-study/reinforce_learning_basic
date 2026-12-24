"""Turn a MuJoCo Menagerie robot into the two files this repository uses.

    python tools/pack_robot.py <menagerie>/unitree_go2/go2_mjx.xml go2
    python tools/pack_robot.py <menagerie>/unitree_g1/g1_mjx.xml g1 \\
        <menagerie>/unitree_g1/scene_mjx.xml

The third argument names a scene whose <contact> block lists the pairs that may collide.

configs/envs/<name>.xml keeps the physics (joints, inertias, collision shapes, actuators)
and a flat floor. document/public/robots/<name>.bin keeps the meshes, simplified and
quantized, because the originals are tens of megabytes. Needs numpy and
fast-simplification, neither of which the site or the algorithms use at run time.
"""

from __future__ import annotations

import json
import re
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import fast_simplification
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FLOOR = '<geom name="floor" type="plane" size="0 0 .05" condim="3" friction="0.8"/>'
# Share of the triangles that is kept, and the count below which a mesh stays as it is.
KEEP, SMALL = 0.14, 900


def read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    for line in path.read_text().splitlines():
        parts = line.split()
        if parts[:1] == ["v"]:
            verts.append([float(x) for x in parts[1:4]])
        elif parts[:1] == ["f"]:
            ids = [int(p.split("/")[0]) - 1 for p in parts[1:]]
            faces += [[ids[0], ids[k], ids[k + 1]] for k in range(1, len(ids) - 1)]
    return np.array(verts, np.float32), np.array(faces, np.int32)


def read_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Binary STL: an 80-byte header, the count, then 50 bytes per triangle."""
    layout = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("unused", "<u2")])
    corners = np.frombuffer(path.read_bytes(), layout, offset=84)["corners"]
    return corners.reshape(-1, 3).copy(), np.arange(len(corners) * 3, dtype=np.int32).reshape(-1, 3)


def weld(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge equal positions; simplification stops at seams otherwise."""
    unique, index = np.unique(np.round(verts, 5), axis=0, return_inverse=True)
    faces = index.reshape(-1)[faces]
    a, b, c = faces.T
    keep = (a != b) & (b != c) & (a != c)
    return unique.astype(np.float32), faces[keep].astype(np.int32)


def numbers(text: str | None, default: list[float]) -> list[float]:
    return [float(x) for x in text.split()] if text else default


def pack(source: Path, name: str, scene: Path | None = None) -> None:
    text = source.read_text()
    root = ET.fromstring(text)
    files = {m.get("name") or Path(m.attrib["file"]).stem: m.attrib["file"]
             for m in root.iter("mesh") if m.get("file")}
    gray = [0.7, 0.7, 0.7]
    colors = {m.attrib["name"]: numbers(m.get("rgba"), gray)[:3] for m in root.iter("material")}
    names: list[str] = []
    geoms: list[dict[str, Any]] = []

    def walk(body: ET.Element) -> None:
        names.append(body.attrib["name"])
        geoms.extend({
            "body": len(names), "mesh": g.attrib["mesh"],
            "color": colors.get(g.get("material", ""), gray),
            "pos": numbers(g.get("pos"), [0, 0, 0]), "quat": numbers(g.get("quat"), [1, 0, 0, 0]),
        } for g in body.findall("geom") if g.get("mesh"))
        for child in body.findall("body"):
            walk(child)

    world = root.find("worldbody")
    assert world is not None
    for body in world.findall("body"):
        walk(body)

    meshes, blob = {}, b""
    for mesh in dict.fromkeys(g["mesh"] for g in geoms):
        path = source.parent / "assets" / files[mesh]
        verts, faces = weld(*(read_obj if path.suffix == ".obj" else read_stl)(path))
        if len(faces) > SMALL:
            keep = max(KEEP, SMALL / len(faces))
            verts, faces = fast_simplification.simplify(verts, faces, 1 - keep)
        low, size = verts.min(0), float((verts.max(0) - verts.min(0)).max())
        meshes[mesh] = {"offset": len(blob), "vertices": len(verts), "triangles": len(faces),
                        "low": low.round(6).tolist(), "size": round(size, 6)}
        blob += np.round((verts - low) / size * 65535).astype("<u2").tobytes()
        blob += np.asarray(faces).astype("<u2").tobytes()
    header = json.dumps({"bodies": names, "geoms": geoms, "meshes": meshes}).encode()
    header += b" " * (-len(header) % 4)
    out = ROOT / "document" / "public" / "robots" / f"{name}.bin"
    out.write_bytes(struct.pack("<I", len(header)) + header + blob)

    text = re.sub(r"\s*<mesh\b[^>]*>", "", text)
    text = re.sub(r'\s*<geom\b[^>]*(class="visual"|type="mesh")[^>]*/>', "", text)
    text = text.replace("<worldbody>", f"<worldbody>\n    {FLOOR}")
    # The original stops the contact solver after a few iterations to suit GPUs. Unconverged
    # forces differ between builds of MuJoCo, so Python and the browser would drift apart.
    limits = r'\biterations="\d+" ls_iterations="\d+"'
    text = re.sub(limits, 'iterations="50" ls_iterations="50"', text)
    if 'timestep=' not in text:
        text = text.replace("<option ", '<option timestep="0.004" ', 1)
    if scene:
        pairs = re.search(r"  <contact>.*?</contact>\n", scene.read_text(), re.DOTALL)
        assert pairs is not None
        text = text.replace("</mujoco>", f"\n{pairs.group()}</mujoco>")
    note = (f"<!-- Physics of {source.name} from MuJoCo Menagerie, packed by tools/pack_robot.py. "
            f"License: third_party/{source.parent.name}/LICENSE -->\n")
    (ROOT / "configs" / "envs" / f"{name}.xml").write_text(note + text)
    print(name, len(names), "bodies", len(geoms), "geoms", out.stat().st_size // 1024, "KB",
          sum(m["triangles"] for m in meshes.values()), "triangles")


if __name__ == "__main__":
    pack(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]) if len(sys.argv) > 3 else None)
