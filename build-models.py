#!/usr/bin/env python3
"""Pack the 3D models in models/ into models.js, so the page still works when opened straight from disk.

Each Poly Haven glTF is shrunk on the way:
  - positions -> int16 and normals -> int8 (KHR_mesh_quantization, which three.js reads natively),
    with a child node carrying the scale/offset that undoes it
  - 32-bit indices -> 16-bit where they fit
  - textures re-encoded as JPEG, small props at 512 px
The horse .glb is packed as-is.

    python3 build-models.py      (needs Pillow)
"""
import base64
import io
import json
import struct
from array import array
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
SRC = HERE / "models"
OUT = HERE / "models.js"

# name -> max texture size. Bigger pieces of furniture keep 1K.
POLYHAVEN = {
    "ArmChair_01": 1024, "GreenChair_01": 1024, "sofa_02": 1024, "round_wooden_table_01": 1024,
    "vintage_cabinet_01": 1024, "book_encyclopedia_set_01": 512, "fancy_picture_frame_01": 512,
    "fancy_picture_frame_02": 512, "mantel_clock_01": 512, "magnifying_glass_01": 512,
    "chemistry_set": 512, "vintage_oil_lamp": 512, "tea_set_01": 512,
}
GLB = {"horse": "horse/horse.glb"}

FMT = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read_accessor(j, bins, i):
    a = j["accessors"][i]
    bv = j["bufferViews"][a["bufferView"]]
    n, comp = NCOMP[a["type"]], a["componentType"]
    size = struct.calcsize(FMT[comp])
    stride = bv.get("byteStride") or n * size
    raw = bins[bv["buffer"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    out = array(FMT[comp])
    if stride == n * size:
        out.frombytes(raw[off:off + a["count"] * stride])
    else:
        for k in range(a["count"]):
            out.frombytes(raw[off + k * stride: off + k * stride + n * size])
    return out, a


class Writer:
    def __init__(self):
        self.buf = bytearray()
        self.views, self.accessors = [], []

    def add(self, data: bytes, stride=None, target=None):
        while len(self.buf) % 4:
            self.buf.append(0)
        v = {"buffer": 0, "byteOffset": len(self.buf), "byteLength": len(data)}
        if stride:
            v["byteStride"] = stride
        if target:
            v["target"] = target
        self.buf += data
        self.views.append(v)
        return len(self.views) - 1

    def accessor(self, view, comp, count, typ, normalized=False, mn=None, mx=None):
        a = {"bufferView": view, "componentType": comp, "count": count, "type": typ}
        if normalized:
            a["normalized"] = True
        if mn is not None:
            a["min"], a["max"] = mn, mx
        self.accessors.append(a)
        return len(self.accessors) - 1


def pack_polyhaven(name, maxsize):
    d = SRC / name
    j = json.loads((d / "model.gltf").read_text())
    bins = [(d / b["uri"]).read_bytes() for b in j["buffers"]]
    w = Writer()
    new_meshes_transform = {}

    for mi, mesh in enumerate(j["meshes"]):
        # one uniform scale per mesh so a single node transform undoes the quantization
        lo, hi = [1e30] * 3, [-1e30] * 3
        for p in mesh["primitives"]:
            a = j["accessors"][p["attributes"]["POSITION"]]
            lo = [min(lo[k], a["min"][k]) for k in range(3)]
            hi = [max(hi[k], a["max"][k]) for k in range(3)]
        c = [(lo[k] + hi[k]) / 2 for k in range(3)]
        s = max((hi[k] - lo[k]) / 2 for k in range(3)) or 1.0
        new_meshes_transform[mi] = (c, s)
        for p in mesh["primitives"]:
            attrs = {}
            for key, idx in p["attributes"].items():
                vals, a = read_accessor(j, bins, idx)
                cnt = a["count"]
                if key == "POSITION":
                    q = array("h")
                    for k in range(cnt):
                        for t in range(3):
                            q.append(max(-32767, min(32767, round((vals[k * 3 + t] - c[t]) / s * 32767))))
                        q.append(0)
                    mn = [min(q[k * 4 + t] for k in range(cnt)) for t in range(3)]
                    mx = [max(q[k * 4 + t] for k in range(cnt)) for t in range(3)]
                    v = w.add(q.tobytes(), stride=8, target=34962)
                    attrs[key] = w.accessor(v, 5122, cnt, "VEC3", True, mn, mx)
                elif key == "NORMAL":
                    q = array("b")
                    for k in range(cnt):
                        for t in range(3):
                            q.append(max(-127, min(127, round(vals[k * 3 + t] * 127))))
                        q.append(0)
                    v = w.add(q.tobytes(), stride=4, target=34962)
                    attrs[key] = w.accessor(v, 5120, cnt, "VEC3", True)
                else:
                    v = w.add(vals.tobytes(), target=34962)
                    attrs[key] = w.accessor(v, a["componentType"], cnt, a["type"], a.get("normalized", False),
                                            a.get("min"), a.get("max"))
            p["attributes"] = attrs
            if "indices" in p:
                vals, a = read_accessor(j, bins, p["indices"])
                if a["componentType"] == 5125 and max(vals) < 65536:
                    vals = array("H", vals)
                comp = 5123 if vals.typecode == "H" else a["componentType"]
                v = w.add(vals.tobytes(), target=34963)
                p["indices"] = w.accessor(v, comp, a["count"], "SCALAR")

    # move each mesh onto a child node that carries the dequantizing transform
    for ni, node in enumerate(list(j["nodes"])):
        if "mesh" not in node:
            continue
        mi = node.pop("mesh")
        c, s = new_meshes_transform[mi]
        child = {"name": (node.get("name") or name) + "_q", "mesh": mi, "translation": c, "scale": [s, s, s]}
        node.setdefault("children", []).append(len(j["nodes"]))
        j["nodes"].append(child)

    # textures: re-encode, embed as data URIs
    for img in j.get("images", []):
        im = Image.open(d / img["uri"])
        if max(im.size) > maxsize:
            im.thumbnail((maxsize, maxsize), Image.LANCZOS)
        b = io.BytesIO()
        im.convert("RGB").save(b, "JPEG", quality=80, optimize=True)
        img["uri"] = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
        img.pop("mimeType", None)

    j["bufferViews"], j["accessors"] = w.views, w.accessors
    j["buffers"] = [{"byteLength": len(w.buf), "uri": "data:application/octet-stream;base64," + base64.b64encode(bytes(w.buf)).decode()}]
    j.setdefault("extensionsUsed", []).append("KHR_mesh_quantization")
    j.setdefault("extensionsRequired", []).append("KHR_mesh_quantization")
    return j


def main():
    parts = {}
    for name, size in POLYHAVEN.items():
        parts[name] = json.dumps(pack_polyhaven(name, size), separators=(",", ":"))
        print(f"{name:28s} {len(parts[name]) / 1e6:5.2f} MB")
    glbs = {}
    for name, path in GLB.items():
        glbs[name] = base64.b64encode((SRC / path).read_bytes()).decode()
        print(f"{name:28s} {len(glbs[name]) / 1e6:5.2f} MB")
    with OUT.open("w") as f:
        f.write("// 3D models for 221B Baker Street, packed so the page works when opened straight from disk.\n"
                "// Furniture and props: Poly Haven (polyhaven.com), CC0. Horse: Quaternius (quaternius.com), CC0.\n"
                "// Generated by build-models.py from models/ - edit there, not here.\n")
        f.write("window.MODELS = {\n")
        for name, s in parts.items():
            f.write(f"{json.dumps(name)}: {s},\n")
        f.write("};\nwindow.MODEL_GLB = {\n")
        for name, s in glbs.items():
            f.write(f"{json.dumps(name)}: {json.dumps(s)},\n")
        f.write("};\n")
    print(f"wrote {OUT.name}: {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
