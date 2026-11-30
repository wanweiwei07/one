"""Mesh file loading: ``load_geometry(path)`` reads STL (ascii/binary) and
DAE into in-house (vertices, faces) geometry; ``load_dae_parts(path)`` keeps
the per-material colors of a DAE for display. Use these instead of
trimesh.load / open3d for reading meshes into the `one` pipeline.
(URDF/xacro robot assets are loaded by one/robots/base/urdf_loader.)"""
import os
import xml.etree.ElementTree as ET
import struct
import numpy as np
import one.geom.geometry as osg


def load_geometry(path):
    if path in osg._geom_cache:
        return osg._geom_cache[path]
    ext = os.path.splitext(path)[1].lower()
    if ext == ".stl":
        vs, fs = _load_stl(path)
    elif ext == ".dae":
        vs, fs = _load_dae(path)
    else:
        raise ValueError(f"Unsupported geom format: {ext}")
    geometry = osg.gen_geom_from_raw(vs, fs)
    osg._geom_cache[path] = geometry
    return geometry


# ==============================
# STL Loader and Saver
# ==============================
def _load_stl(path):
    with open(path, "rb") as f:
        f.read(80)  # ignore header
        tri_count_bytes = f.read(4)
        if len(tri_count_bytes) < 4:
            raise ValueError("Invalid STL file")
        tri_count = struct.unpack("<I", tri_count_bytes)[0]
        # Expected binary size = 84 + M * 50
        file_size = os.path.getsize(path)
        expected = 84 + tri_count * 50
        if file_size == expected:
            return _load_stl_binary(path, tri_count)
        else:
            return _load_stl_ascii(path)


def _save_stl(vs, fs, filename):
    """Save geom to binary STL file."""
    vs = np.asarray(vs, dtype=np.float32)
    fs = np.asarray(fs, dtype=np.int32)
    with open(filename, "wb") as f:
        # 80-byte header
        header = b"ONE geom binary STL"
        f.write(header.ljust(80, b"\0"))
        # number of triangles
        f.write(struct.pack("<I", len(fs)))
        for face in fs:
            v0, v1, v2 = vs[face]
            # compute normal
            normal = np.cross(v1 - v0, v2 - v0)
            n = np.linalg.norm(normal)
            if n > 1e-12:
                normal /= n
            else:
                normal[:] = 0.0
            # write normal + vertices
            f.write(struct.pack("<3f", *normal))
            f.write(struct.pack("<3f", *v0))
            f.write(struct.pack("<3f", *v1))
            f.write(struct.pack("<3f", *v2))
            # attribute byte count (always 0)
            f.write(struct.pack("<H", 0))


_STL_RECORD = np.dtype([("normal", "<f4", (3,)), ("vs", "<f4", (3, 3)),
                        ("attr", "<u2")])   # 50 bytes per triangle


def _load_stl_binary(path, tri_count):
    """All triangles in one read (a per-triangle Python loop took ~1 s per
    600k triangles)."""
    recs = np.fromfile(path, dtype=_STL_RECORD, count=tri_count, offset=84)
    vs = np.ascontiguousarray(recs["vs"].reshape(-1, 3), dtype=np.float32)
    fs = np.arange(tri_count * 3, dtype=np.int32).reshape(-1, 3)
    return vs, fs


def _load_stl_ascii(path):
    vs = []
    fs = []
    current_face = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("vertex"):
                _, x, y, z = line.split()
                current_face.append([float(x), float(y), float(z)])
            elif line.startswith("endfacet"):
                i0 = len(vs) + 0
                i1 = len(vs) + 1
                i2 = len(vs) + 2
                vs.extend(current_face)
                fs.append([i0, i1, i2])
                current_face = []
    return (np.array(vs, dtype=np.float32),
            np.array(fs, dtype=np.int32))


# ==============================
# DAE Loader
# ==============================
def load_dae_parts(path):
    """DAE -> [(vs, fs, rgb)], one part per material group, in the file frame.

    For display only: keeps the per-material colors of the file (rgb is the
    material's diffuse color, or None if it has none). Node transforms of the
    visual scene are applied. ``load_geometry`` returns the same triangles
    merged into one geometry (used for collision etc.)."""
    root = ET.parse(path).getroot()
    ns = {"c": root.tag[1:root.tag.find("}")]}  # COLLADA namespace

    # material id -> diffuse rgb
    eff_rgb = {}
    for eff in root.findall(".//c:effect", ns):
        c = eff.find(".//c:diffuse/c:color", ns)
        if c is not None:
            eff_rgb[eff.attrib["id"]] = np.array(c.text.split(), np.float32)[:3]
    mat_rgb = {}
    for m in root.findall(".//c:library_materials/c:material", ns):
        ie = m.find("c:instance_effect", ns)
        if ie is not None:
            mat_rgb[m.attrib["id"]] = eff_rgb.get(ie.attrib["url"].lstrip("#"))
    # geometry id -> list of (node transform, {material symbol: material id})
    instances = {}

    def walk(node, T):
        mtx = node.find("c:matrix", ns)
        if mtx is not None:
            T = T @ np.array(mtx.text.split(), np.float64).reshape(4, 4)
        for ig in node.findall("c:instance_geometry", ns):
            sym = {im.attrib["symbol"]: im.attrib["target"].lstrip("#")
                   for im in ig.findall(".//c:instance_material", ns)}
            instances.setdefault(ig.attrib["url"].lstrip("#"), []).append((T, sym))
        for child in node.findall("c:node", ns):
            walk(child, T)

    for vscene in root.findall(".//c:library_visual_scenes/c:visual_scene", ns):
        for node in vscene.findall("c:node", ns):
            walk(node, np.eye(4))
    parts = []
    for geom in root.findall(".//c:library_geometries/c:geometry", ns):
        mesh = geom.find("c:mesh", ns)
        if mesh is None:
            continue
        src = {s.attrib["id"]: s for s in mesh.findall("c:source", ns)}
        vin = mesh.find("c:vertices/c:input[@semantic='POSITION']", ns)
        vs = np.array(src[vin.attrib["source"].lstrip("#")].find("c:float_array", ns).text.split(),
                      np.float64).reshape(-1, 3)
        groups = []  # (faces, material symbol)
        for prim in mesh.findall("c:triangles", ns) + mesh.findall("c:polylist", ns):
            p = prim.find("c:p", ns)
            if p is None or not p.text:
                continue
            ins = prim.findall("c:input", ns)
            stride = max(int(i.attrib.get("offset", 0)) for i in ins) + 1
            off = next(int(i.attrib.get("offset", 0)) for i in ins if i.attrib["semantic"] == "VERTEX")
            idx = np.array(p.text.split(), np.int64).reshape(-1, stride)[:, off]
            vc = prim.find("c:vcount", ns)
            if vc is None:  # triangles
                fs = idx.reshape(-1, 3)
            else:  # polylist: fan-triangulate each polygon
                counts = np.array(vc.text.split(), np.int64)
                starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
                fs = np.array([(idx[s], idx[s + k], idx[s + k + 1])
                               for s, n in zip(starts, counts) for k in range(1, n - 1)], np.int64)
            groups.append((fs, prim.attrib.get("material")))
        for T, sym in instances.get(geom.attrib["id"], [(np.eye(4), {})]):
            tvs = (vs @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
            for fs, msym in groups:
                parts.append((tvs, fs.astype(np.int32), mat_rgb.get(sym.get(msym, msym))))
    if not parts:
        raise ValueError(f"no triangle/polylist geometry found in {path}")
    return parts


def _load_dae(path):
    """All parts of ``load_dae_parts`` merged into one (vs, fs)."""
    vs_list, fs_list, n = [], [], 0
    for vs, fs, _ in load_dae_parts(path):
        vs_list.append(vs)
        fs_list.append(fs + n)
        n += len(vs)
    return (np.concatenate(vs_list).astype(np.float32),
            np.concatenate(fs_list).astype(np.int32))
