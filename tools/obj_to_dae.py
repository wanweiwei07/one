"""OBJ (+ MTL) -> COLLADA (.dae) with one triangle group per material, for robot link meshes.

`one.geom.loader` reads STL and DAE.  A vendor mesh that comes as OBJ with several materials (a white cover and
metal parts, say) keeps its colors when it is converted to DAE: `SceneObject.from_file` then makes one visual per
material (see `load_dae_parts`).  Vertices are kept as they are (file frame, no scaling); polygons are split into
triangles as fans; normals and texture coordinates are dropped.

    py -3.12 tools/obj_to_dae.py link1.obj link1.dae          one file
    py -3.12 tools/obj_to_dae.py <folder of .obj> <folder>    every .obj of a folder
"""
import os
import sys


def read_mtl(path):
    """material name -> diffuse rgb (Kd)"""
    rgb, name = {}, None
    if not os.path.exists(path):
        return rgb
    for line in open(path, encoding="utf-8", errors="replace"):
        t = line.split()
        if not t:
            continue
        if t[0] == "newmtl":
            name = " ".join(t[1:])
        elif t[0] == "Kd" and name is not None:
            rgb[name] = tuple(float(x) for x in t[1:4])
    return rgb


def read_obj(path):
    """-> vertices [(x, y, z)], {material name: [(i, j, k)]} (0-based), material colors"""
    vs, groups, mats, cur = [], {}, {}, "default"
    for line in open(path, encoding="utf-8", errors="replace"):
        t = line.split()
        if not t:
            continue
        if t[0] == "v":
            vs.append(tuple(float(x) for x in t[1:4]))
        elif t[0] == "mtllib":
            mats.update(read_mtl(os.path.join(os.path.dirname(path), " ".join(t[1:]))))
        elif t[0] == "usemtl":
            cur = " ".join(t[1:])
        elif t[0] == "f":
            idx = [int(w.split("/")[0]) for w in t[1:]]
            idx = [i - 1 if i > 0 else len(vs) + i for i in idx]
            for k in range(1, len(idx) - 1):
                groups.setdefault(cur, []).append((idx[0], idx[k], idx[k + 1]))
    return vs, groups, mats


def write_dae(path, vs, groups, mats):
    ident = lambda s: "".join(c if c.isalnum() else "_" for c in s)
    out = ['<?xml version="1.0" encoding="utf-8"?>',
           '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">',
           '  <asset><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>', '  <library_effects>']
    for name in groups:
        r, g, b = mats.get(name, (0.8, 0.8, 0.8))
        out.append('    <effect id="%s-effect"><profile_COMMON><technique sid="common"><phong><diffuse><color>%.6f %.6f %.6f 1</color>'
                   '</diffuse></phong></technique></profile_COMMON></effect>' % (ident(name), r, g, b))
    out += ['  </library_effects>', '  <library_materials>']
    for name in groups:
        out.append('    <material id="%s" name="%s"><instance_effect url="#%s-effect"/></material>' % (ident(name), ident(name), ident(name)))
    out += ['  </library_materials>', '  <library_geometries>', '    <geometry id="mesh" name="mesh"><mesh>',
            '      <source id="mesh-positions"><float_array id="mesh-positions-array" count="%d">%s</float_array>' % (
                3 * len(vs), " ".join("%.6f %.6f %.6f" % v for v in vs)),
            '        <technique_common><accessor source="#mesh-positions-array" count="%d" stride="3"><param name="X" type="float"/>'
            '<param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>' % len(vs),
            '      <vertices id="mesh-vertices"><input semantic="POSITION" source="#mesh-positions"/></vertices>']
    for name, fs in groups.items():
        out.append('      <triangles material="%s" count="%d"><input semantic="VERTEX" source="#mesh-vertices" offset="0"/><p>%s</p></triangles>' % (
            ident(name), len(fs), " ".join("%d %d %d" % f for f in fs)))
    out += ['    </mesh></geometry>', '  </library_geometries>', '  <library_visual_scenes><visual_scene id="scene"><node id="node">',
            '    <instance_geometry url="#mesh"><bind_material><technique_common>']
    for name in groups:
        out.append('      <instance_material symbol="%s" target="#%s"/>' % (ident(name), ident(name)))
    out += ['    </technique_common></bind_material></instance_geometry>', '  </node></visual_scene></library_visual_scenes>',
            '  <scene><instance_visual_scene url="#scene"/></scene>', '</COLLADA>']
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


def convert(src, dst):
    vs, groups, mats = read_obj(src)
    if not groups:
        raise ValueError("no faces in " + src)
    write_dae(dst, vs, groups, mats)
    return len(vs), {name: len(fs) for name, fs in groups.items()}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1:]
    if os.path.isdir(src):
        os.makedirs(dst, exist_ok=True)
        for name in sorted(os.listdir(src)):
            if name.lower().endswith(".obj"):
                print(name, *convert(os.path.join(src, name), os.path.join(dst, name[:-4] + ".dae")))
    else:
        print(os.path.basename(src), *convert(src, dst))
