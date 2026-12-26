"""Fine display meshes of the COBOTTA (CVR038) from DENSO WAVE's CAD, one STL per link in the link's own frame:
one/robots/manipulators/denso/cvr038/meshes/visual/. The model draws them when they are there and keeps colliding as
the coarse meshes of DENSO's ROS description (meshes/*.stl).

    py -3.12 tools/cvr038_cad_to_stl.py <cvr038a1-nv6-nnc-nnnxx-nnnn.stp>

The STEP file (DENSO WAVE's member site, CVR038A1-NV6-NNC) is an assembly of seven parts, one per link, in mm, y up,
the arm at J3 = 90 deg and every other joint at 0. Each part is tessellated (cascadio), taken to the robot's base frame
(x = CAD z, y = CAD x, z = CAD y) and from there into its link's frame at that pose. Prints, per link, the triangle
count and how far the coarse mesh's vertices lie from the new surface.
"""
import os
import sys
import tempfile

import numpy as np

import one.geom.loader as ogl
from one.robots.manipulators.denso.cvr038.cvr038 import CVR038

# the CAD's part of each link, base to flange, and the link's mesh name
PARTS = (("COBOTTA_BASE", "base_link"), ("COBOTTA_J2", "j1"), ("COBOTTA_1STARM", "j2"), ("COBOTTA_J34", "j3"),
         ("COBOTTA_2NDARM", "j4"), ("COBOTTA_J6", "j5"), ("COBOTTA_FRANGE", "j6"))
CAD_QS = np.radians([0.0, 0.0, 90.0, 0.0, 0.0, 0.0])  # the pose the CAD is drawn in
CAD_TO_BASE = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # base xyz from CAD xyz
TOL_LINEAR = 0.05  # mm, the facets off the true surface
TOL_ANGULAR = 0.15  # rad between neighbouring facets of a curved face


def cad_parts(step_path):
    """{part name: (vs in m, CAD frame; fs)} of the STEP assembly."""
    import cascadio
    import trimesh
    with tempfile.TemporaryDirectory() as tmp:
        glb = os.path.join(tmp, "cad.glb")
        cascadio.step_to_glb(step_path, glb, tol_linear=TOL_LINEAR, tol_angular=TOL_ANGULAR)
        scene = trimesh.load(glb)
    out = {}
    for node in scene.graph.nodes_geometry:
        tf, name = scene.graph[node]
        mesh = scene.geometry[name]
        out[name] = (trimesh.transform_points(mesh.vertices, tf), np.asarray(mesh.faces))
    return out


def deviation(vs, fs, points):
    """How far ``points`` lie from the mesh (vs, fs): (mean, largest), m."""
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(vs, np.float32)), o3d.core.Tensor(np.asarray(fs, np.uint32)))
    dist = scene.compute_distance(o3d.core.Tensor(np.asarray(points, np.float32))).numpy()
    return float(dist.mean()), float(dist.max())


def main(step_path):
    arm = CVR038()
    arm.fk(qs=CAD_QS.astype(np.float32))
    mesh_dir = arm.structure.default_mesh_dir
    out_dir = os.path.join(mesh_dir, "visual")
    os.makedirs(out_dir, exist_ok=True)
    parts = cad_parts(step_path)
    for (part, name), lnk in zip(PARTS, arm.runtime_lnks):
        vs, fs = parts[part]
        tf = np.linalg.inv(np.asarray(lnk.wd_tf, np.float64))
        vs = (vs @ CAD_TO_BASE.T) @ tf[:3, :3].T + tf[:3, 3]
        ogl._save_stl(vs, fs, os.path.join(out_dir, name + ".stl"))
        coarse = ogl.load_geometry(os.path.join(mesh_dir, name + ".stl"))
        mean, largest = deviation(vs, fs, coarse.vs)
        lo, hi = vs.min(axis=0), vs.max(axis=0)
        print(f"{name:10s} {len(fs):6d} triangles, {np.round(lo, 4)} .. {np.round(hi, 4)} m; "
              f"the coarse mesh off it by {1e3 * mean:.2f} mm (mean), {1e3 * largest:.2f} mm (largest)")


if __name__ == "__main__":
    main(sys.argv[1])
