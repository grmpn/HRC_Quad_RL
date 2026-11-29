"""Diagnose why a mesh is drawn in the wrong place.

Run next to leg.xml (same folder as leg_test.py):
    python check_meshes.py

For each STL it prints the bounding box, signed volume, centroid, and how many edges are "open"
(not shared by exactly two triangles). Then it prints what MuJoCo decided for the same mesh.
For a healthy mesh, MuJoCo's geom_pos equals the STL centroid (link frame == body frame here).
"""
import os
import struct
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def read_stl(path):
    raw = open(path, "rb").read()
    n = struct.unpack("<I", raw[80:84])[0]
    if 84 + 50 * n == len(raw):                       # binary STL
        dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        return np.frombuffer(raw, dt, count=n, offset=84)["v"].astype(np.float64)
    tris = []                                          # ASCII STL
    verts = []
    for line in raw.decode(errors="ignore").splitlines():
        p = line.split()
        if p and p[0] == "vertex":
            verts.append([float(x) for x in p[1:4]])
    return np.array(verts).reshape(-1, 3, 3)


def analyze(tri):
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    vol6 = np.einsum("ij,ij->i", a, np.cross(b, c))     # 6 * signed tetra volume
    vol = vol6.sum() / 6
    cen = ((a + b + c) * vol6[:, None]).sum(0) / (4 * vol6.sum()) if abs(vol) > 1e-15 else np.full(3, np.nan)
    # open-edge count
    key = lambda p: tuple(np.round(p, 6))
    edges = {}
    for t in tri:
        for i in range(3):
            e = tuple(sorted((key(t[i]), key(t[(i + 1) % 3]))))
            edges[e] = edges.get(e, 0) + 1
    open_edges = sum(1 for v in edges.values() if v != 2)
    return vol, cen, open_edges


def main():
    xml_path = os.path.join(HERE, "leg.xml")
    root = ET.parse(xml_path).getroot()
    meshdir = root.find("compiler").get("meshdir", "")
    stl = {}
    for m in root.iter("mesh"):
        path = os.path.join(HERE, meshdir, m.get("file"))
        print(f"--- {m.get('name')}: {os.path.normpath(path)}")
        if not os.path.isfile(path):
            print("    FILE NOT FOUND")
            continue
        tri = read_stl(path)
        vol, cen, open_edges = analyze(tri)
        lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
        print(f"    triangles {len(tri)}   bbox min {np.round(lo,4)}  max {np.round(hi,4)}  (meters if ~0.1-0.3)")
        print(f"    signed volume {vol:.4e} m^3  ({'INVERTED winding' if vol < 0 else 'ok sign'})")
        print(f"    centroid {np.round(cen,5)}   open/non-manifold edges: {open_edges}")
        stl[m.get("name")] = cen

    try:
        import mujoco
    except ImportError:
        return
    try:
        model = mujoco.MjModel.from_xml_path(xml_path)
    except Exception as e:
        print("MuJoCo could not load the model:", e)
        return
    print("\n--- What MuJoCo used (geom_pos = offset of the recentered mesh, in the body frame)")
    for g in range(model.ngeom):
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, model.geom_dataid[g])
            body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g])
            print(f"    mesh {mesh:10s} on body {body:6s} geom_pos {np.round(model.geom_pos[g],5)} "
                  f"geom_quat {np.round(model.geom_quat[g],3)}   STL centroid {np.round(stl.get(mesh, [np.nan]*3),5)}")
    print("\nIf geom_pos and the STL centroid disagree for a mesh, MuJoCo mis-centered that mesh.")


if __name__ == "__main__":
    main()
