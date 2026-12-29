"""truth_map.py: the apartment's obstacles as a top-down 1 cm grid (for scoring only, never seen by the robot).
An obstacle cell: any non-robot, non-floor geom overlapping heights 0.005-0.35 m above the floor there.
Also prints the duck's footprint (its geoms' xy extent in the STAND pose). Writes truth_map.npz."""
import sys, numpy as np, mujoco
from pathlib import Path
SC = Path.home() / "MicroduckLab/repos/microduck_rl/src/mjlab_microduck/robot/microduck/scene_apartment.xml"
m = mujoco.MjModel.from_xml_path(str(SC)); d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, m.key("STAND").id); mujoco.mj_forward(m, d)
RES, X0, X1, Y0, Y1 = 0.01, -4.5, 4.5, -3.5, 3.5
nx, ny = int((X1 - X0) / RES), int((Y1 - Y0) / RES)
occ = np.zeros((ny, nx), bool)
xs = X0 + (np.arange(nx) + 0.5) * RES; ys = Y0 + (np.arange(ny) + 0.5) * RES
GX, GY = np.meshgrid(xs, ys)
# the robot's bodies: the free body's subtree
root = [b for b in range(m.nbody) if m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE][0]
def in_robot(b):
    while b != 0:
        if b == root: return True
        b = m.body_parentid[b]
    return False
rob = [g for g in range(m.ngeom) if in_robot(m.geom_bodyid[g])]
pts = []
for g in rob:
    c, R, s = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
    r = m.geom_rbound[g]
    pts += [c[:2] + [r, 0], c[:2] - [r, 0], c[:2] + [0, r], c[:2] - [0, r]]
pts = np.array(pts); tr = d.xpos[root]
print("trunk", tr.round(3), "robot xy extent rel. trunk: x %.3f..%.3f y %.3f..%.3f (rbound, loose)" % (*(pts[:, 0].min() - tr[0], pts[:, 0].max() - tr[0]), *(pts[:, 1].min() - tr[1], pts[:, 1].max() - tr[1])))
# tighter: AABB of box/capsule/mesh geoms via mj_geomDistance would be overkill; use vertex extents of collision geoms
ext = []
for g in rob:
    if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0: continue
    c, R, s, t = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g], m.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        v = m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]: m.mesh_vertadr[m.geom_dataid[g]] + m.mesh_vertnum[m.geom_dataid[g]]]
        ext.append(v @ R.T + c)
    elif t == mujoco.mjtGeom.mjGEOM_BOX:
        cs = np.array([[a, b, e] for a in (-1, 1) for b in (-1, 1) for e in (-1, 1)]) * s
        ext.append(cs @ R.T + c)
    else:
        r = s[0]; ext.append(np.array([c + [r, r, 0], c - [r, r, 0]]))
E = np.vstack(ext)
print("robot collision extent rel. trunk: x %.3f..%.3f  y %.3f..%.3f  z(abs) %.3f..%.3f" % (E[:, 0].min() - tr[0], E[:, 0].max() - tr[0], E[:, 1].min() - tr[1], E[:, 1].max() - tr[1], E[:, 2].min(), E[:, 2].max()))
n = 0
shapes = []
for g in range(m.ngeom):
    if g in rob or m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0: continue
    t, c, R, s = m.geom_type[g], d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
    # vertical extent
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        zh = np.abs(R[2]) @ s
    elif t in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
        zh = abs(R[2, 2]) * s[1] + (s[0] if t == mujoco.mjtGeom.mjGEOM_CAPSULE else 0) + np.hypot(R[2, 0], R[2, 1]) * s[0]
    elif t == mujoco.mjtGeom.mjGEOM_PLANE:
        continue
    else:
        zh = m.geom_rbound[g]
    lo, hi = c[2] - zh, c[2] + zh
    if hi < 0.005 or lo > 0.35: continue          # floor slabs / high shelves
    P = np.stack([GX - c[0], GY - c[1], np.full_like(GX, np.clip(0.1, lo, hi) - c[2])], -1) @ R  # into the geom frame
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        inside = (np.abs(P[..., 0]) <= s[0]) & (np.abs(P[..., 1]) <= s[1])
    elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        inside = np.hypot(P[..., 0], P[..., 1]) <= s[0]
    elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        q = P.copy(); q[..., 2] = np.clip(q[..., 2], -s[1], s[1]); inside = np.hypot(P[..., 0], P[..., 1]) <= s[0]
    elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
        inside = np.hypot(GX - c[0], GY - c[1]) <= s[0]
    elif t == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        inside = (P[..., 0] / s[0]) ** 2 + (P[..., 1] / s[1]) ** 2 <= 1
    else:
        print("skip geom type", t, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)); continue
    occ |= inside; n += 1
    # exact footprint as a convex polygon in xy (boxes rotated about z; round things as 24-gons) for scoring
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        loc = np.array([[a * s[0], b * s[1], 0] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    else:
        rr = s[0] if t != mujoco.mjtGeom.mjGEOM_ELLIPSOID else None
        an = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        loc = np.stack([np.cos(an) * (rr or s[0]), np.sin(an) * (rr or s[1]), 0 * an], -1)
    poly = (loc @ R.T + c)[:, :2]
    b = m.geom_bodyid[g]
    movable = bool(m.body_jntnum[b]) and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE
    shapes.append((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"g{g}", poly, movable))
print("obstacle geoms", n, "occupied %.1f%%" % (100 * occ.mean()))
# drops: no walkable floor (a colliding geom whose top is within 1 cm of z=0) under the cell
floor = np.zeros_like(occ)
for g in range(m.ngeom):
    if g in rob or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX or m.geom_contype[g] == 0: continue
    c, s_ = d.geom_xpos[g], m.geom_size[g]
    if abs(c[2] + s_[2]) < 0.01:
        floor |= (np.abs(GX - c[0]) <= s_[0]) & (np.abs(GY - c[1]) <= s_[1])
drop = ~floor
print("drop cells inside the flat: %.2f m2" % (drop[(GX > -4) & (GX < 4) & (GY > -3) & (GY < 3)].sum() * RES * RES))
out = Path(__file__).with_name("truth_map.npz")
np.savez_compressed(out, occ=occ, drop=drop, res=RES, x0=X0, y0=Y0)
import pickle
pickle.dump(shapes, open(out.with_name("truth_shapes.pkl"), "wb"))
print("shapes", len(shapes), "movable", [n_ for n_, _, mv in shapes if mv])
import cv2
img = np.where(occ, 0, 255).astype(np.uint8); img = np.stack([img, img, img], -1); img[drop] = (0, 0, 255); img = img[::-1]
cv2.imwrite(str(out.with_suffix(".png")), img); print(out)
