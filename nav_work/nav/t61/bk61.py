"""t61/bk61.py = t60/bk60.py with (1) plan dir t61 (T60D env still overrides), (2) 11-column animal state (plan61: + fold): the bird wing pose is
the blend fold * folded + (1 - fold) * flap(wing) (smooth 0.05 s fold <-> flap transitions); 10-column plans behave exactly as bk60.
Original: t60/bk60.py TAG A B OUTDIR : build the BACKYARD of plan/TAG.{json,npz} (plan60.py) in Blender (bpy 5, EEVEE) and render frames A..B-1.
Run with ~/MicroduckLab/.venvs/blender/bin/python. Per frame writes OUTDIR/{rgb,cls,sha,shb}/NNNNNN.png:
  rgb : the picture (EEVEE, AgX), camera = twin head camera intrinsics (f 434.558 px, 360 x 640 portrait, principal point at the centre)
  cls : truth, emission colour per object class (no AA, 1 sample, Standard view): static black, plant (0,1,0), leaf (0,0,1),
        animal k: (1,0,0) (1,1,0) (1,0,1) (1,1,1)
  sha / shb : white-diffuse lit pass WITH / WITHOUT shadows cast by plants + falling leaves (static px darker in sha = plant shadow, neutral)
Resumable: frames whose 4 files exist are skipped. Env BK_SAMPLES (RGB TAA samples, default 12), BK_NOSHADOW=1 skips sha/shb."""
import sys, os, json, time
import numpy as np
import bpy
from mathutils import Matrix

N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = os.environ.get('T60D', f'{N}/t61'); TEX = f'{N}/t60/tex'   # T60D: smoke tests only
tag, A, B, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
P = json.load(open(f'{D}/plan/{tag}.json')); Z = dict(np.load(f'{D}/plan/{tag}.npz'))
rng = np.random.default_rng([P['seed'], 61])
SAMPLES = int(os.environ.get('BK_SAMPLES', '12')); NOSH = os.environ.get('BK_NOSHADOW') == '1'
F_PX = 434.55844123; W_, H_ = 360, 640
CLS = dict(static=(0, 0, 0), plant=(0, 1, 0), leaf=(0, 0, 1))
ACOL = [(1, 0, 0), (1, 1, 0), (1, 0, 1), (1, 1, 1)]

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene; vl = bpy.context.view_layer
sc.render.engine = 'BLENDER_EEVEE' if 'BLENDER_EEVEE' in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items] else 'BLENDER_EEVEE_NEXT'
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W_, H_, 100
sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_mode = 'RGB'; sc.render.image_settings.compression = 15
sc.eevee.taa_render_samples = SAMPLES


# ------------------------------------------------------------------ materials
def nodes(m): m.use_nodes = True; return m.node_tree.nodes, m.node_tree.links


def mat_tex(name, file, size, rough=0.8, tint=(1, 1, 1)):
    m = bpy.data.materials.new(name); nd, lk = nodes(m); b = nd['Principled BSDF']
    t = nd.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(f'{TEX}/{file}.jpg', check_existing=True); t.projection = 'BOX'; t.projection_blend = 0.3
    mp = nd.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (1 / size, 1 / size, 1 / size)
    tc = nd.new('ShaderNodeTexCoord'); lk.new(tc.outputs['Object'], mp.inputs['Vector']); lk.new(mp.outputs['Vector'], t.inputs['Vector'])
    mix = nd.new('ShaderNodeMix'); mix.data_type = 'RGBA'; mix.blend_type = 'MULTIPLY'; mix.inputs['Factor'].default_value = 1.0
    mix.inputs[7].default_value = (*tint, 1); lk.new(t.outputs['Color'], mix.inputs[6]); lk.new(mix.outputs[2], b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = rough
    return m


def mat_vcol(name, rough=0.7, noise=0.0):
    m = bpy.data.materials.new(name); nd, lk = nodes(m); b = nd['Principled BSDF']
    at = nd.new('ShaderNodeVertexColor'); at.layer_name = 'Col'
    if noise > 0:   # fur / leaf texture: multiply by a noise
        nz = nd.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 120.0; nz.inputs['Detail'].default_value = 4
        mr = nd.new('ShaderNodeMapRange'); mr.inputs['To Min'].default_value = 1 - noise; mr.inputs['To Max'].default_value = 1 + noise * 0.5
        lk.new(nz.outputs['Fac'], mr.inputs['Value'])
        mix = nd.new('ShaderNodeMix'); mix.data_type = 'RGBA'; mix.blend_type = 'MULTIPLY'; mix.inputs['Factor'].default_value = 1.0
        lk.new(at.outputs['Color'], mix.inputs[6]); lk.new(mr.outputs['Result'], mix.inputs[7]); lk.new(mix.outputs[2], b.inputs['Base Color'])
    else: lk.new(at.outputs['Color'], b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = rough
    return m


def mat_rgb(name, rgb, rough=0.6):
    m = bpy.data.materials.new(name); nd, _ = nodes(m); b = nd['Principled BSDF']; b.inputs['Base Color'].default_value = (*rgb, 1); b.inputs['Roughness'].default_value = rough
    return m


M_TRUTH = bpy.data.materials.new('truth'); nd, lk = nodes(M_TRUTH); nd.remove(nd['Principled BSDF'])
oi = nd.new('ShaderNodeObjectInfo'); em = nd.new('ShaderNodeEmission'); lk.new(oi.outputs['Color'], em.inputs['Color']); em.inputs['Strength'].default_value = 1.0
lk.new(em.outputs['Emission'], nd['Material Output'].inputs['Surface'])
M_WHITE = mat_rgb('white', (0.8, 0.8, 0.8), 1.0)


# ------------------------------------------------------------------ mesh helpers
def mesh_obj(name, V, F, col=None, mat=None, cls='static', aid=None):
    me = bpy.data.meshes.new(name); V = np.asarray(V, np.float32); F = np.asarray(F, np.int32)
    me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel())
    k = F.shape[1]; me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.ravel())
    me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, k, dtype=np.int32)); me.polygons.foreach_set('loop_total', np.full(len(F), k, np.int32))
    me.update(calc_edges=True); me.validate()
    if col is not None:
        ca = me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT'); c4 = np.c_[np.asarray(col, np.float32), np.ones(len(V), np.float32)]
        ca.data.foreach_set('color', c4.ravel())
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob)
    if mat is not None: ob.data.materials.append(mat)
    setcls(ob, cls, aid); return ob


def setcls(ob, cls, aid=None):
    ob['cls'] = cls; c = ACOL[aid % 4] if cls == 'animal' else CLS[cls]; ob.color = (*c, 1.0)


def prim(kind, **kw):
    getattr(bpy.ops.mesh, f'primitive_{kind}_add')(**kw); ob = bpy.context.object; return ob


def apply_tf(ob):
    bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True); bpy.context.view_layer.objects.active = ob
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)


def box(name, cx, cy, cz, sx, sy, sz, yaw, mat, cls='static'):
    ob = prim('cube', size=1, location=(cx, cy, cz), rotation=(0, 0, yaw)); ob.scale = (sx, sy, sz); ob.name = name
    apply_tf(ob); ob.data.materials.append(mat); setcls(ob, cls); return ob


def bake_world(ob):
    """apply location too: mesh in world coordinates (object coords = world for the box-projected textures and the wind)"""
    bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True); bpy.context.view_layer.objects.active = ob
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def leaf_quads(cent, nrm, size, rng):
    """leaf cards (4 verts: base, left, tip, right) at centres cent (n,3), facing nrm, random in-plane rotation; returns V, F, s (0 base..1 tip), lid"""
    n = len(cent); a = rng.normal(size=(n, 3)); t1 = np.cross(nrm, a); t1 /= np.linalg.norm(t1, axis=1, keepdims=True) + 1e-9
    t2 = np.cross(nrm, t1); L = size[:, None]; Wd = 0.45 * L
    base = cent - 0.5 * L * t1; tip = cent + 0.5 * L * t1; lft = cent + 0.5 * Wd * t2; rgt = cent - 0.5 * Wd * t2
    V = np.stack([base, lft, tip, rgt], 1).reshape(-1, 3); F = np.arange(4 * n).reshape(n, 4)
    s = np.tile([0.0, 0.5, 1.0, 0.5], n); lid = np.repeat(np.arange(n), 4)
    return V, F, s, lid, np.repeat(nrm, 4, 0)


def green(n, rng, base=(0.12, 0.30, 0.06), var=0.35):
    b = np.array(base); return np.clip(b * (1 + var * rng.uniform(-1, 1, (n, 1))) * (1 + 0.15 * rng.uniform(-1, 1, (n, 3))), 0, 1)


def icosphere(r, sub=2):
    ob = prim('ico_sphere', subdivisions=sub, radius=r); V = np.array([v.co[:] for v in ob.data.vertices]); F = [list(p.vertices) for p in ob.data.polygons]
    bpy.data.objects.remove(ob, do_unlink=True); return V, np.array(F)


WIND = []   # plant meshes: dict(ob, base, w, a, fo, fa, fu, fph, ffq, cx, cy)


def add_wind(ob, base, w, a, fo, fa=None, fu=None, fph=None, ffq=None):
    n = len(base)
    WIND.append(dict(ob=ob, base=base.astype(np.float32), w=w.astype(np.float32), a=float(a), fo=float(fo), ph=float(rng.uniform(0, 6.3)), ph2=float(rng.uniform(0, 6.3)),
                     fa=np.zeros(n, np.float32) if fa is None else fa.astype(np.float32), fu=np.zeros((n, 3), np.float32) if fu is None else fu.astype(np.float32),
                     fph=np.zeros(n, np.float32) if fph is None else fph.astype(np.float32), ffq=np.ones(n, np.float32) if ffq is None else ffq.astype(np.float32),
                     cx=float(base[:, 0].mean()), cy=float(base[:, 1].mean())))


# ------------------------------------------------------------------ scene
XL, YL = P['XL'], P['YL']
g = prim('plane', size=80); g.name = 'lawn'; g.data.materials.append(mat_tex('lawn', 'grass_ground', 2.0, 0.9, (0.85, 0.95, 0.8))); setcls(g, 'static')
for i, gr in enumerate(P['ground']):
    if gr['kind'] in ('patio', 'path'):
        box(f"g{i}", gr['x'], gr['y'], 0.01 if gr['kind'] == 'patio' else 0.004, gr['sx'], gr['sy'], 0.02 if gr['kind'] == 'patio' else 0.008, gr['yaw'],
            mat_tex(f"m{i}", gr['tex'], 1.6 if gr['kind'] == 'patio' else 0.8, 0.85))
    else: box(f"g{i}", gr['x'], gr['y'], 0.006, gr['sx'], gr['sy'], 0.012, gr['yaw'], mat_tex(f"m{i}", 'brown_mud_leaves_01', 1.2, 0.9, (0.8, 0.75, 0.7)))
mf = mat_tex('fence', 'weathered_planks', 1.2, 0.85, (0.9, 0.8, 0.7)); mp_ = mat_tex('post', 'brown_planks_05', 0.8, 0.8)
for (cx, cy, sx, sy) in ((0, YL, 2 * XL, 0.03), (0, -YL, 2 * XL, 0.03), (XL, 0, 0.03, 2 * YL), (-XL, 0, 0.03, 2 * YL)):
    box('fence', cx, cy, 0.85, sx, sy, 1.7, 0, mf)
    L = sx if sx > 1 else sy
    for k in np.arange(-L / 2, L / 2 + 0.01, 2.4):
        box('post', cx + (k if sx > 1 else 0), cy + (k if sy > 1 else 0), 0.9, 0.09, 0.09, 1.8, 0, mp_)
MLEAF = mat_vcol('leafm', 0.65, 0.25); MVC = mat_vcol('vcol', 0.75, 0.15)
lv = lambda d: np.asarray(d)
for oi_, o in enumerate(P['objs']):
    k, x, y, r = o['kind'], o['x'], o['y'], o['r']
    if k == 'tree':
        h, cr, tr = o['h'], o['crown'], o['trunk']
        t = prim('cone', vertices=14, radius1=tr, radius2=tr * 0.55, depth=h * 0.85, location=(x, y, h * 0.425)); bake_world(t)
        t.data.materials.append(mat_tex(f'bark{oi_}', o['bark'], 0.6, 0.9)); setcls(t, 'static')
        V_, F_, C_, Wt, FA, FU, FP = [], [], [], [], [], [], []; nv = 0
        ctr = np.array([x, y, h + cr * 0.25])
        for c in range(int(rng.integers(5, 9))):
            cc = ctr + rng.uniform(-1, 1, 3) * [cr * 0.6, cr * 0.6, cr * 0.35]; rc = rng.uniform(0.45, 0.8) * cr * 0.8
            vi, fi = icosphere(1.0, 2); vi = vi * [rc * 0.78, rc * 0.78, rc * 0.62] + cc
            V_.append(vi); F_.append(np.c_[fi, fi[:, 2]] + nv); C_.append(green(len(vi), rng, (0.05, 0.13, 0.03))); Wt.append(np.ones(len(vi)))
            FA.append(np.zeros(len(vi))); FU.append(np.zeros((len(vi), 3))); FP.append(np.zeros(len(vi))); nv += len(vi)
            nl = int(380 * (rc / 0.6) ** 2); d = rng.normal(size=(nl, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
            cent = cc + d * [rc, rc, rc * 0.8] * rng.uniform(0.85, 1.05, (nl, 1)); size = rng.uniform(0.07, 0.12, nl)
            V, F, s, lid, nr = leaf_quads(cent, d + rng.normal(0, 0.5, (nl, 3)), size, rng)
            V_.append(V); F_.append(F + nv); C_.append(np.repeat(green(nl, rng, (0.10, 0.26, 0.05)), 4, 0)); Wt.append(np.ones(len(V)))
            FA.append(s * 0.3 * np.repeat(size, 4)); FU.append(nr / (np.linalg.norm(nr, axis=1, keepdims=True) + 1e-9)); FP.append(rng.uniform(0, 6.3, nl)[lid]); nv += len(V)
            # branch from the trunk top to the cluster (thin, part of the crown sway)
            b0 = np.array([x, y, h * 0.75]); bv = []; seg = 6
            for j in range(seg): a_ = 2 * np.pi * j / seg; bv.append([np.cos(a_), np.sin(a_)])
            bv = np.array(bv) * tr * 0.35; dvec = cc - b0; up = np.array([0, 0, 1.0])
            p1 = np.cross(dvec, up); p1 /= np.linalg.norm(p1) + 1e-9; p2 = np.cross(dvec, p1); p2 /= np.linalg.norm(p2) + 1e-9
            ring0 = b0 + bv[:, :1] * p1 + bv[:, 1:] * p2; ring1 = cc + 0.4 * (bv[:, :1] * p1 + bv[:, 1:] * p2)
            V_.append(np.r_[ring0, ring1]); F_.append(np.array([[j, (j + 1) % seg, seg + (j + 1) % seg, seg + j] for j in range(seg)]) + nv)
            C_.append(np.tile([0.18, 0.12, 0.08], (2 * seg, 1))); Wt.append(np.r_[np.full(seg, 0.15), np.ones(seg)])
            FA.append(np.zeros(2 * seg)); FU.append(np.zeros((2 * seg, 3))); FP.append(np.zeros(2 * seg)); nv += 2 * seg
        base = np.concatenate(V_); ob = mesh_obj(f'crown{oi_}', base, np.concatenate(F_), np.concatenate(C_), MLEAF, 'plant')
        add_wind(ob, base, np.concatenate(Wt), 0.05, rng.uniform(0.3, 0.6), np.concatenate(FA), np.concatenate(FU), np.concatenate(FP), rng.uniform(2, 5, len(base)))
    elif k == 'shrub':
        h = o['h']; vi, fi = icosphere(1.0, 3); vi = vi * (1 + 0.12 * rng.normal(size=(len(vi), 1))) * [r * 0.85, r * 0.85, h * 0.5 * 0.85] + [x, y, h * 0.45]
        vi[:, 2] = np.maximum(vi[:, 2], 0.0)
        nl = int(1600 * (r / 0.5) ** 2); d = rng.normal(size=(nl, 3)); d[:, 2] = np.abs(d[:, 2]) * 0.8 + 0.05; d /= np.linalg.norm(d, axis=1, keepdims=True)
        cent = np.array([x, y, h * 0.45]) + d * [r, r, h * 0.5] * rng.uniform(0.85, 1.05, (nl, 1)); size = rng.uniform(0.04, 0.08, nl)
        V, F, s, lid, nr = leaf_quads(cent, d + rng.normal(0, 0.5, (nl, 3)), size, rng)
        pal = [(0.08, 0.22, 0.05), (0.15, 0.25, 0.06), (0.07, 0.17, 0.07), (0.2, 0.22, 0.08)][int(rng.integers(4))]
        base = np.r_[vi, V]; Fm = np.r_[np.c_[fi, fi[:, 2]], F + len(vi)]
        col = np.r_[green(len(vi), rng, tuple(np.array(pal) * 0.45)), np.repeat(green(nl, rng, pal), 4, 0)]
        ob = mesh_obj(f'shrub{oi_}', base, Fm, col, MLEAF, 'plant')
        w = np.clip(base[:, 2] / h, 0, 1) ** 1.3
        add_wind(ob, base, w, 0.03, rng.uniform(1.0, 1.6), np.r_[np.zeros(len(vi)), s * 0.3 * np.repeat(size, 4)],
                 np.r_[np.zeros((len(vi), 3)), nr / (np.linalg.norm(nr, axis=1, keepdims=True) + 1e-9)], np.r_[np.zeros(len(vi)), rng.uniform(0, 6.3, nl)[lid]], rng.uniform(2.5, 6, len(base)))
    elif k in ('tuft', 'pot'):
        h = o['h']; z0 = 0.0
        if k == 'pot':
            pt = prim('cone', vertices=20, radius1=r * 0.75, radius2=r, depth=h, location=(x, y, h / 2)); bake_world(pt)
            pt.data.materials.append(mat_rgb(f'pot{oi_}', [(0.55, 0.25, 0.12), (0.3, 0.3, 0.32), (0.15, 0.2, 0.3)][int(rng.integers(3))], 0.7)); setcls(pt, 'static')
            sd = prim('cylinder', vertices=20, radius=r * 0.93, depth=0.01, location=(x, y, h - 0.03)); bake_world(sd); sd.data.materials.append(mat_rgb(f'soil{oi_}', (0.12, 0.08, 0.05), 0.95)); setcls(sd, 'static')
            z0 = h - 0.03; hb = rng.uniform(0.15, 0.35); nb = 40; rr = r * 0.6
        else: hb = h; nb = int(rng.integers(60, 120)); rr = r * 0.5
        seg = 4; V, Fm, col, w = [], [], [], []
        pal = np.array([(0.25, 0.35, 0.1), (0.4, 0.4, 0.15), (0.18, 0.3, 0.12)][int(rng.integers(3))])
        for b_ in range(nb):
            a_ = rng.uniform(0, 2 * np.pi); rad = rng.uniform(0, rr); lean = rng.uniform(0.2, 0.9); L = hb * rng.uniform(0.6, 1.1); wd0 = rng.uniform(0.006, 0.012)
            dirv = np.array([np.cos(a_), np.sin(a_)]); perp = np.array([-dirv[1], dirv[0]]); b0 = np.array([x, y]) + rad * dirv
            for j in range(seg + 1):
                s = j / seg; out = lean * L * s ** 1.6 * 0.6; z = z0 + L * s * (1 - 0.35 * lean * s); wd = wd0 * (1 - s * 0.9)
                c = b0 + out * dirv; V += [[*(c + wd * perp), z], [*(c - wd * perp), z]]; w += [s ** 1.8] * 2
                col += [list(np.clip(pal * (0.6 + 0.6 * s) * rng.uniform(0.85, 1.15), 0, 1))] * 2
            o_ = b_ * 2 * (seg + 1); Fm += [[o_ + 2 * j, o_ + 2 * j + 1, o_ + 2 * j + 3, o_ + 2 * j + 2] for j in range(seg)]
        V = np.array(V); ob = mesh_obj(f'tuft{oi_}', V, Fm, col, MVC, 'plant')
        add_wind(ob, V, np.array(w), 0.15 * hb, rng.uniform(0.8, 1.5))
    elif k == 'stone':
        vi, fi = icosphere(1.0, 3); nz = 1 + 0.18 * np.sin(vi @ rng.normal(size=(3, 4)) * 2.5).sum(1, keepdims=True) / 2
        vi = vi * nz * [r, r * rng.uniform(0.6, 1.0), r * rng.uniform(0.45, 0.8)] + [x, y, 0]; vi[:, 2] = np.maximum(vi[:, 2], -0.02)
        mesh_obj(f'stone{oi_}', vi, np.c_[fi, fi[:, 2]], None, mat_tex(f'st{oi_}', o['tex'], 0.5, 0.9), 'static')
    elif k == 'bench':
        yw = o['yaw']; mb = mat_tex(f'bench{oi_}', 'brown_planks_05', 0.5, 0.7); c, s_ = np.cos(yw), np.sin(yw)
        R2 = lambda u, v: (x + c * u - s_ * v, y + s_ * u + c * v)
        box('seat', *R2(0, 0), 0.45, 1.3, 0.42, 0.04, yw, mb); box('back', *R2(0, 0.2), 0.75, 1.3, 0.03, 0.35, yw, mb)
        for u in (-0.6, 0.6):
            for v in (-0.17, 0.17): box('leg', *R2(u, v), 0.215, 0.05, 0.05, 0.43, yw, mb)
    elif k == 'ball':
        bl = prim('uv_sphere', segments=24, ring_count=12, radius=r, location=(x, y, r)); bake_world(bl)
        bl.data.materials.append(mat_rgb(f'ball{oi_}', [(0.7, 0.1, 0.1), (0.1, 0.3, 0.7), (0.9, 0.7, 0.1)][int(rng.integers(3))], 0.4)); setcls(bl, 'static')
# lawn blades (triangles), wind weight 1 at the tip
bd = Z['blades']
if len(bd):
    nb = len(bd); a = bd[:, 3]; wv = rng.uniform(0.002, 0.0035, nb); hb = bd[:, 2]; lean = rng.uniform(-0.3, 0.3, (nb, 2)) * hb[:, None]
    p0 = np.c_[bd[:, 0] + wv * np.cos(a), bd[:, 1] + wv * np.sin(a), np.zeros(nb)]; p1 = np.c_[bd[:, 0] - wv * np.cos(a), bd[:, 1] - wv * np.sin(a), np.zeros(nb)]
    p2 = np.c_[bd[:, :2] + lean, hb]
    V = np.stack([p0, p1, p2], 1).reshape(-1, 3); Fm = np.arange(3 * nb).reshape(nb, 3)
    base_c = np.array([0.16, 0.30, 0.07]) * rng.uniform(0.7, 1.25, (nb, 1)) * (1 + 0.12 * rng.uniform(-1, 1, (nb, 3)))
    col = np.stack([base_c * 0.55, base_c * 0.55, np.clip(base_c * 1.25, 0, 1)], 1).reshape(-1, 3)
    ob = mesh_obj('blades', V, Fm, col, MVC, 'plant')
    w = np.tile([0.0, 0.0, 1.0], nb); hh = np.repeat(hb, 3)
    add_wind(ob, V, w, 0.0, 2.0, fa=np.repeat(0.12 * hb, 3) * w, fu=np.tile([1.0, 0, 0], (3 * nb, 1)), fph=np.repeat(rng.uniform(0, 1.0, nb), 3), ffq=np.repeat(rng.uniform(1.5, 3.0, nb), 3))
    WIND[-1]['grass'] = True; WIND[-1]['hb'] = hh
# falling leaves: K hexagonal cards in one mesh
LP, LR = Z['LP'], Z['LR']; KL = LP.shape[1]
if KL:
    ang = np.linspace(0, 2 * np.pi, 7)[:-1]; shp = np.c_[np.cos(ang) * 0.5, np.sin(ang) * 0.25, np.zeros(6)]
    LS = rng.uniform(0.04, 0.07, KL); LSH = shp[None] * LS[:, None, None]
    lcol = np.array([(0.75, 0.45, 0.08), (0.6, 0.25, 0.05), (0.45, 0.3, 0.12), (0.8, 0.65, 0.15)])[rng.integers(0, 4, KL)]
    OBL = mesh_obj('leaves', np.zeros((6 * KL, 3)), np.arange(6 * KL).reshape(KL, 6), np.repeat(lcol, 6, 0), MVC, 'leaf')


# ------------------------------------------------------------------ animals
def ell(name, r3, loc, col, mat, cls, aid, seg=12, ring=8):
    ob = prim('uv_sphere', segments=seg, ring_count=ring, radius=1.0, location=(0, 0, 0)); V = np.array([v.co[:] for v in ob.data.vertices])
    Fs = [list(p.vertices) for p in ob.data.polygons]; bpy.data.objects.remove(ob, do_unlink=True)
    V = V * r3 + loc; return V, Fs, col


def build_mesh(name, parts, mat, aid):
    V, F, C = [], [], []; nv = 0
    for pv, pf, pc in parts:
        V.append(pv); F += [[i + nv for i in f] for f in pf]; C.append(pc if np.ndim(pc) == 2 else np.tile(pc, (len(pv), 1))); nv += len(pv)
    V = np.concatenate(V); C = np.concatenate(C)
    # polygons of mixed size: triangulate to quads/tris via a fan into triangles
    T3 = []
    for f in F:
        for j in range(1, len(f) - 1): T3.append([f[0], f[j], f[j + 1]])
    return mesh_obj(name, V, T3, C, mat, 'animal', aid)


def shade(V, top, bot, zc):
    t = np.clip((V[:, 2] - zc) * 40 + 0.5, 0, 1)[:, None]; return bot + (np.array(top) - np.array(bot)) * t


MFUR = mat_vcol('fur', 0.85, 0.35)
ANIM = []
for ai, an in enumerate(P['animals']):
    if an['kind'] == 'bird':
        L = rng.uniform(0.15, 0.25); pal = [((0.33, 0.24, 0.14), (0.75, 0.68, 0.55)), ((0.28, 0.26, 0.24), (0.8, 0.42, 0.15)), ((0.04, 0.04, 0.04), (0.06, 0.06, 0.05)),
                                            ((0.45, 0.45, 0.5), (0.6, 0.6, 0.62)), ((0.18, 0.32, 0.65), (0.8, 0.8, 0.8))][int(rng.integers(5))]
        zc = L * 0.33
        bv, bf, _ = ell('b', [L * 0.32, L * 0.15, L * 0.16], [0, 0, zc], None, None, None, None)
        tv = np.array([[-L * 0.25, -0.01, zc + 0.01], [-L * 0.25, 0.01, zc + 0.01], [-L * 0.62, L * 0.06, zc + L * 0.08], [-L * 0.62, -L * 0.06, zc + L * 0.08]])
        lg = []
        for sy in (-1, 1):
            lg.append((np.array([[0.0, sy * L * 0.05, zc - L * 0.12], [0.004, sy * L * 0.05, zc - L * 0.12], [0.004, sy * L * 0.05, 0.0], [0.0, sy * L * 0.05, 0.0]]), [[0, 1, 2, 3]], np.array([0.3, 0.22, 0.15])))
        body = build_mesh(f'bird{ai}', [(bv, bf, shade(bv, pal[0], pal[1], zc)), (tv, [[0, 1, 2, 3]], np.array(pal[0]) * 0.8)] + lg, MFUR, ai)
        hv, hf, _ = ell('h', [L * 0.11] * 3, [L * 0.06, 0, L * 0.06], None, None, None, None)
        bk = np.array([[L * 0.15, -0.006, L * 0.07], [L * 0.15, 0.006, L * 0.07], [L * 0.24, 0, L * 0.055], [L * 0.15, 0, L * 0.045]])
        head = build_mesh(f'birdh{ai}', [(hv, hf, shade(hv, pal[0], pal[1], L * 0.04)), (bk, [[0, 1, 2], [0, 2, 3], [1, 3, 2]], np.array([0.85, 0.6, 0.1]) if pal[0][0] < 0.1 else np.array([0.2, 0.18, 0.15]))], MFUR, ai)
        head.parent = body; head.location = (L * 0.25, 0, zc + L * 0.08)
        wings = []
        for sy in (-1, 1):
            wv = np.array([[0.04 * L, 0, 0], [-0.25 * L, 0, 0], [-0.35 * L, sy * 0.45 * L, 0], [-0.1 * L, sy * 0.55 * L, 0], [0.08 * L, sy * 0.3 * L, 0]])
            wg = build_mesh(f'birdw{ai}{sy}', [(wv, [[0, 1, 2, 3, 4]], np.array(pal[0]) * 0.9)], MFUR, ai); wg.parent = body; wg.location = (0.02 * L, sy * L * 0.1, zc + L * 0.1); wings.append((wg, sy))
        ANIM.append(dict(kind='bird', body=body, head=head, wings=wings, L=L))
    else:
        Lt = rng.uniform(0.25, 0.4); Bl = 0.52 * Lt; pal = [((0.26, 0.25, 0.23), (0.55, 0.52, 0.48)), ((0.38, 0.22, 0.10), (0.62, 0.52, 0.40)), ((0.22, 0.18, 0.14), (0.45, 0.40, 0.33))][int(rng.integers(3))]
        zc = Bl * 0.32
        bv, bf, _ = ell('b', [Bl * 0.5, Bl * 0.2, Bl * 0.22], [0, 0, zc], None, None, None, None)
        legs = []
        for lx in (Bl * 0.3, -Bl * 0.3):
            for sy in (-1, 1):
                lv_, lf_, _ = ell('l', [Bl * 0.09, Bl * 0.05, zc * 0.6], [lx, sy * Bl * 0.12, zc * 0.55], None, None, None, None, 8, 6); legs.append((lv_, lf_, np.array(pal[0]) * 0.8))
        body = build_mesh(f'sq{ai}', [(bv, bf, shade(bv, pal[0], pal[1], zc))] + legs, MFUR, ai)
        hv, hf, _ = ell('h', [Bl * 0.2, Bl * 0.14, Bl * 0.15], [Bl * 0.12, 0, 0], None, None, None, None)
        ears = [(np.array([[Bl * 0.08, sy * Bl * 0.06, Bl * 0.1], [Bl * 0.14, sy * Bl * 0.07, Bl * 0.1], [Bl * 0.1, sy * Bl * 0.08, Bl * 0.2]]), [[0, 1, 2]], np.array(pal[0])) for sy in (-1, 1)]
        head = build_mesh(f'sqh{ai}', [(hv, hf, shade(hv, pal[0], pal[1], 0.0))] + ears, MFUR, ai); head.parent = body; head.location = (Bl * 0.48, 0, zc + Bl * 0.12)
        tp = []
        for j in range(16):   # bushy tail: overlapping fuzzy blobs along an S curve
            s = j / 15; px = -0.42 * Lt * np.sin(s * 1.3) * 0.9; pz = 0.42 * Lt * (1 - np.cos(s * 2.2)) * 0.55 + 0.02; rr = Bl * (0.12 + 0.16 * s - 0.08 * s * s)
            tv_, tf_, _ = ell('t', [rr * 1.2, rr * 0.9, rr], [px, 0, pz], None, None, None, None, 10, 7)
            tv_ = tv_ + rng.normal(0, rr * 0.08, tv_.shape); tp.append((tv_, tf_, np.array(pal[0]) * rng.uniform(0.85, 1.15)))
        tail = build_mesh(f'sqt{ai}', tp, MFUR, ai); tail.parent = body; tail.location = (-Bl * 0.45, 0, zc)
        ANIM.append(dict(kind='squirrel', body=body, head=head, tail=tail, L=Lt))
AN = Z['AN']

# ------------------------------------------------------------------ light, world, camera
sun = P['sun']; bpy.ops.object.light_add(type='SUN'); SUN = bpy.context.object; SUN.data.energy = sun['strength']; SUN.data.angle = np.radians(1.2)
SUN.rotation_euler = (np.pi / 2 - sun['el'], 0, sun['az'] + np.pi / 2)
wd = bpy.data.worlds.new('w'); sc.world = wd; wd.use_nodes = True; wn, wl = wd.node_tree.nodes, wd.node_tree.links
env = wn.new('ShaderNodeTexEnvironment'); env.image = bpy.data.images.load(f"{TEX}/{sun['hdri']}.hdr"); mpw = wn.new('ShaderNodeMapping'); mpw.inputs['Rotation'].default_value = (0, 0, sun['hdri_rot'])
tcw = wn.new('ShaderNodeTexCoord'); wl.new(tcw.outputs['Generated'], mpw.inputs['Vector']); wl.new(mpw.outputs['Vector'], env.inputs['Vector'])
BG = wn['Background']; wl.new(env.outputs['Color'], BG.inputs['Color']); BG.inputs['Strength'].default_value = 0.8
for at, v in (('use_sun_shadow', False), ('sun_threshold', 1e9)):
    if hasattr(wd, at): setattr(wd, at, v)
bpy.ops.object.camera_add(); CAM = bpy.context.object; sc.camera = CAM
CAM.data.sensor_fit = 'HORIZONTAL'; CAM.data.sensor_width = 36.0; CAM.data.lens = F_PX * 36.0 / W_; CAM.data.clip_start = 0.02; CAM.data.clip_end = 200
FLIP = np.diag([1.0, -1.0, -1.0])
PLANT = [o for o in sc.objects if o.get('cls') in ('plant', 'leaf')]
EXPO = float(os.environ.get('BK_EXPO', '-0.3'))


def frame_state(i):
    t = float(Z['T'][i]); M4 = np.eye(4); M4[:3, :3] = Z['R'][i] @ FLIP; M4[:3, 3] = Z['C'][i]; CAM.matrix_world = Matrix(M4.tolist())
    Tt = Z['T']; G = lambda tt: np.interp(tt, Tt, Z['wg']); d = float(Z['wd'][i]); dv = np.array([np.cos(d), np.sin(d), 0.0]); pv = np.array([-dv[1], dv[0], 0.0])
    for wobj in WIND:
        gd = G(t - (wobj['cx'] * dv[0] + wobj['cy'] * dv[1]) / 3.0); ge = 1.5 * np.tanh(gd / 1.5)
        b = wobj['base']; w = wobj['w']
        if wobj.get('grass'):
            # lawn: travelling wave along the wind + per-blade sway, tip displacement <= ~0.6 blade height
            ph = (b[:, 0] * dv[0] + b[:, 1] * dv[1]) * 2 * np.pi / 1.2
            amp = wobj['hb'] * (0.12 * ge + 0.10 * ge * np.sin(2 * np.pi * 1.1 * t - ph) + 0.05 * np.sin(2 * np.pi * wobj['ffq'] * t + 6.28 * wobj['fph']))
            disp = (w * amp)[:, None] * dv[None] + (w * wobj['hb'] * 0.04 * ge * np.sin(2 * np.pi * wobj['ffq'] * 0.7 * t + 9 * wobj['fph']))[:, None] * pv[None]
        else:
            s1 = np.sin(2 * np.pi * wobj['fo'] * t + wobj['ph']); s2 = np.sin(2 * np.pi * wobj['fo'] * 1.7 * t + wobj['ph2'])
            main = wobj['a'] * (0.55 * ge + 0.45 * ge * s1); side = wobj['a'] * 0.25 * ge * s2
            disp = w[:, None] * (main * dv + side * pv)[None]
            if wobj['fa'].any(): disp = disp + (wobj['fa'] * ge * np.sin(2 * np.pi * wobj['ffq'] * t + wobj['fph']))[:, None] * wobj['fu']
        disp[:, 2] -= np.linalg.norm(disp[:, :2], axis=1) ** 2 * 0.5 / np.maximum(0.05, b[:, 2] + 0.05) * (w > 0)
        me = wobj['ob'].data; me.vertices.foreach_set('co', (b + disp).astype(np.float32).ravel()); me.update()
    if KL:
        V = (np.einsum('kij,kvj->kvi', LR[i], LSH) + LP[i][:, None, :]).reshape(-1, 3)
        OBL.data.vertices.foreach_set('co', V.astype(np.float32).ravel()); OBL.data.update()
    for ai, an in enumerate(ANIM):
        x, y, z, yaw, pitch, roll, wing, head, tail, vis = AN[ai, i][:10]; b = an['body']
        fold = float(AN[ai, i][10]) if AN.shape[-1] > 10 else (1.0 if wing <= -0.99 else 0.0)   # t61: fold blend
        hide = vis < 0.5 or z < -1
        for o in [b] + list(b.children): o.hide_render = bool(hide)
        if hide: continue
        b.location = (float(x), float(y), float(z)); b.rotation_euler = (float(roll), float(pitch), float(yaw))
        if an['kind'] == 'bird':
            an['head'].rotation_euler = (0, float(-head), 0)
            for wg, sy in an['wings']:
                if AN.shape[-1] <= 10:
                    if wing <= -0.99: wg.rotation_euler = (sy * 0.35, 0.0, -sy * 1.35)   # folded along the body
                    else: wg.rotation_euler = (-sy * (0.15 + 0.95 * float(wing)), 0.0, 0.0)
                else:   # t61: smooth blend folded <-> flapping
                    fo = (sy * 0.35, 0.0, -sy * 1.35); fp = (-sy * (0.15 + 0.95 * float(wing)), 0.0, 0.0)
                    wg.rotation_euler = tuple(fold * a_ + (1 - fold) * b_ for a_, b_ in zip(fo, fp))
        else:
            an['head'].rotation_euler = (0, 0, float(head)); an['tail'].rotation_euler = (0, float(-0.6 * (tail - 0.8)), 0)


def set_pass(kind):
    cm = sc.view_settings
    if kind == 'rgb':
        vl.material_override = None; BG.inputs['Strength'].default_value = 0.8; SUN.hide_render = False
        cm.view_transform = 'AgX'; cm.look = 'None'; cm.exposure = EXPO; sc.eevee.taa_render_samples = SAMPLES; sc.render.filter_size = 1.5
    elif kind == 'cls':
        vl.material_override = M_TRUTH; BG.inputs['Strength'].default_value = 0.0; SUN.hide_render = True
        cm.view_transform = 'Standard'; cm.look = 'None'; cm.exposure = 0.0; sc.eevee.taa_render_samples = 1; sc.render.filter_size = 0.0
    else:
        vl.material_override = M_WHITE; BG.inputs['Strength'].default_value = 0.25; SUN.hide_render = False
        cm.view_transform = 'Standard'; cm.look = 'None'; cm.exposure = 0.0; sc.eevee.taa_render_samples = 4; sc.render.filter_size = 1.5
        for o in PLANT: o.visible_shadow = (kind == 'sha')


for d in ('rgb', 'cls', 'sha', 'shb'): os.makedirs(f'{OUT}/{d}', exist_ok=True)
print('scene built', tag, 'objects', len(sc.objects), 'wind meshes', len(WIND), 'verts', sum(len(w['base']) for w in WIND), flush=True)
for i in range(A, min(B, len(Z['T']))):
    fn = f'{i:06d}.png'; kinds = ['rgb', 'cls'] + ([] if NOSH else ['sha', 'shb'])
    if all(os.path.exists(f'{OUT}/{k}/{fn}') for k in kinds): continue
    t0 = time.time(); frame_state(i); tt = []
    for k in kinds:
        set_pass(k); sc.render.filepath = f'{OUT}/{k}/.{fn}'; bpy.ops.render.render(write_still=True); os.replace(f'{OUT}/{k}/.{fn}', f'{OUT}/{k}/{fn}'); tt.append(time.time() - t0)
    print(f'frame {i} ' + ' '.join(f'{k} {v:.2f}' for k, v in zip(kinds, tt)), flush=True)
for o in PLANT: o.visible_shadow = True
print('DONE', tag, A, B, flush=True)
