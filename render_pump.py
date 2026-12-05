"""GLB 软光栅渲染器 v3：法线朝相机修正 + 按零件前缀分材质 + 三点光 + 2x SSAA。
用法: python3 render_pump.py in.glb out.png [W] [H] [az] [elev] [fit]
"""
import json, struct, sys
import numpy as np
from PIL import Image

SRC = sys.argv[1] if len(sys.argv) > 1 else "out/pump.glb"
DST = sys.argv[2] if len(sys.argv) > 2 else "out/render.png"
W = int(sys.argv[3]) if len(sys.argv) > 3 else 1600
H = int(sys.argv[4]) if len(sys.argv) > 4 else 1200
AZ = float(sys.argv[5]) if len(sys.argv) > 5 else 46.0
EL = float(sys.argv[6]) if len(sys.argv) > 6 else 20.0
FIT = float(sys.argv[7]) if len(sys.argv) > 7 else 0.80

raw = open(SRC, "rb").read()
_, _, total = struct.unpack("<III", raw[:12])
off, jsn, binc = 12, None, None
while off < total:
    clen, ctype = struct.unpack("<II", raw[off:off + 8])
    body = raw[off + 8:off + 8 + clen]
    if ctype == 0x4E4F534A:
        jsn = json.loads(body.decode("utf-8"))
    elif ctype == 0x004E4942:
        binc = body
    off += 8 + clen


def acc(i):
    a = jsn["accessors"][i]
    bv = jsn["bufferViews"][a["bufferView"]]
    o = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    dt = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[a["componentType"]]
    return np.frombuffer(binc, dtype=dt, count=a["count"] * nc, offset=o).reshape(a["count"], nc)


def color_of(name):
    n = name.lower()
    if n.startswith("ix_work"):                     return (0.94, 0.56, 0.22)
    if n.startswith("ix_dial"):                     return (0.335, 0.355, 0.395)
    if n.startswith("fr_cab"):                      return (0.175, 0.185, 0.210)
    if n.startswith("fr_top_plate"):                return (0.500, 0.520, 0.560)
    if n.startswith("dt_hose"):                     return (0.235, 0.255, 0.315)
    if n.startswith("dt_"):                         return (0.54, 0.56, 0.60)
    if n.startswith("fd_"):                         return (0.58, 0.60, 0.64)
    if n.startswith("ix_jig"):                      return (0.60, 0.62, 0.66)
    if n.startswith("ps_") or n.startswith("sc_") or n.startswith("ip_"): return (0.66, 0.68, 0.72)
    if n.startswith("gd_"):                         return (0.72, 0.74, 0.78)
    if n.startswith("p_pump"):                      return (0.455, 0.470, 0.500)
    return (0.69, 0.71, 0.75)


def node_mat(nd):
    M = np.eye(4)
    t = np.array(nd.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    s = np.array(nd.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    x, y, z, w = nd.get("rotation", [0.0, 0.0, 0.0, 1.0])
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M[:3, :3] = R @ np.diag(s)
    M[:3, 3] = t
    return M


verts, idxs, cols, base = [], [], [], 0
for ni in jsn["scenes"][jsn.get("scene", 0)]["nodes"]:
    nd = jsn["nodes"][ni]
    if "mesh" not in nd:
        continue
    M = node_mat(nd)
    col = np.array(color_of(nd.get("name", "")), dtype=np.float64)
    for p in jsn["meshes"][nd["mesh"]]["primitives"]:
        P = acc(p["attributes"]["POSITION"]).astype(np.float64)
        Ph = (np.hstack([P, np.ones((len(P), 1))]) @ M.T)[:, :3]
        I0 = acc(p["indices"]).reshape(-1).astype(np.int64)
        verts.append(Ph); idxs.append(I0.reshape(-1, 3) + base); base += len(Ph)
        cols.append(np.tile(col, (len(I0) // 3, 1)))

V = np.vstack(verts); T = np.vstack(idxs); COL = np.vstack(cols)
# glTF 是 Y-up（y=z_forma, z=-y_forma），转回 Z-up
V = np.stack([V[:, 0], -V[:, 2], V[:, 1]], axis=1)
print(f"mesh: {len(V)} verts  {len(T)} tris")

lo, hi = V.min(0), V.max(0)
cen = (lo + hi) / 2
az, el = np.deg2rad(AZ), np.deg2rad(EL)
dvec = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
fwd = -dvec
right = np.cross(fwd, [0, 0, 1]); right /= np.linalg.norm(right)
up = np.cross(right, fwd)
C = cen + dvec * (np.linalg.norm(hi - lo) * 3.0)

sx = (V - C) @ right
sy = (V - C) @ up
dep = (V - C) @ fwd

SS = 2
BW, BH = W * SS, H * SS
span_x, span_y = sx.max() - sx.min(), sy.max() - sy.min()
scale = min(BW * FIT / span_x, BH * FIT / span_y)
px = BW / 2 + (sx - (sx.max() + sx.min()) / 2) * scale
py = BH / 2 - (sy - (sy.max() + sy.min()) / 2) * scale

N = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
ln = np.linalg.norm(N, axis=1); ln[ln < 1e-12] = 1
N /= ln[:, None]
sig = N @ dvec
N = N * np.sign(np.where(np.abs(sig) < 1e-9, 1.0, sig))[:, None]   # 法线一律朝相机
keep = np.abs(sig) > 0.03
T, N, pd, COL = T[keep], N[keep], dep[T[keep]], COL[keep]
print(f"visible tris: {len(T)}")

L1 = (-0.62 * right + 0.72 * up + 0.34 * dvec); L1 /= np.linalg.norm(L1)
L2 = (0.85 * right + 0.25 * up + 0.15 * dvec);  L2 /= np.linalg.norm(L2)
L3 = (0.18 * right - 0.55 * up - 0.30 * dvec);  L3 /= np.linalg.norm(L3)
VW = -dvec
HI = np.array([0.90, 0.95, 1.00])
AMB = 0.272


def shade(n, c):
    d1 = np.clip(n @ L1, 0, None)[:, None]
    d2 = np.clip(n @ L2, 0, None)[:, None]
    d3 = np.clip(n @ L3, 0, None)[:, None]
    h = L1 + VW; h /= np.linalg.norm(h)
    spec = np.clip(n @ h, 0, None)[:, None] ** 24 * 0.50
    rim = np.clip(1 - np.clip(n @ VW, 0, 1), 0, 1)[:, None] ** 3 * 0.09
    return c * (AMB + 0.72 * d1 + 0.12 * d2 + 0.05 * d3) + HI[None, :] * (spec + rim)


TCOL = shade(N, COL)

zbuf = np.full(BW * BH, np.inf)
cbuf = np.zeros((BW * BH, 3))

for i in range(len(T)):
    x = px[T[i]]; y = py[T[i]]
    xmin, xmax = int(np.floor(x.min())), int(np.ceil(x.max()))
    ymin, ymax = int(np.floor(y.min())), int(np.ceil(y.max()))
    if xmax < 0 or ymax < 0 or xmin >= BW or ymin >= BH:
        continue
    ax, ay = x[1] - x[0], y[1] - y[0]
    bx, by = x[2] - x[0], y[2] - y[0]
    det = ax * by - ay * bx
    if abs(det) < 1e-9:
        continue
    gx = np.arange(max(xmin, 0), min(xmax + 1, BW))
    gy = np.arange(max(ymin, 0), min(ymax + 1, BH))
    if len(gx) == 0 or len(gy) == 0:
        continue
    mx, my = np.meshgrid(gx + 0.5, gy + 0.5)
    dx, dy = mx - x[0], my - y[0]
    b1 = (dx * by - dy * bx) / det
    b2 = (ax * dy - ay * dx) / det
    b0 = 1.0 - b1 - b2
    ins = (b0 > -1e-7) & (b1 > -1e-7) & (b2 > -1e-7)
    if not ins.any():
        continue
    z = b0 * pd[i][0] + b1 * pd[i][1] + b2 * pd[i][2]
    flat = (gy[:, None] * BW + gx[None, :])[ins]
    zi = z[ins]
    upd = zi < zbuf[flat]
    zbuf[flat[upd]] = zi[upd]
    cbuf[flat[upd]] = TCOL[i]

img = cbuf.reshape(BH, BW, 3)
mask = np.isfinite(zbuf).reshape(BH, BW)

yy, xx = np.mgrid[0:BH, 0:BW]
bg_top = np.array([0.910, 0.920, 0.940])
bg_bot = np.array([0.740, 0.755, 0.785])
bgv = bg_bot + (bg_top - bg_bot) * np.clip(1 - yy / BH, 0, 1)[:, :, None]
out = np.where(mask[:, :, None], img, bgv)

cx0 = (px.max() + px.min()) / 2
yb = py.max() - span_y * scale * 0.02
e = ((xx - cx0) / (span_x * scale * 0.50)) ** 2 + ((yy - yb) / (span_y * scale * 0.115)) ** 2
sh = np.clip(1 - e, 0, 1) ** 1.25 * 0.45
out = np.where(mask[:, :, None], out, out * (1 - sh[:, :, None]))

r = np.sqrt(((xx - BW / 2) / (BW / 2)) ** 2 + ((yy - BH / 2) / (BH / 2)) ** 2)
out = out * (1 - 0.085 * np.clip(r - 0.55, 0, 3)[:, :, None] ** 1.4)

img8 = (np.clip(out, 0, 1) * 255).astype(np.uint8)
Image.fromarray(img8).resize((W, H), Image.LANCZOS).save(DST)
print("saved", DST, (W, H))
