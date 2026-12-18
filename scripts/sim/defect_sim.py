#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
defect_sim.py - 在图像上模拟 头发丝 / 黑点 缺陷, 带相机成像效果

依赖: pip install numpy opencv-python
输入: png / jpg / bmp (单个文件或整个文件夹); 不给输入时用 --size 生成合成背景
输出: 与输入同格式 (或 --format 指定), 同时输出标注 json, 可选缺陷掩膜 png

成像模型 (每个缺陷独立处理, 大图也不会占用整幅浮点内存):
  1. 物方坐标 (mm) -> 像素坐标 (除以 --pixel-size)
  2. 8 倍 (可调) 超采样绘制, 再按面积平均降采样 -> 亚像素渐进灰度 (抗锯齿)
  3. 高斯 PSF 模糊 (线扫相机可令 x/y 不同) -> 模拟镜头/像元积分
  4. 按对比度叠加: 暗缺陷 out = img * (1 - alpha * contrast)
  5. 在缺陷附近叠加传感器噪声 (可选整图噪声)
缺陷: 头发丝 / 黑点 / 脏污 (多颜色, 多尺寸, 块状/条状/飞溅/油渍环 四种形状)
输出模式: --mode keep(保持原图) | mono8(8位灰度) | rgb(8位3通道彩色)

示例:
  python defect_sim.py                      # 弹出文件框选本地图片
  python defect_sim.py in.png -o out/ --pixel-size 0.039 --hair-count 5-12 --dot-count 30
  python defect_sim.py --size 8192x2048 --bg 170 -o out/ --seed 1
"""
import os

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(2 ** 40))

import argparse
import argparse
import json
import math
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


# ----------------------------------------------------------------------------
# 图像读写 (np.fromfile / tofile 支持中文路径)
# ----------------------------------------------------------------------------
def imread(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"无法读取图像: {path}")
    if img.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"不支持的位深: {img.dtype}")
    return img


def imwrite(path, img, jpg_quality=95):
    ext = Path(path).suffix.lower()
    out = img
    if ext in (".jpg", ".jpeg", ".bmp"):
        if out.dtype == np.uint16:
            out = (out >> 8).astype(np.uint8)
        if out.ndim == 3 and out.shape[2] == 4:
            out = out[..., :3]
    params = [cv2.IMWRITE_JPEG_QUALITY, int(jpg_quality)] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, out, params)
    if not ok:
        raise IOError(f"编码失败: {path}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))


def make_background(W, H, gray, noise, rng):
    """合成背景: 平均灰度 + 低频光照起伏 + 高斯噪声"""
    base = np.full((H, W), float(gray), np.float32)
    lf = rng.normal(0, 1, (max(2, H // 256 + 2), max(2, W // 256 + 2))).astype(np.float32)
    base += cv2.resize(lf, (W, H), interpolation=cv2.INTER_CUBIC) * 3.0
    base += rng.normal(0, noise, (H, W)).astype(np.float32)
    return np.clip(np.rint(base), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------
# 几何生成
# ----------------------------------------------------------------------------
def parse_count(s):
    s = str(s).replace(",", "-").strip()
    if "-" in s:
        a, b = s.split("-", 1)
        a, b = int(a), int(b)
    else:
        a = b = int(s)
    return (a, b) if a <= b else (b, a)


def hair_path(rng, length_px, px_mm, curl_deg, angle_deg):
    """生成轻微弯曲的头发中心线, 总弧长 = length_px, 返回以包围盒中心为原点的点列"""
    step = max(2.0, 0.2 / px_mm)                    # 约 0.2 mm 一步
    n = max(2, int(math.ceil(length_px / step)) + 1)
    ds = length_px / (n - 1)
    ds_mm = ds * px_mm
    kappa_per_mm = rng.normal(0, math.radians(curl_deg))        # 整体弯曲 (rad/mm)
    jitter = math.radians(curl_deg) * 0.25 * math.sqrt(ds_mm)   # 局部抖动
    dth = kappa_per_mm * ds_mm + rng.normal(0, jitter, n - 1)
    theta = math.radians(angle_deg) + np.concatenate([[0.0], np.cumsum(dth)])
    seg = np.stack([np.cos(theta[:-1]), np.sin(theta[:-1])], 1) * ds
    pts = np.vstack([[0.0, 0.0], np.cumsum(seg, 0)])
    pts -= (pts.min(0) + pts.max(0)) / 2
    return pts


def width_profile(rng, n, w0):
    """沿长度缓慢起伏 (+-12%), 两端略变细"""
    t = np.linspace(0, 1, n)
    prof = 1 + 0.12 * np.sin(2 * math.pi * rng.uniform(0.5, 2.0) * t + rng.uniform(0, 2 * math.pi))
    taper = 0.55 + 0.45 * np.minimum(1.0, np.minimum(t, 1 - t) / 0.12)
    return w0 * prof * taper


def make_blob(rng, d_eq_px, aspect):
    """不规则近圆形黑点, 面积精确等于等效直径对应的圆面积"""
    n = 64
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    r = np.ones(n)
    for k in (2, 3, 4, 5):
        r += rng.uniform(0, 0.07) * np.cos(k * th + rng.uniform(0, 2 * math.pi)) / (k / 2)
    x = r * np.cos(th) * math.sqrt(aspect)
    y = r * np.sin(th) / math.sqrt(aspect)
    phi = rng.uniform(0, math.pi)
    c, s = math.cos(phi), math.sin(phi)
    pts = np.stack([c * x - s * y, s * x + c * y], 1)
    area = 0.5 * abs(np.dot(pts[:, 0], np.roll(pts[:, 1], -1)) - np.dot(pts[:, 1], np.roll(pts[:, 0], -1)))
    return pts * math.sqrt(math.pi * (d_eq_px / 2) ** 2 / area)


# ----------------------------------------------------------------------------
# 脏污: 颜色 / 形状
# ----------------------------------------------------------------------------
PRESETS = {  # RGB
    "gray": (95, 95, 95), "black": (35, 35, 35), "brown": (125, 85, 50),
    "yellow": (190, 160, 70), "green": (80, 110, 70), "blue": (60, 80, 130),
    "red": (150, 60, 50), "white": (240, 240, 235),
}
DIRT_SHAPES = ("patch", "streak", "splash", "ring")


def parse_colors(spec):
    out = []
    for t in str(spec).split(","):
        t = t.strip().lower()
        if not t:
            continue
        if t in PRESETS:
            rgb = PRESETS[t]
        elif t.startswith("#") and len(t) == 7:
            rgb = tuple(int(t[i:i + 2], 16) for i in (1, 3, 5))
        else:
            sys.exit(f"未知颜色 '{t}': 可用 {','.join(PRESETS)} 或 #RRGGBB")
        out.append((t, rgb))
    if not out:
        sys.exit("--dirt-colors 不能为空")
    return out


def make_dye(rng, rgb):
    """颜色 +-12% 随机; 深色=按通道透射率相乘(保留底图纹理), 浅色(白粉尘)=直接覆盖"""
    c = np.clip(np.array(rgb, np.float32) * rng.uniform(0.88, 1.12, 3), 0, 255) / 255.0
    lum = float(0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2])
    return {"bgr": c[::-1].copy(), "mode": "blend" if lum > 0.8 else "mult"}


def irregular(rng, rx, ry, rough=0.12, n=96):
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    r = np.ones(n)
    for k in range(2, 8):
        r += rng.uniform(0, rough) * np.cos(k * th + rng.uniform(0, 2 * math.pi)) / (k / 2)
    x, y = r * np.cos(th) * rx, r * np.sin(th) * ry
    phi = rng.uniform(0, math.pi)
    c, s_ = math.cos(phi), math.sin(phi)
    return np.stack([c * x - s_ * y, s_ * x + c * y], 1)


def dirt_polys(rng, shape, size_px, px_mm):
    """返回 [(多边形点列(以0为中心), 填充灰度0-255)], size_px 为最大外形尺寸"""
    R = size_px / 2
    if shape == "patch":                       # 不规则块状污渍
        return [(irregular(rng, R, R / rng.uniform(1.0, 2.0), 0.15), 255)]
    if shape == "ring":                        # 油渍环: 边缘深, 中心浅
        outer = irregular(rng, R, R / rng.uniform(1.0, 1.5), 0.12)
        inner = outer * rng.uniform(0.5, 0.7) + rng.normal(0, R * 0.05, 2)
        return [(outer, 255), (inner, int(255 * rng.uniform(0.2, 0.45)))]
    if shape == "streak":                      # 拖擦条状污渍, 两端收窄
        pts = hair_path(rng, size_px, px_mm, 10.0, rng.uniform(0, 360))
        t = np.linspace(0, 1, len(pts))
        wid = size_px * rng.uniform(0.06, 0.16) * np.sin(math.pi * t) ** 0.6 + 0.4
        tang = np.gradient(pts, axis=0)
        tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
        nrm = np.stack([-tang[:, 1], tang[:, 0]], 1) * (wid[:, None] / 2)
        return [(np.vstack([pts + nrm, (pts - nrm)[::-1]]), 255)]
    # splash: 主液滴 + 方向性卫星点
    d0 = size_px * rng.uniform(0.25, 0.4)
    polys = [(irregular(rng, d0 / 2, d0 / 2 / rng.uniform(1.0, 1.3), 0.1, 48), 255)]
    base = rng.uniform(0, 2 * math.pi)
    for _ in range(int(rng.integers(4, 10))):
        dist = rng.uniform(0.35, 1.0) * R
        ang = base + rng.normal(0, 0.7)
        di = max(1.0, d0 * rng.uniform(0.12, 0.45) * (1.2 - 0.8 * dist / R))
        ctr = np.array([math.cos(ang), math.sin(ang)]) * dist
        polys.append((irregular(rng, di / 2, di / 2 / rng.uniform(1.0, 1.3), 0.1, 32) + ctr, 255))
    return polys


def convert_mode(img, mode):
    """keep: 不变; mono8: 8位灰度; rgb: 8位3通道 (丢弃 alpha)"""
    if mode == "keep":
        return img
    if img.ndim == 3:
        img = img[..., :3]
    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
    if mode == "mono8" and img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif mode == "rgb" and img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(img)


# ----------------------------------------------------------------------------
# 超采样渲染 -> 亚像素 alpha
# ----------------------------------------------------------------------------
def _patch_geom(pts, pad):
    x0 = int(math.floor(pts[:, 0].min() - pad))
    y0 = int(math.floor(pts[:, 1].min() - pad))
    x1 = int(math.ceil(pts[:, 0].max() + pad))
    y1 = int(math.ceil(pts[:, 1].max() + pad))
    return x0, y0, x1 - x0, y1 - y0


def draw_hair(pts, widths, S, pad):
    x0, y0, w, h = _patch_geom(pts, pad)
    big = np.zeros((h * S, w * S), np.uint8)
    q = np.round((pts - [x0, y0]) * S * 16).astype(np.int64)
    for i in range(len(q) - 1):
        th = max(1, int(round(0.5 * (widths[i] + widths[i + 1]) * S)))
        cv2.line(big, (int(q[i, 0]), int(q[i, 1])), (int(q[i + 1, 0]), int(q[i + 1, 1])),
                 255, th, cv2.LINE_AA, 4)
    alpha = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return x0, y0, alpha


def draw_blob(pts, S, pad):
    x0, y0, w, h = _patch_geom(pts, pad)
    big = np.zeros((h * S, w * S), np.uint8)
    q = np.round((pts - [x0, y0]) * S * 16).astype(np.int32)
    cv2.fillPoly(big, [q.reshape(-1, 1, 2)], 255, cv2.LINE_AA, 4)
    alpha = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return x0, y0, alpha


def draw_polys(polys, S, pad):
    allpts = np.vstack([p for p, _ in polys])
    x0, y0, w, h = _patch_geom(allpts, pad)
    big = np.zeros((h * S, w * S), np.uint8)
    for pts, val in polys:
        q = np.round((pts - [x0, y0]) * S * 16).astype(np.int32)
        cv2.fillPoly(big, [q.reshape(-1, 1, 2)], int(val), cv2.LINE_AA, 4)
    alpha = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return x0, y0, alpha


def dirt_texture(rng, alpha, soft):
    """边缘柔化 + 内部浓淡不均"""
    h, w = alpha.shape
    if soft > 0.05:
        alpha = cv2.GaussianBlur(alpha, (0, 0), soft)
    g = rng.random((max(2, h // 6 + 2), max(2, w // 6 + 2))).astype(np.float32)
    g = cv2.GaussianBlur(cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), 2.0)
    g = (g - g.min()) / (float(np.ptp(g)) + 1e-6)
    return alpha * (0.6 + 0.4 * g)


# ----------------------------------------------------------------------------
# 合成到图像
# ----------------------------------------------------------------------------
def composite(img, maxv, x0, y0, alpha, contrast, polarity, sx, sy, noise, rng, mask, dye=None):
    H, W = img.shape[:2]
    if sx > 0 or sy > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=max(sx, 0.05), sigmaY=max(sy, 0.05))
    ph, pw = alpha.shape
    ix0, iy0 = max(x0, 0), max(y0, 0)
    ix1, iy1 = min(x0 + pw, W), min(y0 + ph, H)
    if ix1 <= ix0 or iy1 <= iy0:
        return
    a = alpha[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
    view = img[iy0:iy1, ix0:ix1]
    if view.ndim == 3:
        view = view[..., :3]                         # 保留 alpha 通道不动
    roi = view.astype(np.float32)
    ac = np.clip(a * contrast, 0, 1)
    ac = ac[..., None] if roi.ndim == 3 else ac
    if dye is not None:
        col = dye["bgr"] if roi.ndim == 3 else float(np.dot(dye["bgr"], [0.114, 0.587, 0.299]))
        if dye["mode"] == "mult":
            new = roi * (1 - ac + ac * col)
        else:
            new = roi * (1 - ac) + maxv * col * ac
    elif polarity == "dark":
        new = roi * (1 - ac)
    else:
        new = roi + (maxv - roi) * ac
    if noise > 0:
        wgt = np.clip(cv2.GaussianBlur((a > 0.02).astype(np.float32), (0, 0), 2.0) * 1.5, 0, 1)
        wgt = wgt[..., None] if roi.ndim == 3 else wgt
        sigma = noise * maxv / 255.0 * np.sqrt(0.3 + 0.7 * np.clip(roi / maxv, 0, 1))
        new = new + rng.standard_normal(roi.shape).astype(np.float32) * sigma * wgt
    view[...] = np.rint(np.clip(new, 0, maxv)).astype(img.dtype)
    if mask is not None:
        m = (np.clip(a, 0, 1) * 255).astype(np.uint8)
        mask[iy0:iy1, ix0:ix1] = np.maximum(mask[iy0:iy1, ix0:ix1], m)


def add_global_noise(img, maxv, sigma, rng):
    H, W = img.shape[:2]
    nc = 1 if img.ndim == 2 else min(3, img.shape[2])
    rows = max(1, int(4_000_000 // (W * nc)))
    for r0 in range(0, H, rows):
        blk = img[r0:r0 + rows]
        view = blk if blk.ndim == 2 else blk[..., :3]
        f = view.astype(np.float32)
        s = sigma * maxv / 255.0 * np.sqrt(0.3 + 0.7 * np.clip(f / maxv, 0, 1))
        f += rng.standard_normal(f.shape).astype(np.float32) * s
        view[...] = np.rint(np.clip(f, 0, maxv)).astype(img.dtype)


# ----------------------------------------------------------------------------
# 主模拟
# ----------------------------------------------------------------------------
def simulate(img, a, rng):
    H, W = img.shape[:2]
    maxv = 255 if img.dtype == np.uint8 else 65535
    px = a.pixel_size
    out = img.copy()
    mask = np.zeros((H, W), np.uint8) if a.save_mask else None
    S = max(1, int(a.supersample))
    sx, sy = a.blur_x, a.blur_y
    blur_margin = 4 * max(sx, sy, 0.3)
    ann = []

    # ---------------- 头发丝 ----------------
    lo, hi = parse_count(a.hair_count)
    n_hair = int(rng.integers(lo, hi + 1))
    min_len = (a.hair_min_len_mm / px) if a.hair_min_len_mm > 0 else a.hair_min_len_px
    max_len = max(min_len, a.hair_max_len_mm / px)
    spacing = a.hair_min_spacing / px
    centers = []
    for _ in range(n_hair):
        done = False
        for _try in range(300):
            L = rng.uniform(min_len, max_len)
            ang = rng.uniform(a.hair_angle[0], a.hair_angle[1])
            rel = hair_path(rng, L, px, a.hair_curl, ang)
            w0 = a.hair_width_mm * rng.uniform(0.85, 1.15) / px
            widths = width_profile(rng, len(rel), w0)
            pad = math.ceil(widths.max() / 2 + blur_margin + 2)
            lo_xy, hi_xy = rel.min(0), rel.max(0)
            xmin, xmax = pad - lo_xy[0], W - pad - hi_xy[0]
            ymin, ymax = pad - lo_xy[1], H - pad - hi_xy[1]
            if xmax <= xmin or ymax <= ymin:
                continue
            c = np.array([rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)])
            if centers and np.min(np.hypot(*(np.array(centers) - c).T)) < spacing:
                continue
            centers.append(c)
            pts = rel + c
            x0, y0, alpha = draw_hair(pts, widths, S, pad)
            k = rng.uniform(*a.hair_contrast)
            composite(out, maxv, x0, y0, alpha, k, a.polarity, sx, sy, a.noise, rng, mask)
            bb = [int(max(0, pts[:, 0].min() - w0)), int(max(0, pts[:, 1].min() - w0)),
                  int(min(W - 1, pts[:, 0].max() + w0)), int(min(H - 1, pts[:, 1].max() + w0))]
            ann.append({"type": "hair", "bbox": bb, "length_mm": round(L * px, 3),
                        "length_px": round(L, 1), "width_mm": round(w0 * px, 4),
                        "angle_deg": round(float(ang), 1), "contrast": round(float(k), 3),
                        "start": [round(float(pts[0, 0]), 1), round(float(pts[0, 1]), 1)],
                        "end": [round(float(pts[-1, 0]), 1), round(float(pts[-1, 1]), 1)]})
            done = True
            break
        if not done:
            print("  [警告] 头发丝放置失败 (图像太小或间距太大), 已跳过一根", file=sys.stderr)

    # ---------------- 黑点 ----------------
    lo, hi = parse_count(a.dot_count)
    n_dot = int(rng.integers(lo, hi + 1))
    for _ in range(n_dot):
        d_px = rng.uniform(a.dot_min_dia_mm, max(a.dot_min_dia_mm, a.dot_max_dia_mm)) / px
        aspect = rng.uniform(1.0, max(1.0, a.dot_aspect))
        rel = make_blob(rng, d_px, aspect)
        ext = np.abs(rel).max(0)
        pad = math.ceil(ext.max() + blur_margin + 2)
        if W - 2 * pad <= 0 or H - 2 * pad <= 0:
            print("  [警告] 图像太小, 跳过一个黑点", file=sys.stderr)
            continue
        c = np.array([rng.uniform(pad, W - pad), rng.uniform(pad, H - pad)])
        x0, y0, alpha = draw_blob(rel + c, S, pad)
        k = rng.uniform(*a.dot_contrast)
        composite(out, maxv, x0, y0, alpha, k, a.polarity, sx, sy, a.noise, rng, mask)
        ann.append({"type": "dot",
                    "bbox": [int(max(0, c[0] - ext[0])), int(max(0, c[1] - ext[1])),
                             int(min(W - 1, c[0] + ext[0])), int(min(H - 1, c[1] + ext[1]))],
                    "center": [round(float(c[0]), 1), round(float(c[1]), 1)],
                    "eq_diameter_mm": round(d_px * px, 4), "eq_diameter_px": round(d_px, 2),
                    "aspect": round(float(aspect), 2), "contrast": round(float(k), 3)})

    # ---------------- 脏污 ----------------
    lo, hi = parse_count(a.dirt_count)
    n_dirt = int(rng.integers(lo, hi + 1))
    shapes = [t.strip() for t in a.dirt_shapes.split(",") if t.strip()]
    for t in shapes:
        if t not in DIRT_SHAPES:
            sys.exit(f"未知脏污形状 '{t}': 可用 {','.join(DIRT_SHAPES)}")
    colors = parse_colors(a.dirt_colors) if n_dirt else []
    for _ in range(n_dirt):
        shape = str(shapes[int(rng.integers(len(shapes)))])
        cname, rgb = colors[int(rng.integers(len(colors)))]
        size_px = rng.uniform(a.dirt_min_size_mm, max(a.dirt_min_size_mm, a.dirt_max_size_mm)) / px
        polys = dirt_polys(rng, shape, size_px, px)
        soft = a.dirt_soft * rng.uniform(0.5, 1.5)
        ext = float(np.abs(np.vstack([p for p, _ in polys])).max())
        pad = math.ceil(ext + blur_margin + 3 * soft + 2)
        if W - 2 * pad <= 0 or H - 2 * pad <= 0:
            print("  [警告] 图像太小, 跳过一处脏污", file=sys.stderr)
            continue
        c = np.array([rng.uniform(pad, W - pad), rng.uniform(pad, H - pad)])
        x0, y0, alpha = draw_polys([(p + c, v) for p, v in polys], S, pad)
        alpha = dirt_texture(rng, alpha, soft)
        op = rng.uniform(*a.dirt_opacity)
        composite(out, maxv, x0, y0, alpha, op, a.polarity, sx, sy, a.noise, rng, mask,
                  dye=make_dye(rng, rgb))
        ys, xs = np.nonzero(alpha > 0.05)
        if len(xs):
            ann.append({"type": "dirt", "shape": shape, "color": cname,
                        "bbox": [int(max(0, x0 + xs.min())), int(max(0, y0 + ys.min())),
                                 int(min(W - 1, x0 + xs.max())), int(min(H - 1, y0 + ys.max()))],
                        "size_mm": round(size_px * px, 3), "opacity": round(float(op), 3)})

    if a.global_noise > 0:
        add_global_noise(out, maxv, a.global_noise, rng)
    return out, mask, ann


# ----------------------------------------------------------------------------
# 命令行
# ----------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(description="头发丝 / 黑点缺陷模拟 (带相机成像效果)",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("input", nargs="?",
                   help="输入图像或文件夹 (png/jpg/bmp); 省略且未给 --size 时弹出文件选择框")
    p.add_argument("-o", "--output", default=None,
                   help="输出文件夹, 或带扩展名的输出文件(仅单个任务); 默认: 原图所在目录/sim_output")
    p.add_argument("--format", choices=["png", "jpg", "bmp"], help="输出文件格式, 默认与输入相同")
    p.add_argument("--mode", choices=["keep", "mono8", "rgb"], default="keep",
                   help="像素模式: keep保持原图 / mono8 8位灰度 / rgb 8位3通道彩色")
    p.add_argument("-n", "--num", type=int, default=1, help="每张输入生成的变体数量")
    p.add_argument("--seed", type=int, default=None, help="随机种子 (固定后可复现)")
    p.add_argument("--jpg-quality", type=int, default=95)
    p.add_argument("--save-mask", action="store_true", help="同时输出缺陷掩膜 *_mask.png")
    p.add_argument("--no-json", action="store_true", help="不输出标注 json")

    g = p.add_argument_group("物方 / 合成背景")
    g.add_argument("--pixel-size", type=float, default=0.039, help="物方像素尺寸 mm/px")
    g.add_argument("--size", default=None, help="不读本地图, 直接合成背景, 尺寸 WxH, 如 8192x2048")
    g.add_argument("--bg", type=float, default=170, help="合成背景平均灰度")
    g.add_argument("--bg-noise", type=float, default=1.5, help="合成背景噪声 sigma")

    g = p.add_argument_group("头发丝")
    g.add_argument("--hair-count", default="8", help="数量, 如 8 或 5-12 (随机)")
    g.add_argument("--hair-width-mm", type=float, default=0.05, help="头发直径(物方) mm, 实际 +-15%% 随机")
    g.add_argument("--hair-min-len-mm", type=float, default=5.0, help="最小长度 mm; 设 0 则改用像素长度")
    g.add_argument("--hair-min-len-px", type=float, default=24, help="最小像素长度 (mm 设 0 时生效)")
    g.add_argument("--hair-max-len-mm", type=float, default=12.0, help="最大长度 mm")
    g.add_argument("--hair-min-spacing-mm", dest="hair_min_spacing", type=float, default=2.0,
                   help="头发之间最小间距 mm (中心点距离), 位置随机")
    g.add_argument("--hair-angle", type=float, nargs=2, default=[0, 180], metavar=("MIN", "MAX"),
                   help="随机角度范围(度), 0=沿图像 x 方向")
    g.add_argument("--hair-curl", type=float, default=4.0, help="弯曲程度 (度/mm 量级), 0 为直线")
    g.add_argument("--hair-contrast", type=float, nargs=2, default=[0.55, 0.9], metavar=("MIN", "MAX"),
                   help="完全覆盖像素时的变暗比例范围")

    g = p.add_argument_group("黑点")
    g.add_argument("--dot-count", default="20", help="数量, 如 20 或 10-30 (随机)")
    g.add_argument("--dot-min-dia-mm", type=float, default=0.2, help="最小等效直径 mm")
    g.add_argument("--dot-max-dia-mm", type=float, default=0.5, help="最大等效直径 mm")
    g.add_argument("--dot-aspect", type=float, default=1.3, help="最大长宽比 (>=1), 实际在 1~此值之间随机")
    g.add_argument("--dot-contrast", type=float, nargs=2, default=[0.6, 0.95], metavar=("MIN", "MAX"))

    g = p.add_argument_group("脏污 (不同颜色 / 大小 / 形状)")
    g.add_argument("--dirt-count", default="3", help="数量, 如 3 或 2-6 (随机), 0 为不生成")
    g.add_argument("--dirt-min-size-mm", type=float, default=0.3, help="最小外形尺寸 mm (长边)")
    g.add_argument("--dirt-max-size-mm", type=float, default=3.0, help="最大外形尺寸 mm (长边)")
    g.add_argument("--dirt-shapes", default=",".join(DIRT_SHAPES),
                   help="形状, 逗号分隔: patch块状 / streak拖擦条状 / splash飞溅 / ring油渍环")
    g.add_argument("--dirt-colors", default="gray,black,brown,yellow,green,blue,white",
                   help=f"颜色, 逗号分隔, 预设 {','.join(PRESETS)}, 或 #RRGGBB; 每处随机选一种")
    g.add_argument("--dirt-opacity", type=float, nargs=2, default=[0.25, 0.7], metavar=("MIN", "MAX"),
                   help="浓度范围 0~1")
    g.add_argument("--dirt-soft", type=float, default=0.8, help="边缘柔化 sigma (像素), 实际 0.5~1.5 倍随机")

    g = p.add_argument_group("相机成像")
    g.add_argument("--blur-x", type=float, default=0.6, help="PSF 高斯 sigma, 横向 (像素)")
    g.add_argument("--blur-y", type=float, default=0.6, help="PSF 高斯 sigma, 纵向/走带方向 (像素)")
    g.add_argument("--noise", type=float, default=0.8,
                   help="缺陷附近叠加的噪声 sigma (灰度级, 8bit); 原图本身有噪声时可设 0")
    g.add_argument("--global-noise", type=float, default=0.0, help="整图噪声 sigma (原图很干净时使用)")
    g.add_argument("--supersample", type=int, default=8, help="超采样倍数, 越大越精细越慢")
    g.add_argument("--polarity", choices=["dark", "bright"], default="dark", help="缺陷比背景暗/亮")
    return p


def pick_files():
    """弹出系统文件选择框, 可多选本地图片"""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        sys.exit("当前 Python 没有 tkinter, 请在命令行直接指定图片路径")
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    files = filedialog.askopenfilenames(
        title="选择原始图片 (可多选)",
        filetypes=[("图像", "*.png *.jpg *.jpeg *.bmp"), ("所有文件", "*.*")])
    root.destroy()
    if not files:
        sys.exit("未选择图片, 已退出")
    return [Path(f) for f in files]


def collect_inputs(a):
    if a.input is None:
        return [None] if a.size else pick_files()
    p = Path(a.input)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS)
        if not files:
            sys.exit(f"文件夹中没有 png/jpg/bmp: {p}")
        return files
    if not p.exists():
        sys.exit(f"找不到输入: {p}")
    return [p]


def run_jobs(a, inputs, report=print):
    inputs = collect_inputs(a)
    if a.output:
        out_arg = Path(a.output)
    elif inputs[0] is not None:
        out_arg = inputs[0].parent / "sim_output"
    else:
        out_arg = Path("output")
    out_is_file = out_arg.suffix.lower() in EXTS
    if out_is_file and (len(inputs) * a.num != 1):
        sys.exit("-o 指定了单个文件, 但任务数量大于 1, 请改为文件夹")
    base_seed = a.seed if a.seed is not None else int(np.random.SeedSequence().entropy % (2 ** 31))
    job = 0
    for src in inputs:
        for k in range(a.num):
            rng = np.random.default_rng(base_seed + job)
            if src is None:
                W, H = (int(v) for v in (a.size or "4096x2048").lower().split("x"))
                img = make_background(W, H, a.bg, a.bg_noise, rng)
                stem, ext0 = "synthetic", ".png"
            else:
                img = imread(src)
                stem, ext0 = src.stem, src.suffix.lower()
            img = convert_mode(img, a.mode)
            ext = ("." + a.format) if a.format else (ext0 if ext0 != ".jpeg" else ".jpg")
            if out_is_file:
                dst = out_arg
            else:
                suffix = f"_sim{k:02d}" if a.num > 1 else "_sim"
                dst = out_arg / f"{stem}{suffix}{ext}"
            out, mask, ann = simulate(img, a, rng)
            imwrite(dst, out, a.jpg_quality)
            if mask is not None:
                imwrite(dst.with_name(dst.stem + "_mask.png"), mask)
            if not a.no_json:
                meta = {"image": dst.name, "size": [int(img.shape[1]), int(img.shape[0])],
                        "pixel_size_mm": a.pixel_size, "mode": a.mode, "seed": base_seed + job, "defects": ann}
                dst.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
            cnt = {t: sum(d["type"] == t for d in ann) for t in ("hair", "dot", "dirt")}
            report(f"[{job + 1}] {dst}  头发丝 {cnt['hair']}  黑点 {cnt['dot']}  脏污 {cnt['dirt']}"
                   f"  seed={base_seed + job}")
            job += 1


def launch_gui():
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except ImportError:
        sys.exit("当前 Python 没有 tkinter，请安装 python3-tk 或使用命令行参数")

    root = tk.Tk()
    root.title("缺陷图像模拟器")
    root.geometry("760x720")
    root.minsize(680, 600)
    root.columnconfigure(0, weight=1)
    root.rowconfigure(1, weight=1)

    image_path = tk.StringVar()
    output_path = tk.StringVar(value=str(Path.cwd() / "sim_output"))
    synthetic = tk.BooleanVar(value=False)
    size = tk.StringVar(value="4096x2048")
    pixel_size = tk.StringVar(value="0.039")
    variants = tk.StringVar(value="1")
    seed = tk.StringVar()
    mode = tk.StringVar(value="keep")
    save_mask = tk.BooleanVar(value=False)
    hair_on, dot_on, dirt_on = (tk.BooleanVar(value=value) for value in (True, True, True))
    hair_count, dot_count, dirt_count = (tk.StringVar(value=value) for value in ("8", "20", "3"))
    hair_width = tk.StringVar(value="0.05")
    hair_length = tk.StringVar(value="5-12")
    dot_diameter = tk.StringVar(value="0.2-0.5")
    dirt_size = tk.StringVar(value="0.3-3.0")
    dirt_colors = tk.StringVar(value="gray,black,brown,yellow,green,blue,white")
    dirt_shapes = tk.StringVar(value=",".join(DIRT_SHAPES))
    blur_x, blur_y = tk.StringVar(value="0.6"), tk.StringVar(value="0.6")
    noise = tk.StringVar(value="0.8")
    status = tk.StringVar(value="选择输入图片，勾选缺陷类型并设置数量。")

    source = ttk.LabelFrame(root, text="输入与输出", padding=10)
    source.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 5))
    source.columnconfigure(1, weight=1)

    def path_row(parent, row, label, variable, command):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=4)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", pady=4)
        ttk.Button(parent, text="浏览…", command=command).grid(row=row, column=2, padx=(8, 0), pady=4)

    def choose_input():
        chosen = filedialog.askopenfilename(filetypes=[("图像", "*.png *.jpg *.jpeg *.bmp")])
        if chosen:
            image_path.set(chosen)
            synthetic.set(False)

    def choose_output():
        chosen = filedialog.askdirectory()
        if chosen:
            output_path.set(chosen)

    path_row(source, 0, "输入图片", image_path, choose_input)
    path_row(source, 1, "输出文件夹", output_path, choose_output)
    ttk.Checkbutton(source, text="生成合成背景（不使用输入图片）", variable=synthetic).grid(row=2, column=0, columnspan=2, sticky="w", pady=(5, 0))

    tabs = ttk.Notebook(root)
    tabs.grid(row=1, column=0, sticky="nsew", padx=10, pady=5)
    defects = ttk.Frame(tabs, padding=12)
    imaging = ttk.Frame(tabs, padding=12)
    tabs.add(defects, text="缺陷类型与参数")
    tabs.add(imaging, text="图像与成像参数")

    def defect_section(row, title, enabled, count, fields):
        box = ttk.LabelFrame(defects, text=title, padding=10)
        box.grid(row=row, column=0, sticky="ew", pady=6)
        box.columnconfigure(1, weight=1)
        ttk.Checkbutton(box, text="生成此类缺陷", variable=enabled).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 5))
        ttk.Label(box, text="数量（固定值或范围，如 5-12）").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Entry(box, textvariable=count, width=18).grid(row=1, column=1, sticky="w", pady=3)
        for index, (label, variable) in enumerate(fields, 2):
            ttk.Label(box, text=label).grid(row=index, column=0, sticky="w", padx=(0, 8), pady=3)
            ttk.Entry(box, textvariable=variable).grid(row=index, column=1, sticky="ew", pady=3)

    defect_section(0, "头发丝", hair_on, hair_count, [("直径（mm）", hair_width), ("长度范围（mm）", hair_length)])
    defect_section(1, "黑点", dot_on, dot_count, [("等效直径范围（mm）", dot_diameter)])
    defect_section(2, "彩色脏污", dirt_on, dirt_count, [("大小范围（mm）", dirt_size), ("形状，逗号分隔", dirt_shapes), ("颜色，逗号分隔", dirt_colors)])

    imaging.columnconfigure(1, weight=1)
    imaging_fields = [("物方像素尺寸（mm/px）", pixel_size), ("生成变体数", variants), ("随机种子，留空随机", seed),
                      ("输出模式", mode), ("PSF 模糊 sigma X", blur_x),
                      ("PSF 模糊 sigma Y", blur_y), ("缺陷附近噪声 sigma", noise)]
    for row, (label, variable) in enumerate(imaging_fields):
        ttk.Label(imaging, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=5)
        if label == "输出模式":
            ttk.Combobox(imaging, textvariable=variable, values=("keep", "mono8", "rgb"), state="readonly").grid(row=row, column=1, sticky="ew", pady=5)
        else:
            ttk.Entry(imaging, textvariable=variable).grid(row=row, column=1, sticky="ew", pady=5)
    ttk.Label(imaging, text="合成背景尺寸（宽×高）").grid(row=len(imaging_fields), column=0, sticky="w", padx=(0, 8), pady=5)
    ttk.Entry(imaging, textvariable=size).grid(row=len(imaging_fields), column=1, sticky="ew", pady=5)
    ttk.Checkbutton(imaging, text="保存缺陷掩膜 PNG", variable=save_mask).grid(row=len(imaging_fields) + 1, column=0, columnspan=2, sticky="w", pady=8)

    footer = ttk.Frame(root, padding=(10, 5, 10, 10))
    footer.grid(row=2, column=0, sticky="ew")
    footer.columnconfigure(0, weight=1)
    ttk.Label(footer, textvariable=status, wraplength=550).grid(row=0, column=0, sticky="w")

    def make_args():
        args = build_parser().parse_args([])
        if not synthetic.get() and not image_path.get():
            raise ValueError("请选择输入图片，或勾选生成合成背景")
        if not any(value.get() for value in (hair_on, dot_on, dirt_on)):
            raise ValueError("请至少勾选一种缺陷类型")
        args.input = None if synthetic.get() else image_path.get()
        args.output = output_path.get().strip() or None
        args.size = size.get().strip() if synthetic.get() else None
        args.pixel_size = float(pixel_size.get())
        args.num = max(1, int(variants.get()))
        args.seed = int(seed.get()) if seed.get().strip() else None
        args.mode = mode.get()
        args.save_mask = save_mask.get()
        args.blur_x, args.blur_y, args.noise = float(blur_x.get()), float(blur_y.get()), float(noise.get())
        args.hair_count = hair_count.get() if hair_on.get() else "0"
        args.hair_width_mm = float(hair_width.get())
        args.hair_min_len_mm, args.hair_max_len_mm = (float(value) for value in parse_count(hair_length.get()))
        args.dot_count = dot_count.get() if dot_on.get() else "0"
        args.dot_min_dia_mm, args.dot_max_dia_mm = (float(value) for value in parse_count(dot_diameter.get()))
        args.dirt_count = dirt_count.get() if dirt_on.get() else "0"
        args.dirt_shapes, args.dirt_colors = dirt_shapes.get(), dirt_colors.get()
        args.dirt_min_size_mm, args.dirt_max_size_mm = (float(value) for value in parse_count(dirt_size.get()))
        return args

    def run():
        try:
            args = make_args()
            inputs = [None] if synthetic.get() else [Path(image_path.get())]
            button.configure(state="disabled")
            status.set("正在生成，请稍候…")
        except (ValueError, OSError) as exc:
            messagebox.showerror("参数错误", str(exc), parent=root)
            return

        def work():
            try:
                run_jobs(args, inputs, lambda message: root.after(0, status.set, message))
                destination = args.output or Path.cwd() / "sim_output"
                root.after(0, lambda: messagebox.showinfo("完成", f"模拟图已保存到\n{destination}", parent=root))
            except Exception as exc:
                root.after(0, lambda error=exc: messagebox.showerror("生成失败", str(error), parent=root))
            finally:
                root.after(0, lambda: button.configure(state="normal"))

        threading.Thread(target=work, daemon=True).start()

    button = ttk.Button(footer, text="生成缺陷图", command=run)
    button.grid(row=0, column=1, padx=(10, 0))
    root.mainloop()


def main():
    parser = build_parser()
    if len(sys.argv) == 1:
        launch_gui()
        return
    a = parser.parse_args()
    inputs = collect_inputs(a)
    run_jobs(a, inputs)


if __name__ == "__main__":
    main()
