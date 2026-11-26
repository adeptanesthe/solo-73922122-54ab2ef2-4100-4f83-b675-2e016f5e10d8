"""Gray-level trial fitting inside a small region of the composite base map.

业务背景
--------
脚手架暂时无法挪开，修复员先在缺拍（待补拍）位置试配灰度：

* 在底图上圈一个宽、高都不超过 :data:`TRIAL_MAX_SIDE` 像素的矩形选区；
* 可沿格边加一条贯穿整个选区的横向/纵向分色线，分色线两侧的像素
  不互为四邻；
* 可给至多 :data:`TRIAL_MAX_POINTS` 个待补拍像素填入试色灰度（0–255）。

实拍值（合成底图中非待补拍像素）与试色灰度都作为定值；其余待补拍像素
取选区内有效四邻的均值求解（调和填充）。与任何定值连通不到的像素保持
“待补拍”。取整之前，每个估算值与其有效相邻灰度均值之差不超过
:data:`TRIAL_TOL`。

本模块只做纯计算与小样渲染，不修改正式合成底图。
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

from .core import ValidationError, normalize_box

#: 选区单边最大像素数。
TRIAL_MAX_SIDE = 32
#: 试色点数量上限。
TRIAL_MAX_POINTS = 4
#: 取整前允许的最大均值残差（灰度级）。
TRIAL_TOL = 0.01
#: 均值迭代的安全上限（正常连通情形下远在此限之前收敛）。
TRIAL_MAX_SWEEPS = 20000
#: 每多少轮扫描检查一次残差。
RESIDUAL_CHECK_EVERY = 4

# 小样单元格类型
KIND_REAL = "real"
KIND_TRIAL = "trial"
KIND_ESTIMATE = "estimate"
KIND_MISSING = "missing"

# 小样配色（RGB）
COLOR_GRID = (92, 92, 92)
COLOR_REAL_BORDER = (210, 210, 210)
COLOR_TRIAL_BORDER = (255, 140, 0)
COLOR_ESTIMATE_BORDER = (31, 111, 235)
COLOR_MISSING_FILL = (48, 30, 34)
COLOR_MISSING_BORDER = (220, 60, 60)
COLOR_LINE = (0, 205, 205)


# ---------------------------------------------------------------- 输入校验
def normalize_trial_region(region, w: int, h: int):
    """归一化试配选区，返回半开整数矩形或 None。

    与遮挡框使用同一套裁剪/换序规则，额外限制宽、高均 ≤ 32。
    """
    if region is None:
        return None
    box = normalize_box(region, w, h)
    if box is None:
        raise ValidationError("试配选区不能为空")
    x0, y0, x1, y1 = box
    if x1 - x0 > TRIAL_MAX_SIDE or y1 - y0 > TRIAL_MAX_SIDE:
        raise ValidationError(
            f"试配选区宽、高均不能超过 {TRIAL_MAX_SIDE} 像素，"
            f"当前为 {x1 - x0}×{y1 - y0}"
        )
    return box


def normalize_trial_line(line, region):
    """校验分色线，返回 ``{"orientation", "at"}`` 或 None。

    横向线沿格边 ``y = at`` 贯穿选区，要求 ``y0 < at < y1``；
    纵向线沿格边 ``x = at``，要求 ``x0 < at < x1``。
    """
    if line is None:
        return None
    if region is None:
        raise ValidationError("请先圈定试配选区，再添加分色线")
    if not isinstance(line, dict):
        raise ValidationError("分色线必须是对象或 null")
    orientation = line.get("orientation")
    if orientation not in ("h", "v"):
        raise ValidationError("分色线方向必须是 h（横向）或 v（纵向）")
    try:
        at = int(round(float(line.get("at"))))
    except (TypeError, ValueError):
        raise ValidationError("分色线位置必须是整数格边坐标")
    x0, y0, x1, y1 = region
    if orientation == "h":
        if not (y0 < at < y1):
            raise ValidationError(f"横向分色线必须位于选区内部格边 y={y0}..{y1 - 1} 之后")
    else:
        if not (x0 < at < x1):
            raise ValidationError(f"纵向分色线必须位于选区内部格边 x={x0}..{x1 - 1} 之后")
    return {"orientation": orientation, "at": at}


def normalize_trial_points(points, region, missing: np.ndarray):
    """校验试色点：至多 4 个、选区内、且必须落在待补拍像素上。"""
    if points is None:
        return []
    if not isinstance(points, list):
        raise ValidationError("试色点必须是列表")
    if len(points) > TRIAL_MAX_POINTS:
        raise ValidationError(f"试色点最多 {TRIAL_MAX_POINTS} 个，当前 {len(points)} 个")
    if region is None:
        raise ValidationError("请先圈定试配选区，再添加试色点")
    x0, y0, x1, y1 = region
    out = []
    seen = set()
    for p in points:
        if not isinstance(p, dict):
            raise ValidationError("试色点必须是含 x/y/value 的对象")
        try:
            x = int(round(float(p.get("x"))))
            y = int(round(float(p.get("y"))))
            value = int(round(float(p.get("value"))))
        except (TypeError, ValueError):
            raise ValidationError("试色点的 x、y、value 必须是数值")
        if not (0 <= value <= 255):
            raise ValidationError(f"试色灰度必须在 0–255 之间，收到 {value}")
        if not (x0 <= x < x1 and y0 <= y < y1):
            raise ValidationError(f"试色点 ({x}, {y}) 不在选区内")
        if not bool(missing[y, x]):
            raise ValidationError(f"({x}, {y}) 已是实拍定值，不能再填试色")
        if (x, y) in seen:
            raise ValidationError(f"试色点 ({x}, {y}) 重复")
        seen.add((x, y))
        out.append({"x": x, "y": y, "value": value})
    return out


# ---------------------------------------------------------------- 邻接工具
def _direction_masks(bh: int, bw: int, line, region):
    """四个方向上“目标格是否有该方向邻居”的布尔掩码。

    约定与 :func:`_shift_values` 的位移一致：
    ``up`` 配合 (dy=-1, dx=0) 表示目标格向上取邻，依此类推。
    数组边界与分色线隔断都已包含在内。
    """
    up = np.zeros((bh, bw), dtype=bool)
    down = np.zeros((bh, bw), dtype=bool)
    left = np.zeros((bh, bw), dtype=bool)
    right = np.zeros((bh, bw), dtype=bool)
    up[1:, :] = True       # 目标行 y>=1 才有上方邻居 y-1
    down[:-1, :] = True
    left[:, 1:] = True     # 目标列 x>=1 才有左方邻居 x-1
    right[:, :-1] = True
    if line is not None:
        x0, y0, _, _ = region
        at = line["at"]
        if line["orientation"] == "h":
            edge = at - y0  # 格边在局部行 edge-1 与 edge 之间
            up[edge, :] = False    # 行 edge 向上被隔断
            down[edge - 1, :] = False  # 行 edge-1 向下被隔断
        else:
            edge = at - x0  # 格边在局部列 edge-1 与 edge 之间
            left[:, edge] = False   # 列 edge 向左被隔断
            right[:, edge - 1] = False  # 列 edge-1 向右被隔断
    return up, down, left, right


def _shift_values(values: np.ndarray, dy: int, dx: int, direction_mask=None):
    """平移取值：目标格 (y,x) 取邻居 (y-dy, x-dx) 的值。

    返回 (邻居值, inside)；落在数组外或被 ``direction_mask``（分色线）
    隔断的位置 inside 为假。
    """
    h, w = values.shape
    out = np.zeros_like(values)
    inside = np.zeros((h, w), dtype=bool)
    # 有效目标范围：源 (y-dy, x-dx) 必须在数组内。
    ty = slice(max(0, dy), min(h, h + dy))
    tx = slice(max(0, dx), min(w, w + dx))
    sy = slice(ty.start - dy, ty.stop - dy)
    sx = slice(tx.start - dx, tx.stop - dx)
    out[ty, tx] = values[sy, sx]
    inside[ty, tx] = True
    if direction_mask is not None:
        inside &= direction_mask
    return out, inside


def _neighbor_totals(values: np.ndarray, masks, eligible: Optional[np.ndarray] = None):
    """每个单元格有效邻居的值之和与个数。

    ``eligible`` 给定时，只有该掩码为真的位置（定值或可解未知格）才计入；
    与定值连通不到的未知格不参与任何均值。
    """
    if eligible is None:
        eligible = np.ones(values.shape, dtype=bool)
    up, down, left, right = masks
    total = np.zeros_like(values)
    count = np.zeros(values.shape, dtype=np.int16)
    elig_u8 = eligible.astype(np.uint8)
    # 位移语义：目标 (y,x) 取源 (y-dy, x-dx)；up 即 dy=+1 取 y-1。
    for dy, dx, ok in ((1, 0, up), (-1, 0, down), (0, 1, left), (0, -1, right)):
        vals, inside = _shift_values(values, dy, dx, ok)
        elig, _ = _shift_values(elig_u8, dy, dx, ok)
        valid = inside & elig.astype(bool)
        total += np.where(valid, vals, 0.0)
        count += valid
    return total, count

# ---------------------------------------------------------------- 主求解
def solve_trial(composite: np.ndarray, missing: np.ndarray, region,
                line=None, trial_points=None) -> dict:
    """在选区内做灰度试配求解。

    Returns
    -------
    dict
        ``region / line / points / grid / counts / max_residual / iterations``。
        ``grid`` 按行给出每个像素的全局坐标、类型与灰度值；估算像素另附
        取整前的 ``raw``。
    """
    x0, y0, x1, y1 = region
    bh, bw = y1 - y0, x1 - x0

    fixed = (~missing[y0:y1, x0:x1]).copy()
    values = composite[y0:y1, x0:x1].astype(np.float64).copy()

    for p in trial_points or []:
        ly, lx = p["y"] - y0, p["x"] - x0
        fixed[ly, lx] = True
        values[ly, lx] = float(p["value"])
    trial_lookup = {(p["y"] - y0, p["x"] - x0) for p in (trial_points or [])}

    masks = _direction_masks(bh, bw, line, region)
    unknown = ~fixed

    # ---- 连通性：从定值出发 BFS，能沿有效四邻到达的待补拍像素才可解 ----
    comp_id = np.full((bh, bw), -1, dtype=np.int32)
    comp_fixed_values: dict[int, list[float]] = {}
    next_comp = 0
    for sy in range(bh):
        for sx in range(bw):
            if not unknown[sy, sx] or comp_id[sy, sx] != -1:
                continue
            # BFS 一个未知像素连通块，同时收集相邻定值。
            q = deque([(sy, sx)])
            comp_id[sy, sx] = next_comp
            fixed_vals: list[float] = []
            while q:
                cy, cx = q.popleft()
                for dy, dx, ok in ((-1, 0, masks[0]), (1, 0, masks[1]),
                                   (0, -1, masks[2]), (0, 1, masks[3])):
                    ny, nx = cy + dy, cx + dx
                    if not (0 <= ny < bh and 0 <= nx < bw) or not ok[cy, cx]:
                        continue
                    if fixed[ny, nx]:
                        fixed_vals.append(values[ny, nx])
                    elif comp_id[ny, nx] == -1:
                        comp_id[ny, nx] = next_comp
                        q.append((ny, nx))
            if fixed_vals:
                comp_fixed_values[next_comp] = fixed_vals
            next_comp += 1

    solvable = np.zeros((bh, bw), dtype=bool)
    initial = np.zeros((bh, bw), dtype=np.float64)
    for cid, fvals in comp_fixed_values.items():
        members = comp_id == cid
        solvable |= members
        # 每个连通块用各自相邻定值的均值初始化，不能串块。
        initial[members] = float(np.mean(fvals))

    # ---- 红黑 Gauss–Seidel 均值松弛（仅更新可解像素） ----
    eligible = fixed | solvable
    x = values.copy()
    x[solvable] = initial[solvable]
    yy, xx = np.mgrid[0:bh, 0:bw]
    color_grid = (yy + xx) % 2
    iterations = 0
    max_residual = np.inf
    for iterations in range(1, TRIAL_MAX_SWEEPS + 1):
        for color in (0, 1):
            cells = solvable & (color_grid == color)
            total, count = _neighbor_totals(x, masks, eligible)
            x = np.where(cells, total / np.maximum(count, 1), x)
        if iterations % RESIDUAL_CHECK_EVERY == 0 or iterations == TRIAL_MAX_SWEEPS:
            total, count = _neighbor_totals(x, masks, eligible)
            with np.errstate(invalid="ignore"):
                resid = np.abs(x - total / np.maximum(count, 1))
            max_residual = float(resid[solvable].max()) if solvable.any() else 0.0
            if max_residual <= TRIAL_TOL:
                break
    else:  # pragma: no cover - 连通定值存在时必收敛
        raise RuntimeError("均值迭代未能在安全上限内收敛")

    # ---- 组装结果网格 ----
    grid = []
    counts = {KIND_REAL: 0, KIND_TRIAL: 0, KIND_ESTIMATE: 0, KIND_MISSING: 0}
    for ly in range(bh):
        row = []
        for lx in range(bw):
            gx, gy = x0 + lx, y0 + ly
            if (ly, lx) in trial_lookup:
                kind = KIND_TRIAL
                value = int(round(float(x[ly, lx])))
                row.append({"x": gx, "y": gy, "kind": kind, "value": value})
            elif fixed[ly, lx]:
                kind = KIND_REAL
                row.append({"x": gx, "y": gy, "kind": kind,
                            "value": int(composite[gy, gx])})
            elif solvable[ly, lx]:
                kind = KIND_ESTIMATE
                raw = float(x[ly, lx])
                value = int(np.clip(np.rint(raw), 0, 255))
                row.append({"x": gx, "y": gy, "kind": kind,
                            "value": value, "raw": round(raw, 4)})
            else:
                kind = KIND_MISSING
                row.append({"x": gx, "y": gy, "kind": kind, "value": 0})
            counts[kind] += 1
        grid.append(row)

    return {
        "region": [x0, y0, x1, y1],
        "line": line,
        "points": [dict(p) for p in (trial_points or [])],
        "grid": grid,
        "counts": counts,
        "max_residual": round(max_residual, 6),
        "iterations": iterations,
    }


def filter_live_trial_points(trial_points, missing: np.ndarray):
    """底图更新后，删掉落在已恢复实拍值位置上的试色点，返回保留点列表。"""
    return [p for p in (trial_points or []) if bool(missing[p["y"], p["x"]])]


# ---------------------------------------------------------------- 小样渲染
def render_trial_png(result: dict, cell: int = 14) -> np.ndarray:
    """把求解结果渲染成区分四类像素的 RGB 小样数组。"""
    grid = result["grid"]
    bh = len(grid)
    bw = len(grid[0])
    img = np.zeros((bh * cell, bw * cell, 3), dtype=np.uint8)
    img[:] = (255, 255, 255)

    for ly, row in enumerate(grid):
        for lx, cell_info in enumerate(row):
            kind = cell_info["kind"]
            y, x = ly * cell, lx * cell
            if kind == KIND_MISSING:
                fill = COLOR_MISSING_FILL
            else:
                v = cell_info["value"]
                fill = (v, v, v)
            img[y:y + cell, x:x + cell] = fill
            if kind == KIND_REAL:
                border = COLOR_REAL_BORDER
            elif kind == KIND_TRIAL:
                border = COLOR_TRIAL_BORDER
            elif kind == KIND_ESTIMATE:
                border = COLOR_ESTIMATE_BORDER
            else:
                border = COLOR_MISSING_BORDER
            img[y, x:x + cell] = border
            img[y + cell - 1, x:x + cell] = border
            img[y:y + cell, x] = border
            img[y:y + cell, x + cell - 1] = border

    pil = Image.fromarray(img, mode="RGB")
    draw = ImageDraw.Draw(pil)
    # 细格边
    for k in range(1, bw):
        x = k * cell
        draw.line([(x, 0), (x, bh * cell - 1)], fill=COLOR_GRID, width=1)
    for k in range(1, bh):
        y = k * cell
        draw.line([(0, y), (bw * cell - 1, y)], fill=COLOR_GRID, width=1)
    # 分色线：沿格边贯穿整个选区
    line = result.get("line")
    if line:
        x0, y0, _, _ = result["region"]
        at = line["at"]
        if line["orientation"] == "h":
            y = (at - y0) * cell
            draw.line([(0, y), (bw * cell - 1, y)], fill=COLOR_LINE, width=2)
            draw.line([(0, y + 1), (bw * cell - 1, y + 1)], fill=COLOR_LINE, width=1)
        else:
            x = (at - x0) * cell
            draw.line([(x, 0), (x, bh * cell - 1)], fill=COLOR_LINE, width=2)
            draw.line([(x + 1, 0), (x + 1, bh * cell - 1)], fill=COLOR_LINE, width=1)
    return np.asarray(pil, dtype=np.uint8)
