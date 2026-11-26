"""Unit tests for the gray-level trial fitting (app.trial)."""

from __future__ import annotations

import numpy as np
import pytest

from app import trial
from app.core import ValidationError


def make_world(h=64, w=64, seed=0):
    rng = np.random.default_rng(seed)
    composite = rng.integers(50, 210, (h, w)).astype(np.uint8)
    missing = np.zeros((h, w), dtype=bool)
    return composite, missing


def test_region_size_capped_at_32():
    assert trial.normalize_trial_region(None, 64, 64) is None
    assert trial.normalize_trial_region([2, 3, 34, 10], 64, 64) == (2, 3, 34, 10)
    with pytest.raises(ValidationError, match="32"):
        trial.normalize_trial_region([0, 0, 33, 5], 64, 64)
    with pytest.raises(ValidationError, match="32"):
        trial.normalize_trial_region([0, 0, 5, 33], 64, 64)


def test_line_must_lie_on_an_inner_grid_edge():
    region = (10, 20, 30, 40)
    assert trial.normalize_trial_line(None, region) is None
    assert trial.normalize_trial_line({"orientation": "v", "at": 15}, region) == {
        "orientation": "v", "at": 15}
    assert trial.normalize_trial_line({"orientation": "h", "at": 39}, region) == {
        "orientation": "h", "at": 39}
    # 边界格边（选区外沿）不允许，否则不构成“贯穿选区内部”的隔断。
    for bad in (10, 30):
        with pytest.raises(ValidationError):
            trial.normalize_trial_line({"orientation": "v", "at": bad}, region)
    for bad in (20, 40):
        with pytest.raises(ValidationError):
            trial.normalize_trial_line({"orientation": "h", "at": bad}, region)
    with pytest.raises(ValidationError):
        trial.normalize_trial_line({"orientation": "x", "at": 15}, region)


def test_trial_points_require_missing_pixels_and_0_255_gray():
    composite, missing = make_world()
    missing[30:40, 30:40] = True
    region = (28, 28, 44, 44)
    # 选区内、待补拍像素 -> 通过
    pts = trial.normalize_trial_points(
        [{"x": 30, "y": 30, "value": 0}, {"x": 31, "y": 30, "value": 255}],
        region, missing)
    assert pts == [{"x": 30, "y": 30, "value": 0}, {"x": 31, "y": 30, "value": 255}]
    # 实拍像素上禁止试色
    with pytest.raises(ValidationError, match="实拍"):
        trial.normalize_trial_points([{"x": 28, "y": 28, "value": 10}], region, missing)
    # 灰度越界
    with pytest.raises(ValidationError, match="0–255"):
        trial.normalize_trial_points([{"x": 30, "y": 30, "value": 256}], region, missing)
    with pytest.raises(ValidationError, match="0–255"):
        trial.normalize_trial_points([{"x": 30, "y": 30, "value": -1}], region, missing)
    # 选区外
    with pytest.raises(ValidationError, match="选区"):
        trial.normalize_trial_points([{"x": 5, "y": 5, "value": 10}], region, missing)
    # 最多 4 个、不可重复
    with pytest.raises(ValidationError, match="4"):
        trial.normalize_trial_points(
            [{"x": 30 + i, "y": 30, "value": 10} for i in range(5)], region, missing)
    with pytest.raises(ValidationError, match="重复"):
        trial.normalize_trial_points(
            [{"x": 30, "y": 30, "value": 10}, {"x": 30, "y": 30, "value": 20}],
            region, missing)


def test_fully_missing_region_stays_missing():
    composite, missing = make_world()
    missing[10:18, 10:18] = True
    r = trial.solve_trial(composite, missing, (10, 10, 18, 18))
    assert r["counts"] == {"real": 0, "trial": 0, "estimate": 0, "missing": 64}
    assert r["max_residual"] == 0.0
    assert all(c["kind"] == "missing" for row in r["grid"] for c in row)


def test_harmonic_fill_from_real_border_respects_tolerance():
    composite, missing = make_world(seed=3)
    missing[10:18, 10:18] = True
    region = (6, 10, 14, 18)  # 左 4 列实拍，右 4 列待补拍
    r = trial.solve_trial(composite, missing, region)
    assert r["counts"]["real"] == 32
    assert r["counts"]["estimate"] == 32
    assert r["counts"]["missing"] == 0
    assert r["max_residual"] <= trial.TRIAL_TOL
    # 用求解器同款邻接定义独立复核每个估算格的均值残差。
    grid = r["grid"]
    raw = np.array([[c["raw"] if c["kind"] == "estimate" else float(c["value"])
                     for c in row] for row in grid])
    eligible = np.array([[c["kind"] != "missing" for c in row] for row in grid])
    masks = trial._direction_masks(8, 8, None, region)
    total, count = trial._neighbor_totals(raw, masks, eligible)
    est = np.array([[c["kind"] == "estimate" for c in row] for row in grid])
    assert np.abs(raw - total / count)[est].max() <= 0.01
    # 估算值已四舍五入为 0–255 整数，实拍格保持原灰度。
    for row in grid:
        for c in row:
            assert isinstance(c["value"], int) and 0 <= c["value"] <= 255
            if c["kind"] == "real":
                assert c["value"] == int(composite[c["y"], c["x"]])


def test_vertical_barrier_disconnects_from_fixed_values():
    composite, missing = make_world(seed=4)
    missing[10:18, 10:18] = True
    region = (6, 10, 14, 18)
    # 纵向分色线位于实拍列与缺拍列之间的格边 x=10。
    r = trial.solve_trial(composite, missing, region,
                          line={"orientation": "v", "at": 10})
    assert r["counts"]["real"] == 32
    assert r["counts"]["estimate"] == 0
    assert r["counts"]["missing"] == 32


def test_trial_point_anchors_the_cut_off_component():
    composite, missing = make_world(seed=5)
    missing[10:18, 10:18] = True
    region = (10, 10, 18, 18)
    r = trial.solve_trial(
        composite, missing, region,
        line={"orientation": "v", "at": 14},
        trial_points=[{"x": 10, "y": 10, "value": 10},
                      {"x": 15, "y": 10, "value": 240}])
    # 两个被分色线隔开、各自只挂一个试色点的连通块 -> 块内恒等于试色值。
    left = [c["raw"] for row in r["grid"] for c in row
            if c["kind"] == "estimate" and c["x"] < 14]
    right = [c["raw"] for row in r["grid"] for c in row
             if c["kind"] == "estimate" and c["x"] >= 14]
    assert left and right
    assert all(abs(v - 10) <= 0.01 for v in left)
    assert all(abs(v - 240) <= 0.01 for v in right)
    assert r["counts"]["trial"] == 2 and r["counts"]["missing"] == 0


def test_horizontal_barrier_splits_components():
    composite, missing = make_world(seed=6)
    missing[10:18, 10:18] = True
    # 整块缺拍 + 横向分色线：上下两半都连不到定值。
    r = trial.solve_trial(composite, missing, (10, 10, 16, 16),
                          line={"orientation": "h", "at": 13})
    assert r["counts"] == {"real": 0, "trial": 0, "estimate": 0, "missing": 36}
    # 给下半块一个试色点后，仅下半块可解，上半块仍待补拍。
    r2 = trial.solve_trial(composite, missing, (10, 10, 16, 16),
                           line={"orientation": "h", "at": 13},
                           trial_points=[{"x": 10, "y": 14, "value": 90}])
    assert r2["counts"]["trial"] == 1
    assert r2["counts"]["estimate"] == 17  # 下半块 3×6 减去试色点
    assert r2["counts"]["missing"] == 18   # 上半块 3×6 全部连不通


def test_filter_live_points_drops_recovered_pixels():
    composite, missing = make_world()
    missing[5, 5] = True
    kept = trial.filter_live_trial_points(
        [{"x": 5, "y": 5, "value": 10}, {"x": 0, "y": 0, "value": 20}], missing)
    assert kept == [{"x": 5, "y": 5, "value": 10}]


def test_render_png_distinguishes_all_four_kinds():
    composite, missing = make_world(seed=7)
    missing[10:14, 10:14] = True
    # 纵向分色线把缺拍区分成两半：不给试色点的右半块仍待补拍，
    # 左半块由一个试色点锚定后整体可解 -> 四类像素同框。
    r = trial.solve_trial(
        composite, missing, (8, 10, 14, 14),
        line={"orientation": "v", "at": 12},
        trial_points=[{"x": 10, "y": 10, "value": 77}])
    kinds = {c["kind"] for row in r["grid"] for c in row}
    assert {"real", "trial", "estimate", "missing"} <= kinds
    cell = 14
    png = trial.render_trial_png(r, cell=cell)
    assert png.ndim == 3 and png.shape[2] == 3
    assert png.shape == (4 * cell, 6 * cell, 3)
    # 试色点单元格中心灰度接近 77。
    ty, tx = 0 * cell + cell // 2, 2 * cell + cell // 2
    assert abs(int(png[ty, tx, 0]) - 77) <= 1
    # 待补拍单元格使用暗色填充而非灰度值。
    miss_cell = next(c for row in r["grid"] for c in row if c["kind"] == "missing")
    ly = miss_cell["y"] - 10
    lx = miss_cell["x"] - 8
    center = png[ly * cell + cell // 2, lx * cell + cell // 2]
    assert tuple(center) == trial.COLOR_MISSING_FILL


def test_worst_case_32x32_converges_within_budget():
    # 32×32 选区，仅顶边一行为实拍定值，其余全待补拍（迭代最慢的情形之一）。
    composite = np.full((64, 64), 128, dtype=np.uint8)
    missing = np.ones((64, 64), dtype=bool)
    missing[20, 20:52] = False  # 顶边恢复为实拍
    r = trial.solve_trial(composite, missing, (20, 20, 52, 52))
    assert r["counts"]["real"] == 32
    assert r["counts"]["estimate"] == 32 * 31
    assert r["counts"]["missing"] == 0
    assert r["max_residual"] <= 0.01
    assert r["iterations"] <= trial.TRIAL_MAX_SWEEPS
