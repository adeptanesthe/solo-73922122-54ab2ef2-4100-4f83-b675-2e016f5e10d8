"""API tests for the gray-level trial fitting endpoints."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from app import server
from app.core import CalibrationConflictError


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(server, "store", server.JobStore(tmp_path / "data"))
    monkeypatch.setattr(server, "SAMPLE_DIR",
                        Path(__file__).resolve().parent.parent / "samples")
    server.app.config.update(TESTING=True)
    return server.app.test_client()


def load_sample_and_composite(client):
    jid = client.post("/api/jobs").get_json()["job_id"]
    st = client.post(f"/api/jobs/{jid}/samples").get_json()
    r = client.post(f"/api/jobs/{jid}/annotation",
                    json={"calib": st["calib"], "boxes": st["boxes"]})
    assert r.status_code == 200
    return jid, r.get_json()["state"]


def test_trial_requires_existing_composite(client):
    jid = client.post("/api/jobs").get_json()["job_id"]
    r = client.post(f"/api/jobs/{jid}/trial", json={"region": [0, 0, 10, 10]})
    assert r.status_code == 400
    assert "合成" in r.get_json()["error"]


def test_trial_region_validation(client):
    jid, _ = load_sample_and_composite(client)
    # 单边超过 32
    r = client.post(f"/api/jobs/{jid}/trial",
                    json={"region": [0, 0, 33, 10]})
    assert r.status_code == 400 and "32" in r.get_json()["error"]
    # 缺少选区
    r = client.post(f"/api/jobs/{jid}/trial", json={"region": None})
    assert r.status_code == 400
    # 试色灰度越界
    r = client.post(f"/api/jobs/{jid}/trial",
                    json={"region": [100, 130, 110, 140],
                          "points": [{"x": 100, "y": 130, "value": 300}]})
    assert r.status_code == 400 and "0–255" in r.get_json()["error"]
    # 超过 4 个试色点
    pts = [{"x": 100 + i, "y": 130, "value": 10} for i in range(5)]
    r = client.post(f"/api/jobs/{jid}/trial",
                    json={"region": [100, 130, 110, 140], "points": pts})
    assert r.status_code == 400 and "4" in r.get_json()["error"]


def test_trial_solve_with_and_without_barrier(client):
    jid, _ = load_sample_and_composite(client)
    # 跨缺拍边界的选区：左侧实拍、右侧缺拍，无分色线 -> 缺拍格全部可估算。
    r = client.post(f"/api/jobs/{jid}/trial",
                    json={"region": [88, 130, 112, 146]})
    assert r.status_code == 200
    res = r.get_json()["state"]["trial_result"]
    assert res["counts"]["real"] > 0
    assert res["counts"]["missing"] == 0
    assert res["counts"]["estimate"] > 0
    assert res["max_residual"] <= 0.01

    # 纵向分色线切断缺拍格与实拍列的邻接 -> 右半块回到待补拍。
    r = client.post(f"/api/jobs/{jid}/trial",
                    json={"region": [88, 130, 112, 146],
                          "line": {"orientation": "v", "at": 96}})
    res = r.get_json()["state"]["trial_result"]
    assert res["counts"]["estimate"] == 0
    assert res["counts"]["missing"] == 16 * 16

    # 在被隔断的半块里放一个试色点 -> 该半块全部可解，且试色点计入 trial。
    r = client.post(f"/api/jobs/{jid}/trial",
                    json={"region": [88, 130, 112, 146],
                          "line": {"orientation": "v", "at": 96},
                          "points": [{"x": 100, "y": 130, "value": 77}]})
    res = r.get_json()["state"]["trial_result"]
    assert res["counts"]["trial"] == 1
    assert res["counts"]["missing"] == 0
    assert res["counts"]["estimate"] == 16 * 16 - 1
    # 小样 PNG 可下载且为 RGB。
    png = client.get(f"/api/jobs/{jid}/trial-sample.png")
    assert png.status_code == 200
    assert Image.open(io.BytesIO(png.data)).mode == "RGB"


def test_trial_point_on_real_pixel_rejected(client):
    jid, _ = load_sample_and_composite(client)
    r = client.post(f"/api/jobs/{jid}/trial",
                    json={"region": [88, 130, 112, 146],
                          "points": [{"x": 88, "y": 130, "value": 10}]})
    assert r.status_code == 400 and "实拍" in r.get_json()["error"]


def test_clear_trial_and_sample_404(client):
    jid, _ = load_sample_and_composite(client)
    client.post(f"/api/jobs/{jid}/trial", json={"region": [100, 130, 110, 140]})
    assert client.get(f"/api/jobs/{jid}/trial-sample.png").status_code == 200
    r = client.delete(f"/api/jobs/{jid}/trial")
    assert r.status_code == 200
    st = r.get_json()["state"]
    assert st["trial_region"] is None and st["trial_result"] is None
    assert client.get(f"/api/jobs/{jid}/trial-sample.png").status_code == 404


def test_composite_update_reruns_trial_and_drops_recovered_points(client):
    jid, st = load_sample_and_composite(client)
    # 在中心缺拍区放一个试色点并求解。
    r = client.post(f"/api/jobs/{jid}/trial",
                    json={"region": [88, 130, 112, 146],
                          "points": [{"x": 100, "y": 130, "value": 50}]})
    assert r.status_code == 200
    # 清除全部 4 个中心遮挡框 -> 中心缺拍区恢复实拍，试色点应被自动移除，
    # 小样用新底图重解（选区内不再有待补拍/试填/估算）。
    new_boxes = [None, st["boxes"][1], None, None, None]
    r = client.post(f"/api/jobs/{jid}/annotation",
                    json={"calib": st["calib"], "boxes": new_boxes})
    assert r.status_code == 200
    st2 = r.get_json()["state"]
    assert st2["missing_pixels"] == 0
    tr = st2["trial_result"]
    assert tr is not None
    assert tr["dropped_points"] == 1
    assert tr["points"] == []
    assert tr["counts"]["trial"] == 0
    assert tr["counts"]["estimate"] == 0
    assert tr["counts"]["missing"] == 0
    assert tr["counts"]["real"] == 24 * 16


def test_conflict_keeps_previous_trial_sample(client, monkeypatch):
    jid, st = load_sample_and_composite(client)
    r = client.post(f"/api/jobs/{jid}/trial",
                    json={"region": [100, 130, 110, 140],
                          "points": [{"x": 100, "y": 130, "value": 50}]})
    good_sample = r.get_json()["state"]["trial_result"]

    original = server.core.solve_offsets

    def boom(n, edges):
        raise CalibrationConflictError("模拟冲突")

    server.core.solve_offsets = boom
    try:
        r2 = client.post(f"/api/jobs/{jid}/annotation",
                         json={"calib": st["calib"], "boxes": st["boxes"]})
    finally:
        server.core.solve_offsets = original
    assert r2.status_code == 409
    kept = r2.get_json()["state"]["trial_result"]
    assert kept == good_sample
    # 小样 PNG 仍可访问，内容沿用冲突前版本。
    assert client.get(f"/api/jobs/{jid}/trial-sample.png").status_code == 200


def test_uploading_new_photos_clears_trial(client):
    jid, _ = load_sample_and_composite(client)
    client.post(f"/api/jobs/{jid}/trial", json={"region": [100, 130, 110, 140]})
    # 重新载入示例照片相当于换照片：试色必须清空。
    st = client.post(f"/api/jobs/{jid}/samples").get_json()
    assert st["trial_region"] is None and st["trial_result"] is None
