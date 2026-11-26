"""演示灰度试配小样：对比“无分色线”和“有分色线”两种情形。

直接运行（需要先能载入内置示例并完成一次合成）：

    python scripts/demo_trial.py [输出目录]

脚本通过 Flask 测试客户端走完整接口流程，把小样 PNG 与摘要写入输出目录
（默认 demo_output/）。正式合成底图始终由照片合成，本脚本只生成小样。
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import server  # noqa: E402


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(tempfile.mkdtemp(prefix="trial-demo-") or "/tmp/trial-demo") / "data"
    server.store = server.JobStore(data_dir)
    server.SAMPLE_DIR = Path(__file__).resolve().parent.parent / "samples"
    server.app.config.update(TESTING=True)
    client = server.app.test_client()

    jid = client.post("/api/jobs").get_json()["job_id"]
    st = client.post(f"/api/jobs/{jid}/samples").get_json()
    r = client.post(
        f"/api/jobs/{jid}/annotation",
        json={"calib": st["calib"], "boxes": st["boxes"]},
    )
    assert r.status_code == 200, r.get_data(as_text=True)
    st = r.get_json()["state"]
    print(f"示例合成完成：待补拍像素 {st['missing_pixels']} / {st['total_pixels']}")

    # 选区跨在中心缺拍块左边界上：左边 8 列是实拍定值，右边 16 列是待补拍。
    region = [88, 130, 112, 146]

    cases = [
        ("no_line", None, [], "无分色线：缺拍格经四邻均值全部连通实拍值"),
        ("with_line", {"orientation": "v", "at": 96}, [],
         "有分色线：隔断实拍与缺拍格，右半块连不到定值，仍标待补拍"),
        ("with_line_and_trial",
         {"orientation": "v", "at": 96},
         [{"x": 100, "y": 130, "value": 77}],
         "分色线 + 试色点：右半块改由试色灰度锚定后可解"),
    ]

    summary = []
    for name, line, points, desc in cases:
        payload = {"region": region, "points": points}
        if line is not None:
            payload["line"] = line
        resp = client.post(f"/api/jobs/{jid}/trial", json=payload)
        assert resp.status_code == 200, resp.get_data(as_text=True)
        result = resp.get_json()["state"]["trial_result"]
        png = client.get(f"/api/jobs/{jid}/trial-sample.png")
        assert png.status_code == 200
        out_png = out_dir / f"trial_{name}.png"
        Image.open(io.BytesIO(png.data)).save(out_png)
        item = {
            "case": name,
            "description": desc,
            "region": result["region"],
            "line": result["line"],
            "points": result["points"],
            "counts": result["counts"],
            "max_residual": result["max_residual"],
            "iterations": result["iterations"],
            "png": str(out_png),
        }
        summary.append(item)
        print(f"\n== {name} ==")
        print(desc)
        print("分类计数:", result["counts"],
              "| 最大残差:", result["max_residual"],
              "| 迭代轮数:", result["iterations"])

    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n小样与摘要已写入 {out_dir}")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        __file__).resolve().parent.parent / "demo_output"
    main(target)
