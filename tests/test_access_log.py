"""구조화 요청 로그(app/main.py AccessLog, MLOps 4단계)와 scripts/log_summary.py — 줄 꼴 · 키·사진·읽은 패가 안 들어가는지."""
import io
import json
import logging

from fastapi.testclient import TestClient
from PIL import Image

from app import main as server
from app import roles
from scripts import log_summary

SECRET = "canary-secret-key-0123456789"
TILES = ["1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s", "1z", "1z", "5z", "5z"]


def _jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (20, 120, 60)).save(buf, "JPEG")
    return buf.getvalue()


def _access_lines(caplog) -> list[dict]:
    out = []
    for rec in caplog.records:
        if rec.name == "recognizer.access":
            out.append(json.loads(rec.getMessage()))
    return out


def _fake_read_roles(reader, jpeg, side, grid, mode, net, frame, src):
    return {"face_up": True, "framed": True, "block": False, "mode": mode,
            "tiles": [{"tile": t, "conf": 0.95 if i else 0.5} for i, t in enumerate(TILES)],
            "separate_tile": {"tile": "5z", "conf": 0.6}, "melds": [], "roles": [], "ms": {"total": 12}, "wall_frame": "saved"}


def test_localroles_access_line_has_summary_but_no_key_photo_or_tiles(monkeypatch, caplog):
    monkeypatch.setattr(server, "API_KEY", SECRET)
    monkeypatch.setattr(server, "recognizer", object())
    monkeypatch.setattr(server, "_local_reader", object())
    monkeypatch.setattr(server, "_model_tags", {"det": "7572004b814b", "role": "1d7124c588d1"})
    monkeypatch.setattr(roles, "read_roles", _fake_read_roles)
    monkeypatch.setenv("GIT_SHA", "abc123")
    client = TestClient(server.app)
    photo = _jpeg()
    caplog.set_level(logging.INFO, logger="recognizer.access")
    r = client.post("/v2/localroles", files={"image": ("secret-photo-name.jpg", photo, "image/jpeg")},
                    params={"side": "bottom", "x1": 280, "x2": 745, "y1": 173, "y2": 713, "grid_src": "saved"},
                    headers={"x-api-key": SECRET})
    assert r.status_code == 200, r.text
    lines = [x for x in _access_lines(caplog) if x["path"] == "/v2/localroles"]
    assert len(lines) == 1
    line = lines[0]
    assert line["evt"] == "access" and line["method"] == "POST" and line["status"] == 200
    assert line["git_sha"] == "abc123" and isinstance(line["ms"], float) and line["req_bytes"] > len(photo)
    assert line["resp_bytes"] == len(r.content)
    assert line["roles"] == {"framed": True, "block": False, "tiles": 14, "low_conf": 2, "melds": 0, "wall_frame": "saved"}
    assert line["models"] == {"det": "7572004b814b", "role": "1d7124c588d1"}
    assert set(line) == {"ts", "evt", "method", "path", "status", "ms", "git_sha", "req_bytes", "resp_bytes", "roles", "models"}
    raw = "\n".join(rec.getMessage() for rec in caplog.records if rec.name == "recognizer.access")
    assert SECRET not in raw and "secret-photo-name" not in raw and "1m" not in raw and "grid_src" not in raw
    assert photo[:64].hex() not in raw


def test_access_line_for_rejected_and_health(monkeypatch, caplog):
    monkeypatch.setattr(server, "API_KEY", SECRET)
    monkeypatch.setattr(server, "recognizer", object())
    client = TestClient(server.app)
    caplog.set_level(logging.INFO, logger="recognizer.access")
    assert client.get("/").status_code == 200
    bad = client.post("/v2/localroles", files={"image": ("a.jpg", _jpeg(), "image/jpeg")},
                      params={"side": "bottom", "x1": 280, "x2": 745, "y1": 173, "y2": 713}, headers={"x-api-key": "wrong-key"})
    assert bad.status_code == 401
    monkeypatch.setattr(server, "MAX_UPLOAD", 10)
    monkeypatch.setattr(server, "MULTIPART_SLACK", 0)
    big = client.post("/v2/localroles", files={"image": ("a.jpg", _jpeg(), "image/jpeg")},
                      params={"side": "bottom", "x1": 280, "x2": 745, "y1": 173, "y2": 713}, headers={"x-api-key": "wrong-key"})
    assert big.status_code == 413
    lines = _access_lines(caplog)
    by = [(x["method"], x["path"], x["status"]) for x in lines]
    assert ("GET", "/", 200) in by and ("POST", "/v2/localroles", 401) in by and ("POST", "/v2/localroles", 413) in by
    for x in lines:
        assert "roles" not in x and "models" not in x  # 판독이 끝난 요청에만
    raw = "\n".join(rec.getMessage() for rec in caplog.records if rec.name == "recognizer.access")
    assert SECRET not in raw and "wrong-key" not in raw


def test_log_summary_groups_paths_and_ignores_other_lines():
    lines = [
        "2026-12-21 03:00:00,000 INFO gemini recognizer ready",
        '2026-12-21 03:00:01,000 INFO {"ts":"2026-12-21T03:00:01Z","evt":"access","method":"GET","path":"/","status":200,"ms":1.0,"git_sha":"x"}',
        *[f'2026-12-21 03:00:0{i},000 INFO {{"ts":"t","evt":"access","method":"POST","path":"/v2/localroles","status":200,"ms":{1000 + i * 100},'
          f'"git_sha":"x","roles":{{"block":{"true" if i == 0 else "false"},"tiles":14,"low_conf":{1 if i < 2 else 0}}}}}' for i in range(5)],
        '{"ts":"t","evt":"access","method":"POST","path":"/v2/localroles","status":401,"ms":2.0,"git_sha":"x"}',
        "not json {broken",
    ]
    rows = log_summary.parse(lines)
    assert len(rows) == 7
    table = {r["path"]: r for r in log_summary.summarize(rows)}
    lr = table["/v2/localroles"]
    assert lr["n"] == 6 and lr["errors"] == 1 and abs(lr["error_rate"] - 1 / 6) < 1e-9
    assert lr["ms_max"] == 1400 and lr["ms_median"] == 1150  # 2 · 1000 · 1100 · 1200 · 1300 · 1400
    assert lr["read"] == 5 and lr["block"] == 1 and lr["low_conf_any"] == 2
    assert table["/"]["n"] == 1 and table["/"]["errors"] == 0
    md = log_summary.markdown(log_summary.summarize(rows))
    assert "/v2/localroles" in md and "| 경로 |" in md
