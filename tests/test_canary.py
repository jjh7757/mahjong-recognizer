"""정기 점검(eval/canary.py) — 망 · 사진 없이 가짜 응답으로: 쿼리 꼴 · 채점 · 판정(게이트 규칙 + 시간 경보) · 키 없음 건너뜀."""
import hashlib
import json

import pytest

from eval import canary, gate

WIN14 = "1m 2m 3m 4m 5m 6m 7m 8m 9m 1p 1p 1p 5s 5s".split()


def _evalset(tmp_path, n=2):
    scenes = []
    (tmp_path / "images").mkdir()
    for i in range(n):
        data = f"photo-{i}".encode()
        (tmp_path / "images" / f"s{i}.jpg").write_bytes(data)
        scenes.append({"name": f"s{i}", "set": "visit", "w": 1, "side": "right", "file": f"images/s{i}.jpg",
                       "sha256": hashlib.sha256(data).hexdigest(), "hand": WIN14, "melds": [],
                       "grid": {"x1": 277, "x2": 760, "y1": 159, "y2": 832, "dora": [1, 2, 3, 4], "sticks": [391, 445, 603, 639]}})
    m = {"version": "vt", "scenes": scenes, "set_sha256": gate.set_sha256(scenes)}
    (tmp_path / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    return m


def _baseline(tmp_path, m, ok, p90=2.0):
    n = len(m["scenes"])
    b = {"measured_at": "x", "evalset_set_sha256": m["set_sha256"], "models": {},
         "summary": {"n": n, "ok": ok, "hit": 14 * ok, "want": 14 * n, "unsafe": 0, "bad_auto": 0, "unsafe_app": 0, "bad_auto_app": 0,
                     "err": 0, "hit_rate": 1.0, "time_median_s": 1.5, "time_p90_s": p90, "time_max_s": 3.0}}
    p = tmp_path / "baseline.json"
    p.write_text(json.dumps(b), encoding="utf-8")
    return p


def _answer(tiles, ms=900):
    return {"tiles": [{"tile": t, "conf": 0.9} for t in tiles], "separate_tile": None, "melds": [], "block": False, "ms": {"total": ms}}


def test_query_matches_app_roles_query():
    q = canary.query({"side": "left", "grid": {"x1": 1, "x2": 2, "y1": 3, "y2": 4, "dora": [0, 0, 1, 1], "sticks": [5, 6, 7, 8]}})
    assert q == {"side": "left", "x1": 1, "x2": 2, "y1": 3, "y2": 4, "mode": "hybrid", "grid_src": "saved", "sticks": "5,6,7,8"}
    assert "sticks" not in canary.query({"side": "top", "grid": {"x1": 1, "x2": 2, "y1": 3, "y2": 4}})


def test_score_row_has_no_tiles_and_marks_http_error():
    scene = {"name": "a", "set": "visit", "w": 1, "hand": WIN14, "melds": []}
    ok = canary.score_row(scene, 200, _answer(WIN14), 1.23, 0, None)
    assert ok["ok"] and ok["err"] is None and ok["server_ms"] == 900 and "hand" not in ok and "melds" not in ok
    bad = canary.score_row(scene, 503, None, 0.1, 1, "HTTP 503")
    assert not bad["ok"] and bad["err"] == "HTTP 503" and bad["hit"] == 0


def test_time_alarm_uses_factor_two():
    row = lambda ms, err=None: {"s": 99.0, "server_ms": ms, "err": err}  # noqa: E731 — 응답 시간 s 는 아무리 길어도 안 본다
    base = {"time_p90_s": 2.0}
    assert canary.time_alarm([row(4000)], base) == []
    assert "서버 안 판독 시간 p90" in canary.time_alarm([row(4010)], base)[0]
    assert canary.time_alarm([], base) == [] and canary.time_alarm([row(None, "HTTP 503")], base) == []  # 오류는 err 규칙이 잡는다


def test_time_alarm_fails_when_server_time_missing():
    rows = [{"s": 1.0, "server_ms": 900, "err": None}, {"s": 1.0, "server_ms": None, "err": None}]
    assert "없는 응답 1/2" in canary.time_alarm(rows, {"time_p90_s": 2.0})[0]


def test_run_ignores_slow_network(tmp_path, monkeypatch):
    m = _evalset(tmp_path)
    _fake_http(monkeypatch, [_answer(WIN14), _answer(WIN14)], secs=30.0)
    report, code = canary.run(tmp_path, "http://x", "k", _baseline(tmp_path, m, ok=2, p90=2.0))
    assert code == 0 and report["verdict"]["reasons"] == [] and report["summary"]["time_p90_s"] == 30.0


def _fake_http(monkeypatch, answers, secs=1.0):
    it = iter(answers)
    monkeypatch.setattr(canary, "health", lambda url: ({"status": "ok", "git_sha": "deadbeef"}, None))
    monkeypatch.setattr(canary, "post_scene", lambda url, key, s, data: (200, next(it), secs, 0, None))


def test_run_passes_with_gate_rules(tmp_path, monkeypatch):
    m = _evalset(tmp_path)
    _fake_http(monkeypatch, [_answer(WIN14), _answer(WIN14)])
    report, code = canary.run(tmp_path, "http://x", "k", _baseline(tmp_path, m, ok=2))
    assert code == 0 and report["verdict"]["pass"] and report["server"]["git_sha"] == "deadbeef"
    assert report["summary"]["ok"] == 2 and report["server_time_s"]["median"] == 0.9
    assert "hand" not in json.dumps(report["scenes"])


def test_run_fails_on_unsafe_and_slow(tmp_path, monkeypatch):
    m = _evalset(tmp_path)
    wrong = WIN14[:-2] + ["9s", "9s"]  # 화료형이지만 틀림 → unsafe · 틀린 자동 반영
    _fake_http(monkeypatch, [_answer(WIN14, ms=5000), _answer(wrong, ms=5000)])
    report, code = canary.run(tmp_path, "http://x", "k", _baseline(tmp_path, m, ok=2, p90=2.0))
    why = " ".join(report["verdict"]["reasons"])
    assert code == 1 and "맞음 ok 1 < 기준 2" in why and "unsafe 1 > 기준 0" in why and "서버 안 판독 시간 p90" in why


def test_run_fails_when_server_down(tmp_path, monkeypatch):
    m = _evalset(tmp_path)
    monkeypatch.setattr(canary, "health", lambda url: (None, "URLError: refused"))
    report, code = canary.run(tmp_path, "http://x", "k", _baseline(tmp_path, m, ok=2))
    assert code == 1 and any("응답 없음" in r for r in report["verdict"]["reasons"])


def test_main_skips_without_key(tmp_path, monkeypatch):
    _evalset(tmp_path)
    monkeypatch.delenv("RECOGNIZER_API_KEY", raising=False)
    md = tmp_path / "summary.md"
    code = canary.main(["--evalset", str(tmp_path), "--out", str(tmp_path / "r.json"), "--md", str(md)])
    assert code == canary.SKIPPED == 78
    assert "gh secret set RECOGNIZER_API_KEY" in md.read_text(encoding="utf-8") and not (tmp_path / "r.json").exists()


def test_post_scene_retries_429_then_succeeds(monkeypatch):
    import io
    import urllib.error

    calls = []

    class Resp(io.BytesIO):
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout):
        calls.append(req)
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "too many", {"Retry-After": "2"}, io.BytesIO(b"{}"))
        return Resp(json.dumps(_answer(WIN14)).encode())

    monkeypatch.setattr(canary.urllib.request, "urlopen", urlopen)
    slept = []
    scene = {"side": "right", "grid": {"x1": 1, "x2": 2, "y1": 3, "y2": 4}}
    status, o, secs, retries, err = canary.post_scene("http://x", "the-key", scene, b"jpg", sleep=slept.append)
    assert status == 200 and retries == 1 and slept == [2] and err is None and len(o["tiles"]) == 14
    assert calls[0].get_header("X-api-key") == "the-key" and "grid_src=saved" in calls[0].full_url


@pytest.mark.parametrize("ok,expect", [(2, True), (1, True)])
def test_verdict_is_shared_with_gate(tmp_path, ok, expect):
    m = _evalset(tmp_path)
    base = gate.load_baseline(_baseline(tmp_path, m, ok=ok))
    summ = {**base["summary"], "ok": 2, "hit": 28}
    v = gate.verdict(summ, m["set_sha256"], base)
    assert v["pass"] is expect and v["baseline"]["summary"] == base["summary"]
    assert gate.verdict(summ, "other", base)["pass"] is False
