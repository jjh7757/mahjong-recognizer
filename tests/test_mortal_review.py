"""패보 리뷰 등급(app/mortal_review.py · POST /v2/review/mortal).

시험 자료 tests/fixtures/mortal/<판>.json: 11-14 매장 패보 21판(2반장 10 · 3반장 11, 이름 칸은 "플레이어 N")을
앱 내보내기(tenhou6)로 바꾼 것 — 남의 쯔모기리 모름을 tedashi · tsumogiri 두 가정으로. 기대값은 노트북 1단계 결과
(mahjong_calc metrics 표 16-18)의 hero 결정마다 실제 수 · 1위 · 등급. 만드는 법: scripts/mortal_compare.py --write-fixtures.

libriichi(Rust 확장)가 필요한 시험은 MORTAL_REQUIRED=1 이면 libriichi 가 없을 때 건너뛰지 않고 실패한다(CI test job 이
libriichi 를 빌드하고 이 값을 켠다). 로컬에서 libriichi 없이 돌리면 그 시험만 건너뛴다.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import main as server
from app import mortal_review as mr

FIX = Path(__file__).parent / "fixtures" / "mortal"
GAMES = sorted(p.stem for p in FIX.glob("*.json"))
PATH = "/v2/review/mortal"

try:
    import libriichi.mjai  # noqa: F401

    HAVE_LIBRIICHI = True
except ImportError:
    HAVE_LIBRIICHI = False
if os.environ.get("MORTAL_REQUIRED") == "1" and not HAVE_LIBRIICHI:
    # 조용히 건너뛰지 않게: 수집 단계에서 실패시킨다(CI 가 빨갛게).
    raise RuntimeError("MORTAL_REQUIRED=1 인데 libriichi 를 import 할 수 없다 — CI 의 libriichi 빌드를 확인할 것")
needs_libriichi = pytest.mark.skipif(not HAVE_LIBRIICHI, reason="libriichi 없음(로컬). CI 는 MORTAL_REQUIRED=1")


def _fixture(name: str, assume: str = "tedashi") -> dict:
    return copy.deepcopy(json.loads((FIX / f"{name}.json").read_text(encoding="utf-8"))[assume])


def _req(name: str, assume: str = "tedashi") -> dict:
    return _fixture(name, assume)["request"]


def _winning_kyoku(hand=None, dora=None) -> list:
    """hero(자리 0) 배패 + 9s 쯔모로 쯔모 화료하는 짧은 국(mortal_review.self_check 와 같은 손)."""
    hand = hand or [12, 13, 14, 25, 26, 27, 32, 33, 34, 37, 38, 41, 41]
    k = [[0, 0, 0], [25000] * 4, [11] if dora is None else dora, [], hand, [39], []]
    for _ in range(3):
        k += [[], [], []]
    return k + [["和了", [0, 0, 0, 0], [0, 0, 0, ""]]]


def _wrap(kyoku: list, hero: int = 0) -> dict:
    return {"tenhou6": {"title": ["", ""], "name": [f"플레이어 {i}" for i in range(1, 5)], "log": [kyoku]},
            "hero": hero}


# ---------------------------------------------------------------- 시험 자료 자체

def test_fixtures_have_no_real_names():
    assert len(GAMES) == 21
    for g in GAMES:
        data = json.loads((FIX / f"{g}.json").read_text(encoding="utf-8"))
        assert set(data) == {"tedashi", "tsumogiri"}
        for v in data.values():
            assert v["request"]["tenhou6"]["name"] == ["플레이어 1", "플레이어 2", "플레이어 3", "플레이어 4"]
            assert v["request"]["tenhou6"]["title"] == ["", ""]


# ---------------------------------------------------------------- 등급 규칙(설계서 5절)

def test_grade_rule_constants_in_one_place():
    assert mr.GRADE_RULE == {"tau": 0.1, "good_p": 0.10, "mistake_delta": 0.5, "blunder_delta": 1.5}


@pytest.mark.parametrize("q_actual, want", [
    (1.2, "best"),          # 실제 수가 1위
    (0.9, "good"),          # Δ 0.1 → p = 1/(1+e) ≈ 0.27 ≥ 10%
    (0.7, "inaccuracy"),    # Δ 0.3 → p ≈ 0.047 < 10%, Δ < 0.5
    (0.5, "mistake"),       # Δ 0.5 경계는 mistake
    (-0.49, "mistake"),     # Δ 1.49
    (-0.5, "blunder"),      # Δ 1.5 경계는 blunder
])
def test_grade_thresholds(q_actual, want):
    g = mr.grade({"1m": 1.0, "2m": q_actual}, "2m")
    assert g["grade"] == want


def test_grade_good_uses_p_not_delta():
    # 후보가 많아 1위 확률이 낮을 때: Δ 가 작아도 p ≥ 10% 면 good, 넘으면 inaccuracy
    q = {"1m": 1.0, "2m": 0.95, "3m": 0.95, "4m": 0.95}
    assert mr.grade(q, "2m")["grade"] == "good"
    q = {"1m": 1.0, "2m": 0.75}
    g = mr.grade(q, "2m")
    assert g["p_actual"] < 0.10 and g["grade"] == "inaccuracy"


def test_grade_forced_and_rule_violation():
    assert mr.grade({"Pass": 0.3}, "Pass")["grade"] == "forced"
    g = mr.grade({"Pass": 0.48, "Chi(low)": -0.8}, "Hora")
    assert g["grade"] == "rule_violation" and g["delta"] is None and g["p_actual"] is None and g["best"] == "Pass"


def test_grade_top_is_sorted_and_capped():
    q = {n: -i * 0.1 for i, n in enumerate(["1m", "2m", "3m", "4m", "5m", "6m", "7m"])}
    g = mr.grade(q, "7m")
    assert [t[0] for t in g["top"]] == ["1m", "2m", "3m", "4m", "5m"] and g["rank"] == 7
    assert abs(sum(mr.grade(q, "1m")["top"][k][2] for k in range(5)) - 1) < 0.01


# ---------------------------------------------------------------- 입력 검사

@pytest.mark.parametrize("mutate, msg", [
    (lambda r: r.pop("hero"), "hero"),
    (lambda r: r.update(hero=4), "hero"),
    (lambda r: r.update(hero=True), "hero"),
    (lambda r: r.update(tenhou6=[]), "tenhou6"),
    (lambda r: r["tenhou6"]["log"].append(r["tenhou6"]["log"][0]), "한 국"),
    (lambda r: r["tenhou6"]["log"][0].__delitem__(slice(15, None)), "칸"),
    (lambda r: r["tenhou6"]["log"][0][4].append(99), "배패"),
    (lambda r: r["tenhou6"]["log"][0][6].append("x1"), "표기"),
    (lambda r: r["tenhou6"]["log"][0][5].extend([11] * 50), "목록"),
    (lambda r: r["tenhou6"]["log"][0][2].extend([11] * 5), "표시패"),
])
def test_validate_rejects(mutate, msg):
    req = _req("h3_143158")
    mutate(req)
    with pytest.raises(ValueError, match=msg):
        mr.validate_request(req)


def test_validate_accepts_all_fixtures():
    for g in GAMES:
        for u in ("tedashi", "tsumogiri"):
            mr.validate_request(_req(g, u))


# ---------------------------------------------------------------- 상태(엔진 없이 걸러지는 것)

def test_no_dora_indicator_is_dora_unknown():
    req = _req("r13_132644")
    req["tenhou6"]["log"][0][2] = []
    out = mr.review(req)
    assert out["status"] == "dora_unknown" and "표시패" in out["reason"] and out["decisions"] == []


def test_fifth_indicator_is_dora_unknown():
    # hero 손에 1m 넷 + 표시패 1m → 5장째
    hand = [11, 11, 11, 11, 25, 26, 27, 32, 33, 34, 37, 38, 41]
    out = mr.review(_wrap(_winning_kyoku(hand=hand, dora=[11])))
    assert out["status"] == "dora_unknown" and "1m" in out["reason"]


def test_too_many_copies_not_indicator_is_unsupported():
    hand = [11, 11, 11, 11, 25, 26, 27, 32, 33, 34, 37, 38, 41]
    k = _winning_kyoku(hand=hand, dora=[21])
    k[5] = [11]  # 5장째 1m 을 뽑음
    out = mr.review(_wrap(k))
    assert out["status"] == "unsupported" and "1m" in out["reason"]


def test_no_hero_hand_is_unsupported():
    # 손패 없는 판(1단계 r20): hero 배패가 없음
    k = _winning_kyoku()
    k[4] = []
    out = mr.review(_wrap(k))
    assert out["status"] == "unsupported" and "배패" in out["reason"]


def test_chankan_is_unsupported():
    # 깡 판(자리 2 가 10번째 버림 자리에서 가깡)을 가깡에서 끝나게 자르면 창깡 론 꼴
    req = _req("h3_144748")
    k = req["tenhou6"]["log"][0]
    assert k[12][9] == "47k474747"
    k[11], k[12] = k[11][:10], k[12][:10]
    out = mr.review(req)
    assert out["status"] == "unsupported" and "창깡" in out["reason"]


def test_bad_order_is_unsupported():
    req = _req("h3_143158")
    k = req["tenhou6"]["log"][0]
    k[5][0] = "11p1111"  # hero 첫 뽑기 자리에 울기 표기
    out = mr.review(req)
    assert out["status"] == "unsupported" and "변환 못 함" in out["reason"]


def test_kakan_conversion_events():
    kyoku, hero = mr.validate_request(_req("h3_144748"))
    ev = mr.to_mjai(kyoku, hero)
    kinds = [e["type"] for e in ev]
    i = kinds.index("kakan")
    assert ev[i]["actor"] == 2 and ev[i]["pai"] == "C" and ev[i]["consumed"] == ["C", "C", "C"]
    assert kinds[i + 1] == "tsumo" and ev[i + 1]["actor"] == 2      # 영상패
    assert kinds[i + 2] == "dora" and ev[i + 2]["dora_marker"] == "N"  # 가깡 도라는 버림 바로 앞(convlog 와 같게)
    assert kinds[i + 3] == "dahai"
    assert all(e["pai"] == "?" for e in ev if e["type"] == "tsumo" and e["actor"] != hero)  # 남의 뽑기는 가림
    assert all(h == ["?"] * 13 for p, h in enumerate(ev[1]["tehais"]) if p != hero)


# ---------------------------------------------------------------- 라우트(엔진 없이)

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(server, "API_KEY", "")
    monkeypatch.setattr(server, "recognizer", None)  # Gemini 없이도 돈다
    with TestClient(server.app) as c:
        yield c


def test_route_listed_in_health(client):
    assert PATH in client.get("/").json()["endpoints"]


def test_route_401(client, monkeypatch):
    monkeypatch.setattr(server, "API_KEY", "secret")
    req = _wrap(_winning_kyoku(dora=[]))
    assert client.post(PATH, json=req).status_code == 401
    assert client.post(PATH, json=req, headers={"X-Api-Key": "nope"}).status_code == 401
    assert client.post(PATH, json=req, headers={"X-Api-Key": "secret"}).status_code == 200


def test_route_422_and_413(client):
    assert client.post(PATH, json={"hero": 0}).status_code == 422
    assert client.post(PATH, content=b"{not json", headers={"Content-Type": "application/json"}).status_code == 422
    assert client.post(PATH, content=b"\xff\xfe", headers={"Content-Type": "application/json"}).status_code == 422
    big = b'{"hero": 0, "pad": "' + b"x" * mr.MAX_REQUEST_BYTES + b'"}'
    assert client.post(PATH, content=big, headers={"Content-Type": "application/json"}).status_code == 413


def test_route_status_without_engine(client):
    r = client.post(PATH, json=_wrap(_winning_kyoku(dora=[])))
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "dora_unknown" and body["model"] == "mortal-s42"
    assert body["onnx_sha256"] == mr.ONNX_SHA256 and body["decisions"] == [] and body["reason"]


def test_route_429_own_limiter_and_busy(client, monkeypatch):
    monkeypatch.setattr(server, "_mortal_limiter", server.RateLimiter(per_min=1, burst=1))
    req = _wrap(_winning_kyoku(dora=[]))
    assert client.post(PATH, json=req).status_code == 200
    r = client.post(PATH, json=req)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
    assert server._limiter.tokens == server.RATE_BURST  # 사진 판독 제한기와 따로
    monkeypatch.setattr(server, "_mortal_limiter", server.RateLimiter(per_min=60, burst=10))
    monkeypatch.setattr(server, "_mortal_pending", server.MORTAL_QUEUE)  # 앞 요청이 밀려 있음
    r = client.post(PATH, json=req)
    assert r.status_code == 429 and r.headers["Retry-After"] == str(server.MORTAL_BUSY_RETRY_S)


def test_route_503_without_libriichi(client, monkeypatch):
    def boom():
        raise ImportError("no libriichi")

    monkeypatch.setattr(mr, "get_engine", boom)
    r = client.post(PATH, json=_wrap(_winning_kyoku()))
    assert r.status_code == 503


# ---------------------------------------------------------------- libriichi + ONNX(CI 에서 반드시 돈다)

@needs_libriichi
def test_onnx_file_matches_recorded_sha():
    assert mr.ONNX_PATH.stat().st_size == 43_673_425
    assert mr._sha256(mr.ONNX_PATH) == mr.ONNX_SHA256


@needs_libriichi
def test_self_check():
    assert mr.self_check()["result"] == "pass"


@needs_libriichi
@pytest.mark.parametrize("assume", ["tedashi", "tsumogiri"])
@pytest.mark.parametrize("game", GAMES)
def test_same_answer_as_phase1(game, assume):
    """설계서 10절 5 합격 기준: hero 결정 수 · 실제 수 · 1위 · 등급이 노트북 1단계와 100% 같음."""
    fx = _fixture(game, assume)
    out = mr.review(fx["request"])
    assert out["status"] == "ok", out["reason"]
    got = [{k: d[k] for k in ("actual", "best", "grade")} for d in out["decisions"]]
    assert got == fx["expected"]
    assert sum(out["counts"].values()) == len(got)


@needs_libriichi
def test_furiten_ron_is_rule_violation():
    out = mr.review(_req("h3_151410"))
    bad = [d for d in out["decisions"] if d["grade"] == "rule_violation"]
    assert out["status"] == "ok" and len(bad) == 1
    d = bad[0]
    assert d["n"] == 12 and d["actual"] == "Hora" and d["at_furiten"] is True and d["best"] == "Pass"
    assert d["delta"] is None and d["p_actual"] is None and out["counts"]["rule_violation"] == 1


@needs_libriichi
def test_kakan_game_reviews_all_decisions():
    out = mr.review(_req("h3_144748"))
    assert out["status"] == "ok" and len(out["decisions"]) == 22 and out["counts"]["rule_violation"] == 0


@needs_libriichi
def test_route_ok_shape(client):
    r = client.post(PATH, json=_req("h3_144748", "tsumogiri"))
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["reason"] is None and body["hero"] == 0
    assert set(body["counts"]) == set(mr.GRADES)
    d = body["decisions"][0]
    assert {"n", "trigger", "actual", "best", "top", "delta", "p_actual", "grade"} <= set(d)
    assert 1 <= len(d["top"]) <= 5 and all(len(t) == 3 for t in d["top"])
    assert body["timing"]["infer_ms"] <= body["elapsed_ms"]
