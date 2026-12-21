"""평가 게이트(eval/scoring.py · eval/gate.py)의 채점·판정 — 모델·사진 없이 작은 가짜 값으로."""
import hashlib
import json

import pytest

from eval import gate, scoring

# ---------------------------------------------------------------- 화료형·텐파이 검사(hybrid.check 옮긴 것)
WIN14 = "1m 2m 3m 4m 5m 6m 7m 8m 9m 1p 1p 1p 5s 5s".split()  # 일기통관 + 커쯔 + 머리


def test_check_win_14():
    assert scoring.check(WIN14, []) == (True, "화료형")


def test_check_tenpai_13():
    ok, why = scoring.check(WIN14[:-1], [])  # 5s 단기 대기
    assert ok and why == "텐파이"


def test_check_not_win_14():
    hand = "1m 2m 4m 5m 7m 8m 1p 3p 5p 7p 9p 1s 3s 5s".split()
    assert scoring.check(hand, []) == (False, "14장인데 화료형 아님")


def test_check_no_wait_13():
    hand = "1m 4m 7m 1p 4p 7p 1s 4s 7s 1z 2z 3z 5z".split()
    assert scoring.check(hand, []) == (False, "13장인데 대기패 없음")


def test_check_melds_and_red_five():
    # 울기 2개(치 0s 붉은 5) + 손패 8장 = 14장 화료형. 0 은 5 로 센다.
    hand = "2m 3m 4m 7p 8p 9p 6z 6z".split()
    melds = [["4s", "0s", "6s"], ["1z", "1z", "1z"]]
    assert scoring.check(hand, melds) == (True, "화료형")


def test_check_five_of_a_kind():
    hand = "1m 1m 1m 1m 2m 3m 4m 5m 6m 7m 8m 9m 9m".split()
    assert scoring.check(hand, [["1m", "1m", "1m"]])[1] == "같은 패 5장 이상"


def test_check_chiitoi_and_kokushi():
    chiitoi = "1m 1m 3m 3m 5p 5p 7p 7p 2s 2s 6z 6z 7z 7z".split()
    kokushi = "1m 9m 1p 9p 1s 9s 1z 2z 3z 4z 5z 6z 7z 7z".split()
    assert scoring.check(chiitoi, [])[0] and scoring.check(kokushi, [])[0]


def test_check_wrong_count():
    assert scoring.check(["1m"] * 3, []) == (False, "3장")


# ---------------------------------------------------------------- judge · app_flags
def test_judge_correct():
    j = scoring.judge(WIN14, [], False, WIN14, [])
    assert j["ok"] and j["check"] and not j["unsafe"] and not j["bad_auto"]
    assert (j["hit"], j["want"]) == (14, 14)
    assert not j["unsafe_app"] and not j["bad_auto_app"] and not j["tenpai13"]


def test_judge_unsafe_wrong_but_passes_check():
    got = WIN14[:-2] + ["9s", "9s"]  # 머리만 다르게 읽음 — 여전히 화료형
    j = scoring.judge(got, [], False, WIN14, [])
    assert not j["ok"] and j["check"] and j["unsafe"] and j["bad_auto"]
    assert (j["hit"], j["want"]) == (12, 14)
    assert j["unsafe_app"] and j["bad_auto_app"]


def test_judge_block_is_not_bad_auto():
    got = WIN14[:-2] + ["9s", "9s"]
    j = scoring.judge(got, [], True, WIN14, [])
    assert j["unsafe"] and not j["bad_auto"] and j["unsafe_app"] and not j["bad_auto_app"]


def test_judge_tenpai13_missing_win_tile_is_not_unsafe_app():
    # 정답 14장(떼어 둔 화료패)인데 13장 텐파이로 읽음 → unsafe 이지만 앱은 경고를 붙이므로 unsafe_app 아님
    j = scoring.judge(WIN14[:-1], [], False, WIN14, [])
    assert j["unsafe"] and j["tenpai13"] and not j["unsafe_app"] and not j["bad_auto_app"]


def test_judge_meld_order_and_empty():
    melds_want = ["6s 4s 0s"]
    j = scoring.judge("2m 3m 4m 7p 8p 9p 6z 6z 1z 1z 1z".split(), ["0s 6s 4s"], False,
                      "1z 1z 1z 2m 3m 4m 7p 8p 9p 6z 6z".split(), melds_want)
    assert j["ok"]
    empty = scoring.judge([], [], False, WIN14, [])
    assert not empty["ok"] and not empty["check"] and empty["hit"] == 0


# ---------------------------------------------------------------- summary(무게) · 판정
def _row(ok=True, hit=13, want=13, unsafe=False, bad=False, w=1, err=None, s=1.0):
    return {"w": w, "ok": ok, "hit": hit, "want": want, "unsafe": unsafe, "bad_auto": bad,
            "unsafe_app": unsafe, "bad_auto_app": bad, "err": err, "s": s}


def test_summary_weights_and_times():
    rows = [_row(w=2, s=1.0), _row(ok=False, hit=12, unsafe=True, bad=True, s=3.0), _row(err="X", ok=False, hit=0, s=2.0)]
    t = scoring.summary(rows)
    assert (t["n"], t["ok"], t["hit"], t["want"]) == (4, 2, 2 * 13 + 12, 4 * 13)
    assert (t["unsafe"], t["bad_auto"], t["unsafe_app"], t["bad_auto_app"], t["err"]) == (1, 1, 1, 1, 1)
    assert (t["time_median_s"], t["time_max_s"]) == (2.0, 3.0)


BASE = {"n": 46, "ok": 44, "hit": 600, "want": 606, "unsafe": 1, "bad_auto": 0, "unsafe_app": 1, "bad_auto_app": 0, "err": 0}


def test_decide_pass_same_and_better():
    assert scoring.decide(dict(BASE), BASE, "a", "a") == (True, [])
    better = dict(BASE, ok=46, hit=606, unsafe=0, unsafe_app=0)
    assert scoring.decide(better, BASE, "a", "a")[0]


def test_decide_pass_within_hit_tolerance():
    cur = dict(BASE, hit=600 - 10)  # 약 −1.65%p
    assert scoring.decide(cur, BASE, "a", "a")[0]


@pytest.mark.parametrize("change, word", [
    ({"ok": 43}, "ok"), ({"unsafe": 2}, "unsafe"), ({"bad_auto": 1}, "bad_auto"),
    ({"unsafe_app": 2}, "unsafe_app"), ({"bad_auto_app": 1}, "bad_auto_app"), ({"err": 1}, "err"),
    ({"hit": 600 - 14}, "hit/want"),
])
def test_decide_fail(change, word):
    ok, why = scoring.decide(dict(BASE, **change), BASE, "a", "a")
    assert not ok and any(word in r for r in why)


def test_decide_fail_other_evalset():
    ok, why = scoring.decide(dict(BASE), BASE, "a" * 64, "b" * 64)
    assert not ok and "평가 세트" in why[0]


# ---------------------------------------------------------------- 평가 세트 확인(sha256)
def test_load_evalset_checks_sha(tmp_path):
    (tmp_path / "images").mkdir()
    data = b"\xff\xd8 not really a jpeg"
    (tmp_path / "images" / "a.jpg").write_bytes(data)
    sc = [{"name": "a", "file": "images/a.jpg", "sha256": hashlib.sha256(data).hexdigest()}]
    m = {"version": "t", "scenes": sc, "set_sha256": gate.set_sha256(sc)}
    (tmp_path / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    assert gate.load_evalset(tmp_path)[1] == []
    (tmp_path / "images" / "a.jpg").write_bytes(data + b"!")
    assert any("sha256 다름" in b for b in gate.load_evalset(tmp_path)[1])


def test_markdown_has_table():
    rep = {"summary": dict(BASE, hit_rate=0.99), "verdict": {"pass": False, "reasons": ["ok 43 < 기준 44"], "baseline": {"summary": BASE}},
           "evalset": {"version": "v1", "set_sha256": "e" * 64}, "git_sha": "f" * 40, "scenes": [{"name": "x", "ok": False}]}
    md = gate.markdown(rep)
    assert "| ok | 44 | 44 |" in md and "실패" in md and "x" in md
