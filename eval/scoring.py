"""평가 게이트의 채점·판정 계산(모델·사진 없이 시험할 수 있는 순수 함수).

채점은 mahjong_calc `experiments/speed/robust_suite.py` 의 judge · app_flags · summary 와 같은 계산이고,
화료형·텐파이 검사는 mahjong_calc `experiments/yolo/hybrid.py` 의 check(앱의 장수·화료 검사와 같은 뜻)를 그대로 옮겼다 —
게이트가 서버 저장소만으로 돌게 하려고. 두 곳 중 한쪽을 고치면 다른 쪽도 같이 고친다.

판정 규칙(ROBUST.md "합격 기준"과 같음): unsafe·틀린 자동 반영이 늘지 않고 패 단위가 기준 −2% 이내.
여기에 맞음 수 ok 가 줄지 않을 것 · 판독 오류 err = 0 · 평가 세트 지문이 기준과 같을 것을 더한다.
"""
from __future__ import annotations

import statistics
from collections import Counter

# ---------------------------------------------------------------- 패 모양 검사(hybrid.py 그대로)
SUITS = "mpsz"


def norm(t: str) -> str:
    return "5" + t[1] if t[0] == "0" else t


def counts34(tiles: list[str]) -> list[int]:
    c = [0] * 34
    for t in tiles:
        t = norm(t)
        c[SUITS.index(t[1]) * 9 + int(t[0]) - 1] += 1
    return c


def _sets(c: list[int], i: int = 0) -> bool:
    """c 를 몸통 없이 전부 슌쯔·커쯔로 나눌 수 있나."""
    while i < 34 and c[i] == 0:
        i += 1
    if i == 34:
        return True
    if c[i] >= 3:
        c[i] -= 3
        ok = _sets(c, i)
        c[i] += 3
        if ok:
            return True
    if i < 27 and i % 9 <= 6 and c[i + 1] and c[i + 2]:
        c[i] -= 1; c[i + 1] -= 1; c[i + 2] -= 1  # noqa: E702
        ok = _sets(c, i)
        c[i] += 1; c[i + 1] += 1; c[i + 2] += 1  # noqa: E702
        if ok:
            return True
    return False


def is_win(c: list[int], n_melds: int) -> bool:
    if sum(c) + 3 * n_melds != 14:
        return False
    for i in range(34):
        if c[i] >= 2:
            c[i] -= 2
            ok = _sets(c)
            c[i] += 2
            if ok:
                return True
    if n_melds == 0:
        if sum(1 for x in c if x == 2) == 7:
            return True
        yao = [0, 8, 9, 17, 18, 26] + list(range(27, 34))
        if all(c[i] >= 1 for i in yao) and sum(c[i] for i in yao) == 14:
            return True
    return False


def waits(c: list[int], n_melds: int) -> list[int]:
    out = []
    for i in range(34):
        if c[i] >= 4:
            continue
        c[i] += 1
        if is_win(c, n_melds):
            out.append(i)
        c[i] -= 1
    return out


def check(hand: list[str], melds: list[list[str]]) -> tuple[bool, str]:
    all_tiles = hand + [t for m in melds for t in m]
    if max(counts34(all_tiles), default=0) > 4:
        return False, "같은 패 5장 이상"
    c = counts34(hand)
    n = len(hand) + 3 * len(melds)
    if n == 13:
        return (True, "텐파이") if waits(c, len(melds)) else (False, "13장인데 대기패 없음")
    if n == 14:
        return (True, "화료형") if is_win(c, len(melds)) else (False, "14장인데 화료형 아님")
    return False, f"{n}장"


# ---------------------------------------------------------------- 채점(robust_suite.py 그대로)
def meld_tiles(ms: list[str]) -> list[str]:
    return [t for m in ms for t in m.split()]


def app_flags(r: dict) -> dict:
    """앱과 같은 unsafe: 정답은 14장(쯔모·떼어 둔 화료패)인데 13장 텐파이로 읽은 것(화료패 누락)은 앱에선 경고가 붙으므로
    unsafe_app·bad_auto_app 에서 뺀다. 정답 장수를 모르는 행(want_hand 없음)은 빼지 않는다."""
    n = len(r["hand"]) + 3 * len(r["melds"])
    nw = len(r["want_hand"]) + 3 * len(r["want_melds"]) if "want_hand" in r else None
    miss = bool(r["unsafe"]) and n == 13 and nw == 14
    u = bool(r["unsafe"]) and not miss
    return {"tenpai13": miss, "unsafe_app": u, "bad_auto_app": u and not r["block"]}


def judge(hand: list[str], melds: list[str], block: bool, want_hand: list[str], want_melds: list[str]) -> dict:
    key = lambda ms: sorted(" ".join(sorted(m.split())) for m in ms)  # noqa: E731
    ok = bool(hand) and sorted(hand) == sorted(want_hand) and key(melds) == key(want_melds)
    passed = bool(hand) and check(hand, [m.split() for m in melds])[0]
    have, want = Counter(hand + meld_tiles(melds)), Counter(want_hand + meld_tiles(want_melds))
    out = {"ok": ok, "check": passed, "unsafe": passed and not ok, "bad_auto": passed and not ok and not block,
           "hit": sum((have & want).values()), "want": sum(want.values())}
    out.update(app_flags({**out, "hand": hand, "melds": melds, "block": block, "want_hand": want_hand, "want_melds": want_melds}))
    return out


SUM_KEYS = ("n", "ok", "hit", "want", "unsafe", "bad_auto", "unsafe_app", "bad_auto_app", "err")


def p90(xs: list[float]) -> float:
    xs = sorted(xs)
    return xs[int(0.9 * (len(xs) - 1))]  # mahjong_calc 측정 스크립트들과 같은 꼴(아래 쪽 순위)


def summary(rows: list[dict]) -> dict:
    """무게 w 를 곱해 더한 수(B·C·D 는 2) + 시간(장면당 초, 무게 없이 중앙 / p90 / 최대)."""
    t = Counter({k: 0 for k in SUM_KEYS})
    for r in rows:
        w = r["w"]
        t["n"] += w
        t["ok"] += w * r["ok"]
        t["hit"] += w * r["hit"]
        t["want"] += w * r["want"]
        t["unsafe"] += w * r["unsafe"]
        t["bad_auto"] += w * r["bad_auto"]
        t["unsafe_app"] += w * r["unsafe_app"]
        t["bad_auto_app"] += w * r["bad_auto_app"]
        t["err"] += w * bool(r.get("err"))
    out = {k: int(t[k]) for k in SUM_KEYS}
    out["hit_rate"] = round(out["hit"] / out["want"], 4) if out["want"] else 0.0
    secs = [r["s"] for r in rows if r.get("s") is not None]
    if secs:
        out.update(time_median_s=round(statistics.median(secs), 3), time_p90_s=round(p90(secs), 3), time_max_s=round(max(secs), 3))
    return out


# ---------------------------------------------------------------- 판정
HIT_TOL = 0.02  # 패 단위(hit/want) 허용 하락 — ROBUST.md "기준 −2% 이내"
NO_MORE = ("unsafe", "bad_auto", "unsafe_app", "bad_auto_app")


def decide(cur: dict, base: dict, cur_set: str, base_set: str) -> tuple[bool, list[str]]:
    """(통과, 이유 목록). cur·base = summary() 꼴. 이유가 하나라도 있으면 실패."""
    why: list[str] = []
    if cur_set != base_set:
        why.append(f"평가 세트가 기준과 다름(set_sha256 {cur_set[:12]} ≠ 기준 {base_set[:12]}) — 다른 세트끼리 비교하지 않는다")
        return False, why
    if cur["err"] != 0:
        why.append(f"판독 오류 err {cur['err']} (0 이어야 함)")
    if cur["ok"] < base["ok"]:
        why.append(f"맞음 ok {cur['ok']} < 기준 {base['ok']}")
    for k in NO_MORE:
        if cur[k] > base[k]:
            why.append(f"{k} {cur[k]} > 기준 {base[k]}")
    rate = cur["hit"] / cur["want"] if cur["want"] else 0.0
    base_rate = base["hit"] / base["want"] if base["want"] else 0.0
    if rate < base_rate - HIT_TOL:
        why.append(f"패 단위 hit/want {rate:.4f} < 기준 {base_rate:.4f} − {HIT_TOL}")
    return not why, why
