"""패보 리뷰 — Mortal-S42(딥러닝 마작 AI)로 hero 결정마다 Q 값 · 최선의 수 · 등급(POST /v2/review/mortal).

설계: mahjong_calc/docs/mortal_review_design_1201.md 5절(등급 규칙) · 10절(이 라우트 명세).
흐름: tenhou.net/6 한 국 → mjai 사건(남의 배패 · 뽑은 패는 `?` 로 가림) → libriichi `Bot`(관측 인코더 · 합법수,
Rust · AGPL-3.0-or-later, third_party/mortal) → ONNX 모델(app/assets/mortal-s42.onnx, onnxruntime, PyTorch 없음) →
hero 결정마다 Q 값 → 실제 수와 견줘 등급.

노트북 1단계(mahjong_calc experiments/paifu_review/mortal_local.py · mortal_onnx/{ort_engine,run_check}.py)에서
동작을 확인한 코드를 옮겼다. 다른 점: 표시패가 없으면 임시 표시패를 넣지 않고 `dora_unknown` 으로 돌려준다.

상태: ok · dora_unknown(표시패 없음 · 5장째가 되는 표시패) · unsupported(손패 없는 판 · 창깡 · 변환 못 함 ·
libriichi 가 거절). 입력 모양이 틀리면 ValueError(라우트가 422).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from collections import Counter
from pathlib import Path

log = logging.getLogger("recognizer")

MODEL_NAME = "mortal-s42"
ONNX_PATH = Path(__file__).resolve().parent / "assets" / "mortal-s42.onnx"
# 1단계에서 내보낸 파일(43,673,425 바이트) 그대로. 읽을 때 이 값과 대조한다.
ONNX_SHA256 = "30381bf21389e2d25d3edf48fed11bf772336ef3daeee67d1bdae7fb9dd30cb4"
# onnxruntime 연산 스레드(운영 t4g.small 은 2코어). 노트북에서 1 · 2 가 기본(16)보다 빨랐다(metrics 표 16-17).
THREADS = int(os.environ.get("MORTAL_THREADS", 2))

# ---------------------------------------------------------------- 등급 규칙(설계서 5절 — 결과를 보고 바꾸지 말 것)
# Δ = Q(1위) − Q(실제 수), p = softmax(Q/τ) 의 실제 수 확률.
TAU = 0.1
GOOD_P = 0.10          # p ≥ 10% 면 good(1위가 아닐 때)
MISTAKE_DELTA = 0.5    # p < 10% 이고 Δ < 0.5 면 inaccuracy
BLUNDER_DELTA = 1.5    # 0.5 ≤ Δ < 1.5 mistake, Δ ≥ 1.5 blunder
GRADES = ("best", "good", "inaccuracy", "mistake", "blunder", "forced", "rule_violation")
GRADE_RULE = {"tau": TAU, "good_p": GOOD_P, "mistake_delta": MISTAKE_DELTA, "blunder_delta": BLUNDER_DELTA}

# ---------------------------------------------------------------- 입력 상한(2GB 서버를 지킨다)
MAX_REQUEST_BYTES = 32 * 1024   # 한 국 tenhou6 는 2KB 안팎
MAX_LIST = 40                   # 자리마다 뽑기 · 버림 목록 길이(한 국에 많아야 30 남짓)
MAX_EVENTS = 400                # mjai 사건 수(한 국 200 안팎)

# ---------------------------------------------------------------- 패 · 행동 이름(libriichi 행동 46개 순서)
HONORS = {41: "E", 42: "S", 43: "W", 44: "N", 45: "P", 46: "F", 47: "C"}
ACTION_TILES = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + list("ESWNPFC") + ["5mr", "5pr", "5sr"]
ACTION_NAMES = ACTION_TILES + ["Riichi", "Chi(low)", "Chi(mid)", "Chi(high)", "Pon", "Kan", "Hora", "Ryukyoku",
                               "Pass"]
TILE_CODES = frozenset([*(s * 10 + n for s in (1, 2, 3) for n in range(1, 10)), *range(41, 48), 51, 52, 53])
_CALL = re.compile(r"^(?:\d\d)*[cpmak]\d\d(?:\d\d)*$")
_REACH = re.compile(r"^r\d\d$")


class Unsupported(Exception):
    """판을 리뷰할 수 없음(status unsupported / dora_unknown). 판 전체 500 이 아니라 200 + 까닭."""

    def __init__(self, status: str, reason: str):
        super().__init__(reason)
        self.status = status
        self.reason = reason


def tile(code: int) -> str:
    if code in (51, 52, 53):
        return "5" + "mps"[code - 51] + "r"
    if code in HONORS:
        return HONORS[code]
    return f'{code % 10}{"mps"[code // 10 - 1]}'


def _kind(name: str) -> str:
    """적5 를 보통 5 로(장수 세기용)."""
    return name[:2] if name.endswith("r") else name


def split_call(s: str):
    """'4646p46' → ('p', 칸 위치 4, [46,46,46], 부른 패 46)."""
    for i, ch in enumerate(s):
        if ch.isalpha():
            letter, pos = ch, i
            break
    nums = s[:pos] + s[pos + 1:]
    tiles = [int(nums[k:k + 2]) for k in range(0, len(nums), 2)]
    called = int(s[pos + 1:pos + 3])
    return letter, pos, tiles, called


# ---------------------------------------------------------------- 입력 검사

def _need(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def validate_request(req) -> tuple[list, int]:
    """{"tenhou6": {"log": [한 국]}, "hero": 0~3} → (한 국 log, hero). 모양이 틀리면 ValueError."""
    _need(isinstance(req, dict), "요청이 JSON 객체가 아님")
    hero = req.get("hero")
    _need(_is_int(hero) and 0 <= hero <= 3, "hero 는 0~3 정수")
    t6 = req.get("tenhou6")
    _need(isinstance(t6, dict) and isinstance(t6.get("log"), list), "tenhou6 는 log 목록이 있는 객체")
    _need(len(t6["log"]) == 1, f"tenhou6 log 는 한 국이어야 함(받은 국 {len(t6['log'])})")
    kyoku = t6["log"][0]
    _need(isinstance(kyoku, list) and len(kyoku) in (16, 17), "국은 16 또는 17칸 목록")
    head = kyoku[0]
    _need(isinstance(head, list) and len(head) == 3 and all(_is_int(x) and x >= 0 for x in head)
          and head[0] <= 15, "국 머리 [국 번호 0~15, 본장, 공탁]")
    _need(isinstance(kyoku[1], list) and len(kyoku[1]) == 4 and all(_is_int(x) for x in kyoku[1]), "점수 4개")
    for k, what in ((2, "도라 표시패"), (3, "뒷도라 표시패")):
        _need(isinstance(kyoku[k], list) and len(kyoku[k]) <= 5 and all(x in TILE_CODES for x in kyoku[k]),
              f"{what}는 패 번호 목록(5장까지)")
    for p in range(4):
        hai, takes, discs = kyoku[4 + 3 * p], kyoku[5 + 3 * p], kyoku[6 + 3 * p]
        _need(isinstance(hai, list) and len(hai) <= 13 and all(x in TILE_CODES for x in hai), f"자리 {p} 배패")
        for name, seq, plain in (("뽑기", takes, TILE_CODES), ("버림", discs, TILE_CODES | {0, 60})):
            _need(isinstance(seq, list) and len(seq) <= MAX_LIST, f"자리 {p} {name} 목록({MAX_LIST}개까지)")
            for x in seq:
                if isinstance(x, str):
                    _need(len(x) <= 16 and (_CALL.match(x) or (name == "버림" and _REACH.match(x))),
                          f"자리 {p} {name}의 모르는 표기 {x[:16]!r}")
                    if x[0] == "r":
                        _need(int(x[1:]) in TILE_CODES | {60}, f"자리 {p} 리치 표기 {x}")
                    else:
                        digits = re.sub(r"[a-z]", "", x)
                        nums = [int(digits[k:k + 2]) for k in range(0, len(digits), 2)]
                        _need(all(n in TILE_CODES for n in nums), f"자리 {p} 울기 표기 {x}")
                else:
                    _need(_is_int(x) and x in plain, f"자리 {p} {name}의 패 번호 {x!r}")
    if len(kyoku) == 17:
        _need(isinstance(kyoku[16], list) and len(kyoku[16]) <= 12, "결과 칸")
    return kyoku, hero


# ---------------------------------------------------------------- tenhou6 → mjai(mortal_local.to_mjai 그대로)

def to_mjai(log_: list, hero: int) -> list[dict]:
    """깡: 대명깡은 뽑기 목록의 'm' 문자열 + 버림 목록의 0, 안깡 · 가깡은 버림 목록의 'a' · 'k' 문자열.
    셋 다 같은 자리가 영상패를 뽑는다(tsumo). 새 도라(dora 이벤트)는 tenhou6 dora 목록 두 번째부터 깡 순서대로 쓰고,
    때는 mjai-reviewer convlog(Mortal 학습 자료 변환기)와 같게 — 안깡은 깡 바로 뒤, 대명깡 · 가깡은 영상패 뒤 버림(또는 다음 안깡) 바로 앞,
    가깡 뒤 또 가깡이면 그 다음 뽑기 앞. 변환할 수 없으면 ValueError."""
    (kidx, honba, kyotaku), scores, doras, _ura = log_[0], log_[1], log_[2], log_[3]
    hai = [log_[4 + 3 * p] for p in range(4)]
    takes = [log_[5 + 3 * p] for p in range(4)]
    discs = [log_[6 + 3 * p] for p in range(4)]
    oya = kidx % 4
    ev = [{"type": "start_game", "names": ["A", "B", "C", "D"]},
          {"type": "start_kyoku", "bakaze": "ESWN"[kidx // 4], "dora_marker": tile(doras[0]),
           "kyoku": kidx % 4 + 1, "honba": honba, "kyotaku": kyotaku, "oya": oya, "scores": scores,
           "tehais": [[tile(t) for t in hai[p]] if p == hero else ["?"] * 13 for p in range(4)]}]
    dora_feed = iter(doras[1:])
    need_at_discard = need_at_tsumo = False

    def new_dora():
        try:
            ev.append({"type": "dora", "dora_marker": tile(next(dora_feed))})
        except StopIteration:
            raise ValueError("깡 도라 표시패가 모자람(tenhou6 dora 목록)") from None

    ti, di = [0] * 4, [0] * 4
    actor, called_in = oya, False
    while True:
        if len(ev) > MAX_EVENTS:
            raise ValueError(f"사건이 너무 많음(> {MAX_EVENTS})")
        drawn = None
        if not called_in:
            if ti[actor] >= len(takes[actor]):
                break  # 유국 등
            t = takes[actor][ti[actor]]
            ti[actor] += 1
            if isinstance(t, str) or t in (0, 60):
                raise ValueError(f"순서 어긋남: 자리 {actor} 의 뽑기 자리에 {t}")
            if need_at_tsumo:
                new_dora()
                need_at_tsumo = False
            drawn = t
            ev.append({"type": "tsumo", "actor": actor, "pai": tile(t) if actor == hero else "?"})
        if di[actor] >= len(discs[actor]):
            break  # 쯔모 화료
        d = discs[actor][di[actor]]
        di[actor] += 1
        if isinstance(d, str) and ("a" in d or "k" in d):
            # 안깡 · 가깡 → 같은 자리가 영상패를 뽑는다
            if called_in or drawn is None:
                raise ValueError(f"자리 {actor} 가 뽑지 않고 깡 {d}")
            letter, pos, tiles_, called = split_call(d)
            if letter == "a":
                if need_at_discard:
                    new_dora()
                    need_at_discard = False
                ev.append({"type": "ankan", "actor": actor, "consumed": [tile(x) for x in tiles_]})
                new_dora()
            else:
                if need_at_discard:
                    need_at_tsumo = True
                consumed = list(tiles_)
                consumed.remove(called)  # 'k' 바로 뒤가 더한 패
                ev.append({"type": "kakan", "actor": actor, "pai": tile(called),
                           "consumed": [tile(x) for x in consumed]})
                need_at_discard = True
            if ti[actor] >= len(takes[actor]):
                break  # 창깡 론 등으로 끝남
            called_in = False
            continue
        if d == 0:
            raise ValueError(f"자리 {actor}: 대명깡 뒤가 아닌데 버림 0")
        reach = False
        if isinstance(d, str):
            if not d.startswith("r"):
                raise ValueError(f"모르는 버림 표기 {d}")
            reach, d = True, int(d[1:])
            ev.append({"type": "reach", "actor": actor})
        if d == 60:
            if drawn is None:
                raise ValueError(f"자리 {actor}: 뽑지 않았는데 쯔모기리(60)")
            pai, tg = drawn, True
        else:
            pai, tg = d, False
        if need_at_discard:
            new_dora()
            need_at_discard = False
        ev.append({"type": "dahai", "actor": actor, "pai": tile(pai), "tsumogiri": tg})
        # 울기 찾기(퐁 · 깡이 치보다 먼저)
        caller = None
        for off in (1, 2, 3):
            p = (actor + off) % 4
            if ti[p] < len(takes[p]) and isinstance(takes[p][ti[p]], str):
                letter, pos, tiles_, called = split_call(takes[p][ti[p]])
                src = {0: 3, 2: 2, 4: 1, 6: 1}.get(pos) if letter != "c" else 3
                if src is None:
                    raise ValueError(f"자리 {p} 울기 표기 {takes[p][ti[p]]} 의 문자 위치")
                norm = lambda x: {51: 15, 52: 25, 53: 35}.get(x, x)  # noqa: E731
                if (p + src) % 4 == actor and norm(called) == norm(pai):
                    if caller is None or letter != "c":
                        caller = (p, letter, tiles_, called)
        if reach:
            # 이 버림으로 론이 나면 성립 안 함
            ended = all(ti[q] >= len(takes[q]) for q in range(4) if q != actor) and caller is None
            if not (ended and di[actor] >= len(discs[actor])):
                ev.append({"type": "reach_accepted", "actor": actor})
        if caller:
            p, letter, tiles_, called = caller
            ti[p] += 1
            consumed = list(tiles_)
            consumed.remove(called)
            kind = {"c": "chi", "p": "pon", "m": "daiminkan"}[letter]
            if kind == "daiminkan" and need_at_discard:
                new_dora()  # 앞 깡의 도라(convlog 와 같게, 깡 플래그는 다시 선다)
            ev.append({"type": kind, "actor": p, "target": actor, "pai": tile(called),
                       "consumed": [tile(x) for x in consumed]})
            if kind == "daiminkan":
                # 버림 목록의 빈 자리(0)를 넘기고 같은 자리가 영상패를 뽑는다
                if di[p] >= len(discs[p]) or discs[p][di[p]] != 0:
                    raise ValueError(f"자리 {p} 대명깡 {takes[p][ti[p] - 1]} 뒤 버림 목록이 0 이 아님")
                di[p] += 1
                need_at_discard = True
                actor, called_in = p, False
                continue
            actor, called_in = p, True
            continue
        nxt = (actor + 1) % 4
        if ti[nxt] >= len(takes[nxt]):
            break  # 이 버림으로 론(또는 유국)
        actor, called_in = nxt, False
    return ev


# ---------------------------------------------------------------- 실제 수(run_check.actual_of 그대로)

def chi_kind(pai: str, consumed: list[str]) -> str:
    c = int(pai[0])
    nums = sorted(int(x[0]) for x in consumed)
    if c < nums[0]:
        return "Chi(low)"
    if c > nums[1]:
        return "Chi(high)"
    return "Chi(mid)"


def actual_of(events: list[dict], i: int, hero: int, hero_won: bool):
    """결정 사건 i 뒤 hero 가 실제로 한 것 → (행동 이름, 행동 사건 번호 · 'end' · None).
    치는 low/mid/high 로 나누고 reach_accepted 는 건너뛴다. 사건 끝에 남은 결정은 hero 화료일 때만 Hora."""
    trig = events[i]
    for j in range(i + 1, len(events)):
        e = events[j]
        t = e["type"]
        if t == "reach_accepted":
            continue
        if e.get("actor") != hero:
            if trig["type"] in ("dahai", "kakan") and trig["actor"] != hero:
                return "Pass", None
            continue
        if t == "dahai":
            return e["pai"], j
        if t == "reach":
            return "Riichi", j
        if t == "pon":
            return "Pon", j
        if t in ("daiminkan", "ankan", "kakan"):
            return "Kan", j
        if t == "chi":
            return chi_kind(e["pai"], e["consumed"]), j
        if t == "tsumo":
            return "Pass", None
        return f"?{t}", j
    return ("Hora", "end") if hero_won else ("Pass", None)


def hero_action_events(events: list[dict], hero: int) -> list[int]:
    return [j for j, e in enumerate(events)
            if e.get("actor") == hero and e["type"] in ("dahai", "reach", "pon", "chi", "daiminkan", "ankan", "kakan")]


# ---------------------------------------------------------------- 등급(설계서 5절)

def grade(q_legal: dict[str, float], act: str) -> dict:
    """합법 행동의 Q → 등급 · Δ · p. 합법수 1개 = forced, 실제 수가 합법 밖 = rule_violation(후리텐 론 등)."""
    names = sorted(q_legal, key=lambda n: -q_legal[n])
    mx = q_legal[names[0]]
    z = sum(math.exp((v - mx) / TAU) for v in q_legal.values())
    p = {n: math.exp((v - mx) / TAU) / z for n, v in q_legal.items()}
    legal = act in q_legal
    out = {"best": names[0],
           "top": [[n, round(q_legal[n], 4), round(p[n], 4)] for n in names[:5]],
           "delta": (mx - q_legal[act]) if legal else None,
           "p_actual": p[act] if legal else None,
           "rank": names.index(act) + 1 if legal else None}
    if not legal:
        out["grade"] = "rule_violation"
    elif len(q_legal) == 1:
        out["grade"] = "forced"
    elif names[0] == act:
        out["grade"] = "best"
    elif p[act] >= GOOD_P:
        out["grade"] = "good"
    elif out["delta"] < MISTAKE_DELTA:
        out["grade"] = "inaccuracy"
    elif out["delta"] < BLUNDER_DELTA:
        out["grade"] = "mistake"
    else:
        out["grade"] = "blunder"
    return out


# ---------------------------------------------------------------- 엔진(onnxruntime, libriichi Bot 이 부른다)

class OrtEngine:
    """libriichi(agent/mortal.rs)가 엔진에서 읽는 것: react_batch · name · is_oracle · version · enable_quick_eval ·
    enable_rule_based_agari_guard, py_agent.rs 의 engine_type. react_batch(관측 목록, 마스크 목록, invisible) →
    (행동, Q(46), 마스크, is_greedy). 마지막 배치를 `last` 에 남긴다 — 안깡 · 가깡이 되는 자리는 [깡 고르기 관측, 본 관측]
    둘이 한 배치로 오므로 결정의 Q 는 배치 마지막 것(1단계와 같게)."""

    engine_type = "mortal"

    def __init__(self, onnx_path: Path, threads: int):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self.name = "S42.8k-onnx"
        self.is_oracle = False
        self.version = 4
        self.enable_quick_eval = False
        self.enable_rule_based_agari_guard = True  # inference.load_engine 과 같게
        self.last: list[tuple] = []
        self.infer_sec = 0.0

    def react_batch(self, obs, masks, invisible_obs):
        import numpy as np

        o = np.stack(obs, axis=0).astype(np.float32, copy=False)
        m = np.stack(masks, axis=0).astype(bool, copy=False)
        t0 = time.perf_counter()
        q = self.sess.run(["q"], {"obs": o, "mask": m})[0]
        self.infer_sec += time.perf_counter() - t0
        self.last = [(m[k].copy(), q[k].copy()) for k in range(len(o))]
        return q.argmax(-1).tolist(), q.tolist(), m.tolist(), [True] * len(o)


_engine: OrtEngine | None = None
_load_lock = threading.Lock()
# 한 번에 한 판만(엔진의 `last` 기록 · 2GB 서버 메모리). 라우트는 이 잠금 밖에서 줄 길이를 따로 센다.
review_lock = threading.Lock()


def _sha256(path: Path) -> str:
    import hashlib

    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get_engine() -> OrtEngine:
    """첫 호출 때 ONNX 세션을 읽는다(다른 라우트만 쓰는 동안은 메모리를 안 쓴다). libriichi 가 없으면 ImportError."""
    global _engine
    with _load_lock:
        if _engine is None:
            import libriichi.mjai  # noqa: F401 — 없으면 여기서 ImportError(503)

            digest = _sha256(ONNX_PATH)
            if digest != ONNX_SHA256:
                raise RuntimeError(f"mortal onnx sha256 다름: {digest}")
            t0 = time.perf_counter()
            _engine = OrtEngine(ONNX_PATH, THREADS)
            log.info("mortal engine ready: %s threads=%d in %d ms", ONNX_PATH.name, THREADS,
                     round((time.perf_counter() - t0) * 1000))
        return _engine


# ---------------------------------------------------------------- 판 검사(변환 뒤 · libriichi 앞)

def _check_counts(events: list[dict], hero: int) -> None:
    """hero 에게 보이는 패 중 한 종류가 5장째가 되면 libriichi 가 판을 거절한다. 각 패를 처음 보일 때 한 번만 센다:
    hero 배패 · 뽑기, 표시패, 남의 버림, 남의 울기에서 손에서 나온 패(치 · 퐁 · 대명깡 · 안깡의 consumed, 가깡은 더한 패).
    표시패가 5장째를 만든 것이면 dora_unknown(표시패 기록이 틀렸을 가능성), 아니면 unsupported."""
    seen: Counter = Counter()
    markers: set[str] = set()
    for e in events:
        t = e["type"]
        names: list[str] = []
        mine = e.get("actor") == hero
        if t == "start_kyoku":
            names = list(e["tehais"][hero]) + [e["dora_marker"]]
            markers.add(_kind(e["dora_marker"]))
        elif t == "dora":
            names = [e["dora_marker"]]
            markers.add(_kind(e["dora_marker"]))
        elif t == "tsumo" and mine:
            names = [e["pai"]]
        elif t == "dahai" and not mine:
            names = [e["pai"]]
        elif t in ("chi", "pon", "daiminkan", "ankan") and not mine:
            names = list(e["consumed"])
        elif t == "kakan" and not mine:
            names = [e["pai"]]
        seen.update(_kind(x) for x in names)
    over = sorted(k for k, n in seen.items() if n > 4)
    if not over:
        return
    bad = [k for k in over if k in markers]
    if bad:
        raise Unsupported("dora_unknown", f"표시패 {', '.join(bad)} 가 5장째가 됨 — 표시패 기록을 확인할 것")
    raise Unsupported("unsupported", f"패 장수가 4장을 넘음: {', '.join(over)}")


def _hero_won(kyoku: list, hero: int) -> bool:
    result = kyoku[16] if len(kyoku) > 16 else None
    return bool(result and result[0] == "和了" and any(
        isinstance(result[w], list) and result[w] and result[w][0] == hero for w in range(2, len(result), 2)))


def prepare(kyoku: list, hero: int) -> tuple[list[dict], bool]:
    """검사를 거친 mjai 사건 · hero 화료 여부. 리뷰할 수 없으면 Unsupported."""
    if len(kyoku[4 + 3 * hero]) != 13:
        raise Unsupported("unsupported", "hero 배패가 13장이 아님(손패 없는 판)")
    if not kyoku[2]:
        raise Unsupported("dora_unknown", "도라 표시패 기록 없음")
    try:
        events = to_mjai(kyoku, hero)
    except (ValueError, IndexError, KeyError) as e:
        raise Unsupported("unsupported", f"변환 못 함: {e}") from None
    if events[-1]["type"] in ("kakan", "ankan"):
        raise Unsupported("unsupported", "창깡으로 끝난 판은 지원 안 함")
    _check_counts(events, hero)
    return events, _hero_won(kyoku, hero)


# ---------------------------------------------------------------- 리뷰

def _replay(engine: OrtEngine, events: list[dict], hero: int) -> list[tuple[int, dict, object, object]]:
    """사건을 Bot 에 먹이고, 결정마다 (사건 번호, meta, 마스크, Q)."""
    from libriichi.mjai import Bot

    bot = Bot(engine, hero)
    out = []
    for i, e in enumerate(events):
        engine.last = []
        raw = bot.react(json.dumps(e))
        r = None if raw is None else json.loads(raw)
        if r is not None and "meta" in r:
            if not 1 <= len(engine.last) <= 2:
                raise RuntimeError(f"사건 {i}: 엔진 배치 {len(engine.last)}")
            mask, q = engine.last[-1]
            out.append((i, r["meta"], mask, q))
        elif engine.last:
            raise RuntimeError(f"사건 {i}: 결정 없이 엔진이 불림")
    return out


def review_kyoku(kyoku: list, hero: int, engine: OrtEngine) -> dict:
    """검사를 마친 한 국 → 결정 목록 · 등급 수. 리뷰할 수 없으면 Unsupported."""
    events, hero_won = prepare(kyoku, hero)
    try:
        decs = _replay(engine, events, hero)
    except BaseException as e:  # noqa: BLE001 — libriichi 가 판을 거절(장수 · 순서 등). Rust panic 은 BaseException
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        first = str(e).splitlines()[0] if str(e) else type(e).__name__
        raise Unsupported("unsupported", f"libriichi 가 거절: {first[:300]}") from None
    rows, covered = [], set()
    counts = Counter()
    for n, (i, meta, mask, q) in enumerate(decs, 1):
        bits = meta.get("mask_bits", 0)
        if any(bool(bits >> a & 1) != bool(mask[a]) for a in range(46)):
            raise RuntimeError(f"결정 {n}: meta 마스크와 엔진 마스크가 다름")
        act, j = actual_of(events, i, hero, hero_won)
        if act.startswith("?"):
            raise Unsupported("unsupported", f"결정 {n} 뒤 hero 행동을 알 수 없음({act[1:]})")
        if j is not None and j != "end":
            covered.add(j)
        q_legal = {ACTION_NAMES[a]: float(q[a]) for a in range(46) if mask[a]}
        g = grade(q_legal, act)
        e = events[i]
        rows.append({"n": n, "trigger": f"{e['type']}:{e.get('actor')}:{e.get('pai', '')}", "actual": act,
                     "best": g["best"], "top": g["top"],
                     "delta": None if g["delta"] is None else round(g["delta"], 4),
                     "p_actual": None if g["p_actual"] is None else round(g["p_actual"], 4),
                     "grade": g["grade"], "rank": g["rank"], "n_legal": len(q_legal),
                     "shanten": meta.get("shanten"), "at_furiten": meta.get("at_furiten")})
        counts[g["grade"]] += 1
    missed = [j for j in hero_action_events(events, hero) if j not in covered]
    if missed:
        what = ", ".join(f"{events[j]['type']}:{events[j].get('pai', '')}" for j in missed[:3])
        raise Unsupported("unsupported", f"Mortal 결정 없이 한 hero 행동 {len(missed)}개({what}) — 변환 확인 필요")
    return {"decisions": rows, "counts": {g: counts.get(g, 0) for g in GRADES}, "n_events": len(events)}


def review(req) -> dict:
    """라우트 본체: 요청 dict → 응답 dict. 입력 모양이 틀리면 ValueError, 엔진이 없으면 ImportError/RuntimeError."""
    kyoku, hero = validate_request(req)
    base = {"model": MODEL_NAME, "onnx_sha256": ONNX_SHA256, "hero": hero, "grade_rule": GRADE_RULE}
    t0 = time.perf_counter()
    try:
        # 엔진 없이도 걸러지는 것(손패 없음 · 표시패 없음 · 변환 못 함)은 엔진을 읽기 전에 돌려준다.
        prepare(kyoku, hero)
    except Unsupported as u:
        return {"status": u.status, "reason": u.reason, **base, "decisions": [], "counts": {},
                "elapsed_ms": round((time.perf_counter() - t0) * 1000)}
    engine = get_engine()
    with review_lock:
        t1 = time.perf_counter()
        engine.infer_sec = 0.0
        try:
            out = review_kyoku(kyoku, hero, engine)
        except Unsupported as u:
            return {"status": u.status, "reason": u.reason, **base, "decisions": [], "counts": {},
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000)}
        infer_ms = round(engine.infer_sec * 1000)
        work_ms = round((time.perf_counter() - t1) * 1000)
    return {"status": "ok", "reason": None, **base, **out, "elapsed_ms": round((time.perf_counter() - t0) * 1000),
            "timing": {"work_ms": work_ms, "infer_ms": infer_ms}}


def self_check() -> dict:
    """이미지 점검(배포 워크플로가 push 전에 컨테이너 안에서 부른다): libriichi .so · ONNX 세션 · 등급이 한 판에서 도는지.
    hero 손패 2m3m4m 5p6p7p 2s3s4s 7s8s EE 에 9s 쯔모 → Hora 가 합법이고 1위여야 한다(libriichi inference.smoke 와 같은 손)."""
    hand = [12, 13, 14, 25, 26, 27, 32, 33, 34, 37, 38, 41, 41]
    blank = [[], [], []]
    kyoku = [[0, 0, 0], [25000] * 4, [11], [], hand, [39], [], *blank * 3, ["和了", [0, 0, 0, 0], [0, 0, 0, ""]]]
    req = {"tenhou6": {"log": [kyoku]}, "hero": 0}
    out = review(req)
    ok = out["status"] == "ok" and out["decisions"] and out["decisions"][-1]["actual"] == "Hora" \
        and out["decisions"][-1]["grade"] == "best"
    if not ok:
        raise RuntimeError(f"self_check 실패: {json.dumps(out, ensure_ascii=False)[:600]}")
    return {"result": "pass", "decisions": len(out["decisions"]), "elapsed_ms": out["elapsed_ms"]}


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--self-check"]:
        print(json.dumps(self_check(), ensure_ascii=False))
    else:
        print("쓰기: python -m app.mortal_review --self-check", file=sys.stderr)
        sys.exit(2)
