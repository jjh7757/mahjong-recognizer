"""Mortal 리뷰 같은 답 대조 — 서버 코드 경로(app.mortal_review.review)를 노트북 1단계 결과와 견준다.

1단계 자료(mahjong_calc experiments/paifu_review/mortal_onnx): tenhou6/<판>_<가정>.json(+ .log 의 heroIndex) ·
games/<판>.json(판마다 hero 결정 · 1위 · 등급). 합격 기준(설계서 10절 5, 재기 전에 정함): hero 결정 수 · 1위 · 등급 100% 같음,
후리텐 1건은 rule_violation, tenhou6 가 없는 판(r20 — 앱 내보내기가 거절)은 거절로 셈.

쓰기:
  python scripts/mortal_compare.py <mortal_onnx 폴더> [--out result.json]
  python scripts/mortal_compare.py <mortal_onnx 폴더> --write-fixtures tests/fixtures/mortal
    → 시험 자료(이름 칸을 "플레이어 N" 으로 바꾼 tenhou6 + hero, 기대값 = 1단계 결과의 실제 수 · 1위 · 등급)를 쓴다.
libriichi 확장 모듈이 import 되어야 한다(PYTHONPATH 등).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import mortal_review as mr  # noqa: E402

ASSUME = ("tedashi", "tsumogiri")


def load_inputs(base: Path) -> dict:
    """{(판, 가정): (요청 dict | None, 까닭)}."""
    t6dir = base / "tenhou6"
    out = {}
    for logf in sorted(t6dir.glob("*.log")):
        name, assume = logf.stem.rsplit("_", 1)
        j = logf.with_suffix(".json")
        text = logf.read_text(encoding="utf-8")
        if not j.exists():
            out[(name, assume)] = (None, text.strip().splitlines()[0])
            continue
        hero = int(text.split("heroIndex: ")[1].split()[0])
        t6 = json.loads(j.read_text(encoding="utf-8"))
        t6["name"] = [f"플레이어 {i + 1}" for i in range(4)]
        out[(name, assume)] = ({"tenhou6": t6, "hero": hero}, None)
    return out


def expected(base: Path, name: str, assume: str) -> list[dict] | None:
    g = base / "games" / f"{name}.json"
    if not g.exists():
        return None
    r = json.loads(g.read_text(encoding="utf-8")).get(assume, {})
    if "kyoku" not in r:
        return None
    rows = []
    for k in r["kyoku"]:
        assert not k.get("dora_placeholder"), f"{name}: 1단계 결과가 임시 표시패를 씀"
        for d in k.get("decisions", []):
            rows.append({"actual": d["actual"], "best": d["best"],
                         "grade": "rule_violation" if d["grade"] == "illegal" else d["grade"],
                         "top": [t[0] for t in d["top5"]], "delta": d["delta"], "p_actual": d["p_actual"]})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--write-fixtures", type=Path)
    a = ap.parse_args()
    inputs = load_inputs(a.base)
    mr.get_engine()  # 세션 읽기는 시간에서 뺀다
    tot = {u: {"games": 0, "rejected": [], "decisions": 0, "exp_decisions": 0, "count_same_games": 0,
               "actual_same": 0, "best_same": 0, "grade_same": 0, "top5_same": 0, "rule_violation": [],
               "max_delta_diff": 0.0, "max_p_diff": 0.0, "sec": [], "mismatch": []} for u in ASSUME}
    fixtures = {}
    for (name, u), (req, why) in sorted(inputs.items()):
        T = tot[u]
        exp = expected(a.base, name, u)
        if req is None:
            T["rejected"].append({"game": name, "where": "tenhou6 없음(앱 내보내기 거절)", "why": why})
            continue
        t0 = time.perf_counter()
        res = mr.review(req)
        T["sec"].append(time.perf_counter() - t0)
        if res["status"] != "ok":
            T["rejected"].append({"game": name, "where": "서버", "status": res["status"], "why": res["reason"]})
            if exp:
                T["mismatch"].append({"game": name, "what": f"1단계는 결정 {len(exp)}, 서버는 {res['status']}"})
            continue
        T["games"] += 1
        got = res["decisions"]
        T["decisions"] += len(got)
        T["exp_decisions"] += len(exp or [])
        if exp is None or len(exp) != len(got):
            T["mismatch"].append({"game": name, "what": f"결정 수 서버 {len(got)} · 1단계 {len(exp or [])}"})
            continue
        T["count_same_games"] += 1
        for d, e in zip(got, exp):
            same = {"actual": d["actual"] == e["actual"], "best": d["best"] == e["best"],
                    "grade": d["grade"] == e["grade"], "top5": [t[0] for t in d["top"]] == e["top"]}
            for k, v in same.items():
                T[f"{k}_same"] += v
            if d["delta"] is not None and e["delta"] is not None:
                T["max_delta_diff"] = max(T["max_delta_diff"], abs(d["delta"] - e["delta"]))
                T["max_p_diff"] = max(T["max_p_diff"], abs(d["p_actual"] - e["p_actual"]))
            if d["grade"] == "rule_violation":
                T["rule_violation"].append({"game": name, "n": d["n"], "trigger": d["trigger"], "actual": d["actual"]})
            if not all(same.values()):
                T["mismatch"].append({"game": name, "n": d["n"], "server": {k: d[k] for k in ("actual", "best", "grade")},
                                      "phase1": {k: e[k] for k in ("actual", "best", "grade")}})
        if a.write_fixtures:
            fixtures.setdefault(name, {})[u] = {
                "request": req, "expected": [{k: e[k] for k in ("actual", "best", "grade")} for e in exp]}
    summary = {}
    for u, T in tot.items():
        s = sorted(T.pop("sec"))
        T["sec_median_p90_max"] = [round(statistics.median(s), 3), round(s[int(0.9 * (len(s) - 1))], 3),
                                   round(s[-1], 3)] if s else None
        n = T["decisions"]
        T["pass"] = (not T["mismatch"] and T["exp_decisions"] == n and T["actual_same"] == n and T["best_same"] == n
                     and T["grade_same"] == n)
        summary[u] = T
        print(f"[{u}] 판 {T['games']} · 거절 {len(T['rejected'])} · 결정 {n}/{T['exp_decisions']} · "
              f"결정 수 같은 판 {T['count_same_games']} · 실제 수 {T['actual_same']}/{n} · 1위 {T['best_same']}/{n} · "
              f"등급 {T['grade_same']}/{n} · top5 순서 {T['top5_same']}/{n} · Δ 최대 차 {T['max_delta_diff']:.1e} · "
              f"p 최대 차 {T['max_p_diff']:.1e} · rule_violation {len(T['rule_violation'])} · "
              f"한 판 초(중앙/p90/최대) {T['sec_median_p90_max']} · {'합격' if T['pass'] else '불합격'}")
        for r in T["rejected"]:
            print("   거절:", json.dumps(r, ensure_ascii=False))
        for r in T["rule_violation"]:
            print("   rule_violation:", json.dumps(r, ensure_ascii=False))
        for m in T["mismatch"][:10]:
            print("   다름:", json.dumps(m, ensure_ascii=False))
    if a.out:
        a.out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.write_fixtures:
        a.write_fixtures.mkdir(parents=True, exist_ok=True)
        for name, by in fixtures.items():
            (a.write_fixtures / f"{name}.json").write_text(
                json.dumps(by, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        print(f"시험 자료 {len(fixtures)}판 → {a.write_fixtures}")
    sys.exit(0 if all(T["pass"] for T in summary.values()) else 1)


if __name__ == "__main__":
    main()
