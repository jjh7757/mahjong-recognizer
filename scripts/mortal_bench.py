"""Mortal 리뷰 라우트 시간 · 메모리 측정 — 떠 있는 서버(보통 docker 컨테이너)에 시험 자료 판을 보낸다. 표준 라이브러리만.

설계서(mahjong_calc docs/mortal_review_design_1201.md) 10절 6: GitHub Actions ubuntu-24.04-arm 에서 컨테이너를
--cpus 2 --memory 2g 로 띄워 판마다 리뷰 왕복 시간(중앙 / p90 / 최대) · 컨테이너 메모리 증가를 잰다(참고값, 운영은 4단계).
기준(6절): 한 판 중앙 ≤ 10초, 증가 ≤ 400MB.

쓰기:
  python scripts/mortal_bench.py --url http://127.0.0.1:8000 [--container 이름] [--repeat 3] [--assume tedashi]
      [--out result.json]
--container 를 주면 `docker exec` 로 컨테이너 cgroup 의 memory.current · memory.peak 를 읽는다(cgroup v2).
첫 요청(ONNX 세션 읽기 포함)은 따로 적고, 판마다 반복의 중앙값으로 중앙 / p90 / 최대를 낸다.
답이 시험 자료 기대값(노트북 1단계)과 같은지도 센다(ARM 에서도 같은 답인지).
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cgroup_mb(container: str | None) -> dict | None:
    if not container:
        return None
    out = {}
    for name in ("memory.current", "memory.peak"):
        try:
            v = subprocess.run(["docker", "exec", container, "cat", f"/sys/fs/cgroup/{name}"], check=True,
                               capture_output=True, text=True, timeout=20).stdout.strip()
            out[name] = round(int(v) / 2**20, 1)
        except Exception as e:  # noqa: BLE001
            out[name] = f"읽기 실패: {type(e).__name__}"
    return out


def post(url: str, body: dict, key: str | None) -> tuple[float, dict]:
    data = json.dumps(body, ensure_ascii=False).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json",
                                                          **({"X-Api-Key": key} if key else {})})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        res = json.loads(r.read())
    return time.perf_counter() - t0, res


def pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--key")
    ap.add_argument("--container")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--assume", default="tedashi", choices=["tedashi", "tsumogiri"])
    ap.add_argument("--fixtures", type=Path, default=ROOT / "tests" / "fixtures" / "mortal")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    games = {p.stem: json.loads(p.read_text(encoding="utf-8"))[a.assume] for p in sorted(a.fixtures.glob("*.json"))}
    route = a.url.rstrip("/") + "/v2/review/mortal"

    mem_before = cgroup_mb(a.container)
    # 첫 요청: ONNX 세션 읽기 포함(따로 적음)
    first_name = next(iter(games))
    first_sec, _ = post(route, games[first_name]["request"], a.key)
    mem_after_load = cgroup_mb(a.container)

    per_game: dict[str, list[float]] = {g: [] for g in games}
    server_ms: dict[str, list[int]] = {g: [] for g in games}
    infer_ms: dict[str, list[int]] = {g: [] for g in games}
    same = total = 0
    decisions = {}
    for r in range(a.repeat):
        for g, fx in games.items():
            sec, res = post(route, fx["request"], a.key)
            per_game[g].append(sec)
            server_ms[g].append(res.get("elapsed_ms", 0))
            infer_ms[g].append((res.get("timing") or {}).get("infer_ms", 0))
            if r == 0:
                got = [{k: d[k] for k in ("actual", "best", "grade")} for d in res.get("decisions", [])]
                decisions[g] = len(got)
                total += len(fx["expected"])
                same += sum(x == y for x, y in zip(got, fx["expected"])) if len(got) == len(fx["expected"]) else 0
    mem_end = cgroup_mb(a.container)

    med = [statistics.median(v) for v in per_game.values()]
    smed = [statistics.median(v) for v in server_ms.values()]
    imed = [statistics.median(v) for v in infer_ms.values()]
    n_dec = sum(decisions.values())
    out = {
        "games": len(games), "assume": a.assume, "repeat": a.repeat, "decisions": n_dec,
        "same_as_phase1": f"{same}/{total}",
        "first_request_sec(세션 읽기 포함)": round(first_sec, 3),
        "roundtrip_sec_median_p90_max": [round(statistics.median(med), 3), round(pct(med, 0.9), 3), round(max(med), 3)],
        "server_ms_median_p90_max": [round(statistics.median(smed)), round(pct(smed, 0.9)), round(max(smed))],
        "infer_ms_median_p90_max": [round(statistics.median(imed)), round(pct(imed, 0.9)), round(max(imed))],
        "infer_ms_per_decision": round(sum(imed) / n_dec, 1) if n_dec else None,
        "memory_mb": {"before": mem_before, "after_first": mem_after_load, "end": mem_end},
        "per_game_sec": {g: round(statistics.median(v), 3) for g, v in per_game.items()},
    }
    try:
        out["memory_increase_mb(peak - before)"] = round(mem_end["memory.peak"] - mem_before["memory.current"], 1)
    except (TypeError, KeyError):
        pass
    text = json.dumps(out, ensure_ascii=False, indent=1)
    print(text)
    if a.out:
        a.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
