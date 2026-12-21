"""구조화 요청 로그 요약(MLOps 4단계): app/main.py AccessLog 가 남긴 JSON 줄을 모아 경로별 표로.

  docker logs mahjong-recognizer 2>&1 | python scripts/log_summary.py            (stdin)
  python scripts/log_summary.py server.log [다른.log …] [--since 2026-12-21] [--json]

- 줄마다 첫 '{' 부터를 JSON 으로 읽고 evt == "access" 인 것만 센다(앞의 "시각 INFO " 꼬리표 · 다른 로그 줄은 건너뜀).
- 경로별: 요청 수 · 오류(상태 ≥ 400) 수와 비율 · 처리 ms 중앙 / p90 / 최대 · 판독 요약이 있는 요청(/v2/localroles) 중 block 비율 ·
  낮은 확신 패가 하나라도 있는 비율. p90 은 eval/scoring.p90 과 같은 꼴(아래쪽 순위).
- 운영 로그 가져오기는 docs/mlops.md "운영 감시" 의 SSM 명령(이 스크립트는 네트워크를 쓰지 않는다).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from collections.abc import Iterable


def parse(lines: Iterable[str], since: str | None = None) -> list[dict]:
    rows = []
    for line in lines:
        i = line.find("{")
        if i < 0:
            continue
        try:
            d = json.loads(line[i:])
        except ValueError:
            continue
        if not isinstance(d, dict) or d.get("evt") != "access":
            continue
        if since and str(d.get("ts", "")) < since:
            continue
        rows.append(d)
    return rows


def _p90(xs: list[float]) -> float:
    xs = sorted(xs)
    return xs[int(0.9 * (len(xs) - 1))]


def summarize(rows: list[dict]) -> list[dict]:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[str(r.get("path"))].append(r)
    out = []
    for path, rs in sorted(by.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        ms = [float(r["ms"]) for r in rs if isinstance(r.get("ms"), (int, float))]
        errors = sum(1 for r in rs if isinstance(r.get("status"), int) and r["status"] >= 400)
        read = [r["roles"] for r in rs if isinstance(r.get("roles"), dict)]
        row = {"path": path, "n": len(rs), "errors": errors, "error_rate": errors / len(rs),
               "ms_median": statistics.median(ms) if ms else None, "ms_p90": _p90(ms) if ms else None, "ms_max": max(ms) if ms else None,
               "read": len(read), "block": sum(1 for x in read if x.get("block")),
               "low_conf_any": sum(1 for x in read if (x.get("low_conf") or 0) > 0),
               "git_sha": sorted({str(r.get("git_sha"))[:12] for r in rs})}
        out.append(row)
    return out


def _f(v, nd=0) -> str:
    return "" if v is None else f"{v:.{nd}f}"


def markdown(table: list[dict]) -> str:
    lines = ["| 경로 | 요청 | 오류 | 오류율 | ms 중앙 | p90 | 최대 | 판독 | block | 낮은 확신 있음 | git_sha |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in table:
        rd = r["read"]
        block = f"{r['block'] / rd:.1%}" if rd else ""
        low = f"{r['low_conf_any'] / rd:.1%}" if rd else ""
        lines.append(f"| {r['path']} | {r['n']} | {r['errors']} | {r['error_rate']:.1%} | {_f(r['ms_median'])} | {_f(r['ms_p90'])} | "
                     f"{_f(r['ms_max'])} | {rd or ''} | {block} | {low} | {', '.join(r['git_sha'])} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="로그 파일(없으면 stdin)")
    ap.add_argument("--since", default=None, help="ts 가 이 값 이상인 줄만(예: 2026-12-21 또는 2026-12-21T03)")
    ap.add_argument("--json", action="store_true", help="표 대신 JSON")
    a = ap.parse_args(argv)
    rows: list[dict] = []
    if a.files:
        for name in a.files:
            with open(name, encoding="utf-8", errors="replace") as f:
                rows += parse(f, a.since)
    else:
        rows = parse(sys.stdin, a.since)
    table = summarize(rows)
    if a.json:
        print(json.dumps(table, ensure_ascii=False, indent=1))
    else:
        print(f"접근 로그 {len(rows)}줄")
        print(markdown(table), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
