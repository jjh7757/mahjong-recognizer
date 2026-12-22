"""정기 점검(canary, MLOps 4단계): 운영 서버에 평가 세트 사진을 HTTP 로 보내 채점하고 기준(eval/baseline.json)과 비교한다.

  RECOGNIZER_API_KEY=… python -m eval.canary --evalset <manifest.json 이 있는 폴더> --out <report.json>
                       [--url https://mahjong.ai-agent-develop.cloud] [--baseline eval/baseline.json] [--md <markdown 파일>]
                       [--allow-no-key]   (로컬 ALLOW_NO_AUTH=1 서버용: 키 없이 보냄)

- 운영에 실제 손님 요청이 거의 없어서, 감시 데이터를 이 점검이 스스로 만든다(매일 .github/workflows/canary.yml).
- 보내는 것: 사진 원본 바이트를 `POST /v2/localroles` 에 multipart `image` 로, 쿼리는 앱과 같은 뜻 —
  side · x1 · x2 · y1 · y2 · sticks(있으면) · mode=hybrid · grid_src=saved(저장 격자), 헤더 x-api-key.
  서버는 prepare_image(4080) → read_roles(hybrid) 를 돌리므로 게이트(eval/gate.py 의 in-process 읽기)와 같은 경로다.
- 장면은 하나씩 차례로 보낸다(동시 요청 없음 — 운영 서버는 t4g.small). 429 는 Retry-After 만큼 쉬고 다시, 5xx·연결 오류는 한 번 더.
- 채점은 eval/scoring.py, 판정은 eval/gate.verdict(게이트와 같은 규칙: 맞음 · unsafe · 틀린 자동 반영 · 패 단위 · 오류 · 세트 지문) +
  시간 경보(서버 안 판독 시간 p90 > 기준 p90 × TIME_FACTOR 이면 실패, 망 · 업로드가 든 응답 시간은 기록만, 근거는 docs/mlops.md "운영 감시").
- 보고서에 정답·읽은 패는 넣지 않는다(공개 저장소 산출물 — 게이트와 같음). API 키는 환경 변수 RECOGNIZER_API_KEY 에서만 읽고 어디에도 쓰지 않는다.
- 종료 코드: 통과 0 · 실패 1 · 키 없음으로 건너뜀 78(SKIPPED, 워크플로가 실패와 구분).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from . import gate, scoring

DEFAULT_URL = "https://mahjong.ai-agent-develop.cloud"
ROUTE = "/v2/localroles"
MODE = "hybrid"
GRID_SRC = "saved"  # 앱의 저장 격자. 서버 WALL_FRAME=hybrid 에서 saved 는 격자 그대로(게이트의 grid_src 없음과 같은 경로)
# 시간 경보: 서버 안 판독 시간(응답 ms.total) p90 이 기준 p90 의 이 배수를 넘으면 실패. 기준 p90 은 게이트(로컬 in-process)로 잰 값.
# 응답 시간으로 판정하지 않는 까닭: GitHub 러너에서는 업로드 몫이 커서 서버가 평소와 같아도 문턱에 가까워진다(docs/mlops.md).
TIME_FACTOR = 2.0
TIMEOUT_S = 120
MAX_429 = 3  # 429 를 받았을 때 다시 보내는 횟수
RETRY_429_CAP_S = 60
SKIPPED = 78  # 키 없음(EX_CONFIG). 워크플로는 이 코드를 실패로 치지 않는다


def write_json(p: Path, obj) -> None:
    gate.write_json(p, obj)


# ---------------------------------------------------------------- HTTP
def _multipart(field: str, filename: str, data: bytes) -> tuple[bytes, str]:
    b = uuid.uuid4().hex
    head = (f"--{b}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{filename}\"\r\n"
            "Content-Type: image/jpeg\r\n\r\n").encode()
    return head + data + f"\r\n--{b}--\r\n".encode(), f"multipart/form-data; boundary={b}"


def query(scene: dict) -> dict:
    """앱 TableReader.rolesQuery + grid_src=saved, mode=hybrid. 게이트가 read_roles 에 넘기는 격자(x1·x2·y1·y2·sticks)와 같은 뜻."""
    g = scene["grid"]
    q = {"side": scene["side"], "x1": g["x1"], "x2": g["x2"], "y1": g["y1"], "y2": g["y2"], "mode": MODE, "grid_src": GRID_SRC}
    if g.get("sticks"):
        q["sticks"] = ",".join(str(int(v)) for v in g["sticks"])
    return q


def post_scene(url: str, key: str | None, scene: dict, data: bytes, sleep=time.sleep) -> tuple[int, dict | None, float, int, str | None]:
    """(상태 코드, 응답 JSON, 마지막 시도의 응답 시간 초, 다시 보낸 횟수, 오류). 사진 이름은 보내지 않는다(filename=scene.jpg)."""
    body, ctype = _multipart("image", "scene.jpg", data)
    full = f"{url.rstrip('/')}{ROUTE}?{urllib.parse.urlencode(query(scene))}"
    headers = {"Content-Type": ctype, "User-Agent": "mahjong-recognizer-canary"}
    if key:
        headers["x-api-key"] = key
    retries, n429, n5xx = 0, 0, 0
    while True:
        req = urllib.request.Request(full, data=body, headers=headers, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
                raw = r.read()
                secs = time.perf_counter() - t0
                return r.status, json.loads(raw), secs, retries, None
        except urllib.error.HTTPError as e:
            secs = time.perf_counter() - t0
            if e.code == 429 and n429 < MAX_429:
                n429 += 1
                retries += 1
                wait = min(RETRY_429_CAP_S, max(1, int(e.headers.get("Retry-After") or 5)))
                print(f"  429 — {wait}초 뒤 다시({n429}/{MAX_429})", flush=True)
                sleep(wait)
                continue
            if e.code >= 500 and n5xx < 1:
                n5xx += 1
                retries += 1
                sleep(5)
                continue
            detail = ""
            try:
                detail = str(json.loads(e.read()).get("detail", ""))[:120]
            except Exception:  # noqa: BLE001
                pass
            return e.code, None, secs, retries, f"HTTP {e.code} {detail}".strip()
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            secs = time.perf_counter() - t0
            if n5xx < 1:
                n5xx += 1
                retries += 1
                sleep(5)
                continue
            return 0, None, secs, retries, f"{type(e).__name__}: {str(e)[:120]}"


def health(url: str) -> tuple[dict | None, str | None]:
    """GET / → (응답, 오류). git_sha 는 운영 이미지의 커밋."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url.rstrip("/") + "/", headers={"User-Agent": "mahjong-recognizer-canary"}),
                                    timeout=20) as r:
            return json.loads(r.read()), None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {str(e)[:120]}"


# ---------------------------------------------------------------- 채점
def score_row(scene: dict, status: int, o: dict | None, secs: float, retries: int, err: str | None) -> dict:
    """장면 한 줄(정답·읽은 패 없이 맞음·지표만). 응답이 없거나 200 이 아니면 err."""
    if o is None or status != 200:
        o = {"tiles": [], "separate_tile": None, "melds": []}
        err = err or f"HTTP {status}"
    hand_t = o.get("tiles", []) + ([o["separate_tile"]] if o.get("separate_tile") else [])
    hand = [t["tile"] for t in hand_t]
    melds = [" ".join(m["tiles"]) for m in o.get("melds", [])]
    block = bool(o.get("block", False))
    j = scoring.judge(hand, melds, block, scene["hand"], scene["melds"])
    server_ms = (o.get("ms") or {}).get("total")
    return {"name": scene["name"], "set": scene["set"], "w": scene["w"], "s": round(secs, 3), "server_ms": server_ms,
            "status": status, "retries": retries, "err": err, "block": block, **j}


def time_stats(xs: list[float]) -> dict:
    if not xs:
        return {}
    return {"median": round(statistics.median(xs), 3), "p90": round(scoring.p90(xs), 3), "max": round(max(xs), 3)}


def time_alarm(rows: list[dict], base_summ: dict, factor: float = TIME_FACTOR) -> list[str]:
    """서버 안 판독 시간 p90 > 기준 p90 × factor 이면 이유 하나. 읽은 응답에 그 시간이 없으면 조용히 통과시키지 않고 그것도 이유로."""
    done = [r for r in rows if r["err"] is None]
    if not done:
        return []
    ms = [r["server_ms"] for r in done if isinstance(r.get("server_ms"), (int, float))]
    if len(ms) < len(done):
        return [f"서버 안 판독 시간(ms.total) 없는 응답 {len(done) - len(ms)}/{len(done)} — 느려졌는지 판정할 수 없음"]
    cur, ref = scoring.p90(ms) / 1000, base_summ.get("time_p90_s")
    if ref and cur > ref * factor:
        return [f"서버 안 판독 시간 p90 {cur:.3f}s > 기준 p90 {ref:.3f}s × {factor:g} = {ref * factor:.3f}s"]
    return []


# ---------------------------------------------------------------- 보고
def markdown(report: dict) -> str:
    s, v = report["summary"], report["verdict"]
    b = (v.get("baseline") or {}).get("summary") or {}
    keys = ["n", "ok", "hit", "want", "hit_rate", "unsafe", "bad_auto", "unsafe_app", "bad_auto_app", "err",
            "time_median_s", "time_p90_s", "time_max_s"]
    mark = {True: "✅ 통과", False: "❌ 실패", None: "— 판정 없음"}[v["pass"]]
    srv = report["server"]
    lines = [f"### 운영 정기 점검: {mark}", "",
             f"대상 `{report['target']}` · 운영 git_sha `{str(srv.get('git_sha'))[:12]}` · 평가 세트 {report['evalset']['version']} "
             f"`{report['evalset']['set_sha256'][:12]}` · 잰 시각 {report['measured_at']}", "",
             "| 지표 | 지금 | 기준 |", "| --- | --- | --- |"]
    lines += [f"| {k} | {s.get(k, '')} | {b.get(k, '')} |" for k in keys]
    st = report.get("server_time_s") or {}
    if st:
        lines += ["", f"서버 안 판독 시간(응답 ms.total — 시간 경보는 이 p90 으로, 위 표의 시간은 망 포함 응답 시간) 중앙 {st.get('median')} / p90 {st.get('p90')} / 최대 {st.get('max')} 초 · "
                      f"다시 보냄 {report['retries']}회 · 시간 경보 기준 × {report['config']['time_factor']:g}"]
    if v["reasons"]:
        lines += ["", "**실패 이유**", *[f"- {r}" for r in v["reasons"]]]
    fails = [r["name"] for r in report["scenes"] if not r["ok"]]
    lines += ["", f"틀린 장면 {len(fails)}: {', '.join(fails) if fails else '없음'}"]
    return "\n".join(lines) + "\n"


def skipped_markdown(reason: str) -> str:
    return f"### 운영 정기 점검: ⏭ 건너뜀\n\n{reason}\n"


def run(folder: Path, url: str, key: str | None, baseline: Path | None, factor: float = TIME_FACTOR) -> tuple[dict, int]:
    manifest, bad = gate.load_evalset(folder)
    if bad:
        raise SystemExit("평가 세트 확인 실패:\n  " + "\n  ".join(bad))
    print(f"평가 세트 {manifest['version']} 장면 {len(manifest['scenes'])} set_sha256 {manifest['set_sha256'][:12]} → {url}", flush=True)
    started, t_start = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.perf_counter()  # 잰 시각 = 시작 시각
    h, herr = health(url)
    rows = []
    if h is not None:
        print(f"운영 git_sha {h.get('git_sha')} status {h.get('status')}", flush=True)
        for s in manifest["scenes"]:
            data = (folder / s["file"]).read_bytes()
            status, o, secs, retries, err = post_scene(url, key, s, data)
            row = score_row(s, status, o, secs, retries, err)
            rows.append(row)
            print(f"{s['name']:>16s} {'O' if row['ok'] else 'X'}{' UNSAFE' if row['unsafe'] else ''}{' 자동틀림' if row['bad_auto'] else ''} "
                  f"{row['hit']}/{row['want']} {secs:.2f}s 서버 {row['server_ms']}ms{' ' + err if err else ''}", flush=True)
            if status == 401:
                print("401 — 키가 틀렸다. 나머지 장면은 보내지 않는다", flush=True)
                break
    summ = scoring.summary(rows) if rows else {k: 0 for k in scoring.SUM_KEYS} | {"hit_rate": 0.0}
    report = {
        "schema": 1, "kind": "canary", "measured_at": started, "duration_s": round(time.perf_counter() - t_start, 1), "target": url,
        "server": {"git_sha": (h or {}).get("git_sha"), "status": (h or {}).get("status"), "error": herr},
        "evalset": {"version": manifest["version"], "set_sha256": manifest["set_sha256"], "n_scenes": len(manifest["scenes"])},
        "config": {"route": ROUTE, "mode": MODE, "grid_src": GRID_SRC, "sequential": True, "time_factor": factor,
                   "time_basis": "summary 의 시간 = 응답 시간(요청 보내기 시작 ~ 응답 다 받음, 망 · 업로드 포함)",
                   "time_alarm_basis": "서버 안 판독 시간(응답 ms.total) p90"},
        "summary": summ,
        "server_time_s": time_stats([r["server_ms"] / 1000 for r in rows if isinstance(r.get("server_ms"), (int, float))]),
        "retries": sum(r["retries"] for r in rows),
        "verdict": {"pass": None, "reasons": [], "baseline": None},
        "scenes": rows,
    }
    extra = []
    if h is None:
        extra.append(f"운영 GET / 응답 없음({herr})")
    elif len(rows) < len(manifest["scenes"]):
        extra.append(f"장면 {len(rows)}/{len(manifest['scenes'])} 만 보냄")
    if baseline is not None:
        base = gate.load_baseline(baseline)
        extra += time_alarm(rows, base["summary"], factor)
        report["verdict"] = gate.verdict(summ, manifest["set_sha256"], base, extra)
        code = 0 if report["verdict"]["pass"] else 1
    else:
        why = extra + ([f"판독 오류 err {summ['err']}"] if summ["err"] else [])
        report["verdict"]["reasons"] = why
        code = 1 if why else 0
    return report, code


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="python -m eval.canary", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evalset", required=True, help="manifest.json 이 있는 폴더")
    ap.add_argument("--out", required=True, help="보고서 JSON")
    ap.add_argument("--url", default=os.environ.get("CANARY_URL", DEFAULT_URL))
    ap.add_argument("--baseline", default=str(gate.DEFAULT_BASELINE), help="기준 JSON(빈 값이면 판정 없음)")
    ap.add_argument("--md", default=None, help="요약 markdown 을 덧붙여 쓸 파일(CI 는 $GITHUB_STEP_SUMMARY)")
    ap.add_argument("--allow-no-key", action="store_true", help="키 없이 보냄(로컬 ALLOW_NO_AUTH=1 서버 전용)")
    ap.add_argument("--time-factor", type=float, default=TIME_FACTOR, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)

    key = os.environ.get("RECOGNIZER_API_KEY", "").strip() or None
    if key is None and not a.allow_no_key:
        msg = "RECOGNIZER_API_KEY 가 없다 — 정기 점검을 건너뜀(gh secret set RECOGNIZER_API_KEY -R jjh7757/mahjong-recognizer 로 넣을 것)"
        print(msg)
        if a.md:
            with open(a.md, "a", encoding="utf-8", newline="\n") as f:
                f.write(skipped_markdown(msg))
        return SKIPPED

    report, code = run(Path(a.evalset), a.url, key, Path(a.baseline) if a.baseline else None, a.time_factor)
    out = Path(a.out)
    write_json(out, report)
    print("요약", json.dumps(report["summary"], ensure_ascii=False))
    print("서버 안 판독 시간(초)", json.dumps(report["server_time_s"], ensure_ascii=False))
    for r in report["verdict"]["reasons"]:
        print("실패 이유:", r)
    print("판정:", {True: "통과", False: "실패", None: "판정 없음"}[report["verdict"]["pass"]], "→", out)
    if a.md:
        with open(a.md, "a", encoding="utf-8", newline="\n") as f:
            f.write(markdown(report))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
