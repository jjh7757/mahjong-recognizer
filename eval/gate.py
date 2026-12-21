"""모델 평가 게이트(MLOps 2단계): 고정 평가 세트를 서버 코드로 읽어 채점하고, 기준(eval/baseline.json)보다 나빠졌으면 실패.

  python -m eval.gate --evalset <manifest.json 이 있는 폴더> --out <report.json>
                      [--baseline eval/baseline.json] [--write-baseline] [--mlflow] [--md <markdown 파일>] [--threads 2]

- 평가 세트: 비공개 저장소(mahjong_calc experiments/mlops/freeze_evalset.py)가 얼린 폴더. CI 는 S3 evalsets/v1/ 에서 받는다.
  정답·사진 이름은 이 공개 저장소에 두지 않는다 — baseline.json 에는 숫자 요약·세트 지문·모델 sha256·잰 시각만.
- 읽기: mahjong_calc `experiments/speed/robust_suite.py run --models prod`(변형 orig)와 같은 경로 —
  LocalReader(threads) + RoleNet(ROLE_MODEL) 를 한 번 만들고, 사진마다 원본 바이트 → prepare_image(4080) → read_roles(hybrid), 격자는 저장 격자.
  시간은 prepare_image 부터 read_roles 끝까지(장면당 초).
- 채점·판정: eval/scoring.py(robust_suite judge·app_flags·summary, hybrid.check 를 옮김, B·C·D 무게 2).
- 종료 코드: 통과 0, 실패 1(이유를 찍는다). --baseline 이 없으면 판정 없이 err > 0 일 때만 1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import scoring

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "models" / "registry.json"
DEFAULT_BASELINE = ROOT / "eval" / "baseline.json"
MAX_SIDE = 4080  # robust_suite.run 과 같음
MODE = "hybrid"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def set_sha256(scenes: list[dict]) -> str:
    """freeze_evalset.set_sha256 과 같음: 장면 sha256 을 이름 순으로 이은 것의 sha256."""
    return hashlib.sha256("".join(s["sha256"] for s in sorted(scenes, key=lambda s: s["name"])).encode("ascii")).hexdigest()


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")


def git_sha() -> str:
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        if r.returncode == 0 and r.stdout.strip():
            dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                                   capture_output=True, text=True, timeout=10).stdout.strip()
            return r.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        pass
    return os.environ.get("GITHUB_SHA") or os.environ.get("GIT_SHA") or "unknown"


# ---------------------------------------------------------------- 평가 세트
def load_evalset(folder: Path) -> tuple[dict, list[str]]:
    """(manifest, 문제 목록). 사진마다 sha256 을 manifest 와 맞춰 본다 — 하나라도 틀리면 문제."""
    m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    bad = []
    for s in m["scenes"]:
        p = folder / s["file"]
        if not p.exists():
            bad.append(f"사진 없음: {s['file']}")
        elif sha256_file(p) != s["sha256"]:
            bad.append(f"sha256 다름: {s['file']}")
    if set_sha256(m["scenes"]) != m["set_sha256"]:
        bad.append("manifest set_sha256 이 장면 sha256 과 안 맞음")
    return m, bad


# ---------------------------------------------------------------- 모델
def model_info(reader, net) -> dict:
    """판독이 실제로 연 모델 파일의 sha256 과 등록부(active) 대조."""
    reg = json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else {"models": []}
    by_sha = {m["sha256"]: m for m in reg["models"]}
    out = {}
    paths = {"det": reader.det_model, "seat": reader.seat_model, "cls": reader.cls_model, "cls2": reader.alt_cls_model, "role": net.path}
    for k, p in paths.items():
        if p is None:
            out[k] = None
            continue
        p = Path(p)
        digest = sha256_file(p) if p.exists() else None
        hit = by_sha.get(digest)
        out[k] = {"file": p.name, "sha256": digest, "registry": hit["name"] if hit else None, "status": hit["status"] if hit else None}
    return out


def model_problems(models: dict) -> list[str]:
    return [f"{k} 모델 {v['file']} 이 등록부에 없음(sha256 {str(v['sha256'])[:12]})" for k, v in models.items() if v and v["registry"] is None]


# ---------------------------------------------------------------- 읽기·채점
def read_all(folder: Path, manifest: dict, threads: int, detail: bool) -> tuple[list[dict], dict]:
    from app import local_read as lr
    from app import roles
    from app.recognizer import prepare_image

    reader = lr.LocalReader(threads=threads)
    net = roles.RoleNet(roles.ROLE_MODEL, threads=threads)
    rows = []
    for s in manifest["scenes"]:
        data = (folder / s["file"]).read_bytes()
        t0 = time.perf_counter()
        try:
            jpeg = prepare_image(data, MAX_SIDE)
            o = roles.read_roles(reader, jpeg, s["side"], s["grid"], MODE, net=net)
            err = None
        except Exception as e:  # noqa: BLE001 — 한 장 실패가 전체를 멈추지 않게(robust_suite 와 같음)
            o, err = {"tiles": [], "separate_tile": None, "melds": [], "framed": False}, f"{type(e).__name__}: {e}"
        secs = time.perf_counter() - t0
        hand_t = o["tiles"] + ([o["separate_tile"]] if o.get("separate_tile") else [])
        hand = [t["tile"] for t in hand_t]
        melds = [" ".join(m["tiles"]) for m in o["melds"]]
        block = o.get("block", False)
        j = scoring.judge(hand, melds, block, s["hand"], s["melds"])
        row = {"name": s["name"], "set": s["set"], "w": s["w"], "s": round(secs, 3), "err": err, "block": bool(block), **j}
        if detail:  # 읽은 패(정답이 아님). 기본은 빼 둔다 — CI 산출물이 공개라서
            row.update(hand=hand, melds=melds)
        rows.append(row)
        print(f"{s['name']:>16s} {'O' if j['ok'] else 'X'}{' UNSAFE' if j['unsafe'] else ''}{' 자동틀림' if j['bad_auto'] else ''} "
              f"{j['hit']}/{j['want']} {secs:.2f}s{' ' + err if err else ''}", flush=True)
    return rows, model_info(reader, net)


# ---------------------------------------------------------------- 판정(게이트 · 정기 점검 eval/canary.py 가 같이 씀)
def load_baseline(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def verdict(summ: dict, set_sha: str, base: dict, extra: list[str] | None = None) -> dict:
    """보고서의 verdict 칸. 규칙은 scoring.decide(맞음 · unsafe · 틀린 자동 반영 · 패 단위 · 오류 · 세트 지문) + [extra] 이유(모델 등록부 등)."""
    ok, why = scoring.decide(summ, base["summary"], set_sha, base["evalset_set_sha256"])
    why = why + list(extra or [])
    return {"pass": ok and not why, "reasons": why,
            "baseline": {"measured_at": base.get("measured_at"), "summary": base["summary"], "models": base.get("models")}}


# ---------------------------------------------------------------- 보고
def markdown(report: dict) -> str:
    s, v = report["summary"], report["verdict"]
    b = (v.get("baseline") or {}).get("summary")
    keys = ["n", "ok", "hit", "want", "hit_rate", "unsafe", "bad_auto", "unsafe_app", "bad_auto_app", "err",
            "time_median_s", "time_p90_s", "time_max_s"]
    lines = [f"### 평가 게이트: {'✅ 통과' if v['pass'] else '❌ 실패' if v['pass'] is False else '— 판정 없음'}", "",
             f"평가 세트 {report['evalset']['version']} `{report['evalset']['set_sha256'][:12]}` · 코드 `{report['git_sha'][:12]}`", "",
             "| 지표 | 지금 | 기준 |", "| --- | --- | --- |"]
    lines += [f"| {k} | {s.get(k, '')} | {b.get(k, '') if b else ''} |" for k in keys]
    if v["reasons"]:
        lines += ["", "**실패 이유**", *[f"- {r}" for r in v["reasons"]]]
    fails = [r["name"] for r in report["scenes"] if not r["ok"]]
    lines += ["", f"틀린 장면 {len(fails)}: {', '.join(fails) if fails else '없음'}"]
    return "\n".join(lines) + "\n"


def log_mlflow(report: dict, report_path: Path) -> None:
    """MLFLOW_TRACKING_URI 가 있고 mlflow 를 import 할 수 있을 때만 실험 eval-gate 에 기록. 아니면 조용히 건너뜀."""
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return
    try:
        import mlflow
    except ImportError:
        return
    mlflow.set_experiment("eval-gate")
    with mlflow.start_run(run_name=f"gate {report['git_sha'][:12]} {report['measured_at']}"):
        mlflow.set_tags({"git_sha": report["git_sha"], "evalset_version": report["evalset"]["version"],
                         "evalset_set_sha256": report["evalset"]["set_sha256"],
                         "verdict": {True: "pass", False: "fail", None: "none"}[report["verdict"]["pass"]],
                         **{f"model.{k}": f"{v['file']}:{v['sha256']}" for k, v in report["models"].items() if v}})
        mlflow.log_params({"threads": report["config"]["threads"], "max_side": report["config"]["max_side"], "mode": report["config"]["mode"]})
        mlflow.log_metrics({k: float(v) for k, v in report["summary"].items() if isinstance(v, (int, float))})
        mlflow.log_artifact(str(report_path))


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="python -m eval.gate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evalset", required=True, help="manifest.json 이 있는 폴더")
    ap.add_argument("--out", required=True, help="보고서 JSON")
    ap.add_argument("--baseline", default=None, help="기준 JSON(없으면 판정 없음). --write-baseline 이면 쓸 곳(기본 eval/baseline.json)")
    ap.add_argument("--write-baseline", action="store_true", help="지금 결과를 기준으로 쓴다(판정 안 함)")
    ap.add_argument("--mlflow", action="store_true", help="MLFLOW_TRACKING_URI 가 있으면 실험 eval-gate 에 기록")
    ap.add_argument("--md", default=None, help="요약 markdown 을 덧붙여 쓸 파일(CI 는 $GITHUB_STEP_SUMMARY)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--detail", action="store_true", help="장면별 읽은 패도 보고서에(기본 뺌)")
    a = ap.parse_args(argv)

    folder = Path(a.evalset)
    manifest, bad = load_evalset(folder)
    if bad:
        print("평가 세트 확인 실패:", *bad, sep="\n  ")
        return 1
    print(f"평가 세트 {manifest['version']} 장면 {len(manifest['scenes'])} set_sha256 {manifest['set_sha256'][:12]}", flush=True)

    rows, models = read_all(folder, manifest, a.threads, a.detail)
    summ = scoring.summary(rows)
    report = {
        "schema": 1, "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_sha": git_sha(),
        "evalset": {"version": manifest["version"], "set_sha256": manifest["set_sha256"], "n_scenes": len(manifest["scenes"])},
        "models": models,
        "config": {"threads": a.threads, "max_side": MAX_SIDE, "mode": MODE, "grid": "saved"},
        "summary": summ,
        "verdict": {"pass": None, "reasons": [], "baseline": None},
        "scenes": rows,
    }
    code = 0
    if a.write_baseline:
        if summ["err"]:
            print(f"err {summ['err']} — 오류가 있는 결과로 기준을 쓰지 않는다")
            code = 1
        else:
            bpath = Path(a.baseline) if a.baseline else DEFAULT_BASELINE
            write_json(bpath, {"measured_at": report["measured_at"], "evalset_set_sha256": manifest["set_sha256"],
                               "models": {k: v["sha256"] for k, v in models.items() if v}, "summary": summ})
            print("기준을 씀 →", bpath)
    elif a.baseline:
        base = load_baseline(Path(a.baseline))
        report["verdict"] = verdict(summ, manifest["set_sha256"], base, model_problems(models))
        code = 0 if report["verdict"]["pass"] else 1
    elif summ["err"]:
        report["verdict"]["reasons"] = [f"판독 오류 err {summ['err']}"]
        code = 1

    out = Path(a.out)
    write_json(out, report)
    print("요약", json.dumps(summ, ensure_ascii=False))
    for r in report["verdict"]["reasons"]:
        print("실패 이유:", r)
    print("판정:", {True: "통과", False: "실패", None: "판정 없음"}[report["verdict"]["pass"]], "→", out)
    if a.md:
        with open(a.md, "a", encoding="utf-8", newline="\n") as f:
            f.write(markdown(report))
    if a.mlflow:
        log_mlflow(report, out)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
