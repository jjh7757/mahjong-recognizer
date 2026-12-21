"""모델 등록부(models/registry.json) 도구 — 표준 라이브러리만, S3 는 `aws` CLI 를 부른다.

ONNX 는 git 에 넣지 않고(.gitignore app/assets/*.onnx) S3 s3://<bucket>/<s3_key> 에 둔다. 등록부의 sha256 이 진짜 기준이다.

  python scripts/models.py verify [--all]     app/assets 파일 sha256 이 등록부와 같은지(기본 active 만, --all 은 옛 버전까지). 틀리면 종료 코드 1
  python scripts/models.py fetch  [--all]     S3 에서 받아 sha256 확인 후 제자리에(이미 맞는 파일은 건너뜀). 틀리면 지우고 실패
  python scripts/models.py push               등록부 파일 전부를 S3 에 올림(키가 이미 있으면 건너뜀 — 키에 sha256 앞 12자가 들어 있어 덮어쓰지 않는다)

push 는 늘 전부(되돌리기용 옛 버전도 올려 둠). fetch 는 CI·배포에 필요한 active 만이 기본.
자격 증명은 aws CLI 기본 사슬(환경 변수 · OIDC 로 받은 임시 키 · 프로필)을 그대로 쓴다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "models" / "registry.json"


def load(path: Path = REGISTRY) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pick(reg: dict, all_: bool) -> list[dict]:
    return [m for m in reg["models"] if all_ or m["status"] == "active"]


def aws(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    exe = shutil.which("aws")
    if exe is None:
        raise SystemExit("aws CLI 를 찾지 못함")
    return subprocess.run([exe, *args], capture_output=True, text=True, check=check)


def s3_url(reg: dict, m: dict) -> str:
    return f"s3://{reg['bucket']}/{m['s3_key']}"


def verify(reg: dict, all_: bool) -> int:
    bad = 0
    for m in pick(reg, all_):
        p = ROOT / m["file"]
        if not p.exists():
            print(f"없음  {m['file']}")
            bad += 1
            continue
        got = sha256_file(p)
        if got != m["sha256"] or p.stat().st_size != m["bytes"]:
            print(f"다름  {m['file']} sha256 {got[:12]} (등록부 {m['sha256'][:12]})")
            bad += 1
        else:
            print(f"같음  {m['file']} {m['status']} {got[:12]}")
    print(f"verify: {'통과' if not bad else f'실패 {bad}'}")
    return 1 if bad else 0


def fetch(reg: dict, all_: bool) -> int:
    bad = 0
    for m in pick(reg, all_):
        p = ROOT / m["file"]
        if p.exists() and sha256_file(p) == m["sha256"]:
            print(f"있음  {m['file']}")
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".part")
        os.close(fd)
        tmp_p = Path(tmp)
        try:
            r = aws("s3", "cp", "--only-show-errors", "--region", reg["region"], s3_url(reg, m), str(tmp_p), check=False)
            if r.returncode != 0:
                print(f"받기 실패  {m['s3_key']}: {r.stderr.strip()}")
                bad += 1
                continue
            got = sha256_file(tmp_p)
            if got != m["sha256"]:
                print(f"sha256 다름  {m['s3_key']}: {got} (등록부 {m['sha256']})")
                bad += 1
                continue
            os.replace(tmp_p, p)
            print(f"받음  {m['file']} {got[:12]}")
        finally:
            if tmp_p.exists():
                tmp_p.unlink()
    print(f"fetch: {'통과' if not bad else f'실패 {bad}'}")
    return 1 if bad else 0


def push(reg: dict, all_: bool) -> int:
    bad = 0
    for m in pick(reg, all_):
        p = ROOT / m["file"]
        if not p.exists() or sha256_file(p) != m["sha256"]:
            print(f"올리지 않음(파일 없음 또는 sha256 다름)  {m['file']}")
            bad += 1
            continue
        head = aws("s3api", "head-object", "--region", reg["region"], "--bucket", reg["bucket"], "--key", m["s3_key"], check=False)
        if head.returncode == 0:
            print(f"이미 있음  {m['s3_key']}")
            continue
        r = aws("s3", "cp", "--only-show-errors", "--region", reg["region"], str(p), s3_url(reg, m),
                "--metadata", f"sha256={m['sha256']}", check=False)
        if r.returncode != 0:
            print(f"올리기 실패  {m['s3_key']}: {r.stderr.strip()}")
            bad += 1
        else:
            print(f"올림  {m['s3_key']}")
    print(f"push: {'통과' if not bad else f'실패 {bad}'}")
    return 1 if bad else 0


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["verify", "fetch", "push"])
    ap.add_argument("--all", action="store_true", help="active 뿐 아니라 rollback 까지")
    ap.add_argument("--registry", default=str(REGISTRY))
    a = ap.parse_args()
    reg = load(Path(a.registry))
    if a.cmd == "verify":
        code = verify(reg, a.all)
    elif a.cmd == "fetch":
        code = fetch(reg, a.all)
    else:
        code = push(reg, True)  # push 는 늘 전부(되돌리기용 옛 버전도 S3 에 있어야 되돌릴 수 있다)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
