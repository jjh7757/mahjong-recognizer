"""마작 패 인식 서버 (Gemini 비전).

모든 엔드포인트: multipart `image`, 헤더 `X-Api-Key`, 응답에 `notes`·`model`·`latency_ms`·`prep_ms`·`usage` 공통.

POST /v1/recognize  눕힌 손패 크롭
  → {"tiles":[{"tile":"5m","conf":0.93},...], "count":13,
     "melds":[{"type":"pon","tiles":["7z","7z","7z"],"conf":0.8}], "win_tile":{"tile":"7s","conf":0.7}|null, ...}
POST /v1/locate     테이블 전경(긴 변 1024 정도로 줄인 것)
  → {"hands":[{"side":"bottom","box":[ymin,xmin,ymax,xmax],"face_up":true,"conf":0.9},...],
     "rivers":[...], "dead_wall":{"box":[...],"conf":..}|null, "center":{"box":[...]}|null,
     "face_up_sides":["bottom"], ...}
POST /v1/table      테이블 중앙 크롭(강 4개 + 왕패)
  → {"dora_indicators":[{"tile":"3p","conf":0.9}], "ura_dora_indicators":[...](리치 화료 뒤 공개했을 때만),
     "riichi":{"bottom":true,...}, "riichi_conf":{...},
     "last_discards":{"bottom":"7s","top":null,...}, "last_discards_conf":{...}, ...}
GET  /              헬스체크(+ 저장소 주소 `source`, AGPL §13).
POST /v2/review/explain  패보 리뷰 사실표(JSON, 사진 아님) → 검증한 LLM 해설(app/review.py).
POST /v2/review/mortal   패보 한 국(tenhou.net/6 JSON) + hero → Mortal-S42 의 결정별 Q 값 · 최선의 수 · 등급(app/mortal_review.py).

좌표는 0~1000 정규화, side 는 이미지 기준(bottom/right/top/left). 설계: mahjong_calc/docs/table_reading_design.md

오류: 401 키 틀림 · 400 디코딩 실패·픽셀 과다 · 413 크기 초과(Content-Length 로 본문 받기 전에, 또는 파일 크기) ·
429 + Retry-After(이 서버의 요청 제한, 또는 Gemini 429) · 503 + Retry-After(Gemini 5xx·시간 초과·예산 초과) · 502 그 밖의 실패.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import math
import os
import secrets
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar

from fastapi import FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse

from . import mortal_review, review
from .observe import LAST_MULTI_MAX
from .local_read import rss_mb
from .recognizer import GeminiCall, GeminiRecognizer, prepare_image, rate_limited, retryable
from .shared import Shared, digest
from .river import gate_wait_ms, reset_gate_wait

log = logging.getLogger("recognizer")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

API_KEY = os.environ.get("RECOGNIZER_API_KEY", "")
# 키가 비면 기동을 거부한다(전엔 조용히 인증이 꺼졌다, 2026-10-30). 로컬 실험에서만 ALLOW_NO_AUTH=1 로 연다.
ALLOW_NO_AUTH = os.environ.get("ALLOW_NO_AUTH", "0") == "1"
# AGPL-3.0 §13: 네트워크로 쓰는 사람에게 소스 받을 곳을 알린다(/ 응답의 source).
SOURCE_URL = os.environ.get("SOURCE_URL", "https://github.com/jjh7757/mahjong-recognizer")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_THINKING = os.environ.get("GEMINI_THINKING", "default")  # default | low | off
# 구역 나누기(locate)는 낮은 생각에서 모서리 울기·왕패를 자주 놓친다(2026-10-24 매장 실험). 따로 정한다.
LOCATE_THINKING = os.environ.get("LOCATE_THINKING", "default")
# 이미지 해상도 수준을 ULTRA_HIGH 로 올려 읽을 /v2 판독. 자리 구역(손패 + 모서리)은 크고 대부분 빈 곳이라 패가 작다.
ULTRA_HIGH_KINDS = {k for k in os.environ.get("ULTRA_HIGH_KINDS", "seat,handonly").split(",") if k}
# 왕패 찾기(/v2/wall, 판 시작 때 한 번)의 생각 수준. minimal 은 gemini-3.8-flash 가 지원하지 않음(400).
WALL_THINKING = os.environ.get("WALL_THINKING", "low")
# 자리 판독(/v2/seat)을 몇 번 동시에 읽어 맞춰 볼지. 모두 같아야 확신(다르면 다른 패의 확신도를 0 으로).
SEAT_READS = int(os.environ.get("SEAT_READS", 3))
# /v2/seatwide 조각·모서리를 각각 몇 번 읽나. 0 이면 SEAT_READS. 1 번도 3 번과 정답이 같고 호출은 ⅓(mahjong_calc metrics 표 1-25)
WIDE_READS = int(os.environ.get("WIDE_READS", 1))
MAX_UPLOAD = int(os.environ.get("MAX_UPLOAD_BYTES", 4 * 1024 * 1024))
# Content-Length 선검사에서 multipart 겉포장(경계·헤더·파일 이름)에 주는 여유.
MULTIPART_SLACK = 64 * 1024
# 요청 제한(요청당 1, 사진 수와 무관). 토큰 버킷: 한 번에 RATE_BURST 까지 몰아 보낼 수 있고 분당 RATE_PER_MIN 씩 다시 찬다.
# 화료 1회 = locate 1 + 판독 최대 10호출, 추적 중엔 자리·강 끝·도라 산이 겹쳐 온다. 10-29 측정에서 분당 40 고정 창에
# /v2/last3 가 사진 수(3~4)만큼 깎여 429 가 났다. 비용 보호(사고로 무한 호출)는 시간·일 상한이 따로 맡는다.
RATE_PER_MIN = int(os.environ.get("RATE_PER_MIN", 40))
RATE_BURST = int(os.environ.get("RATE_BURST", 20))
RATE_PER_HOUR = int(os.environ.get("RATE_PER_HOUR", 600))
RATE_PER_DAY = int(os.environ.get("RATE_PER_DAY", 3000))
# Gemini 가 429 를 돌려줘 끝내 실패했을 때 앱에 알리는 Retry-After(초). 5xx·시간 초과는 UPSTREAM_DOWN_RETRY_S.
UPSTREAM_429_RETRY_S = int(os.environ.get("UPSTREAM_429_RETRY_S", 10))
UPSTREAM_DOWN_RETRY_S = int(os.environ.get("UPSTREAM_DOWN_RETRY_S", 5))
# 화료 1회 = locate 1 + 판독 최대 10호출(손패·울기·강 4·가운데·왕패)을 동시에 보낸다. 4 로 두면 판독이 줄을 서 2~3배 느려졌다(2026-10-24).
MAX_CONCURRENT = int(os.environ.get("MAX_CONCURRENT", 16))
# 강 끝(/v2/last3)의 강 틀을 YOLO11 검출로 잡을지(app/river.py). 0 이면 강 크롭을 통째로 읽는다. 검출 기준값은 RIVER_CONF.
RIVER_FRAME = os.environ.get("RIVER_FRAME", "1") == "1"
RIVER_CONF = float(os.environ.get("RIVER_CONF", 0.04))
# 자리 판독(/v2/seat)의 손패 틀을 YOLO11 검출로 잡아 조각 그림 한 장만 읽을지(app/seat.py). 틀을 못 잡으면 통째 읽기.
SEAT_FRAME = os.environ.get("SEAT_FRAME", "1") == "1"
# 손패 전용(/v2/handonly, 울기를 잘라 낸 사진)도 같은 손패 틀 + 조각 읽기로. 틀의 장수 검사에는 요청의 ?melds=(앱이 게임 중에
# 확정한 울기 수)를 더한다. SEAT_FRAME 이 꺼져 있으면(검출기 없음) 이것도 통째 읽기.
# B·D 60장면 같은 순간: 통째 p90 10.7 → 틀 8.0초, 정답 60/60 둘 다(mahjong_calc docs/metrics.md 표 2-1, 2026-10-28).
HANDONLY_FRAME = os.environ.get("HANDONLY_FRAME", "1") == "1"
# 자리 판독에 ?hand_frac= 가 오면, 한 장 규칙이 손패 틀을 못 잡은 자리를 손패 칸·모서리 칸으로 나눠 한 번 더 잡을지(seat.frame_split).
# 오프라인 B·C·D 틀 4/6 → 6/6(먼 자리 B), 검사 통과한 틀린 틀 0(mahjong_calc docs/metrics.md 표 2-3, 2026-10-28).
SEAT_SPLIT = os.environ.get("SEAT_SPLIT", "1") == "1"
# 자리 틀을 잡기 전에 탁자 끝(펠트 경계 + 패 1.7장 여유) 밖을 지울지(seat.table_only). 기본 끔: 오프라인 틀은 같거나 나았지만
# 같은 순간 Gemini 비교에서 C·D 가 +0.87초(p=0.006)·D 엇갈림 7/40(기준 1/40)이었다(metrics 표 2-1, 2026-10-28).
# 탁자 밖은 앱이 처음 사진을 펼 때(rectify.dart) 한 번에 자르는 쪽으로 간다.
SEAT_TABLE = os.environ.get("SEAT_TABLE", "0") == "1"
# 패보 리뷰 해설(/v2/review/explain, app/review.py). 글만 오가는 LLM 호출 — 모델 · 생각 수준 · 요청 제한을 사진 판독과 따로 둔다.
# 한 판에 한 번(재시도 포함 Gemini 호출 2번까지)이라 제한은 작게: 한도에 걸리면 해설 쪽이 먼저 끊긴다(설계서 9절).
REVIEW_MODEL = os.environ.get("REVIEW_MODEL") or GEMINI_MODEL
# 생각 수준 기본 low: 첫 실제 호출에서 default 32.1초 · low 4.2초, 검증은 둘 다 통과(mahjong_calc metrics 표 15-1, 규격 A-8).
REVIEW_THINKING = os.environ.get("REVIEW_THINKING", review.DEFAULT_THINKING)  # default | low | off
REVIEW_RATE_PER_MIN = int(os.environ.get("REVIEW_RATE_PER_MIN", 6))
REVIEW_RATE_BURST = int(os.environ.get("REVIEW_RATE_BURST", 3))
REVIEW_RATE_PER_HOUR = int(os.environ.get("REVIEW_RATE_PER_HOUR", 60))
REVIEW_RATE_PER_DAY = int(os.environ.get("REVIEW_RATE_PER_DAY", 200))

app = FastAPI(title="mahjong-recognizer", version="0.4.0")
recognizer: GeminiRecognizer | None = None
_sem = asyncio.Semaphore(MAX_CONCURRENT)
_stages: ContextVar[dict | None] = ContextVar("stages", default=None)  # 이 요청의 단계별 시간(응답 `timing`)
# Gemini 호출·디코딩이 도는 스레드. asyncio.to_thread 의 기본 실행기는 min(32, cpu+4) 라 2 vCPU 에서 6개 — 세마포어 16 이
# 무의미하고 판독이 여섯 개씩 줄을 섰다(2026-10-30). 세마포어 안의 호출 16 + 디코딩 몫 4.
_executor = ThreadPoolExecutor(max_workers=MAX_CONCURRENT + 4, thread_name_prefix="call")


class RateLimiter:
    """요청 수 제한(프로세스 전역, 요청당 1).

    토큰 버킷: 토큰은 [burst] 개까지 쌓이고 분당 [per_min] 개씩 다시 찬다 → 화료 한 번의 묶음 호출을 한 번에 받고,
    평균은 분당 [per_min] 으로 묶는다. [per_hour]·[per_day] 는 비용 사고를 막는 고정 창 상한(0 이면 없음)."""

    def __init__(self, per_min: int, burst: int, per_hour: int = 0, per_day: int = 0,
                 clock: Callable[[], float] = time.monotonic):
        self.per_min = max(1, per_min)
        self.rate = self.per_min / 60.0  # 초당 채우는 토큰
        self.burst = max(1, burst)
        self.caps = {3600: per_hour, 86400: per_day}
        self.clock = clock
        now = clock()
        self.tokens = float(self.burst)
        self.updated = now
        self.windows = {span: [now, 0] for span in self.caps}  # 창 길이 → [시작 시각, 그 창의 요청 수]
        self.lock = threading.Lock()

    def take(self) -> float:
        """허용이면 0, 아니면 다시 보내도 될 때까지의 초(> 0)."""
        now = self.clock()
        with self.lock:
            self.tokens = min(float(self.burst), self.tokens + (now - self.updated) * self.rate)
            self.updated = now
            for span, cap in self.caps.items():
                start, n = self.windows[span]
                if now - start >= span:
                    self.windows[span] = [now, 0]
                    start, n = now, 0
                if cap and n >= cap:
                    return span - (now - start)
            if self.tokens < 1:
                return (1 - self.tokens) / self.rate
            self.tokens -= 1
            for w in self.windows.values():
                w[1] += 1
            return 0.0

    def allow(self) -> bool:
        return self.take() == 0


_limiter = RateLimiter(RATE_PER_MIN, RATE_BURST, RATE_PER_HOUR, RATE_PER_DAY)
# 해설 전용 제한기(사진 판독의 _limiter 와 따로 센다).
_review_limiter = RateLimiter(REVIEW_RATE_PER_MIN, REVIEW_RATE_BURST, REVIEW_RATE_PER_HOUR, REVIEW_RATE_PER_DAY)
# 해설의 generate(prompt, schema) -> (dict, 입력 토큰, 출력 토큰). GEMINI_API_KEY 가 있으면 startup 에서 만든다.
review_generator: review.GeminiTextGenerator | None = None


class BodyLimit:
    """Content-Length 가 한도를 넘는 요청은 본문을 받기 전에 413. 전엔 본문을 다 받은 뒤에야 크기를 봤다(2026-10-30).
    한도 = 사진 MAX_UPLOAD × 장수(/v2/last3 는 LAST_MULTI_MAX, 나머지 1) + multipart 겉포장 여유. Content-Length 가 없거나
    (chunked) 속이면 _read_image 가 파일 크기로 다시 막는다."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            length = dict(scope["headers"]).get(b"content-length", b"")
            if length.isdigit():
                n_images = LAST_MULTI_MAX if scope["path"] == "/v2/last3" else 1
                if int(length) > MAX_UPLOAD * n_images + MULTIPART_SLACK:
                    response = JSONResponse({"detail": f"body too large (> {MAX_UPLOAD} bytes per image)"},
                                            status_code=413)
                    await response(scope, receive, send)
                    return
        await self.app(scope, receive, send)


app.add_middleware(BodyLimit)


# ---------------------------------------------------------------- 구조화 요청 로그(MLOps 4단계, docs/mlops.md "운영 감시")
# 요청마다 JSON 한 줄(logger recognizer.access). 칸: ts · evt · method · path · status · ms · git_sha · req_bytes · resp_bytes,
# 라우트가 _access_note 로 더한 요약(/v2/localroles: roles · models). 사진 바이트 · 읽은 패 · API 키 · 쿼리 · 파일 이름은 넣지 않는다.
# scripts/log_summary.py 가 이 줄을 모아 경로별 요청 수 · 오류율 · 처리 ms · 경고 비율을 낸다.
access_log = logging.getLogger("recognizer.access")
_access: ContextVar[dict | None] = ContextVar("access", default=None)
LOW_CONF = 0.7  # 낮은 확신 패: 앱 lib/table/merge.dart 의 uncertainBelow 기본값과 같음


def _access_note(**kw) -> None:
    """이 요청의 접근 로그 줄에 칸을 더한다(미들웨어 밖이면 아무것도 안 함)."""
    if (d := _access.get()) is not None:
        d.update(kw)


class AccessLog:
    """순수 ASGI 미들웨어(본문을 읽지 않음): 응답 시작에서 상태 코드, 본문 조각에서 응답 크기, 끝에서 한 줄. 예외면 500 으로 적고 다시 던진다."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        t0 = time.perf_counter()
        note: dict = {}
        token = _access.set(note)
        st = {"status": 500, "resp_bytes": 0}

        async def send_wrap(message):
            if message["type"] == "http.response.start":
                st["status"] = message["status"]
            elif message["type"] == "http.response.body":
                st["resp_bytes"] += len(message.get("body", b""))
            await send(message)

        try:
            await self.app(scope, receive, send_wrap)
        finally:
            _access.reset(token)
            length = dict(scope["headers"]).get(b"content-length", b"")
            line = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z", "evt": "access", "method": scope.get("method"),
                    "path": scope.get("path"), "status": st["status"], "ms": round((time.perf_counter() - t0) * 1000, 1),
                    "git_sha": os.environ.get("GIT_SHA", "unknown"), "req_bytes": int(length) if length.isdigit() else None,
                    "resp_bytes": st["resp_bytes"], **note}
            access_log.info(json.dumps(line, ensure_ascii=False, separators=(",", ":")))


app.add_middleware(AccessLog)  # 마지막에 더한 것이 가장 바깥 — BodyLimit 의 413 도 적힌다


_model_tags: dict | None = None


def _compute_model_tags() -> dict:
    """/v2/localroles 가 여는 모델 파일의 sha256 앞 12자(등록부 models/registry.json 의 sha256 과 같은 뜻). 파일이 없으면 뺌. 한 번만 잰다."""
    from . import local_read as lr
    from . import roles

    r = _local_reader
    paths = {"det": getattr(r, "det_model", lr.DET_MODEL), "seat": getattr(r, "seat_model", lr.SEAT_MODEL),
             "cls": getattr(r, "cls_model", lr.CLS_MODEL), "cls2": getattr(r, "alt_cls_model", lr.ALT_CLS_MODEL),
             "role": roles.ROLE_MODEL}
    out = {}
    for k, pth in paths.items():
        try:
            if pth is not None and os.path.isfile(pth):
                out[k] = digest_file(pth)[:12]
        except OSError:
            pass
    return out


async def _models_once() -> dict:
    global _model_tags
    if _model_tags is None:
        _model_tags = await _run(_compute_model_tags)
    return _model_tags


def digest_file(path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _roles_summary(out: dict) -> dict:
    """/v2/localroles 응답 요약(응답에 실제로 있는 칸만): 틀을 잡았나 · block · 손패 장수(떼어 둔 패 포함) · 울기 수 · 낮은 확신 수 · wall_frame."""
    s: dict = {}
    if "framed" in out:
        s["framed"] = bool(out["framed"])
    if "block" in out:
        s["block"] = bool(out["block"])
    tiles = list(out.get("tiles") or []) + ([out["separate_tile"]] if out.get("separate_tile") else [])
    if "tiles" in out:
        s["tiles"] = len(tiles)
        s["low_conf"] = sum(1 for t in tiles if isinstance(t, dict) and isinstance(t.get("conf"), (int, float)) and t["conf"] < LOW_CONF)
    if "melds" in out:
        s["melds"] = len(out["melds"] or [])
    if isinstance(out.get("wall_frame"), str):
        s["wall_frame"] = out["wall_frame"]
    return s


@app.on_event("startup")
def startup() -> None:
    global recognizer, review_generator
    if not API_KEY:
        if not ALLOW_NO_AUTH:
            raise RuntimeError("RECOGNIZER_API_KEY 가 비어 있다 — 인증 없이 띄우려면 ALLOW_NO_AUTH=1 (로컬 실험만)")
        log.warning("RECOGNIZER_API_KEY 없음: ALLOW_NO_AUTH=1 로 인증 없이 받는다")
    if GEMINI_API_KEY:
        locator = seat_locator = None
        if RIVER_FRAME:
            from .river import RiverLocator

            locator = RiverLocator(conf=RIVER_CONF)
        if SEAT_FRAME:
            from .seat import SeatLocator

            seat_locator = SeatLocator(shared=locator, conf=RIVER_CONF, table=SEAT_TABLE)  # 검출 모델은 강 틀과 하나
        recognizer = GeminiRecognizer(GEMINI_API_KEY, model=GEMINI_MODEL, thinking=GEMINI_THINKING,
                                      locate_thinking=LOCATE_THINKING, seat_reads=SEAT_READS, river_locator=locator,
                                      seat_locator=seat_locator, handonly_frame=HANDONLY_FRAME)
        recognizer.wall_thinking = WALL_THINKING
        recognizer.wide_reads = WIDE_READS or None
        log.info("gemini recognizer ready: model=%s thinking=%s locate_thinking=%s max_concurrent=%d seat_reads=%d "
                 "river_frame=%s(conf %.2f) seat_frame=%s handonly_frame=%s seat_split=%s seat_table=%s", GEMINI_MODEL,
                 GEMINI_THINKING, LOCATE_THINKING, MAX_CONCURRENT, SEAT_READS, RIVER_FRAME, RIVER_CONF, SEAT_FRAME,
                 HANDONLY_FRAME, SEAT_SPLIT, SEAT_TABLE)
        review_generator = review.GeminiTextGenerator(GEMINI_API_KEY, model=REVIEW_MODEL, thinking=REVIEW_THINKING)
        log.info("review generator ready: model=%s thinking=%s prompt=%s rate=%d/min burst=%d hour=%d day=%d",
                 REVIEW_MODEL, REVIEW_THINKING, review.PROMPT_VERSION, REVIEW_RATE_PER_MIN, REVIEW_RATE_BURST,
                 REVIEW_RATE_PER_HOUR, REVIEW_RATE_PER_DAY)
    else:
        log.warning("GEMINI_API_KEY 가 없다 — /v1/* 는 503")
    log.info("limits: rate=%d/min burst=%d hour=%d day=%d upload=%d bytes executor=%d threads", RATE_PER_MIN,
             RATE_BURST, RATE_PER_HOUR, RATE_PER_DAY, MAX_UPLOAD, _executor._max_workers)


@app.get("/")
def health() -> dict:
    # endpoints 는 등록된 POST 라우트에서 뽑는다(손으로 적던 목록에 /v2/handonly 가 빠졌던 적이 있다).
    # git_sha 는 Dockerfile 이 넣는 GIT_SHA — 배포 워크플로가 이 값으로 새 이미지가 떴는지 확인한다.
    endpoints = sorted(r.path for r in app.routes if "POST" in getattr(r, "methods", ()))
    return {"status": "ok", "backend": "gemini", "model": GEMINI_MODEL if recognizer else None,
            "git_sha": os.environ.get("GIT_SHA", "unknown"), "endpoints": endpoints,
            "source": SOURCE_URL, "license": "AGPL-3.0-only"}


def _check_key(x_api_key: str | None) -> None:
    if not API_KEY:
        return
    # bytes 로 비교한다: str 끼리의 compare_digest 는 비ASCII 가 들어오면 TypeError(500)였다.
    if not x_api_key or not secrets.compare_digest(x_api_key.encode(), API_KEY.encode()):
        raise HTTPException(status_code=401, detail="invalid api key")


def _gate(x_api_key: str | None) -> None:
    """키·설정·요청 제한. 요청당 한 번(사진 수와 무관)."""
    _stages.set({"t0": time.perf_counter(), "decode_ms": 0, "queue_ms": 0, "gate_ms": 0})
    _check_key(x_api_key)
    if recognizer is None:
        raise HTTPException(status_code=503, detail="recognizer not configured")
    wait_s = _limiter.take()
    if wait_s:
        retry = max(1, math.ceil(wait_s))
        raise HTTPException(status_code=429, detail=f"too many requests (retry after {retry}s)",
                            headers={"Retry-After": str(retry)})


async def _run(fn: Callable, *args):
    return await asyncio.get_running_loop().run_in_executor(_executor, functools.partial(fn, *args))


# 같은 원본(앱이 /v2/localroles·/v2/localdora 에 같이 보내는 화료 사진)은 prepare_image(12MP 디코딩 + 재인코딩)를 한 번만
# (app/shared.py, metrics 표 1-86). 큰 사진만: 작은 크롭은 요청마다 다르고, 테스트의 작은 그림이 설정을 바꿔 가며 재사용되지 않게.
SHARE_MIN_BYTES = 512 * 1024
_prepared = Shared(size=2, ttl=10.0)


def _prepare_shared(data: bytes, max_side: int) -> bytes:
    if len(data) < SHARE_MIN_BYTES:
        return prepare_image(data, max_side)
    return _prepared.get((digest(data), max_side), lambda: prepare_image(data, max_side))


async def _read_image(image: UploadFile, max_side: int = 1568) -> bytes:
    """크기(파일 크기, 넘는 순간 중단)·디코딩 검사를 거친 JPEG 바이트."""
    if image.size is not None and image.size > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail=f"image too large (> {MAX_UPLOAD} bytes)")
    chunks, total = [], 0
    while chunk := await image.read(1 << 20):
        total += len(chunk)
        if total > MAX_UPLOAD:
            raise HTTPException(status_code=413, detail=f"image too large (> {MAX_UPLOAD} bytes)")
        chunks.append(chunk)
    t0 = time.perf_counter()
    try:
        return await _run(_prepare_shared, b"".join(chunks), max_side)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"cannot decode image: {e}") from e
    finally:
        if (stages := _stages.get()) is not None:
            stages["decode_ms"] += round((time.perf_counter() - t0) * 1000)


async def _accept(image: UploadFile, x_api_key: str | None, max_side: int = 1568) -> bytes:
    """키·설정·속도 제한·크기·디코딩 검사를 거친 JPEG 바이트."""
    _gate(x_api_key)
    return await _read_image(image, max_side)


def _usage(input_tokens: int, output_tokens: int) -> dict:
    """토큰 수. 앱이 촬영 기록에 남겨 비용을 집계한다."""
    return {"input_tokens": input_tokens, "output_tokens": output_tokens}


def _timing(c: GeminiCall) -> dict:
    """`timing`: handler_ms = 키 검사부터 응답 직전까지, decode_ms = 디코딩·줄이기, queue_ms = 세마포어·실행기 대기, prep_ms·work_ms =
    판독 함수의 전처리·전체, gate_ms = 검출 차례 대기(prep_ms 안), gemini_ms = Gemini 호출마다. 앱의 호출 시간 − handler_ms = 망·업로드·파싱."""
    stages = _stages.get()
    timing = {"prep_ms": c.prep_ms, "work_ms": c.latency_ms, "gemini_ms": c.gemini_ms, "rss_mb": rss_mb()}
    if stages is not None:
        timing |= {k: stages[k] for k in ("decode_ms", "queue_ms", "gate_ms")}
        timing["handler_ms"] = round((time.perf_counter() - stages["t0"]) * 1000)
    return {"model": c.model, "latency_ms": c.latency_ms, "prep_ms": c.prep_ms,
            "usage": _usage(c.input_tokens, c.output_tokens), "timing": timing}


# ---------------------------------------------------------------- 자체 모델 그림자(app/local_read.py)
# 같은 사진을 자체 모델로도 읽어 응답 `local` 과 서버 로그에 남긴다. 답에는 쓰지 않고, 기다리지 않으며, 실패해도 판독에 영향이 없다.
# 스레드 하나에서 차례로, 밀리면 건너뛴다(화료자를 몰라 네 자리를 읽는 장면 등).
# 기본 끔: 운영 80d48ac 에서 켜 보니 seatwide 전처리 9.0 → 11.5초(mahjong_calc metrics 표 1-30). 평가는 저장 사진으로 따로 한다.
LOCAL_SHADOW = os.environ.get("LOCAL_SHADOW", "0") == "1"
LOCAL_QUEUE = 3
_local_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="local")
_local_pending = 0
_local_guard = threading.Lock()
_local_reader = None


def _get_local_reader():
    global _local_reader
    if _local_reader is None:
        from .local_read import LocalReader

        locator = getattr(recognizer, "seat_locator", None)
        _local_reader = LocalReader(gate=locator._detector().gate if locator is not None else None)
    return _local_reader


def _shadow(kind: str, name, fn: Callable):
    """그림자 판독을 시작한다. 끄거나 밀리면 None."""
    global _local_pending
    if not LOCAL_SHADOW:
        return None
    with _local_guard:
        if _local_pending >= LOCAL_QUEUE:
            log.info("local %s %s: skipped (queue full)", kind, name)
            return None
        _local_pending += 1

    def work() -> dict:
        global _local_pending
        try:
            out = fn(_get_local_reader())
            log.info("local %s %s -> %s", kind, name, str(out)[:400])
            return out
        except Exception as e:  # noqa: BLE001 — 그림자가 깨져도 판독은 계속
            log.warning("local %s %s failed", kind, name, exc_info=True)
            return {"error": type(e).__name__}
        finally:
            with _local_guard:
                _local_pending -= 1

    return _local_pool.submit(work)


def _shadow_result(shadow) -> dict:
    """Gemini 답이 왔을 때 끝나 있으면 응답에 넣는다. 안 끝났으면 기다리지 않는다(서버 로그에는 남는다)."""
    if shadow is None:
        return {}
    return {"local": shadow.result() if shadow.done() else {"pending": True}}


async def _call(fn: Callable[[bytes], object], jpeg):
    stages = _stages.get()
    t0 = time.perf_counter()

    def timed(j):
        if stages is not None:
            stages["queue_ms"] = round((time.perf_counter() - t0) * 1000)
        reset_gate_wait()
        try:
            return fn(j)
        finally:
            if stages is not None:
                stages["gate_ms"] = gate_wait_ms()

    async with _sem:
        try:
            return await _run(timed, jpeg)
        except Exception as e:  # noqa: BLE001
            if rate_limited(e):
                # Gemini 429 가 재시도(recognizer.call) 뒤에도 남았다: 앱이 쉬고 다시 보내게 429 + Retry-After.
                log.warning("gemini 429 after retry -> 429 to client")
                raise HTTPException(status_code=429, detail="upstream rate limited (gemini 429)",
                                    headers={"Retry-After": str(UPSTREAM_429_RETRY_S)}) from e
            if retryable(e):
                log.warning("gemini unavailable (%s) -> 503 to client", type(e).__name__)
                raise HTTPException(status_code=503, detail=f"upstream unavailable: {type(e).__name__}",
                                    headers={"Retry-After": str(UPSTREAM_DOWN_RETRY_S)}) from e
            log.exception("gemini call failed")
            raise HTTPException(status_code=502, detail=f"recognition failed: {type(e).__name__}") from e


@app.post("/v1/recognize")
async def recognize(image: UploadFile = File(...), x_api_key: str | None = Header(default=None)) -> dict:
    jpeg = await _accept(image, x_api_key)
    result = await _call(recognizer.recognize, jpeg)
    log.info("recognize %s -> %d tiles, %d melds, win=%s in %d ms (tokens %d+%d) tiles=%s notes=%r",
             image.filename, len(result.tiles), len(result.melds),
             result.win_tile["tile"] if result.win_tile else None,
             result.latency_ms, result.input_tokens, result.output_tokens,
             " ".join(t["tile"] for t in result.tiles), result.notes[:200])
    return {
        "tiles": result.tiles,
        "count": len(result.tiles),
        "melds": result.melds,
        "win_tile": result.win_tile,
        "notes": result.notes,
        "model": result.model,
        "latency_ms": result.latency_ms,
        "prep_ms": 0,
        "usage": _usage(result.input_tokens, result.output_tokens),
    }


@app.post("/v1/locate")
async def locate(image: UploadFile = File(...), x_api_key: str | None = Header(default=None)) -> dict:
    jpeg = await _accept(image, x_api_key)
    c: GeminiCall = await _call(recognizer.locate, jpeg)
    d = c.data
    log.info("locate %s -> hands=%s face_up=%s rivers=%d dead_wall=%s in %d ms (tokens %d+%d) notes=%r",
             image.filename, [h["side"] for h in d["hands"]], d["face_up_sides"], len(d["rivers"]),
             d["dead_wall"] is not None, c.latency_ms, c.input_tokens, c.output_tokens, d["notes"][:200])
    return {**d, **_timing(c)}


@app.post("/v1/table")
async def table(image: UploadFile = File(...), x_api_key: str | None = Header(default=None)) -> dict:
    jpeg = await _accept(image, x_api_key)
    c: GeminiCall = await _call(recognizer.read_table, jpeg)
    d = c.data
    log.info("table %s -> dora=%s ura=%s riichi=%s last=%s in %d ms (tokens %d+%d) notes=%r",
             image.filename, " ".join(t["tile"] for t in d["dora_indicators"]),
             " ".join(t["tile"] for t in d["ura_dora_indicators"]),
             [s for s, v in d["riichi"].items() if v], d["last_discards"],
             c.latency_ms, c.input_tokens, c.output_tokens, d["notes"][:200])
    return {**d, **_timing(c)}


async def _observe(kind: str, image: UploadFile, x_api_key: str | None, melds: int = 0,
                   hand_frac: float | None = None) -> dict:
    # 이미지 해상도를 ULTRA_HIGH 로 읽는 판독은 원본에 가깝게 받는다(1568 로 줄이면 올린 효과가 줄어든다).
    jpeg = await _accept(image, x_api_key, max_side=3072 if kind in ULTRA_HIGH_KINDS else 1568)
    opts: dict = {"melds": melds} if melds else {}  # 손패 전용에서 앱이 이미 읽은 울기 수(있을 때만)
    if hand_frac is not None and SEAT_SPLIT:
        opts["hand_frac"] = hand_frac  # 자리 판독에서 앱이 보낸 격자 손패 칸 폭 비율(있을 때만)
    shadow = _shadow("seat", image.filename, lambda r: r.read_seat(jpeg, hand_frac)) if kind == "seat" else None
    c: GeminiCall = await _call(lambda j: recognizer.observe(j, kind, ultra_high=kind in ULTRA_HIGH_KINDS, **opts), jpeg)
    log.info("observe/%s%s %s -> %s in %d ms (prep %d) (tokens %d+%d)", kind,
             f"[{c.data['method']}]" if "method" in c.data else "", image.filename,
             str({k: v for k, v in c.data.items() if k not in ("notes", "method")})[:300],
             c.latency_ms, c.prep_ms, c.input_tokens, c.output_tokens)
    return {**c.data, **_timing(c), **_shadow_result(shadow)}


@app.post("/v2/hand")
async def observe_hand(image: UploadFile = File(...), x_api_key: str | None = Header(default=None)) -> dict:
    """화료자 손패 크롭(그 자리 사람 방향으로 세운 것) → 깐 손패·떨어진 한 장·울기 묶음."""
    return await _observe("hand", image, x_api_key)


@app.post("/v2/river")
async def observe_river(image: UploadFile = File(...), x_api_key: str | None = Header(default=None)) -> dict:
    """강 크롭 하나(그 자리 사람 방향으로 세운 것) → 버린 순서대로 패·가로 여부, 리치봉."""
    return await _observe("river", image, x_api_key)


@app.post("/v2/meld")
async def observe_meld(image: UploadFile = File(...), x_api_key: str | None = Header(default=None)) -> dict:
    """울기 묶음 크롭 하나(그 자리 사람 방향으로 세운 것) → 패·가로 위치·뒤집힌 위치."""
    return await _observe("meld", image, x_api_key)


@app.post("/v2/center")
async def observe_center(image: UploadFile = File(...), x_api_key: str | None = Header(default=None)) -> dict:
    """가운데 또는 왕패 크롭 → 앞면 표시패 전부, 자리별 리치봉."""
    return await _observe("center", image, x_api_key)


@app.post("/v2/seatwide")
async def observe_seat_wide(image: UploadFile = File(...), x_api_key: str | None = Header(default=None)) -> dict:
    """화료자 쪽 테이블 절반(그 자리 방향으로 세운 것) → 손패 줄, 낱장(lone = 펠트 위 외톨이), 모서리 울기. 앱이 /v2/seat 로
    답을 못 정한 장면에서만 부른다. row 가 비면 틀을 못 잡은 것(method "none")."""
    jpeg = await _accept(image, x_api_key, max_side=4080)
    c: GeminiCall = await _call(recognizer.observe_seat_wide, jpeg)
    log.info("observe/seatwide[%s] %s -> %s in %d ms (prep %d) (tokens %d+%d)", c.data["method"], image.filename,
             str({k: c.data[k] for k in ("row", "singles", "melds")})[:300], c.latency_ms, c.prep_ms, c.input_tokens, c.output_tokens)
    return {**c.data, **_timing(c)}


@app.post("/v2/corner")
async def observe_corner(image: UploadFile = File(...), x_api_key: str | None = Header(default=None)) -> dict:
    """미리 그은 격자의 모서리 칸(그 자리 방향으로 세운 것) → 울기 묶음 전부, 묶음 아닌 앞면 패."""
    return await _observe("corner", image, x_api_key)


@app.post("/v2/last")
async def observe_last(image: UploadFile = File(...), x_api_key: str | None = Header(default=None)) -> dict:
    """가운데 칸의 한 자리 쪽(그 자리 방향으로 세운 것) → 그 자리 강의 마지막 패 한 장."""
    return await _observe("last", image, x_api_key)


@app.post("/v2/last3")
async def observe_last_multi(images: list[UploadFile] = File(...),
                             x_api_key: str | None = Header(default=None)) -> dict:
    """가운데 칸을 자리마다 세운 크롭 여러 장(보통 화료자 빼고 3장, 최대 4장) → 사진 순서대로 강의 마지막 패. 한 번의 Gemini 호출.
    강 틀은 YOLO11 검출로 잡아 마지막 패만 잘라 읽고(method "frame", rows·sideways 도 줌), 못 잡으면 통째로 읽는다(method "whole").
    요청 제한은 요청당 1(사진 수만큼 깎지 않는다)."""
    if not 1 <= len(images) <= LAST_MULTI_MAX:
        raise HTTPException(status_code=400, detail=f"images must be 1..{LAST_MULTI_MAX}")
    _gate(x_api_key)
    jpegs = [await _read_image(im) for im in images]
    shadow = _shadow("last3", [im.filename for im in images], lambda r: r.read_rivers(jpegs))
    c: GeminiCall = await _call(recognizer.observe_last_multi, jpegs)
    log.info("observe/last3[%s] %s -> %s in %d ms (prep %d) (tokens %d+%d)", c.data.get("method"),
             [im.filename for im in images],
             [r["last_tile"]["tile"] if r["last_tile"] else None for r in c.data["rivers"]],
             c.latency_ms, c.prep_ms, c.input_tokens, c.output_tokens)
    return {**c.data, **_timing(c), **_shadow_result(shadow)}


@app.post("/v2/sticks")
async def observe_sticks(image: UploadFile = File(...), x_api_key: str | None = Header(default=None)) -> dict:
    """자동탁 가운데 기기 크롭 → 자리별 리치봉."""
    return await _observe("sticks", image, x_api_key)


@app.post("/v2/dora")
async def observe_dora(image: UploadFile = File(...), x_api_key: str | None = Header(default=None)) -> dict:
    """격자 가운데 칸 → 강 밖에 따로 놓인 앞면 패(도라 표시패)."""
    return await _observe("dora", image, x_api_key)


@app.post("/v2/wall")
async def observe_wall(image: UploadFile = File(...), x_api_key: str | None = Header(default=None)) -> dict:
    """판 시작 때 테이블 전체(줄인 것) → 왕패(도라 산) 상자 {found, box, side, notes}. 앱이 그 판 동안 들고 있다."""
    return await _observe("wall", image, x_api_key)


@app.post("/v2/setup")
async def observe_setup(image: UploadFile = File(...), x_api_key: str | None = Header(default=None)) -> dict:
    """처음 설정 때 테이블 전체(줄인 것) → 네 자리 손패·울기 틀과 가운데 기기 틀. 앱이 격자 선·리치봉 상자를 정한다."""
    return await _observe("setup", image, x_api_key)


@app.post("/v2/walldora")
async def observe_walldora(image: UploadFile = File(...), x_api_key: str | None = Header(default=None)) -> dict:
    """왕패 상자 크롭(그 패산 앞 사람 쪽으로 세운 것) → 패산 위·옆 앞면 패(도라·깡도라 표시패)."""
    return await _observe("walldora", image, x_api_key)


def _frame_param(frame: str | None):
    """요청 frame=(탁자 기준점 JSON, app/table_frame.TableFrame.to_json) → 기준점. WALL_FRAME 이 꺼져 있으면 받아도 쓰지 않는다."""
    from . import table_locate as tl

    try:
        return tl.parse_frame(frame)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=f"frame: {e}") from None


def _grid_src(v: str | None) -> str | None:
    """요청 grid_src=(WALL_FRAME=hybrid 의 격자 출처, 8b-3c): saved|manual|felt|none|default. 없으면 None, 틀리면 422."""
    from . import table_locate as tl

    if v is None or v == "":
        return None
    v = v.strip().lower()
    if v not in tl.GRID_SRCS:
        raise HTTPException(status_code=422, detail="grid_src=" + "|".join(tl.GRID_SRCS))
    return v


@app.post("/v2/localdora")
async def observe_local_dora(image: UploadFile = File(...), x_api_key: str | None = Header(default=None),
                             frame: str | None = Query(None),
                             x1: int | None = Query(None, ge=1, le=999), x2: int | None = Query(None, ge=1, le=999),
                             y1: int | None = Query(None, ge=1, le=999), y2: int | None = Query(None, ge=1, le=999),
                             grid_src: str | None = Query(None)) -> dict:
    """테이블 전체 사진 → 패산에 뒤집어 둔 표시패(자체 모델, Gemini 없음). 찾지 못하면 indicators 가 빈다.
    WALL_FRAME(실험, 개선 계획 8b)이면 탁자 기준점(frame= 또는 사진에서)으로 후보를 표시패 칸에 든 것만, 짝에 zone.
    WALL_FRAME=hybrid(8b-3c)는 격자 출처 grid_src(saved|manual|felt → 지금 경로, none|default → rot2, 없으면 지금 경로 — 8b-4a)로 고른다. 격자 x1·x2·y1·y2 는 진단(wall_frame_check)에만 쓴다."""
    grid = None
    if None not in (x1, x2, y1, y2):
        if not (x1 < x2 and y1 < y2):
            raise HTTPException(status_code=422, detail="grid")
        grid = {"x1": x1, "x2": x2, "y1": y1, "y2": y2}
    fr = _frame_param(frame)
    jpeg = await _accept(image, x_api_key, max_side=4080)
    src = _grid_src(grid_src)
    out = await _run(_get_local_reader().read_wall, jpeg, fr, grid, src)
    log.info("localdora %s wall_frame=%s -> %s", image.filename, out.get("wall_frame"), str(out)[:300])
    return out


@app.post("/v2/localseat")
async def observe_local_seat(image: UploadFile = File(...), x_api_key: str | None = Header(default=None),
                             hand_frac: float | None = Query(None, gt=0, lt=1)) -> dict:
    """자리 크롭 → /v2/seat 모양의 답(자체 모델만, Gemini 없음)."""
    jpeg = await _accept(image, x_api_key, max_side=3072)
    return await _run(_get_local_reader().read_seat_app, jpeg, hand_frac)


@app.post("/v2/localroles")
async def observe_local_roles(image: UploadFile = File(...), x_api_key: str | None = Header(default=None),
                              side: str = Query(...), x1: int = Query(..., ge=1, le=999), x2: int = Query(..., ge=1, le=999),
                              y1: int = Query(..., ge=1, le=999), y2: int = Query(..., ge=1, le=999),
                              sticks: str | None = Query(None), mode: str = Query("hybrid"), frame: str | None = Query(None),
                              grid_src: str | None = Query(None)) -> dict:
    """사진 전체 + 격자(1000 분율 x1·x2·y1·y2, 리치봉 상자 sticks=ymin,xmin,ymax,xmax) + 화료자 자리 → 상자 배치 역할 모델로 그 자리의
    손패·울기(/v2/seat 모양, 자체 모델만, Gemini 없음) + 상자별 역할. mode=hybrid(모델이 고른 상자만 규칙 틀에) | model(역할로 바로 묶기).
    WALL_FRAME=axis|rot(실험, 개선 계획 8b)이면 탁자 기준점(frame= JSON 이 오면 그것, 없으면 사진에서)으로 자르고 응답에 frame
    (못 잡으면 frame_error 와 함께 격자로). hybrid(8b-3c)는 grid_src(격자 출처)로 지금 경로·rot2 를 고른다."""
    from . import roles

    if side not in roles.SIDES or mode not in ("hybrid", "model") or not (x1 < x2 and y1 < y2):
        raise HTTPException(status_code=422, detail="side/mode/grid")
    fr = _frame_param(frame)
    src = _grid_src(grid_src)
    grid: dict = {"x1": x1, "x2": x2, "y1": y1, "y2": y2}
    if sticks:
        try:
            grid["sticks"] = [int(v) for v in sticks.split(",")]
            assert len(grid["sticks"]) == 4
        except (ValueError, AssertionError):
            raise HTTPException(status_code=422, detail="sticks=ymin,xmin,ymax,xmax") from None
    jpeg = await _accept(image, x_api_key, max_side=4080)
    out = await _run(roles.read_roles, _get_local_reader(), jpeg, side, grid, mode, None, fr, src)
    _access_note(roles=_roles_summary(out), models=await _models_once())
    log.info("localroles %s %s %s wall_frame=%s -> %s", image.filename, side, mode, out.get("wall_frame"), str({k: v for k, v in out.items() if k != "roles"})[:300])
    return out


@app.post("/v2/locallast3")
async def observe_local_last3(images: list[UploadFile] = File(...), x_api_key: str | None = Header(default=None),
                              sides: str | None = Query(None), frame: str | None = Query(None),
                              x1: int | None = Query(None, ge=1, le=999), x2: int | None = Query(None, ge=1, le=999),
                              y1: int | None = Query(None, ge=1, le=999), y2: int | None = Query(None, ge=1, le=999),
                              grid_src: str | None = Query(None)) -> dict:
    """강 크롭 1~4장 → /v2/last3 모양의 답과 눕힌 패(자체 모델만, Gemini 없음).
    sides=right,top,left(실험, 개선 계획 8b)를 주면 images 는 사진 전체 한 장이고 서버가 그 자리들의 강 끝을 자른다 — WALL_FRAME 이면
    탁자 기준점(frame= 또는 사진에서)으로, 아니면(또는 못 잡으면) 격자 x1·x2·y1·y2 로 앱 lastZone 과 같게."""
    if not 1 <= len(images) <= 4:
        raise HTTPException(status_code=422, detail="images must be 1~4")
    from . import roles

    side_list = [s for s in (sides or "").split(",") if s]
    if sides is not None and (len(images) != 1 or not 1 <= len(side_list) <= 4 or any(s not in roles.SIDES for s in side_list)):
        raise HTTPException(status_code=422, detail="sides=bottom,right,top,left 중 1~4개 + 사진 전체 한 장")
    grid = None
    if None not in (x1, x2, y1, y2):
        if not (x1 < x2 and y1 < y2):
            raise HTTPException(status_code=422, detail="grid")
        grid = {"x1": x1, "x2": x2, "y1": y1, "y2": y2}
    fr = _frame_param(frame)
    src = _grid_src(grid_src)
    # 요청 제한은 요청당 한 번(사진마다 깎으면 버킷이 빈 뒤 앞 사진만 토큰을 먹고 계속 429, metrics 표 1-84).
    _gate(x_api_key)
    if sides is not None:
        jpeg = await _read_image(images[0], max_side=4080)
        out = await _run(_get_local_reader().read_rivers_full, jpeg, side_list, grid, fr, src)
        log.info("locallast3 %s sides=%s grid_src=%s wall_frame=%s cut=%s", images[0].filename, sides, src, out.get("wall_frame"), out.get("cut"))
        return out
    jpegs = [await _read_image(i, max_side=3072) for i in images]
    out = await _run(_get_local_reader().read_rivers_app, jpegs)
    log.info("locallast3 crops=%d grid_src=%s", len(jpegs), src)  # 8b-4a: 크롭 경로(지금 그대로) 수 세기
    return out


@app.post("/v2/handonly")
async def observe_handonly(image: UploadFile = File(...), x_api_key: str | None = Header(default=None),
                           melds: int = Query(0, ge=0, le=4)) -> dict:
    """판 상태 추적용: 격자 자리의 손패 칸만(울기 모서리는 잘라 낸 것, 그 자리 방향으로 세운 것) → 앞면 여부·손패·따로 놓인 패.
    울기는 앱이 게임 중에 미리 읽어 둔 것을 쓴다(melds 는 늘 빈 배열). /v2/seat 와 같이 SEAT_READS 번 동시에 읽어 `agreement`.
    [melds] 는 그 울기 묶음 수 — 손패 틀(HANDONLY_FRAME)의 장수 검사(손패 + 떨어진 한 장 + 울기×3 = 13·14)에 더한다."""
    return await _observe("handonly", image, x_api_key, melds)


@app.post("/v2/seat")
async def observe_seat(image: UploadFile = File(...), x_api_key: str | None = Header(default=None),
                       hand_frac: float | None = Query(None, gt=0, lt=1)) -> dict:
    """격자 5구역의 한 자리(손패 + 오른쪽 모서리, 그 자리 방향으로 세운 것) → 앞면 여부·손패·울기 전부·따로 놓인 패.
    SEAT_READS 번 동시에 읽어 맞춘 결과와 `agreement`({reads, agree, unanimous, alternatives, requested}).
    [hand_frac] 은 손패 칸(격자 선 사이 변)이 이 크롭에서 차지하는 폭 비율(왼쪽부터) — 손패 틀을 못 잡으면 손패 칸·모서리 칸으로
    나눠 한 번 더 잡는다(SEAT_SPLIT). 없으면 지금처럼."""
    return await _observe("seat", image, x_api_key, hand_frac=hand_frac)


# ---------------------------------------------------------------- 패보 리뷰 해설(app/review.py, 규격: mahjong_calc 설계서 1118 부록 A)


async def _read_review_body(request: Request, cap: int = review.MAX_REQUEST_BYTES) -> bytes:
    """본문을 [cap](기본 해설 review.MAX_REQUEST_BYTES)까지만 읽는다(넘으면 413).
    전역 BodyLimit(사진 4MB 기준)보다 훨씬 작다."""
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > cap:
        raise HTTPException(status_code=413, detail=f"body too large (> {cap} bytes)")
    chunks, total = [], 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > cap:
            raise HTTPException(status_code=413, detail=f"body too large (> {cap} bytes)")
        chunks.append(chunk)
    return b"".join(chunks)


@app.post("/v2/review/explain")
async def review_explain(request: Request, x_api_key: str | None = Header(default=None)) -> dict:
    """패보 리뷰 해설: 앱이 계산한 사실표(JSON, 글뿐) → LLM 해설(총평 + 차례마다 제목 · 본문)을 코드로 검증해서.
    걸린 항목만 한 번 다시 받고, 또 걸리면 그 항목은 source "fallback"(title · text null). 오류: 401 키 · 503 Gemini 키 없음 ·
    413 본문 과다 · 422 규격 밖 · 429 이 라우트의 요청 제한 또는 Gemini 429(Retry-After) · 502 그 밖의 LLM 실패."""
    _check_key(x_api_key)
    if review_generator is None:
        raise HTTPException(status_code=503, detail="review generator not configured")
    body = await _read_review_body(request)
    try:
        req = json.loads(body)
        review.validate_request(req)
    except ValueError as e:  # JSON 깨짐 · UTF-8 아님 · 규격 밖
        raise HTTPException(status_code=422, detail=f"bad review request: {e}") from None
    wait_s = _review_limiter.take()
    if wait_s:
        retry = max(1, math.ceil(wait_s))
        raise HTTPException(status_code=429, detail=f"too many review requests (retry after {retry}s)",
                            headers={"Retry-After": str(retry)})
    model = getattr(review_generator, "model", REVIEW_MODEL)
    async with _sem:
        try:
            out = await _run(review.explain, req, review_generator, model)
        except Exception as e:  # noqa: BLE001
            if rate_limited(e):
                log.warning("review: gemini 429 after retry -> 429 to client")
                raise HTTPException(status_code=429, detail="upstream rate limited (gemini 429)",
                                    headers={"Retry-After": str(UPSTREAM_429_RETRY_S)}) from e
            log.warning("review: llm call failed: %s", type(e).__name__)
            raise HTTPException(status_code=502, detail=f"review failed: {type(e).__name__}") from e
    # 사실표 · 해설 본문은 찍지 않는다(차례 수 · 시도 수 · 토큰 · 대체 수만).
    log.info("review/explain turns=%d attempts=%d fallback=%d summary=%s in %d ms (tokens %d+%d) model=%s prompt=%s",
             len(out["turns"]), out["attempts"], sum(t["source"] == "fallback" for t in out["turns"]),
             out["summary"]["source"], out["elapsed_ms"], out["input_tokens"], out["output_tokens"], model,
             out["prompt_version"])
    return out


# ---------------------------------------------------------------- 패보 리뷰 등급(Mortal-S42, app/mortal_review.py)
# 설계: mahjong_calc/docs/mortal_review_design_1201.md 10절. Gemini 없이 돈다(키 인증 · 요청 제한만 같음).
# 한 판 = 결정 20개 안팎 × ONNX 추론. 2GB 서버를 지키려고 한 번에 한 판(스레드 하나), 기다리는 것까지 MORTAL_QUEUE 개.
MORTAL_RATE_PER_MIN = int(os.environ.get("MORTAL_RATE_PER_MIN", 10))
MORTAL_RATE_BURST = int(os.environ.get("MORTAL_RATE_BURST", 4))
MORTAL_RATE_PER_HOUR = int(os.environ.get("MORTAL_RATE_PER_HOUR", 200))
MORTAL_RATE_PER_DAY = int(os.environ.get("MORTAL_RATE_PER_DAY", 1000))
MORTAL_QUEUE = int(os.environ.get("MORTAL_QUEUE", 2))
MORTAL_BUSY_RETRY_S = 2
_mortal_limiter = RateLimiter(MORTAL_RATE_PER_MIN, MORTAL_RATE_BURST, MORTAL_RATE_PER_HOUR, MORTAL_RATE_PER_DAY)
_mortal_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mortal")
_mortal_pending = 0
_mortal_guard = threading.Lock()


@app.post("/v2/review/mortal")
async def review_mortal(request: Request, x_api_key: str | None = Header(default=None)) -> dict:
    """패보 한 국(tenhou.net/6) + hero 자리 → Mortal-S42 가 hero 결정마다 매긴 Q 값 · 최선의 수 · 등급.
    입력 {"tenhou6": {"log": [한 국]}, "hero": 0~3}. 출력 status ok | dora_unknown | unsupported(+ reason) · decisions · counts.
    오류: 401 키 · 413 본문 과다 · 422 모양 틀림 · 429 요청 제한 또는 앞 요청이 밀림(Retry-After) · 503 Mortal 런타임 없음."""
    global _mortal_pending
    _check_key(x_api_key)
    body = await _read_review_body(request, cap=mortal_review.MAX_REQUEST_BYTES)
    try:
        req = json.loads(body)
        mortal_review.validate_request(req)
    except ValueError as e:  # JSON 깨짐 · UTF-8 아님 · 모양 틀림
        raise HTTPException(status_code=422, detail=f"bad mortal review request: {e}") from None
    wait_s = _mortal_limiter.take()
    if wait_s:
        retry = max(1, math.ceil(wait_s))
        raise HTTPException(status_code=429, detail=f"too many mortal review requests (retry after {retry}s)",
                            headers={"Retry-After": str(retry)})
    with _mortal_guard:
        if _mortal_pending >= MORTAL_QUEUE:
            raise HTTPException(status_code=429, detail="mortal review busy",
                                headers={"Retry-After": str(MORTAL_BUSY_RETRY_S)})
        _mortal_pending += 1
    try:
        out = await asyncio.get_running_loop().run_in_executor(_mortal_pool, mortal_review.review, req)
    except ImportError as e:
        log.error("mortal: runtime not available: %s", e)
        raise HTTPException(status_code=503, detail="mortal runtime not available") from None
    except Exception as e:  # noqa: BLE001
        log.exception("mortal review failed")
        raise HTTPException(status_code=500, detail=f"mortal review failed: {type(e).__name__}") from e
    finally:
        with _mortal_guard:
            _mortal_pending -= 1
    # 패보 본문은 찍지 않는다(상태 · 결정 수 · 등급 수 · 시간만).
    log.info("review/mortal status=%s decisions=%d counts=%s in %d ms timing=%s rss_mb=%s reason=%s", out["status"],
             len(out["decisions"]), {k: v for k, v in out["counts"].items() if v}, out["elapsed_ms"],
             out.get("timing"), rss_mb(), out["reason"])
    return out


# POST /v2/review/ask(복기 에이전트 질문)는 11-24 사용자 결정으로 운영에서 뗐다(앱 질문 창도 접음).
# app/review_agent.py · tests/test_review_agent.py 는 남겨 둔다 — 다시 붙이려면 커밋 9fe2d5e 의 review_ask 라우트를 되살린다.
