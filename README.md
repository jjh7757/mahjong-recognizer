# mahjong-recognizer

> 리치마작 탁자 사진에서 패를 읽고, 대국 기록(패보)을 리뷰해 주는 서버입니다. [mahjong_calc](https://github.com/jjh7757/mahjong_calc) 앱의 백엔드입니다.

🔗 [포트폴리오](https://jjh7757.github.io/mahjong-portfolio/) · [앱 저장소](https://github.com/jjh7757/mahjong_calc) · [기록 사이트 저장소](https://github.com/jjh7757/mahjong-records)

---

## 프로젝트 정보

| 항목 | 내용 |
|---|---|
| 형태 | 1인 개인 프로젝트(앱 · 서버 · 기록 사이트 중 서버) |
| 기간 | 2026.10 ~ 2026.11 |
| 운영 | https://mahjong.ai-agent-develop.cloud (EC2 t4g.small) |
| 역할 | 서버는 키 보관 · 전처리 · 요청 제한 · 판독 · 리뷰를 맡고, 점수 계산은 앱이 합니다 |

## 주요 기능

### 손패 · 탁자 사진 판독
- 손패 크롭에서 패 · 울기 · 화료패를, 탁자 중앙 크롭에서 도라 표시패 · 리치 · 마지막 버림패를 읽습니다(Gemini 비전).
- 탁자 전경에서는 손패 · 강 · 왕패 구역의 위치만 찾아 앱이 구역별로 잘라 보내게 합니다.

### 자체 모델 판독(Gemini 없이)
- 검출(YOLO26n · 회전 상자) → 분류(MobileNetV3 Small 37종) → 역할(작은 Transformer) 순서로 자리 · 강 끝 · 표시패를 읽습니다.

### 패보 리뷰 해설
- 앱이 계산한 리뷰 사실표를 받아 Gemini 가 한국어 해설(판 총평 + 차례별 제목 · 본문)을 씁니다.

### 패보 리뷰 등급(Mortal)
- 딥러닝 마작 AI Mortal-S42 가 한 국의 hero 결정마다 Q 값을 내고, 실제 수와 견줘 `best` ~ `blunder` 등급을 매깁니다.

## 기술 스택

| 분류 | 기술 |
|---|---|
| 서버 | Python 3.12, FastAPI, uvicorn |
| 비전 LLM | Google Gemini(`google-genai`, 기본 `gemini-3.8-flash`) |
| 자체 모델 | onnxruntime, YOLO11s · YOLO26n, MobileNetV3 Small, OpenCV |
| 리뷰 AI | Mortal-S42(ONNX), libriichi(Rust · pyo3) |
| 인프라 | Docker(다단계 빌드), GitHub Actions → ECR → SSM → EC2 t4g.small, Caddy |
| 시험 | pytest |

## 아키텍처

```
mahjong_calc 앱 ── 사진 · 사실표 JSON · 패보 JSON (X-Api-Key)
      │
      ▼
Caddy → FastAPI (Docker, EC2 t4g.small)
  ├─ 요청 제한: 토큰 버킷 + 시간 · 하루 상한
  ├─ /v1 · /v2 판독: 틀 잡기(YOLO, onnxruntime) → 조각 → Gemini 비전 → 맞추기
  ├─ /v2/local*: 검출 · 분류 · 역할 모델만(Gemini 없음)
  ├─ /v2/review/explain: Gemini 해설 → 사실표 대조 검증 → 재요청 / 대체 문구
  └─ /v2/review/mortal: libriichi + Mortal-S42 ONNX → 결정별 등급
```

## 기술적 고민

### 탁자 전경 통째 판독의 한계
- 문제: 전경 사진은 버림패 · 벽패가 섞이고 패가 작아 Gemini 가 패를 거의 못 읽었습니다.
- 해결: 전경으로는 구역 위치만 찾고, 앱이 원본에서 구역별로 잘라 보냅니다(패 한 장 100px 이상, 서버는 긴 변 1568px 로 줄임).
- 결과: 손패만 보이게 찍은 실제 사진 3장 전부 정답. 화료자 쪽 절반을 통째로 읽으면 B·C·D 12/12 → 8/12 로 떨어져, 그 경로는 자리 판독이 답을 못 정한 장면에서만 부릅니다.

### LLM 해설이 사실과 어긋나지 않게
- 문제: 해설 글의 패 이름 · 장수 · 샹텐 숫자가 사실표와 다를 수 있습니다.
- 해결: 서버가 글을 사실표와 대조(대괄호 패 · N장 · N종 · N샹텐 · N순 · 금지어 · 길이)하고, 걸린 항목만 위반 목록을 붙여 한 번 더 받습니다.
- 결과: 두 번째도 걸리면 그 항목은 `source: "fallback"` 으로 내려 앱이 정해진 카드 문구만 보여 줍니다.

### 작은 ARM 서버에서 Mortal 돌리기
- 문제: t4g.small(arm64)에서 PyTorch 없이 Mortal 을 돌려야 했습니다.
- 해결: 가중치를 ONNX 로 바꿔 onnxruntime 으로 돌리고, libriichi 는 Docker 다단계 빌드로 런타임과 같은 이미지에서 빌드해 `.so` 하나만 복사합니다. 한 번에 한 판, 대기는 `MORTAL_QUEUE`(기본 2)까지입니다.
- 결과: 이미지에서만 디버그 정보를 꺼 `.so` 23.7MB → 3.7MB(x86). 배포 job 은 push 전에 arm64 이미지 안에서 `--self-check` 를 돌립니다.

## 운영

- 주소: https://mahjong.ai-agent-develop.cloud
- master push → pytest → 이미지 빌드 · 배포(GitHub Actions → ECR → SSM → EC2), 기반 이미지는 digest 로 고정하고 비루트 사용자로 실행합니다.

## 더 알아보기

- API 요약: [`app/main.py`](app/main.py) 머리 주석
- 배포 구성: [jjh7757/TIL — AWS배포환경](https://github.com/jjh7757/TIL/tree/master/AWS배포환경)
- 모델 · 의존성 출처와 라이선스: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
- 프로젝트 전체 소개: [포트폴리오](https://jjh7757.github.io/mahjong-portfolio/)

---

이 서버는 GNU AGPL-3.0(`LICENSE`)입니다. Mortal 런타임 libriichi(AGPL-3.0-or-later, `third_party/mortal/`) · Mortal-S42 가중치(Apache-2.0) · YOLO11s 모델(nikmomo/Mahjong-YOLO, MIT)을 쓰며, 소스 위치는 `/` 응답의 `source` 로 알립니다(AGPL §13).
