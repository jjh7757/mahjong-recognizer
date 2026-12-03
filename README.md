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
![아키텍처](docs/architecture.png)

파란 테두리는 이 저장소(판독 서버)가 맡는 부분입니다.

### 전체적인 구조/흐름
1. 매장 손님 4명이 대국하는 동안, 탁자 위에 거치한 휴대폰(카메라 헤드)이 탁자를 찍어 같은 와이파이로 옆의 태블릿 앱에 보냅니다.
2. 화료하면 태블릿 앱이 사진을 판독 서버에 보내고, 서버가 읽은 패를 돌려주면 점수는 앱 안의 Dart 엔진이 계산합니다.
3. 판독 서버(FastAPI)는 직접 학습한 모델 셋(YOLO 검출 · MobileNetV3 분류 · Transformer 역할)을 ONNX Runtime 으로 돌립니다. Gemini 는 예비 판독 · 해설용입니다.
4. 복기 화면의 수 평가는 판독 서버의 딥러닝 마작 AI Mortal-S42 가 매깁니다.
5. 반장이 끝나면 앱이 대국 · 정산 · 패보를 기록 서버(FastAPI)에 올려 PostgreSQL 에 쌓고, 손님은 휴대폰으로 기록 사이트(React)에서 순위표 · 패보를 봅니다.
6. 대국 뒤에는 패보 생성 에이전트(LangGraph)가 녹화 영상을 판 단위로 나눠 Claude 에 손패 칸 읽기를 맡기고, 결과를 모아 패보를 만듭니다.
7. 판독 서버와 기록 서버는 Docker 컨테이너로 같은 AWS EC2(t4g.small)에서 돌고, Caddy 가 한 도메인 아래로 나눠 줍니다.
8. master 에 push 하면 GitHub Actions 가 시험 → 이미지 빌드(Amazon ECR) → EC2 배포까지 자동으로 합니다. 모델 학습은 Kaggle GPU 에서 PyTorch 로 했습니다.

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
