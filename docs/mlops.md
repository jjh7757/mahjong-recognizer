# MLOps — 모델 등록부 · 평가 게이트 · 실험 추적

이 서버가 쓰는 ONNX 모델을 어떻게 만들고, 기록하고, 검사해서, 운영에 올리고, 되돌리는지 한 장으로 정리한다.

## 흐름

```
 학습(비공개 실험 저장소)
   │  학습 스크립트 → ONNX
   ▼
 MLflow 기록·등록(비공개 실험 저장소의 추적 저장소)
   │  실험 "tile-models": run 하나 = 모델 파일 하나(params: 학습 스크립트·데이터·커밋, tags: sha256·상태·표 번호, metrics)
   │  Model Registry: tile-det · tile-obb · tile-cls · tile-cls-alt · tile-roles · river-yolo11s · mortal-s42
   │  운영 버전에 alias "production"
   ▼
 python scripts/models.py push          ← ONNX 를 S3 s3://mahjong-mlops-403187831140/models/<이름>/<sha256 앞 12자>.onnx 로
   ▼
 models/registry.json 갱신               ← 새 항목(sha256·bytes·s3_key·provenance·mlflow), 바꿀 모델의 status: active / 옛 것 rollback
   ▼
 PR(master 대상)
   │  test 잡:  OIDC(mahjong-mlops-ci) → scripts/models.py fetch → pytest
   │  eval 잡:  OIDC → fetch → S3 evalsets/v1/ 받기 → python -m eval.gate … --baseline eval/baseline.json
   │            → 보고서(eval-report.json)는 Actions 산출물, 요약 표는 실행 Summary
   ▼
 master 병합(push)
   │  deploy 잡(needs: test, eval): fetch(MLOps 역할) → 지금 배포 역할로 ECR 빌드·푸시 → SSM 배포
   ▼
 운영 확인: GET / 의 git_sha 가 이 커밋인지, 코드의 라우트가 운영에 다 있는지(deploy 잡 마지막 단계)
```

- ONNX 는 git 에 넣지 않는다(`.gitignore` 의 `app/assets/*.onnx`). **등록부의 sha256 이 기준**이고, `fetch` 는 받은 파일의 sha256 이
  다르면 실패한다. 로컬에서 파일이 맞는지는 `python scripts/models.py verify [--all]`.
- 코드가 여는 경로는 그대로다(`app/local_read.py`·`app/roles.py`·`app/river.py`·`app/mortal_review.py` 의 기본 경로 = `app/assets/<file>`).
  등록부의 `env` 는 그 기본값을 바꿔 끼우는 환경 변수다(`LOCAL_DET_MODEL`·`LOCAL_SEAT_MODEL`·`LOCAL_CLS_MODEL`·`LOCAL_ALT_CLS_MODEL`·`LOCAL_ROLE_MODEL`).
  강 틀(YOLO11s)·Mortal 은 코드 상수라 env 가 없다(Mortal 은 코드의 `ONNX_SHA256` 도 같이 고쳐야 한다).

## 모델 등록부 `models/registry.json`

| 칸 | 뜻 |
| --- | --- |
| `name` · `file` | 등록부 이름(파일 이름) · 저장소 안 경로 |
| `sha256` · `bytes` | 파일 지문 · 크기(검사 기준) |
| `status` | `active` = 운영 기본값 / `rollback` = 되돌리기용 옛 버전 |
| `env` | 바꿔 끼우는 환경 변수(없으면 null) |
| `role` | 무엇을 하는 모델인가 |
| `s3_key` | `models/<file stem>/<sha256 앞 12자>.onnx` — 같은 키를 덮어쓰지 않는다 |
| `provenance` | `introduced_commit`(이 파일을 처음 넣은 서버 커밋) · `last_commit` · `train_script`·`export_script`(실험 저장소 경로) · `data` · `metrics_tables`(실험 저장소 측정 표 번호, 모르면 null) |
| `mlflow` | 등록 모델 이름 · 버전 |

한 등록 모델 이름(예: tile-cls) 안에서 `active` 는 하나만 둔다.

## 평가 게이트 `eval/`

```
python -m eval.gate --evalset <manifest.json 이 있는 폴더> --out report.json [--baseline eval/baseline.json] [--write-baseline] [--mlflow] [--md <파일>]
```

- **읽기 경로:** 사진 원본 바이트 → `prepare_image(4080)` → `roles.read_roles(..., "hybrid")`(= `/v2/localroles`), 저장 격자. 판독기는 한 번 만들어 모든 장면에 쓴다.
- **채점(`eval/scoring.py`):** 장면마다 맞음(손패+떼어 둔 패와 울기가 정답과 같음) · 화료형/텐파이 검사 통과 · unsafe(검사는 통과했는데 틀림) ·
  틀린 자동 반영(unsafe 이고 서버 `block` 도 없음) · 패 단위(정답과 겹친 장수 / 정답 장수) · 앱 기준 unsafe(화료패 하나만 빠진 13장 텐파이는 앱이 경고를 붙이므로 뺌) · 판독 오류.
  장면 무게가 있다(세트 정의에 적힘). 시간은 장면당 초의 중앙 / p90 / 최대(판정에는 안 씀).
- **판정(실패 시 종료 코드 1, 이유 출력):** 맞음 ≥ 기준 · unsafe · 틀린 자동 반영 · 앱 기준 unsafe · 앱 기준 틀린 자동 반영 ≤ 기준 ·
  패 단위 ≥ 기준 − 0.02 · 오류 0 · 판독에 쓴 모델 파일이 등록부에 있을 것 · **평가 세트 지문(`set_sha256`)이 기준과 같을 것**(다르면 비교하지 않고 실패).
- **기준 `eval/baseline.json`:** 숫자 요약 · 평가 세트 지문 · 모델 sha256 · 잰 시각만 둔다(정답·장면 이름은 공개 저장소에 두지 않음).
  지금 기준은 운영 모델로 잰 값이며, 운영 모델은 이 평가 세트 사진을 학습에 썼으므로 **게이트는 나빠짐을 막는 장치이지 일반화 성능 평가가 아니다.**
- **`--mlflow`:** `mlflow` 를 import 할 수 있고 `MLFLOW_TRACKING_URI` 가 있을 때만 실험 "eval-gate" 에 기록한다(서버 requirements 에는 넣지 않음). 없으면 조용히 건너뛴다.
- 보고서의 장면별 결과에는 장면 이름과 맞음·지표만 있고 정답·읽은 패는 없다(`--detail` 을 주면 읽은 패도 넣는다 — CI 에서는 쓰지 않음).

## 모델 바꾸기(PR)

1. 실험 저장소에서 학습 → ONNX → MLflow run·버전 등록(실험 저장소 `experiments/mlops/mlflow_backfill.py` 가 등록부를 읽어 run·버전을 만든다).
2. 새 파일을 `app/assets/` 에 두고 `models/registry.json` 에 항목을 더한다(sha256·bytes·s3_key·provenance). 바꿀 모델은 `active`, 옛 것은 `rollback`.
   코드 기본 경로가 파일 이름을 가리키므로 파일 이름이 바뀌면 코드 기본값도 같은 PR 에서 고친다.
3. `python scripts/models.py verify --all` → `python scripts/models.py push`(MLOps 쓰기 권한이 있는 사람이 손으로).
4. 로컬에서 `python -m eval.gate --evalset <평가 세트> --out report.json --baseline eval/baseline.json` 로 먼저 본다.
5. PR → test + eval 통과 → 병합 → 배포 → 운영 git_sha 확인.
6. 모델이 좋아져서 기준을 올릴 때만, 같은 PR 에서 `--write-baseline` 으로 다시 잰 `eval/baseline.json` 을 함께 올린다(잰 그대로, 숫자를 고치지 않는다).

## 되돌리기

- **빠른 길(코드 배포 없이):** 운영 컨테이너의 env 로 옛 파일을 끼운다 — 예: `LOCAL_CLS_MODEL=/srv/app/app/assets/tile-cls-mnv3s-v2.onnx`.
  옛 버전 파일이 이미지에 있어야 하므로, 되돌릴 가능성이 있는 버전은 `fetch --all` 로 받아 이미지에 넣거나(지금 deploy 잡은 active 만 받는다) 아래 길을 쓴다.
- **정식 길:** `models/registry.json` 에서 상태를 바꾼다(되돌릴 버전 `active`, 지금 것 `rollback`) + 코드 기본 경로가 그 파일을 가리키게 →
  PR → 게이트 → 병합·배포. MLflow 의 alias `production` 도 같은 버전으로 옮긴다(`mlflow_backfill.py` 를 다시 돌리면 등록부를 따라 옮긴다).

## 평가 세트를 바꿀 때

- 얼린 세트는 고치지 않는다. 사진·정답·제외 목록이 바뀌면 **새 버전(v2)으로 다시 얼린다**(실험 저장소 `experiments/mlops/freeze_evalset.py`, 폴더 `evalset_v2`).
- 새 세트를 S3 `evalsets/v2/` 에 올리고(`aws s3 sync <폴더>/ s3://mahjong-mlops-403187831140/evalsets/v2/`), 워크플로의 `EVALSET` 을 v2 로,
  같은 PR 에서 운영 모델로 `--write-baseline` 해 `eval/baseline.json` 을 다시 만든다. 다른 세트끼리의 숫자는 비교하지 않는다(게이트가 지문으로 막는다).
- 평가 세트 manifest 에는 정답이 들어 있으므로 이 공개 저장소에는 넣지 않는다.

## AWS(아직 없음 — 만들어야 돌아간다)

- 버킷 `mahjong-mlops-403187831140`(ap-northeast-2): `models/…`(ONNX), `evalsets/v1/…`(manifest.json + images/). 공개 접근 차단.
- 역할 `arn:aws:iam::403187831140:role/mahjong-mlops-ci`: GitHub OIDC(`token.actions.githubusercontent.com`, 이 저장소)만 믿고,
  `s3:GetObject` (`models/*`, `evalsets/*`) · `s3:ListBucket`(`evalsets/` 접두) 만. 쓰기(push·평가 세트 올리기)는 사람 자격 증명으로.
- 포크에서 온 PR 은 OIDC 토큰이 없어 test·eval 잡이 모델을 못 받는다(이 저장소 브랜치에서 PR 을 연다).

## 알려진 것

- 게이트가 채점하는 것은 화료자 자리 판독(`read_roles` — 검출 · 회전 상자 · 분류기 둘 · 역할 모델)뿐이다. 강 끝 틀(`mahjong-yolo11s`),
  강 끝 · 표시패 경로(`/v2/locallast3` · `/v2/localdora`), Mortal 리뷰(`mortal-s42`)는 게이트 밖 — 바꿀 때는 따로 재야 한다.
- `scripts/**` 가 paths-ignore 에 있어 `scripts/models.py` 만 바꾼 push · PR 에는 워크플로가 돌지 않는다(`workflow_dispatch` 로 돌림).
- `.github/workflows/mortal-bench.yml` 도 빌드 전에 같은 OIDC + `scripts/models.py fetch` 로 모델을 받는다.
- 실험 추적 저장소(MLflow sqlite · 산출물)는 실험 저장소 로컬에 있다. 팀·CI 에서 같이 쓰려면 추적 서버를 따로 띄워야 한다(지금은 범위 밖).
