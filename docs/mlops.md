# MLOps — 모델 등록부 · 평가 게이트 · 실험 추적 · 운영 감시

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
   ▼
 운영 감시(아래 "운영 감시")
   │  canary 워크플로(매일 03:00 KST · 손으로도): OIDC → S3 evalsets/v1/ → python -m eval.canary → 운영 /v2/localroles 에 차례로
   │            → 게이트와 같은 판정 + 시간 경보, 실패면 잡 실패(GitHub 실패 메일), 보고서는 산출물(90일) · 요약은 Summary
   │  요청 로그: 요청마다 JSON 한 줄(recognizer.access) → scripts/log_summary.py 로 경로별 표
   ▼
 실험 저장소 pull_canary.py → MLflow 실험 "prod-canary"(날마다 run 하나)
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

## 재학습 파이프라인(손으로 시작)

위 "모델 바꾸기" 1 ~ 5 를 실험 저장소의 `experiments/mlops/retrain.py` 가 단계로 잇는다. 첫 대상은 자리 검출기(tile-obb, 캐글 GPU) — 대상별 차이는 그 파일의 어댑터(`TARGETS`)에만 있다.
실행 폴더 `experiments/mlops/retrain_runs/<run_id>/state.json` 이 단계 상태를 갖고, 끝난 단계는 다시 돌리지 않는다.

```
prepare(라벨 검토 표시 --labels-reviewed 필수) → kaggle-push★ → kaggle-pull → log(MLflow 실험 retrain-tile-det)
  → gate(시험 worktree 에 등록부 항목 · 코드 기본 경로 → python -m eval.gate, 실패면 멈춤) → register(MLflow 버전, S3 push★) → pr(git push · gh pr create★)
```

- ★ 는 바깥에 효과가 있는 단계로, `--execute` 를 줄 때만 실제로 부른다(기본은 부를 명령만 보여 줌). 완전 자동 트리거는 두지 않는다 — 새 라벨이 저절로 생기지 않고, 학습 전 라벨 검토 규칙이 있다.
- 커널은 운영 판(r8) 커널을 틀로 데이터셋 id · run_id 만 바꾸고, ultralytics 판을 고정하며, 데이터셋의 이미지 수 · 바이트 · 라벨 지문이 로컬과 다르면 바로 멈춘다(옛 데이터셋 버전으로 학습한 사고 방지).
- **한계:** 게이트는 나빠짐만 막는다. 오프라인 시험에서 채택하지 않았던 9회차 검출기도 46/46 으로 통과했다 — 평가 세트 v1 사진을 운영 모델과 후보가 모두 학습했기 때문이다.
  더 나은지 가르려면 학습에 안 쓴 사진(새 매장 사진, 또는 나눔 모델로 재는 평가)이 따로 있어야 한다.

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

## AWS 자원(2026-12-21 만듦)

- 버킷 `mahjong-mlops-403187831140`(ap-northeast-2): `models/…`(ONNX), `evalsets/v1/…`(manifest.json + images/). 공개 접근 차단.
- 역할 `arn:aws:iam::403187831140:role/mahjong-mlops-ci`: GitHub OIDC(`token.actions.githubusercontent.com`, 이 저장소)만 믿고,
  `s3:GetObject` (`models/*`, `evalsets/*`) · `s3:ListBucket`(`evalsets/` 접두) 만. 쓰기(push·평가 세트 올리기)는 사람 자격 증명으로.
- 포크에서 온 PR 은 OIDC 토큰이 없어 test·eval 잡이 모델을 못 받는다(이 저장소 브랜치에서 PR 을 연다).

## 운영 감시

운영에는 실제 손님 요청이 거의 없다. 그래서 "서버가 나빠졌나" 를 보는 데이터를 **정기 점검(canary)** 이 스스로 만든다.

### 정기 점검 `eval/canary.py` · `.github/workflows/canary.yml`

```
RECOGNIZER_API_KEY=… python -m eval.canary --evalset <manifest.json 이 있는 폴더> --out canary-report.json \
                     [--url https://mahjong.ai-agent-develop.cloud] [--baseline eval/baseline.json] [--md <파일>]
python -m eval.canary --evalset <폴더> --out r.json --url http://127.0.0.1:8000 --allow-no-key   ← 로컬 ALLOW_NO_AUTH=1 서버
```

- **보내는 것:** 게이트와 같은 평가 세트(S3 `evalsets/v1/`)의 사진 원본 바이트를 `POST /v2/localroles` 에 multipart `image` 로.
  쿼리는 앱 `TableReader.rolesQuery` 와 같은 뜻 — `side · x1 · x2 · y1 · y2 · sticks(있으면) · mode=hybrid · grid_src=saved`(저장 격자), 헤더 `x-api-key`.
  서버는 `prepare_image(4080) → read_roles(hybrid)` 를 돌리므로 게이트의 in-process 읽기와 같은 경로다
  (12-21 로컬 서버에서 게이트와 장면별 맞음 · 지표가 40장면 모두 같았다).
- **차례로 하나씩**(동시 요청 없음 — 운영은 t4g.small). 429 는 `Retry-After` 만큼 쉬고 최대 3번 다시, 5xx · 연결 오류는 5초 뒤 한 번 더. 401 이면 멈춘다.
  요청 제한(분당 40 · 몰아서 20)은 장면당 2초 남짓이라 걸리지 않는다.
- **판정:** `eval/gate.verdict` 를 그대로 쓴다(게이트와 같은 규칙 — 맞음 ≥ 기준 · unsafe · 틀린 자동 반영 · 앱 기준 둘 ≤ 기준 · 패 단위 ≥ 기준 − 0.02 ·
  오류 0 · 세트 지문 같음). 더해서 운영 `GET /` 응답이 없거나 장면을 다 못 보냈으면 실패.
- **시간 경보:** 서버 안 판독 시간(응답 `ms.total`) p90 > 기준 p90 × `TIME_FACTOR`(2) 이면 실패. 읽은 응답에 `ms.total` 이 없어도 실패(판정할 수 없는데 통과시키지 않는다).
  - 기준 p90(2.234초)은 게이트가 로컬 in-process 로 잰 값이라 망 몫이 없다. 2배(4.47초)는 큰 느려짐(모델이 무거워짐 · 스레드 설정 잘못 · 서버 메모리 압박 등)만 잡으려는 값이다.
  - 근거: 처음에는 응답 시간(망 · 업로드 포함)으로 판정했는데, 12-22 GitHub 러너 첫 실행에서 응답 p90 이 4.018초로 문턱에 가까웠다. 같은 실행의 서버 안 p90 은 2.206초로
    12-21 이 컴퓨터에서 보낸 두 번(2.131 · 2.186초)과 비슷했다 — 늘어난 것은 서버가 아니라 업로드 몫이라 서버 안 시간으로 바꿨다.
  - 응답 시간(요청 보내기 시작 ~ 응답 다 받음)은 `summary` 에 계속 적지만 판정에는 안 쓴다. `ms.total` 은 업로드 받기 · 사진 준비(`prepare_image`)를 포함하지 않으므로 그 몫만 느려진 것은 경보로 못 잡는다.
- **보고서**(gate 보고서와 같은 꼴): `measured_at`(시작 시각) · `duration_s` · `target` · `server.git_sha`(운영 `GET /`) · `evalset`(버전 · 지문) ·
  `summary`(시간 = 응답 시간) · `server_time_s` · `retries` · `verdict` · 장면별 맞음 · 지표 · 시간 · 상태 코드. **정답 · 읽은 패는 넣지 않는다**(산출물은 공개).
- **종료 코드:** 통과 0 · 실패 1 · 키 없음 78(건너뜀). API 키는 환경 변수 `RECOGNIZER_API_KEY` 에서만 읽고 어디에도 쓰지 않는다.
- **워크플로:** `schedule`(cron `0 18 * * *` = 03:00 KST) + `workflow_dispatch`, `concurrency: canary`(겹치지 않게 기다림), 30분 제한.
  OIDC 로 기존 읽기 역할 `mahjong-mlops-ci` 를 쓴다(신뢰 조건 `repo:jjh7757/mahjong-recognizer:*` 라 schedule · workflow_dispatch 실행도 맞음, 12-21 확인).
  산출물 `canary-report-<KST 날짜-시각>`(90일), 요약 표는 실행 Summary. 판정 실패면 잡 실패 → GitHub 기본 실패 메일.
  schedule 은 이 파일이 **master 에 있어야** 돈다. 공개 저장소에 60일 동안 커밋이 없으면 GitHub 가 schedule 을 멈춘다(Actions 화면에서 다시 켬).

### 비밀값 넣기(사용자가 직접)

```
gh secret set RECOGNIZER_API_KEY -R jjh7757/mahjong-recognizer      ← 붙여 넣기 프롬프트에 운영 키(서버 컨테이너의 RECOGNIZER_API_KEY 와 같은 값)
```

없으면 워크플로는 Summary 에 "비밀값 없음 — gh secret set RECOGNIZER_API_KEY 로 넣을 것" 을 쓰고 **성공**으로 끝낸다(경보 남발 방지).
넣은 뒤 `gh workflow run canary.yml -R jjh7757/mahjong-recognizer` 로 한 번 돌려 본다.

### 요청 로그(`app/main.py` AccessLog)

요청마다 JSON 한 줄을 logger `recognizer.access` 로 남긴다(순수 ASGI 미들웨어 하나, 본문을 읽지 않음). `docker logs` 에는 `<시각> INFO {…}` 꼴로 보인다.

| 칸 | 뜻 |
| --- | --- |
| `ts` · `evt` | UTC 시각 · 늘 `"access"` |
| `method` · `path` · `status` | 쿼리는 넣지 않는다. 413(본문 한도) · 401 · 422 도 적힌다, 처리 중 예외는 500 |
| `ms` | 미들웨어에 들어온 때부터 응답 끝까지(업로드 받기 포함) |
| `git_sha` | 운영 이미지의 `GIT_SHA` |
| `req_bytes` · `resp_bytes` | 요청 Content-Length(없으면 null) · 응답 본문 크기 |
| `roles` | `/v2/localroles` 판독이 끝났을 때만: `framed` · `block`(응답에 있을 때만) · `tiles`(손패 + 떼어 둔 패 장수) · `low_conf`(그중 확신 < 0.7 — 앱 `merge.dart` 의 uncertainBelow) · `melds` · `wall_frame` |
| `models` | `/v2/localroles` 가 여는 모델(det · seat · cls · cls2 · role) 파일 sha256 앞 12자 — 등록부 sha256 과 대조. 처음 한 번만 잰다 |

사진 바이트 · 파일 이름 · 읽은 패 · API 키는 넣지 않는다(`tests/test_access_log.py`). 예전의 `localroles …` 사람용 줄은 그대로 있다.

### 로그 요약 `scripts/log_summary.py`

```
python scripts/log_summary.py server.log [--since 2026-12-21] [--json]
docker logs mahjong-recognizer 2>&1 | python scripts/log_summary.py
```

경로별 요청 수 · 오류(≥ 400) 수와 비율 · `ms` 중앙 / p90 / 최대 · 판독(roles 있는 요청) 수 · block 비율 · 낮은 확신 패가 있는 비율 · git_sha.

운영 로그 가져오기(SSM, 손으로 — 컨테이너 이름은 `deploy-app` 이 정한 것, 다르면 `docker ps` 로 확인):

```
CMD_ID=$(aws ssm send-command --instance-ids i-05ee0665bbba15a52 --document-name AWS-RunShellScript \
  --parameters 'commands=["docker logs --since 24h mahjong-recognizer 2>&1 | grep evt...access | tail -n 100"]' \
  --query Command.CommandId --output text)
aws ssm get-command-invocation --command-id "$CMD_ID" --instance-id i-05ee0665bbba15a52 \
  --query StandardOutputContent --output text > prod-access.log
python scripts/log_summary.py prod-access.log
```

`get-command-invocation` 의 출력은 24,000자에서 잘린다(줄 100개 남짓). 더 길게는 `send-command --output-s3-bucket-name` 으로 S3 에 받아야 하는데,
지금 배포 역할 · 버킷에 그 쓰기 권한을 따로 주지 않았다(필요해지면 만든다).

### MLflow 로 끌어오기(실험 저장소 `experiments/mlops/pull_canary.py`)

```
python -X utf8 experiments/mlops/pull_canary.py                      최근 canary 실행(--limit 30)의 산출물을 gh 로 받아 기록
python -X utf8 experiments/mlops/pull_canary.py --report <json>      로컬 보고서 하나
```

실험 `prod-canary` 에 보고서 하나 = run 하나: start_time = 잰 시각, tags = 운영 git_sha · 평가 세트 지문 · 판정 · gh run id, metrics = summary + 서버 안 시간 + 다시 보낸 횟수,
산출물 = 보고서. 같은 실행은 두 번 넣지 않는다(tag `dedup_key` = `gh:<run id>` 또는 `file:<보고서 sha256>`). 다른 실험(tile-models · eval-gate · history-*)은 건드리지 않는다.

### 한계

- 평가 세트는 운영 모델의 **학습 사진**이다. 그래서 정기 점검은 일반화 성능 감시가 아니라 **"서버가 나빠졌나"(배포 · 설정 · 자원 · 모델 파일이 바뀌었나) 감시**다.
  매장 실사용의 정확도 변화는 못 본다 — 그건 새 매장 사진을 모아 따로 재야 한다.
- 화료자 자리 판독(`/v2/localroles`)만 본다. 강 끝 · 표시패(`/v2/locallast3` · `/v2/localdora`) · Mortal 리뷰 · Gemini 경로는 점검 밖.
- 하루 한 번이라 그 사이의 짧은 장애는 못 잡는다(가용성 감시는 따로 — 지금은 없음).
- 시간 경보는 서버 안 판독 시간만 본다. 망 · 업로드 · 사진 준비가 느려진 것은 `summary` 의 응답 시간을 사람이 봐야 안다.
- 요청 로그는 컨테이너 표준 출력에만 있다(이미지를 다시 띄우면 사라짐). 오래 모으려면 CloudWatch Logs 등으로 보내야 한다(범위 밖).

## 알려진 것

- 게이트가 채점하는 것은 화료자 자리 판독(`read_roles` — 검출 · 회전 상자 · 분류기 둘 · 역할 모델)뿐이다. 강 끝 틀(`mahjong-yolo11s`),
  강 끝 · 표시패 경로(`/v2/locallast3` · `/v2/localdora`), Mortal 리뷰(`mortal-s42`)는 게이트 밖 — 바꿀 때는 따로 재야 한다.
- `scripts/**` 가 paths-ignore 에 있어 `scripts/models.py` 만 바꾼 push · PR 에는 워크플로가 돌지 않는다(`workflow_dispatch` 로 돌림).
- `.github/workflows/mortal-bench.yml` 도 빌드 전에 같은 OIDC + `scripts/models.py fetch` 로 모델을 받는다.
- 실험 추적 저장소(MLflow sqlite · 산출물)는 실험 저장소 로컬에 있다. 팀·CI 에서 같이 쓰려면 추적 서버를 따로 띄워야 한다(지금은 범위 밖).
