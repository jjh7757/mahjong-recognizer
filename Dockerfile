# 기반 이미지는 digest 로 고정(multi-arch 목록 digest, linux/arm64 빌드에 그대로 쓴다). 2026-10-30 python:3.12-slim.
# 올릴 때: docker buildx imagetools inspect python:3.12-slim 의 목록 digest 로 바꾸고 테스트·배포.
ARG PYTHON_IMAGE=python:3.12-slim@sha256:aa943ce411423c7582288f18707ff66eddcbaeb510502d747a72aeb34f30d159
# Rust 툴체인만 가져올 이미지(1.100.0, 2026-11-24 목록 digest). python:3.12-slim 과 같은 Debian trixie 라 glibc 가 맞는다.
# 1.100.0 = 노트북 1단계에서 libriichi 를 빌드한 판. 올릴 때는 위와 같이 imagetools 로 digest 를 바꾸고 테스트.
ARG RUST_IMAGE=rust:1.100.0-slim-trixie@sha256:24516ae4487ab804e3db145c93f7240e58e225587ab9b7c62ea31a218727bf67

# ---------------------------------------------------------------- 1단계: libriichi(Mortal 관측 인코더, Rust + pyo3)
# 런타임과 같은 python 이미지에서 빌드해 파이썬 ABI(cpython-312) · glibc 를 맞춘다. 런타임에는 .so 하나만 복사한다.
FROM ${RUST_IMAGE} AS rust
FROM ${PYTHON_IMAGE} AS mortal-build
COPY --from=rust /usr/local/cargo /usr/local/cargo
COPY --from=rust /usr/local/rustup /usr/local/rustup
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH
# gcc · libc6-dev: 링크와 mimalloc(C) 빌드
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
# AGPL-3.0-or-later 런타임 소스(upstream Mortal 0cff2b5, third_party/mortal/NOTICE)
COPY third_party/mortal/Cargo.toml third_party/mortal/Cargo.lock ./
COPY third_party/mortal/libriichi ./libriichi
COPY third_party/mortal/exe-wrapper ./exe-wrapper
# --lib: 확장 모듈만. libriichi 의 bin(stat · validate_logs)은 리눅스에서 extension-module 로 파이썬 심볼 링크가 안 된다.
# CARGO_PROFILE_RELEASE_DEBUG=0: upstream 프로필의 debug = 1(디버그 정보)을 이미지에서만 끈다(x86 .so 23.7MB → 3.7MB, 동작 같음).
RUN CARGO_PROFILE_RELEASE_DEBUG=0 PYO3_PYTHON=/usr/local/bin/python cargo build --release --locked -p libriichi --lib \
    && mkdir /out \
    && cp target/release/libriichi.so "/out/libriichi$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')" \
    && ls -l /out

# ---------------------------------------------------------------- 2단계: 서버
FROM ${PYTHON_IMAGE}

WORKDIR /srv/app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# wget: 서버 compose 의 healthcheck 가 쓴다. app: 서버를 돌리는 비루트 사용자(쓰는 파일 없음, 업로드 임시 파일은 /tmp).
RUN apt-get update && apt-get install -y --no-install-recommends wget \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --no-create-home --shell /usr/sbin/nologin app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# libriichi 확장 모듈(import libriichi). PyTorch 는 넣지 않는다 — 모델은 app/assets/mortal-s42.onnx 를 onnxruntime 으로.
COPY --from=mortal-build /out/ /usr/local/lib/python3.12/site-packages/

COPY app ./app
# AGPL-3.0(서버) + 제3자 모델·데이터·Python 의존성 출처(app/assets/mahjong-yolo11s.onnx 등) + Mortal 런타임 소스
COPY LICENSE THIRD_PARTY_NOTICES.md ./
COPY third_party/mortal/LICENSE third_party/mortal/NOTICE ./third_party/mortal/

ARG GIT_SHA=unknown
ENV GIT_SHA=$GIT_SHA

USER app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
