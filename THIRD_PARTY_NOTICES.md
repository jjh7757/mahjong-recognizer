# Third-party notices

This server (mahjong-recognizer) is licensed under the GNU Affero General Public License v3.0 (see `LICENSE`).
It is a non-commercial project. The components below are included or used as described.

## Own models — `app/assets/tile-yolo26n.onnx`, `app/assets/tile-obb-r8.onnx`, `app/assets/tile-cls-mnv3s.onnx`, `app/assets/tile-cls-mnv3s-v2.onnx`, `app/assets/tile-cls-alt-v2.onnx`, `app/assets/tile-roles.onnx`, `app/assets/tile-roles-rot.onnx`, `app/assets/tile-roles-v3r15d.onnx`

Used by the local (Gemini-free) reads in `app/local_read.py`, `app/obb.py` and `app/roles.py`. Run with onnxruntime.

- `tile-yolo26n.onnx`: Ultralytics YOLO26n trained by this project on its own table photos. Ultralytics states that models
  trained with Ultralytics YOLO are licensed under AGPL-3.0 by default (https://www.ultralytics.com/license).
- `tile-obb-r8.onnx`: Ultralytics YOLO26n-obb (rotated boxes, tile face and back) trained by this project on its own table
  photos; same AGPL-3.0 note as above. Used for seat reads.
- `tile-roles.onnx`, `tile-roles-rot.onnx`, `tile-roles-v3r15d.onnx` (current default): a small set Transformer trained by this project (synthetic layouts + its own table photos) that labels
  each detected tile box with a role (hand, meld, river, wall, pair, loose).
- `tile-cls-mnv3s.onnx`: torchvision MobileNetV3 Small (ImageNet weights, BSD-3-Clause code) fine-tuned by this project.
- `tile-cls-mnv3s-v2.onnx`, `tile-cls-alt-v2.onnx`: the same architecture, first trained on synthetic table-scene crops made
  from this project's own tile photos, then fine-tuned as above (two seeds; the second one feeds an uncertainty signal).

## Tile detection model — `app/assets/mahjong-yolo11s.onnx`

Used only to find where tiles lie: in a discard-pile (river) crop (`app/river.py`) and in a seat crop, where it
frames the hand row and meld groups (`app/seat.py`). Tile kinds are read by Gemini.
Run with onnxruntime; the Ultralytics library itself is not used by this server.

- Source: nikmomo/Mahjong-YOLO — https://github.com/nikmomo/Mahjong-YOLO (`mahjong-yolos-best.onnx`, unmodified, renamed)
- Model: Ultralytics YOLO11s, trained by the author above (ONNX metadata: Ultralytics 8.3.162, 2025-07-16)
- Ultralytics states that models trained with Ultralytics YOLO are licensed under AGPL-3.0 by default
  (https://www.ultralytics.com/license). This server is distributed under AGPL-3.0 accordingly.

The repository is released under the MIT License:

```
MIT License

Copyright (c) 2024 Shin Zhang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Training data of the model above

- Kaggle dataset "Mahjong hand photos taken with mobile camera" by shinz114514 —
  https://www.kaggle.com/datasets/shinz114514/mahjong-hand-photos-taken-with-mobile-camera
- License: MIT (Kaggle dataset metadata, checked 2026-10-26)

## Reference sheet — `app/assets/ref_sheet_ps.jpg`

Photographed and cut by the author of this project (own tile set). No third-party content.

## Mortal runtime (libriichi) — `third_party/mortal/`

Used by the game-record review route `POST /v2/review/mortal` (`app/mortal_review.py`): libriichi turns a game record
(mjai events) into the model's observation and legal-action mask. Built from source in the Docker image (Rust, pyo3) and
loaded as the Python extension module `libriichi`; only the `.so` is copied into the runtime image.

- Upstream: Equim-chan/Mortal — https://github.com/Equim-chan/Mortal, commit `0cff2b52982be5b1163aa9a62fb01f03ce91e0d2`
- Taken from the Mortal-S42 release (Hugging Face `haor/Mortal-S42`, `runtime/`), which ships the upstream `libriichi`
  source, the workspace `Cargo.toml` / `Cargo.lock` and `mortal/model.py` unmodified. The workspace lists `exe-wrapper`,
  which the release did not include; its two files (`exe-wrapper/Cargo.toml`, `exe-wrapper/src/main.rs`) were taken
  unmodified from the same upstream commit so that `cargo build --locked` works. `exe-wrapper` is not built or used here.
- License: **AGPL-3.0-or-later** (`third_party/mortal/LICENSE`, release notice `third_party/mortal/NOTICE`).
  This server is AGPL-3.0 and its source (including this directory) is public, as §13 requires.

## Mortal-S42 model — `app/assets/mortal-s42.onnx`

- Weights: Mortal-S42 inference checkpoint `S42.8k` (Hugging Face `haor/Mortal-S42`, `weights/s42-inference.pth`,
  sha256 `e5f6955b6f19007fd65315e53291b36994493046bc118b991b959e9dc596d660`), license **Apache-2.0**
  (https://www.apache.org/licenses/LICENSE-2.0; release `NOTICE`, `model-identity.json` `weight_license: apache-2.0`).
- Converted by this project to ONNX (opset 18, batch axis dynamic) with `torch.onnx.export` from the upstream model
  definition `third_party/mortal/mortal/model.py` (`Brain(version=4, conv_channels=192, num_blocks=40)` + `DQN(version=4)`,
  input `obs` (batch, 1012, 34) float32 and `mask` (batch, 46) bool, output `q` (batch, 46)); weights unchanged
  (largest Q difference to PyTorch 6.7e-6 on 371 decisions). File: 43,673,425 bytes,
  sha256 `30381bf21389e2d25d3edf48fed11bf772336ef3daeee67d1bdae7fb9dd30cb4` (checked when the route loads it).
- Run with onnxruntime; PyTorch is not used by this server.

## Python dependencies in the Docker image

Direct dependencies pinned in `requirements.txt` (versions as of 2026-10-30). Each is used unmodified; their own
notices are in the installed packages (`pip show <name>` / `*.dist-info/`). Transitive dependencies (starlette,
pydantic, httpx, anyio, websockets, …) carry their own permissive licenses (MIT / BSD-3-Clause / Apache-2.0).

| Package | Version | License |
| --- | --- | --- |
| fastapi | 0.159.1 | MIT |
| uvicorn | 0.54.0 | BSD-3-Clause |
| python-multipart | 0.0.32 | Apache-2.0 |
| pillow | 13.0.0 | MIT-CMU (HPND) |
| google-genai | 1.75.0 | Apache-2.0 |
| onnxruntime | 1.29.0 | MIT |
| numpy | 2.5.2 | BSD-3-Clause |
| opencv-python-headless | 5.0.0.93 | Apache-2.0 (OpenCV), wheel bundles third-party libraries under their own licenses |

Base image: `python:3.12-slim` (Debian; Python PSF-2.0, Debian packages under their respective licenses).
The Rust toolchain (`rust:1.100.0-slim-trixie`, MIT / Apache-2.0) and the crates in `third_party/mortal/Cargo.lock`
(mostly MIT / Apache-2.0) are used only in the build stage; the runtime image contains the compiled `libriichi` module.

## Source offer (AGPL-3.0 §13)

Anyone interacting with this server over a network can get its source: the health endpoint `GET /` returns
`source` (the repository URL, default https://github.com/jjh7757/mahjong-recognizer, env `SOURCE_URL`) and `license`.
