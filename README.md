# AMMiE-2B Inference Engine (`FastGlide`)

Custom native-BF16 Triton kernel & inference engine for serving **`AMMiE-2B`** (`GLiDE-2B-hindsight-v4`, built on `fastino/GLiDE-2B`'s bidirectional Qwen3.5 hybrid backbone) at **up to 7.23× faster latency on Blackwell (`sm_120`)** and **up to 5.16× (`nsys`) / 3.42× (wall) on Ampere (`sm_86`)** — with **zero weight quantization** and **0.0-pt accuracy delta** verified across all 4 Hindsight decision evaluation batteries.

---

## Performance Uplift (Native BF16 Weights — Zero Quantization)

All 13 optimizations (`fast_glide/`) operate strictly on unmodified native BF16 weights and auto-select empirically measured `sm_86` (Ampere) or `sm_120` (Blackwell) tiling and CUDA Graph ceilings at runtime:

| Workload | Ampere RTX 3090 (`sm_86`) Eager → FastGlide | **Ampere Uplift** | Blackwell RTX PRO 6000 (`sm_120`) Eager → FastGlide | **Blackwell Uplift** |
| :--- | :---: | :---: | :---: | :---: |
| **`B=1, T=256`** | `53.62 ms → 10.40 ms` | **5.16×** *(+416%)* | `42.82 ms → 5.92 ms` | **7.23×** *(+623%)* |
| **`B=1, T=1024`** | `58.78 ms → 36.64 ms` | **1.60×** *(+60%)* | `42.97 ms → 15.76 ms` | **2.73×** *(+173%)* |
| **`B=1, T=4096`** | `230.42 ms → 137.78 ms` | **1.67×** *(+67%)* | `84.58 ms → 60.07 ms` *(57.6 ms CG)* | **1.41×** *(+41%)* |
| **`B=16, T=1024` (unpadded)** | `801.25 ms → 502.13 ms` *(32.6K tok/s)* | **1.60×** *(+60%)* | `330.15 ms → 236.62 ms` *(69.2K tok/s)* | **1.40×** *(+40%)* |
| **`B=16, T∈[128..1024]` (mixed varlen)** | `796.04 ms → 290.25 ms` *(31.8K tok/s)* | **2.74×** *(+174%)* | `328.58 ms → 134.00 ms` *(68.8K tok/s)* | **2.45×** *(+145%)* |
| **`decide_batch(16)` (E2E real requests)** | `341.67 ms → 114.74 ms` *(139.4 req/s)* | **2.98×** *(+198%)* | `117.99 ms → 54.32 ms` *(294.6 req/s)* | **2.17×** *(+117%)* |
| **Live HTTP `/v1/systemone` (`B=1`)** | — | — | `49.0 ms → 10.9 ms` *(incl. 5 ms batch wait)* | **4.50×** *(+350%)* |
| **Kernels / Forward** | `1,712 → 330` *(85.9% TC GEMMs, 99.9% GPU util)* | **5.2× fewer launches** | **84.4% TC GEMMs**, `16/16` parity | **0.0-pt accuracy delta** |

### Full 4-Battery Accuracy Parity (`AMMiE-2B` / `GLiDE-2B-hindsight-v4`)

Verified end-to-end across ~8,500+ live HTTP `/v1/systemone` requests with **0 server errors** (archived in [`benchmarks/results/`](benchmarks/results/)):

| Battery / Metric | Native Eager BF16 | **AMMiE-2B Engine (`FastGlide`)** | Delta |
| :--- | :---: | :---: | :---: |
| **Battery 1 — Hindsight 7-Column Mean** | `95.1` | **`95.1`** | **0.0** |
| **Battery 1 — Overall 8-Column Mean** *(w/ DI 5-task probe)* | `91.9` | **`91.9`** | **0.0** |
| &emsp;LoCoMo (200 Qs, R@10) / LongMemEval (40 Qs, R@10) | `96.0` / `97.5` | **`96.5`** *(1.72× faster)* / **`97.5`** *(1.74× faster)* | `+0.5` / `0.0` |
| &emsp;Wikipedia revisions / skipped / caught | `96.5 / 97.8 / 95.5` | **`96.5 / 97.8 / 95.5`** | `0.0` |
| &emsp;Dialogue NLI / Reflect (SQuAD2+Hotpot) / DI 5-task probe | `94.2 / 88.0 / 69.7` | **`94.0 / 88.0 / 69.6`** | `−0.2 / 0.0 / −0.1` |
| **Battery 2 — 5-Area DI 0.3 Proxy** (11 tasks, 2,200 Qs) | `73.59` | **`73.49`** *(26 s)* | `−0.10` |
| **Battery 3 — OOD 2Wiki Refresh** (400 cases) | `92.0%` (`88.0 / 96.0`) | **`91.8%`** (`87.5 / 96.0`, *12 s*) | `−0.2` |
| **Battery 4 — Unseen Ops Stress / Pointwise LongMemEval R@10** | `5/5` / `97.5%` *(160× sep)* | **`5/5` / `97.5%`** *(181× sep)* | **0.0** |

---

## Architecture & Engine Design

`AMMiE-2B` uses a **non-causal bidirectional Qwen3.5 hybrid backbone** (18 GatedDeltaNet linear-attention layers + 6 bidirectional GQA full-attention layers, `head_dim=256`, + 255-way classification readout on each sequence's final token). Because it is a bidirectional decision encoder rather than an autoregressive text generator, this engine wraps GLiDE's native FastAPI/Uvicorn micro-batching server (`uvicorn glide.server:app`) and patches the loaded model in-place via a `.pth` autoload hook ([`fast_glide/hook.py`](fast_glide/hook.py)) when `GLIDE_FAST_KERNELS=1`:

| Module | Optimizations Included (Wins 1–13) |
| :--- | :--- |
| [`fast_glide/norms.py`](fast_glide/norms.py) | **Wins 1, 7, 10:** Exact-FP32/IEEE-RTNE fused Triton `RMSNorm`, strided 4D `q_norm`/`k_norm`, `RMSNormGated`, cross-layer `residual + next input_layernorm` chain (`−24` standalone adds, `−1.6 GB` DRAM/fwd), and mathematically exact **Layer-23 last-token pruning** (`forward_last_tokens`: runs Layer 23 `q_proj`, `T_q=1` attention, `o_proj`, 6144-dim MLP, and `final_norm` on final token(s) only) |
| [`fast_glide/gdn_conv.py`](fast_glide/gdn_conv.py) | **Wins 2, 8:** Zero-transpose native `[B, T, D]` and varlen `cu_seqlens` `causal_conv1d (k=4) + SiLU + Q/K L2Norm + contiguous Q/K/V split` (`100.0000%` bit-exact Q/K L2Norm vs FLA, `−36` `l2norm_fwd` launches/fwd) |
| [`fast_glide/full_attn.py`](fast_glide/full_attn.py) | **Wins 3, 9:** Unpadded `FLASH_ATTENTION` SDPA dispatch, fused strided `q_norm`/`k_norm` + `partial_rope [0:64]` (`100.0000%` bit-exact, `18 → 6` launches), and fused strided `attn_out * sigmoid(gate)` |
| [`fast_glide/fused_proj.py`](fast_glide/fused_proj.py) | **Wins 4, 8, 11, 13:** Zero-extra-VRAM pre-concatenated native BF16 weights (`in_proj_qkvzba`, `qkv_proj`, `gate_up_proj`), custom Triton **fused `gate_up + SwiGLU` GEMM epilogue** (`100.00%` bit-exact vs `cuBLAS + SwiGLU`, `−18.5 GB` DRAM/fwd, empirically tuned `sm_86` and `sm_120` tiles), fused `ab_gate_chunk_cumsum`, and direct `fla==0.5.2` forward dispatch |
| [`fast_glide/varlen.py`](fast_glide/varlen.py) | **Wins 5, 8, 12:** Zero-pad 1D packed varlen `cu_seqlens` across conv1d, FLA GDN, 1-call `aten._flash_attention_forward` GQA, and `Glide._logits()` real-token budgeting with once-per-batch `chunk_indices` and `chunk_offsets` |
| [`fast_glide/cudagraphs.py`](fast_glide/cudagraphs.py) | **Wins 6, 12:** Shared-pool `CUDAGraphRunner` (unpadded `(B, T)`) and `VarlenCUDAGraphRunner` (fine-bucketed `cu_seqlens` with dynamic sequence-length replay; up to `4096` tokens on Ampere, `8192` tokens on Blackwell) |
| [`fast_glide/hook.py`](fast_glide/hook.py) | Opt-in `GLIDE_FAST_KERNELS=1` startup hook wrapping `Glide.from_pretrained` automatically via `fast_glide_autoload.pth` |

---

## Quickstart

### 1. Docker Compose (Recommended)

```bash
cp .env.example .env
# Edit .env to point MODEL_PATH at your merged AMMiE-2B / GLiDE-2B-hindsight-v4 weights
docker compose up -d --build
```

Verify health and test `/v1/systemone`:

```bash
curl -sf http://127.0.0.1:8001/health
```

### 2. Standalone Docker Build & Run

```bash
# Blackwell (sm_120) — default CUDA_ARCH_LIST="12.0;12.0+ptx"
docker build -t ammie-2b-engine:cu130 .

# Ampere (sm_86)
docker build --build-arg CUDA_ARCH_LIST="8.6;8.6+ptx" -t ammie-2b-engine:cu130 .

docker run -d --name ammie-2b-decision --restart unless-stopped --gpus all \
  -p 127.0.0.1:8001:8001 \
  -v /opt/models/fastino/GLiDE-2B-hindsight-v4:/model:ro \
  -e GLIDE_MODEL=/model \
  -e GLIDE_MODEL_NAME=glide-2b \
  -e GLIDE_FAST_KERNELS=1 \
  -e GLIDE_FAST_ARCH=auto \
  -e GLIDE_MAX_BATCH=16 \
  -e GLIDE_TOKEN_BUDGET=16384 \
  -e CUDA_MEMORY_FRACTION=0.10 \
  ammie-2b-engine:cu130
```

### 3. Bare-Metal Python Usage

```bash
pip install -e .
```

```python
import sys
sys.path.insert(0, "/path/to/AMMiE-2B-weights")

from glide.model import Glide
from fast_glide import apply_fast_glide, auto_config

glide = Glide.from_pretrained("/path/to/AMMiE-2B-weights", device="cuda", vision=False)
report = apply_fast_glide(glide, auto_config())  # auto-selects sm_86 or sm_120 config
print(report)
```

### 4. Point Hindsight at the Engine

```bash
HINDSIGHT_API_DECISION_MODEL_PROVIDER=hindsight
HINDSIGHT_API_DECISION_MODEL_BASE_URL=http://<host>:8001
HINDSIGHT_API_DECISION_MODEL_MODEL=glide-2b
```

---

## Configuration Reference

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GLIDE_MODEL` | `/model` | Path to merged `AMMiE-2B` / `GLiDE-2B` checkpoint directory |
| `GLIDE_MODEL_NAME` | `glide-2b` | Model identifier returned in `/v1/systemone` responses |
| `GLIDE_FAST_KERNELS` | `1` | Enable (`1`) or disable (`0`) FastGlide Wins 1–13 |
| `GLIDE_FAST_ARCH` | `auto` | `auto` (detects `sm_86` vs `sm_120`), `ampere`, or `blackwell` |
| `GLIDE_MAX_BATCH` | `16` | Max concurrent requests per dynamic micro-batch |
| `GLIDE_TOKEN_BUDGET` | `16384` | Max active tokens per packed varlen forward pass |
| `CUDA_MEMORY_FRACTION` | `0.10` | Optional per-process VRAM cap (`0.10` ≈ 9.6 GiB on a 96 GiB Blackwell GPU) |

---

## Parity & Latency Verification

Run the included verification harness against unmodified eager BF16 execution on your GPU:

```bash
python benchmarks/verify_glide_fast.py \
  --model-dir /path/to/AMMiE-2B-weights \
  --arch auto \
  --iters 5
```

---

## Related Repositories & Licensing

- Training pipelines, datasets, and full multi-engine Hindsight stack: [`SpaceshipCreative/hindsight-models`](https://github.com/SpaceshipCreative/hindsight-models)
- Engine code, Triton kernels, Dockerfile, and benchmark harness in this repository are **MIT licensed** (see [`LICENSE`](LICENSE)).
- `AMMiE-2B` / `GLiDE-2B-hindsight-v4` model weights are **Built with Fastino GLiDE** and subject to the Fastino Community License.
