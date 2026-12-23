# Qwen3.6-27B NVFP4 on RTX 5090 with vLLM

Run [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) on a single **NVIDIA RTX 5090** (32 GB) using [vLLM](https://github.com/vllm-project/vllm) with **NVFP4 quantization**.

Default model: [lyf/Qwen3.6-27B-Uncensored-HauhauCS-Aggressive-NVFP4](https://huggingface.co/lyf/Qwen3.6-27B-Uncensored-HauhauCS-Aggressive-NVFP4) — a HauhauCS-derived text backbone quantized to NVFP4, with preserved MTP/vision tensors. See the model card for lineage and license.

Existing installations using `MODEL_ID=lyf/Qwen3.6-27B-NVFP4` should update `.env` to the public model ID above. This changes the text backbone to the HauhauCS variant. See [issue #1](https://github.com/li-yifei/vllm-qwen3.6-nvfp4-5090/issues/1) for the original download report.

HauhauCS model profile: [lyf/Qwen3.6-27B-Uncensored-HauhauCS-Aggressive-NVFP4](https://huggingface.co/lyf/Qwen3.6-27B-Uncensored-HauhauCS-Aggressive-NVFP4) — text NVFP4 with preserved MTP/vision tensors and an agent-safe `/v1/responses` template.

## Features

- 32K multimodal default with FP8 KV cache; a separate text-only profile uses 128K context
- NVFP4 quantization via Marlin or FlashInfer-Cutlass GEMM backend
- Works out of the box with vLLM v0.17+ — no patches or custom builds needed
- Uses the `vllm/vllm-openai:cu130-nightly` Docker image
- Optional Responses API chat template for caller-controlled Qwen thinking
- Fully parameterized via `.env` — switch models by changing `MODEL_ID`

## GPU Compatibility

> **⚠️ This setup is tested and verified on NVIDIA RTX 5090 only.**

NVFP4 quantization requires Blackwell architecture FP4 tensor core instructions. The `vllm/vllm-openai:cu130-nightly` Docker image ships with PyTorch kernels compiled for **SM 12.0**, which matches the RTX 5090 but may not work on other Blackwell GPUs with different compute capabilities (e.g. DGX Spark GB10 is SM 12.1).

## Quick Start

```bash
# Clone this repo
git clone https://github.com/li-yifei/vllm-qwen3.6-nvfp4-5090.git
cd vllm-qwen3.6-nvfp4-5090

# Create your .env from the template
cp .env.example .env
# Edit .env with your HF token and cache paths
vim .env

# Start the server
docker compose up -d

# Check logs (model loading takes ~5-10 min on first run)
docker compose logs -f
```

The OpenAI-compatible API will be available at `http://localhost:8000`.

### Serve A Local Quantized Checkpoint

If you quantized the model locally and want to serve it from disk instead of the Hub:

```bash
# Save any existing .env first. Set MODEL_DIR and MODEL_ID in the copy.
cp .env.qwen36-local.example .env
docker compose -f docker-compose.yml -f docker-compose.local-model.yml config --quiet
docker compose -f docker-compose.yml -f docker-compose.local-model.yml up -d
```

Set `MODEL_DIR` to the existing parent directory on the host. Compose mounts it read-only at `/models`. For example, if the checkpoint is in `/data/models/my-qwen`, use `MODEL_DIR=/data/models` and `MODEL_ID=/models/my-qwen`. The checkpoint directory should contain `config.json` and the weights.

If you previously used this override, add `MODEL_DIR` to your existing `.env` before starting. Other profiles do not require it.

### Serve The HauhauCS Agent-Safe Profile

This profile matches the validated local setup for `lyf/Qwen3.6-27B-Uncensored-HauhauCS-Aggressive-NVFP4`: Marlin backend, 128K context, FP8 KV cache, one active sequence, and a custom template that keeps `/v1/responses` non-thinking unless the request includes `reasoning`.

```bash
cp .env.hauhaucs .env
docker compose -f docker-compose.hauhaucs.yml up -d
```

This profile mounts a local model directory. Set `LOCAL_MODEL_PATH` to your downloaded HauhauCS snapshot, and set `HF_CACHE` and `VLLM_CACHE` to directories on your machine before starting it. For direct Hub loading, use the Quick Start with `.env.example` and `docker-compose.yml`.

## Configuration

All user-specific settings live in `.env` (see [`.env.example`](.env.example)):

| Variable | Description |
|---|---|
| `HF_TOKEN` | Your [Hugging Face token](https://huggingface.co/settings/tokens) (required for gated models) |
| `HF_CACHE` | Path to your local HF cache directory (e.g. `/home/user/.cache/huggingface`) |
| `VLLM_CACHE` | Path to vLLM AOT compilation cache (e.g. `/home/user/.cache/vllm`) |
| `MODEL_ID` | HuggingFace model ID (default: `lyf/Qwen3.6-27B-Uncensored-HauhauCS-Aggressive-NVFP4`) |

### Key vLLM Parameters

| Parameter | Default | Notes |
|---|---|---|
| `MAX_MODEL_LEN` | `32768` | 32K multimodal context; local text-only HauhauCS profile uses 128K |
| `GPU_MEMORY_UTILIZATION` | `0.92` | Model-card recommendation for RTX 5090 |
| `MAX_NUM_SEQS` | `1` | Max concurrent sequences |
| `MAX_NUM_BATCHED_TOKENS` | `4096` | Per-batch token budget |
| `KV_CACHE_DTYPE` | `fp8` | KV cache precision |
| `NVFP4_BACKEND` | `marlin` | NVFP4 GEMM backend; `flashinfer-cutlass` is the main fallback/tuning alternative |
| `CHAT_TEMPLATE` | `/templates/qwen3.6_responses_reasoning_switch.jinja` | Used by `docker-compose.hauhaucs.yml`; the default compose uses the model template |

### Other Public Models

My [Hugging Face model list](https://huggingface.co/lyf) also includes:

- [Qwen3.6-27B-uncensored-heretic-v2-NVFP4-MTP](https://huggingface.co/lyf/Qwen3.6-27B-uncensored-heretic-v2-NVFP4-MTP)
- [Qwen3.8-27B-Huihui-Abliterated-NVFP4-MTP-VL](https://huggingface.co/lyf/Qwen3.8-27B-Huihui-Abliterated-NVFP4-MTP-VL)

Follow each model card for its runtime requirements, lineage, and deployment settings. The defaults in this repository target the HauhauCS Qwen3.6 model above.

### Marlin Status

`VLLM_NVFP4_GEMM_BACKEND=marlin` is validated on the fixed HauhauCS Qwen3.6 NVFP4 artifact with `vllm/vllm-openai:cu130-nightly`:

- text-only startup and `/v1/responses` generation
- full multimodal startup and image chat generation
- MTP startup with `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`
- text-only 128K startup on port `8018` with `--language-model-only`

If a Qwen3.6 NVFP4 checkpoint fails with an error like `size_n = 96 is not divisible by tile_n_size = 64`, first check whether non-64-aligned linear-attention or visual layers were accidentally quantized or routed into the NVFP4 Marlin kernel. In the fixed HauhauCS artifact, those linear-attention weights remain BF16 and the visual tower remains FP16/BF16, so they do not enter Marlin GEMM.

### Agent-Safe `/v1/responses`

The default Qwen3.6 chat template can make `/v1/responses` open `<think>` even for plain agent calls. This repo includes `templates/qwen3.6_responses_reasoning_switch.jinja` for a publishable no-patch workaround:

- requests without `reasoning` get an empty `<think></think>` prefill and start directly in answer mode
- requests with `reasoning: {"effort": "low"|"medium"|"high"}` open normal Qwen thinking
- do not pass `--reasoning-parser qwen3` with this template if you need caller-visible reasoning text; vLLM will not split hidden reasoning without a separate parser path
- validated loop-stall probe result after the template fix: `12/12` pass, `0/12` loop flags

Example:

```bash
curl http://localhost:8018/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "/models/hauhaucs-nvfp4",
    "input": "Return only: READY",
    "max_output_tokens": 512
  }'
```

## About the Patch (vLLM v0.16 only)

> **vLLM v0.17+ has fixed this issue natively — the patch is no longer needed.** The default `docker-compose.yml` uses v0.17+ and does not include the patch.

The Qwen3.6 Mamba-hybrid architecture has layers that must remain in BF16 even when the rest of the model is NVFP4-quantized. In vLLM v0.16, the HuggingFace-to-vLLM name mapping didn't correctly translate the checkpoint's quantization ignore list for this architecture. The included `fix_linear_attn_nvfp4_exclusion.py` patched vLLM at container startup to:

1. **Exclude BF16 layers** from NVFP4 quantization: `linear_attn` (Mamba), `shared_expert_gate`, `.mlp.gate` (MoE router), and `mtp.*` layers
2. **Handle weight size mismatches** gracefully during loading, re-materializing affected parameters as unquantized tensors

vLLM v0.17 fixed this upstream via [`apply_vllm_mapper`](https://github.com/vllm-project/vllm/issues/28072), which now properly translates the exclude_modules list from HF names to vLLM names.

If you need to use vLLM v0.16, use the legacy configuration:

```bash
docker compose -f docker-compose.v16.yml up -d
```

## Requirements

- **NVIDIA RTX 5090** (32 GB VRAM) — see [GPU Compatibility](#gpu-compatibility)
- A recent NVIDIA driver (tested with 580.x)
- Docker with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- A [Hugging Face token](https://huggingface.co/settings/tokens) with access to gated models

## License

This configuration is provided as-is. The model itself is subject to the [Qwen License](https://huggingface.co/Qwen/Qwen3.6-27B/blob/main/LICENSE).
