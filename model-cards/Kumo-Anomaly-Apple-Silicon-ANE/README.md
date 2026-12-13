---
license: apache-2.0
base_model: nvidia/Kumo-Anomaly
base_model_relation: quantized
pipeline_tag: other
library_name: coreai
language:
  - en
tags:
  - coreai
  - aimodel
  - apple-silicon
  - ane
  - on-device
  - time-series
  - anomaly-detection
  - diffusion
thumbnail: https://huggingface.co/alexpospekhov/Kumo-Anomaly-Apple-Silicon-ANE/resolve/main/assets/showcase-kumo-anomaly-milton-ane.png
---

# Kumo-Anomaly on Apple Silicon (Core AI)

<p align="center">
  <a href="https://github.com/alexpospekhov/kumo-apple-silicon">GitHub Code &amp; Scripts</a> |
  <a href="https://huggingface.co/collections/alexpospekhov/nvidia-kumo-on-apple-neural-engine-6b1e41427e2c851c14d978ee">HF Collection</a> |
  <a href="https://huggingface.co/nvidia/Kumo-Anomaly">Base Model</a> |
  <a href="https://huggingface.co/papers/2610.12754">Paper (arXiv:2610.12754)</a>
</p>

Native Apple Core AI conversion of [nvidia/Kumo-Anomaly](https://huggingface.co/nvidia/Kumo-Anomaly), a 2.44M parameter diff_TSDiffuser time-series anomaly diffusion model over 1x40x100 windows. Runs 100% on the 16-core Apple Neural Engine with 0% GPU usage at 50.13 ms median per denoiser step, executing 2.26x faster than the M3 Max 40-core GPU in FP16 and 2.07x faster than GPU FP32.

<img src="./assets/showcase-kumo-anomaly-milton-ane.png" alt="Live Kumo-Anomaly Core AI FP16 ANE zero-shot diffusion anomaly detection peaking at exact Hurricane Milton minimum pressure on real NOAA Buoy 42036" />

<img class="block dark:hidden" src="./assets/chart-placement-overview-light.svg" alt="12-Model Apple Silicon placement, latency, and FP64 parity overview" />
<img class="hidden dark:block" src="./assets/chart-placement-overview-dark.svg" alt="12-Model Apple Silicon placement, latency, and FP64 parity overview" />

## What changed during porting

1. Pre-gathered float diffusion-step and masking-strategy embeddings outside the compiled graph so the ANE graph contains zero integer lookup ops, avoiding load error AIModelError 1.
2. Preserved exact activation ordering by placing ReLU after norm_after_proj1, matching upstream PyTorch at 115.19 dB SNR (1.60e-6 MAE) in the FP32 GPU bundle.
3. Compiled ahead-of-time via coreai-build 3610.5.4 for Apple Neural Engine FP16 and Metal GPU FP16 and FP32 targets.

## Measured benchmarks on M3 Max

Recorded synchronously on Apple M3 Max (48 GB unified memory, macOS 27.3 RC) across 4,000 output elements and verified against an independent IEEE-754 double-precision FP64 oracle.

| Variant | Size (MB) | Median/step (ms) | FP64 cosine | SNR (dB) |
| --- | ---: | ---: | ---: | ---: |
| Core AI ANE FP16 | 6.02 | 50.13 | 0.999906 | 37.16 |
| Core AI GPU FP16 | 4.83 | 113.27 | 0.999992 | 48.03 |
| Core AI GPU FP32 | 9.44 | 103.98 | 1.000000 | 115.19 |

The ANE variant compiles into 1 fused ANE region with p10 latency 49.86 ms per denoiser step (50.13 ms median, 37.16 dB synthetic single-step SNR), 64 KB IOAccelerator, and 16 KB graphics swap. On continuous 7-channel NOAA Buoy 42036 telemetry during Hurricane Milton across 192 sequential DPM-Solver++ steps, ANE matches PyTorch FP32 at 0.999999 cosine and 56.21 dB SNR, rising from a 0.42 baseline to a 0.8105 peak on 2024-10-09 22:00 UTC (998.8 hPa, 25.7 m/s gusts, 4.90 m waves at peak hour; storm wave peak 5.48 m one hour later) before recovering to 0.38.

## Quickstart

```zsh
hf download alexpospekhov/Kumo-Anomaly-Apple-Silicon-ANE --local-dir ./Kumo-Anomaly-Apple-Silicon-ANE
cd ./Kumo-Anomaly-Apple-Silicon-ANE
shasum -a 256 -c SHA256SUMS
```

```python
import asyncio
from coreai.runtime import AIModel, SpecializationOptions, ComputeUnitKind

async def run():
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    model = await AIModel.load("kumo_anomaly_v2_fp16_ane.h15c.aimodelc", specialization_options=opts)
    fn = model.load_function("main")
    print("Loaded 100% ANE Kumo-Anomaly model:", fn.desc.input_names)

asyncio.run(run())
```

Run with USE_OS_COREAI=1 on M3 Max (h15c, macOS 27.3+) and coreai-core 1.0.0. Standalone runners, benchmarks, and sibling ports live in [kumo-apple-silicon](https://github.com/alexpospekhov/kumo-apple-silicon).

## Limitations and what failed

- Leaving integer `nn.Embedding` lookup ops inside the ANE graph caused runtime load failure (`AIModelError 1`); pre-gathering float step embeddings on the host resolved the failure.
- Input window shape is static at 1x40x100; longer series must be windowed on the host.
- Ships compiled Core AI .h15c.aimodelc packages only; zero pickle files.

## Credits and license

Original model and weights by NVIDIA Corporation ([nvidia/Kumo-Anomaly](https://huggingface.co/nvidia/Kumo-Anomaly)), released under Apache 2.0. This conversion retains the Apache 2.0 license.

```bibtex
@misc{nvidia2026kumoanomaly,
  title  = {Kumo-Anomaly: Diffusion-based multivariate time-series anomaly detection},
  author = {NVIDIA Research},
  year   = {2026},
  url    = {https://huggingface.co/nvidia/Kumo-Anomaly}
}
```
