---
license: apache-2.0
base_model: nvidia/Kumo-Forecast
base_model_relation: quantized
pipeline_tag: time-series-forecasting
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
  - forecasting
  - t5
thumbnail: https://huggingface.co/alexpospekhov/Kumo-Forecast-Apple-Silicon-ANE/resolve/main/assets/showcase-kumo-forecast-milton-ane.png
---

# Kumo-Forecast 1.2.0 on Apple Silicon (Core AI)

<p align="center">
  <a href="https://github.com/alexpospekhov/kumo-apple-silicon">GitHub Code &amp; Scripts</a> |
  <a href="https://huggingface.co/collections/alexpospekhov/nvidia-kumo-on-apple-neural-engine-6b1e41427e2c851c14d978ee">HF Collection</a> |
  <a href="https://huggingface.co/nvidia/Kumo-Forecast">Base Model</a> |
  <a href="https://huggingface.co/papers/2402.03885">Paper (arXiv:2402.03885)</a>
</p>

Native Apple Core AI conversion of [nvidia/Kumo-Forecast](https://huggingface.co/nvidia/Kumo-Forecast) v1.2.0, a 313.38M parameter 24-layer T5 BackboneLFPlusCRS multivariate time-series forecaster with missingness-aware cross-channel attention. Runs at 44 forecasts/s on 100% Apple Neural Engine with 0% GPU usage, or 84 forecasts/s on M3 Max Metal GPU with zero swap.

<img src="./assets/showcase-kumo-forecast-milton-ane.png" alt="Live Kumo-Forecast 1.2.0 Core AI FP16 ANE 24-hour zero-shot forecast on real NOAA Buoy 42036 Hurricane Milton telemetry vs PyTorch FP32" />

## What changed during porting

1. Replaced data-dependent branching inside cross_channel_attn with a branchless masked formulation so `torch.export` traces cleanly without GuardOnDataDependentSymNode errors.
2. Replaced aten.unfold patch slicing with an exact static reshape and moved obs_attn_bias precomputation to the host; the exported FP32 GPU bundle matches upstream PyTorch at 118.97 dB SNR (3.21e-7 MAE).
3. Compiled four ahead-of-time Core AI variants via coreai-build 3610.5.4: ANE FP16 in 1 fused ANE region, GPU FP16, GPU FP32, and GPU LUT8 at half the disk footprint.

## Measured benchmarks on M3 Max

Recorded synchronously on Apple M3 Max (48 GB unified memory, macOS 27.3 RC) for 1x7x96 input context to 1x7x24 forecast horizon with real missing segments, verified against an independent IEEE-754 double-precision FP64 oracle.

| Variant | Size (MB) | Median (ms) | FP64 cosine | SNR (dB) |
| --- | ---: | ---: | ---: | ---: |
| Core AI ANE FP16 | 627.5 | 22.73 | 0.999995 | 49.97 |
| Core AI GPU FP16 | 626.5 | 11.86 | 0.999999 | 57.65 |
| Core AI GPU FP32 | 1,252.7 | 12.21 | 1.000000 | 118.97 |
| Core AI GPU LUT8 | 317.8 | 54.78 | 0.999954 | 40.25 |

Best-case p10 latency is 21.28 ms on 100% ANE with 0 B swap, 11.51 ms on GPU FP16 with 6.2 MB IOAccelerator, and 11.57 ms on GPU FP32 with 9.4 MB IOAccelerator. On continuous real NOAA Buoy 42036 telemetry offshore West Tampa during Hurricane Milton, ANE FP16 finishes in 18.5 to 20.8 ms at 1.000000 cosine and 0.0014 to 0.0017 normalized MAE (103.4 to 105.7 dB un-demeaned physical-unit SNR; 49.97 dB zero-mean synthetic SNR), with 1.74 hPa diurnal and 3.08 hPa hurricane-approach barometric pressure MAE vs real buoy ground truth.

<img class="block dark:hidden" src="./assets/chart-placement-overview-light.svg" alt="12-Model Apple Silicon placement, latency, and FP64 parity overview" />
<img class="hidden dark:block" src="./assets/chart-placement-overview-dark.svg" alt="12-Model Apple Silicon placement, latency, and FP64 parity overview" />

## Quickstart

```zsh
hf download alexpospekhov/Kumo-Forecast-Apple-Silicon-ANE --local-dir ./Kumo-Forecast-Apple-Silicon-ANE
cd ./Kumo-Forecast-Apple-Silicon-ANE
shasum -a 256 -c SHA256SUMS
```

```python
import asyncio
from coreai.runtime import AIModel, NDArray, SpecializationOptions, ComputeUnitKind

async def forecast(x_norm_f16, channel_mask_f16, d_bias_f16):
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    model = await AIModel.load("kumo_forecast_fp16_ane.h15c.aimodelc", specialization_options=opts)
    fn = model.load_function("main")
    out = await fn({
        "x_norm": NDArray(x_norm_f16),
        "channel_mask": NDArray(channel_mask_f16),
        "d_bias": NDArray(d_bias_f16),
    })
    return next(iter(out.values())).numpy()
```

Run with USE_OS_COREAI=1 on M3 Max (h15c, macOS 27.3+) and coreai-core 1.0.0. Standalone runners, benchmarks, and sibling ports live in [kumo-apple-silicon](https://github.com/alexpospekhov/kumo-apple-silicon).

## Limitations and what failed

- Core AI 8-bit weight palettization (per_tensor and per_grouped_channel group size 32) cuts intermediate `.aimodel` size to 313 to 318 MB, but offline ANE compilation fails (`aneCompileStatus=1`) under coreai-build 3610.5.4. GPU LUT8 compiles cleanly at 317.8 MB but slows median latency 4.6x vs GPU FP16 due to software dequantization.
- Core ML 9 conversion fails on an unsupported FX alias node.
- RevIN input normalization and obs_attn_bias stay as lightweight host preprocessing steps outside the static graph.
- Ships compiled Core AI .h15c.aimodelc packages only; zero pickle files.

## Credits and license

Original model and trained weights by NVIDIA Corporation ([nvidia/Kumo-Forecast](https://huggingface.co/nvidia/Kumo-Forecast)), released under Apache 2.0. This conversion retains the Apache 2.0 license.

```bibtex
@misc{nvidia2026kumoforecast,
  title  = {Kumo-Forecast: Missingness-aware multivariate time-series forecasting},
  author = {NVIDIA Research},
  year   = {2026},
  url    = {https://huggingface.co/nvidia/Kumo-Forecast}
}
```
