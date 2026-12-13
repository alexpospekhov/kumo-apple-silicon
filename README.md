<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/hero-light.svg">
    <img src="./assets/hero-light.svg" width="100%" alt="NVIDIA Kumo on Apple Neural Engine: Kumo-Forecast 1.2 and Kumo-Anomaly at 100% ANE and 0% GPU">
  </picture>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Apple_Silicon-M3_Max_h15c_ANE-000000?style=flat&logo=apple&logoColor=white" alt="Apple Silicon M3 Max h15c ANE">
  <img src="https://img.shields.io/badge/runtime-Core_AI_1.0_GA_ANE-1a7f37?style=flat" alt="Core AI 1.0 GA ANE">
  <img src="https://img.shields.io/badge/weights-zero_CUDA_%C2%B7_zero_pickle-0969da?style=flat" alt="Zero CUDA and zero pickle">
  <a href="https://huggingface.co/alexpospekhov"><img src="https://img.shields.io/badge/Hugging_Face-2_Kumo_ANE_Ports-ffd21e?style=flat&logo=huggingface&logoColor=000" alt="Hugging Face Kumo Ports"></a>
</p>

<p align="center">
  <a href="#models">Models</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#live-hurricane-milton-buoy-outputs">Live outputs</a> ·
  <a href="#porting-techniques">Techniques</a> ·
  <a href="#what-failed">What failed</a> ·
  <a href="#licenses">Licenses</a>
</p>

# NVIDIA Kumo on Apple Neural Engine

Native Apple Neural Engine ports of NVIDIA's two multivariate time-series foundation models: Kumo-Forecast 1.2 and Kumo-Anomaly. Both compiled Core AI 1.0 GA bundles execute 100% on the 16-core Apple Neural Engine with 0% Metal GPU contention, zero CUDA extensions, and zero pickle weight files.

Every build was verified against upstream PyTorch FP32 references with independent IEEE-754 float64 cosine similarity and SNR checks, then validated end-to-end on continuous 7-channel NOAA NDBC Buoy 42036 telemetry offshore West Tampa during Hurricane Milton. Each package also includes an FP32 Metal GPU oracle bundle hitting 1.0000000 cosine and 115.2 to 119.0 dB SNR.

## Models

All measurements were recorded synchronously on one MacBook Pro (Mac15,9, Apple M3 Max, 16-core h15c ANE, 40-core GPU, 48 GB unified memory) running macOS 27.3 RC and Core AI 1.0 GA (build 3610.5.4).

| Model | Target runtime | Size (MB) | Median / step | FP64 cosine |
| --- | --- | ---: | ---: | ---: |
| [Kumo-Forecast 1.2](./model-cards/Kumo-Forecast-Apple-Silicon-ANE/README.md) | Core AI ANE FP16 | 627.5 | 22.7 ms | 0.999995 |
| [Kumo-Anomaly](./model-cards/Kumo-Anomaly-Apple-Silicon-ANE/README.md) | Core AI ANE FP16 | 6.0 | 50.1 ms/step | 0.999906 |

Static tensor scopes: 1x7x96 multivariate context to 1x7x24 forecast horizon for Kumo-Forecast 1.2 (44 forecasts/s on ANE, 0 B swap; 84 forecasts/s at 11.9 ms on GPU FP16), and 1x40x100 sliding windows for Kumo-Anomaly (50.1 ms per denoiser step on ANE, 64 KB IOAccelerator, 16 KB graphics swap; full buoy anomaly scoring executes 192 sequential ANE steps; single-step synthetic SNR is 37.16 dB while the 192-step real buoy anomaly curve reaches 56.21 dB).

<details>
<summary>Full FP32 reference-parity GPU builds (both models at 1.0000000 cosine)</summary>

| Model | Target runtime | Size (MB) | Median (ms) | SNR (dB) |
| --- | --- | ---: | ---: | ---: |
| Kumo-Forecast 1.2 | Core AI GPU FP32 | 1,252.7 | 12.2 | 118.97 |
| Kumo-Anomaly | Core AI GPU FP32 | 9.4 | 104.0 | 115.19 |

*Both FP32 bundles match upstream PyTorch FP32 at 1.0000000 cosine similarity across synchronous GPU runs.*

</details>

## Quickstart

Clone this repository for the standalone Core AI runner in [examples/](./examples/), pull either weight package with the `hf` CLI, and verify offline checksums with SHA256SUMS.

```zsh
git clone https://github.com/alexpospekhov/kumo-apple-silicon.git
cd kumo-apple-silicon
hf download alexpospekhov/Kumo-Forecast-Apple-Silicon-ANE --local-dir ./Kumo-Forecast-Apple-Silicon-ANE
(cd ./Kumo-Forecast-Apple-Silicon-ANE && shasum -a 256 -c SHA256SUMS)
USE_OS_COREAI=1 python3 ./examples/run_coreai_model.py \
  ./Kumo-Forecast-Apple-Silicon-ANE/kumo_forecast_fp16_ane.h15c.aimodelc \
  --compute ane
```

```zsh
hf download alexpospekhov/Kumo-Anomaly-Apple-Silicon-ANE --local-dir ./Kumo-Anomaly-Apple-Silicon-ANE
(cd ./Kumo-Anomaly-Apple-Silicon-ANE && shasum -a 256 -c SHA256SUMS)
USE_OS_COREAI=1 python3 ./examples/run_coreai_model.py \
  ./Kumo-Anomaly-Apple-Silicon-ANE/kumo_anomaly_v2_fp16_ane.h15c.aimodelc \
  --compute ane
```

Prerequisites: Apple Silicon Mac tested on M3 Max 48 GB under macOS 27.3 RC, Python 3.12 with `coreai-core` 1.0.0 (`USE_OS_COREAI=1`). Precompiled `.h15c.aimodelc` bundles target M3 Max (h15c) on macOS 27.3+.

## Live Hurricane Milton buoy outputs

Both Kumo models were evaluated end-to-end on continuous 7-channel NOAA NDBC Buoy 42036 telemetry (West Tampa Offshore, Florida, zero sensor outage) during Hurricane Milton, comparing every Apple Neural Engine output against upstream PyTorch FP32 and measured buoy ground truth.

### 24-hour multivariate telemetry forecast: Kumo-Forecast 1.2 (100% ANE)

On live Buoy 42036 windows, Kumo-Forecast 1.2 runs in 18.5 to 20.8 ms on 100% Apple Neural Engine, matching PyTorch FP32 at 1.000000 cosine and 0.0014 to 0.0017 normalized MAE (103.4 to 105.7 dB un-demeaned physical-unit SNR; 49.97 dB zero-mean synthetic SNR) while holding 1.74 hPa diurnal and 3.08 hPa hurricane-approach barometric pressure MAE against real buoy measurements.

<p align="center">
  <img src="./assets/showcase-kumo-forecast-milton-ane.png" width="100%" alt="Live Kumo-Forecast 1.2.0 Core AI FP16 ANE 24-hour forecast on real NOAA Buoy 42036 Hurricane Milton telemetry vs PyTorch FP32">
</p>

### Zero-shot diffusion anomaly detection: Kumo-Anomaly (100% ANE)

Kumo-Anomaly executes 192 sequential DPM-Solver++ denoiser steps on 100% ANE (1 fused ANE region, 49.86 ms p10 per step), matching PyTorch FP32 at 0.999999 cosine and 56.21 dB SNR. Anomaly scores rise from a 0.42 baseline to a 0.8105 peak on the exact hour of Hurricane Milton's minimum barometric pressure (2024-10-09 22:00 UTC, 998.8 hPa, 25.7 m/s gusts, 4.90 m waves at peak hour; storm wave peak 5.48 m one hour later) before recovering to 0.38.

<p align="center">
  <img src="./assets/showcase-kumo-anomaly-milton-ane.png" width="100%" alt="Live Kumo-Anomaly Core AI FP16 ANE zero-shot diffusion anomaly detection peaking at exact Hurricane Milton minimum pressure on NOAA Buoy 42036">
</p>

## Porting techniques

1. Branchless static forecasting graph: removing data-dependent control flow and `aten.unfold` in Kumo-Forecast 1.2 enables 100% ANE compilation at 22.7 ms median latency while keeping RevIN normalization and observation attention masks as lightweight host steps.
2. Host-gathered diffusion step embeddings: replacing dynamic integer `nn.Embedding` lookups in Kumo-Anomaly with pre-gathered float step tensors resolves ANE runtime load errors and keeps the entire denoiser inside one 6.0 MB fused ANE region.
3. Paired FP32 GPU verification bundles: compiling matching FP32 Metal GPU variants (118.97 dB and 115.19 dB SNR) gives every downstream pipeline a bit-accurate local reference without requiring PyTorch.

## What failed

- Core AI 8-bit weight palettization on ANE: both per-tensor and grouped-channel (group size 32) LUT8 shrink intermediate Kumo-Forecast `.aimodel` size to 313 to 318 MB, but offline ANE compilation fails (`aneCompileStatus=1`) under `coreai-build 3610.5.4`. GPU LUT8 compiles at 317.8 MB, yet software dequantization slows median latency 4.6x from 11.9 ms to 54.8 ms.
- Core ML 9 export of Kumo-Forecast: conversion fails on an unsupported FX alias node; Core AI 1.0 GA traces the static branchless graph cleanly.
- In-graph integer embedding lookups on Kumo-Anomaly: leaving `nn.Embedding` inside the ANE graph caused `AIModelError 1` at load time until pre-gathered as float inputs on the host.

## Licenses

Both converted weight packages strictly retain their upstream Apache 2.0 licenses from NVIDIA Research:

- Apache 2.0: `Kumo-Forecast`, `Kumo-Anomaly`

All original model architectures, training corpora, and base weights belong to NVIDIA Corporation. Scripts and benchmarks in this repository are licensed under [Apache-2.0](LICENSE).
