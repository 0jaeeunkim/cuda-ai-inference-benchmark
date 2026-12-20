# CUDA-based DistilBERT Inference Optimization
**CUDA 병렬 프로그래밍 개인 프로젝트 1–3 · 김재은 · 숭실대학교**

DistilBERT의 Text Classification Inference를 대상으로 GPU 실행 성능을 분석하고, Batch 구성 방식과 Model 내부 연산을 최적화한 프로젝트이다. 최종 프로젝트에서는 Padding으로 발생하는 불필요한 FFN 연산을 제거하는 **FFN Token Compaction**을 구현하고, 데이터 이동에 사용되는 Gather/Restore 연산을 Custom CUDA Kernel로 최적화하였다.

| 주요 실험 결과 | 관측 결과 |
| --- | ---: |
| 최대 Application E2E Speedup (V0 → V5, B=64) | **2.255×** |
| FFN Compaction 적용 시 실행시간 감소 (V1 → V3, B=64) | **29.7%** |
| Gather/Restore GPU 활동 시간 감소 (V3 → V4, B=64) | **34.4%** |
| SST-2 Validation Accuracy / Baseline 예측 일치율 | **91.06% / 100%** |

위 수치는 서로 다른 비교 대상을 기준으로 한다. E2E Speedup은 872개 Sample 전체 처리시간 기준이며, Gather/Restore 시간은 별도로 수집한 Profiling 결과이다.

## 1. Introduction & Motivation

### 1.1. Project Overview

| Project | 목적 및 수행 내용 | 이전 실험 결과 |
| --- | --- | --- |
| Project 1 | CPU/GPU Inference 성능 분석, Batch Size와 Cold/Warm 실행 조건 비교 | [Project 1 README](https://github.com/0jaeeunkim/cuda-ai-inference-benchmark/blob/4ab640f994c489254ce28c384a2d7f415e5061e4/README.md) · [결과 분석](results/analysis.md) · [최종 보고](FINAL_HANDOFF.md) |
| Project 2 | Pinned Memory, Non-blocking Copy, CUDA Stream/Event를 활용한 비동기 실행 최적화 | [Project 2 결과 분석](results/project2/sessions/2026-10-25T113152.111380_0000_43aecc1c/analysis.md) · [최종 보고](docs/project2/FINAL_HANDOFF.md) |
| Project 3 | Batch-level Optimization과 Model-level FFN Compaction을 비교하고 Custom CUDA Kernel의 효과를 검증 | 본 문서 |

Project 1에서는 GPU Inference의 성능 특성을 분석하였다. Project 2에서는 Host와 Device 사이의 데이터 전송 및 동기화 구조를 변경하였다. 최종 Project 3에서는 Model 내부에서 발생하는 불필요한 연산을 제거하고, 해당 실행 경로를 Custom CUDA Kernel로 구현하였다.

Project 1/2의 기존 GPU, Timing Scope 및 실행 조건과 Project 3의 조건이 다르므로 이전 프로젝트의 수치를 이번 실험의 Speedup 분모로 사용하지 않았다.

### 1.2. Padding으로 인한 불필요한 연산

GPU에서 여러 문장을 동시에 추론하려면 Batch 내 Tensor의 shape가 일정해야 한다. 길이가 서로 다른 문장들을 Batch로 묶을 때 부족한 위치를 Padding Token으로 채운다.

DistilBERT의 한 Transformer Block은 Attention과 Feed-Forward Network(FFN)를 포함한다. Attention Mask는 유효한 Query가 Padding Key를 참조하지 않도록 하지만, 일반적인 Dense FFN은 입력 Tensor에 존재하는 모든 Token 행에 동일한 Linear 및 Activation 연산을 수행한다.

따라서 유효한 Token이 아닌 Padding Token에도 FFN 계산이 발생할 수 있다. 본 프로젝트의 실제 SST-2 입력 872개에는 최대 길이 64 기준으로 55,808개의 Token Slot이 존재하지만, 유효 Token은 21,943개이다. Fixed Padding 조건에서는 전체 Slot의 약 60.7%가 Padding이다.

### 1.3. Project Goal

- Dynamic Padding과 Length Bucketing을 적용하여 Batch 내 Padding을 감소시킨다.
- Model 내부에서 유효 Token만 FFN 연산에 참여하도록 Compaction을 구현한다.
- Gather/Restore 연산을 CUDA Kernel로 직접 구현하고 Memory Access와 Restore 방식을 최적화한다.
- 각 최적화의 효과를 Kernel-level 및 Application E2E 성능으로 구분하여 평가하고, Sorting Window에 따른 상대적 성능 차이를 분석한다.

## 2. Optimization Strategy

### 2.1. Batch-level Optimization과 FFN Compaction

![FFN Token Compaction과 Batch-level Optimization 개념도](figures/project3/PNG/01_ffn_rows.png)

Figure 1. 길이가 2, 6, 3, 7인 네 개 Sample을 B=2로 구성했을 때의 FFN 입력 행 수 비교 (개념 예시).

- **Fixed Padding (V0):** 모든 Sample을 최대 길이 64로 Padding한다. 이번 Project 3의 Padding 최적화 미적용 Baseline이다.
- **Dynamic Padding (V1):** 각 Batch의 가장 긴 Sample 길이까지만 Padding한다. 위 그림에서는 길이 2와 6을 묶으면 12개, 길이 3과 7을 묶으면 14개로 총 26개의 Token 행을 처리한다.
- **Length Bucketing (V2):** 길이가 비슷한 Sample끼리 묶은 다음 Dynamic Padding을 적용한다. 길이 2와 3을 같은 Batch로, 6과 7을 같은 Batch로 구성하면 총 20개의 행으로 감소한다. Attention과 FFN으로 전달하는 Dense Tensor의 크기가 줄어든다.
- **FFN Compaction (V3/V4):** Batch 구성과 관계없이 유효 Token 행만 모아 FFN 연산을 수행한다. 이 예시에서는 유효 Token 18개만 FFN을 통과한다. Attention의 Dense Tensor shape는 그대로 유지한다.
- **Hybrid (V5):** Length Bucketing으로 전체 Block의 Dense Tensor 크기를 줄이고, 남은 Padding Token까지 FFN에서 제외한다.

Dynamic Padding과 Length Bucketing은 기존에 알려진 Batch 구성 최적화 기법이며 본 프로젝트에서는 이를 직접 Batch Planning 로직에 적용하였다. FFN Compaction 역시 알려진 최적화 접근법으로, 본 과제의 구현 범위는 DistilBERT의 FFN 경로에 이를 적용하고 CUDA Kernel을 직접 구현하여 효과를 비교한 것이다.

**관련 코드:** [Batch Planning — project3_protocol.py](src/project3_protocol.py) (`make_plan`), [Batch/Model Execution — project3_pipeline.py](src/project3_pipeline.py) (`DenseRunner`).

### 2.2. FFN Token Compaction 동작 원리

DistilBERT의 Hidden Dimension은 768이며 FFN은 Token별로 768 → 3072 → 768의 변환을 수행한다. FFN에서는 서로 다른 Token 행이 직접 정보를 주고받지 않으므로, 동일한 Weight와 Activation을 유지하면서 유효 Token 행만 연산하는 것이 가능하다.

다음은 한 Batch의 FFN 실행 과정이다.

```text
Input hidden state:  [B, L, 768]
                           │
                   Flatten [B*L, 768]
                           │
                  Gather (valid rows)
                           ▼
                     [Nvalid, 768]
                           │
                   Original FFN
                 768 → 3072 → 768
                           │
                           ▼
                     [Nvalid, 768]
                           │
             Restore (original positions)
                           ▼
Output hidden state: [B, L, 768]
```

- **Gather:** Attention Mask를 기준으로 Padding 행을 제외하고 유효 Token의 Hidden State만 연속된 Compact Tensor에 복사한다.
- **FFN:** Compact Tensor에 기존 DistilBERT의 Linear → GELU → Linear를 적용한다. Padding 행의 FFN 연산을 수행하지 않는다.
- **Restore:** FFN 결과를 각 Token의 원래 위치에 복원하고, Padding 위치의 FFN 출력은 0으로 설정한다. 이후 기존 Residual Connection, LayerNorm 및 다음 Block의 Dense shape를 유지한다.

예를 들어 Flatten한 행 8개 중 유효 행이 `[0, 1, 2, 4, 5]`라면 Gather는 해당 5개 행만 추출한다. FFN의 출력은 같은 순서의 5개 행이며 Restore는 이를 원래 인덱스에 기록하고 나머지 3개 위치에는 0을 기록한다.

Padding 위치의 전체 Hidden State까지 0으로 고정하는 것이 아니다. Padding 위치의 **FFN 출력**만 0으로 설정하고, 기존 Attention Mask와 Residual/LayerNorm 구조는 유지한다. 유효 위치의 Hidden State와 분류 결과가 보존되는지는 실험으로 검증하였다.

6개 Transformer Block에서 동일한 Batch-level Index를 반복 사용한다. Index는 CPU의 Attention Mask에서 Batch당 한 번 생성·전송하며, V4-c에서는 Restore용 Inverse Index도 준비한다. 학습이나 Model Weight 변경은 수행하지 않는다.

### 2.3. PyTorch Compaction (V3)

V3에서는 Model의 FFN을 감싸는 Wrapper를 구현하되 Gather/Restore에는 PyTorch의 기존 연산을 사용하였다.

```python
# 개념을 보여주기 위해 기존 구현의 핵심만 발췌
compact = hidden.reshape(-1, hidden.shape[-1]).index_select(0, index)
compact = original_ffn(compact)
flat = compact.new_zeros((B * L, H))
flat.index_copy_(0, index, compact)
output = flat.view(B, L, H)
```

V3는 Custom CUDA Kernel을 직접 작성한 방식이 아니다. 기존 PyTorch 연산을 조합하여 FFN Compaction을 적용한 비교 조건이다. 따라서 V1 → V3는 Compaction 자체의 효과, V3 → V4는 데이터 이동 연산의 CUDA 구현 및 최적화 효과를 비교할 수 있다.

**관련 코드:** [project3_compaction.py](src/project3_compaction.py) — `valid_token_index`, `gather_tokens`, `scatter_tokens`, `CompactFFN`.

## 3. CUDA Kernel Implementation

V4에서는 V3의 PyTorch Gather 및 Restore 연산을 직접 구현한 CUDA C++ Kernel로 교체하였다. FFN 내부의 GEMM 및 GELU는 기존 PyTorch Model을 그대로 사용한다.

### 3.1. V4-a — Scalar Kernel with Coalesced Memory Access

한 유효 Token 행에 하나의 Thread Block을 할당하고, 각 Block에 192개의 Thread를 사용한다. Hidden Dimension 768을 192개 Thread가 4개의 Scalar FP32 원소씩 처리한다.

```cpp
// gather_scalar의 핵심
for (int col = threadIdx.x; col < 768; col += blockDim.x) {
    compact[i * 768 + col] = input[row * 768 + col];
}
```

각 반복에서 인접한 Thread가 연속된 FP32 주소에 접근하므로 Coalesced Memory Access가 가능하다. Restore의 Scalar Scatter도 동일한 방식으로 유효 행을 원래 위치에 기록하며, 출력은 별도로 Zero Initialization한다.

### 3.2. V4-b — Vectorized Memory Access

![Scalar와 float4의 Memory Access 방식 비교](figures/project3/PNG/CUDA_Vectorized_Memory_Access.png)

Figure 2. V4-a와 V4-b의 Thread별 데이터 처리 방식 (개념도).

V4-a에서는 Thread 하나가 4개의 FP32 원소를 각각 처리한다. V4-b에서는 연속된 4개의 FP32 원소(16 Bytes)를 `float4` 하나로 묶어 한 Thread가 처리한다.

```cpp
// gather_float4의 핵심
compact[i * 192 + threadIdx.x] =
    input[row * 192 + threadIdx.x];
```

| | V4-a | V4-b |
| --- | --- | --- |
| Datatype | float (4 B) | float4 (16 B) |
| Threads per Block | 192 | 192 |
| Thread별 접근 방식 | 4회 Scalar 원소 처리 | 1개 Vector 처리 |
| Token 행당 데이터 크기 | 768 × 4 B | 768 × 4 B |

두 방식 모두 인접 Thread가 연속된 메모리 영역에 접근하도록 구성되어 있다. Vectorization은 접근하는 전체 유효 데이터의 크기를 줄이는 기법이 아니라, 소스 코드 수준에서 Load/Store 연산을 묶어 같은 데이터를 효율적으로 처리하도록 하는 기법이다. 주소는 16-byte Alignment를 만족하도록 검사하였다. 실제 Machine Instruction 또는 DRAM Transaction 횟수의 감소는 별도로 측정하지 않았다.

### 3.3. V4-c — Fused Restore

![기존 Restore와 Fused Restore 비교](figures/project3/PNG/02_fused_restore.png)

Figure 3. 유효 행 5개와 Padding 행 3개를 복원할 때의 논리적인 행 쓰기 횟수 (개념 예시).

V3 및 V4-a/b의 Restore 과정은 다음 두 작업으로 구성된다.

1. Dense Output Tensor 전체를 0으로 초기화한다.
2. Gather된 유효 Token의 FFN 결과를 원래 위치에 기록한다.

이때 유효 위치는 초기화와 복원 과정에서 두 번 쓰인다. V4-c는 두 작업을 하나의 Restore Kernel로 결합한다. 밀집 출력 행에 대응하는 Compact 행 번호를 담은 Inverse Index를 사용한다. Padding 위치는 -1로 표시한다.

```cpp
const long long i = inverse[row];
float4 value = {0.f, 0.f, 0.f, 0.f};
if (i >= 0) {
    value = compact[i * 192 + threadIdx.x];
}
output[row * 192 + threadIdx.x] = value;
```

V4-c의 Gather는 V4-b의 `gather_float4`를 그대로 이용한다. Restore는 Dense 출력의 모든 행을 각각 한 번만 기록한다. 유효 위치에는 계산 결과를, Padding 위치에는 0을 쓴다.

Figure 3의 예에서는 기존 방식이 전체 초기화 8행 + 복원 5행 = 13행을 쓰지만, Fused Restore는 총 8행만 쓴다. 따라서 **별도 Zero Initialization 및 유효 위치의 중복 Write를 제거**한다. Padding 위치의 Write 자체를 모두 생략한 것은 아니며, 그림의 행 쓰기 횟수는 실제 DRAM Transaction 측정값이 아니다.

| Optimization | V4-a | V4-b | V4-c |
| --- | :---: | :---: | :---: |
| Custom CUDA Kernel | O | O | O |
| Coalesced Memory Access | O | O | O |
| Vectorized Memory Access (float4) | — | O | O |
| Fused Restore | — | — | O |

세 Variant는 최적화를 단계적으로 추가한 Kernel-level Ablation 구성이다. V4-c는 Padding이 포함된 Dense Tensor를 복원할 때 Inverse Index 생성 및 전송이라는 추가 비용이 존재한다. Microbenchmark에서는 Index를 미리 준비하고, Application E2E에서는 이 준비 비용을 포함하였다.

**관련 코드:** [CUDA Kernels — project3_kernels.cu](src/project3_kernels.cu), [NVRTC Build / CUDA Kernel Launch — project3_cuda.py](src/project3_cuda.py). 기존 CUDA Python 바인딩과 NVRTC를 사용하여 Kernel을 컴파일하고 PyTorch와 동일한 CUDA Stream에서 실행한다.

## 4. Experimental Methodology

### 4.1. Experimental Setup

| 항목 | 설정 |
| --- | --- |
| Model | DistilBERT (distilbert-base-uncased-finetuned-sst-2-english) |
| Dataset | SST-2 Validation, 872 Samples |
| GPU | NVIDIA GeForce RTX 5070 Ti (Compute Capability 12.0) |
| Python / PyTorch | Python 3.10.20 / PyTorch 2.12.0+cu130 |
| CUDA Runtime / Driver | 13.0 / 595.112.07 |
| Batch Size (B) | 8, 64 |
| Maximum Sequence Length | 64 |
| Precision | FP32, TF32 Disabled |
| Attention Backend | SDPA |
| GPU Execution | Single CUDA Stream, Pinned Memory, Non-blocking Copy |

Model 및 Dataset의 Revision과 Tokenized Input Hash를 고정하였다. V0~V5 모두 동일한 실행 환경과 I/O 계약을 사용한다. Project 3의 V0도 GPU 추론 및 공통 전송 경로를 사용하며, Padding 관련 최적화만 미적용한 Baseline이다.

**환경 정보:** [environment.json](results/project3/submission/2026-12-19T083304.987090_0000_06e6c5cb/environment.json), [metadata.json](results/project3/submission/2026-12-19T083304.987090_0000_06e6c5cb/metadata.json).

### 4.2. Evaluation Variants

| **Variant** | **설명** | **Configuration** | **Batch 구성** | **FFN 실행 방식** |
| --- | --- | --- | --- | --- |
| V0 | Padding 관련 최적화 미적용 | **Baseline** | Fixed Padding (64) | Dense FFN |
| V1 | 기존 Batch-level Optimization 기법 적용 | Dynamic Padding | Batch별 최대 길이 | Dense FFN |
| V2 | Length Bucketing 적용 | Length Bucketing | 길이 기준 정렬 후 Dynamic Padding | Dense FFN |
| V3 | Model 내부의 FFN Compaction을 구현하고 PyTorch의 Gather/Scatter 연산 활용 | PyTorch Compaction | V1과 동일 | PyTorch Gather/Restore |
| V4 | V3에서 사용한 Gather/Scatter를 직접 구현하고 최적화한 CUDA Kernel로 교체 | CUDA Compaction | V1과 동일 | CUDA Gather/Restore |
| V5 | V2와 V4를 결합한 Hybrid 방식 | Hybrid | V2와 동일 | CUDA Gather/Restore |

Dynamic Padding은 V1부터 V5까지 공통으로 적용된다. V2/V5는 길이 순서로 Batch를 재구성하고, 추론 결과를 Sample ID로 원래 순서에 복원한다. E2E 실험의 Length Bucketing은 전체 Dataset을 정렬하는 W=872 조건이며, V4/V5에는 Kernel Microbenchmark에서 선정한 V4-c를 적용한다.

### 4.3. Measurement Protocol

| Experiment | 측정 조건 및 지표 |
| --- | --- |
| Kernel Microbenchmark (M4-1) | B=8/64, L=64, FP32, Padding 50%; CUDA Event로 Gather/Restore/Combined 측정. Warm-up 20회, 측정 구간당 100회 호출, 조건별 30개 측정값 |
| E2E (M4-2) | B=8/64 × V0–V5 × 2개 Timing Scope. 각 조건 20회, 총 480개 측정값. 전체 872개 Sample 처리시간의 중앙값 |
| Sorting Window (M4-3) | B=64 고정, W=64/128/256/512/872. V2/V5의 10개 조건과 V1/V4 기준 조건 2개, 각 20회 |
| Profiling (M4-4) | B=64에서 7개 대표 조건 각각 Warm-up 3회 후 Kineto CPU/CUDA Trace 1회 수집 |

- **Prepared E2E:** 준비된 Batch 및 Index의 전송부터 Forward, CPU로 Logits 복사 및 최종 동기화까지 측정한다. Batch Planning과 CPU Index 생성 등의 사전 준비를 제외한다.
- **Application E2E:** Tokenized CPU 입력의 Batch 구성 및 정렬부터 Index 생성·전송, Forward, CPU Logits 및 원래 순서 복원과 최종 동기화까지 포함한다. Model Loading 및 Tokenization은 제외한다.
- **Speedup:** 동일 Batch Size 및 측정 범위의 Baseline 중앙값 / 비교 대상 중앙값.
- **Profiling GPU Time:** CUDA Kernel 및 해당 Memory Operation의 GPU 활동 Duration 합계. E2E Latency와는 별개이며 CPU 대기시간 등을 포함하지 않는다.

### 4.4. Correctness Validation

성능 실험에 앞서 Custom CUDA Kernel의 Gather/Restore 결과를 PyTorch와 원소별로 비교하였다. 또한 전체 872개 Sample에 대해 B=8/64 × V0–V5의 12개 조건을 검증하였다.

- 정확히 한 번의 Sample 처리 및 원래 순서 복원
- Logits의 유한성 및 FP32 출력 shape 확인
- 동일 B의 V0 대비 Logits 비교 (atol=1e-5, rtol=1e-4)
- Baseline 대비 Prediction Agreement: 100%
- SST-2 Validation Accuracy: 모든 조건 91.06%

이는 해당 Dataset과 실험 환경에서 모델의 분류 성능이 유지되었다는 의미이며, 모든 입력에서 Bitwise 동일한 출력을 보장한다는 의미는 아니다.

**검증 근거:** [Kernel Correctness](results/project3/submission/2026-12-19T081223.800474_0000_e0fc9fbd/correctness.json), [Full Correctness](results/project3/submission/2026-12-19T082508.343669_0000_3f4e54e4/correctness.json).

## 5. Experimental Results & Analysis

### 5.1. Custom CUDA Kernel Microbenchmark

![Gather + Restore Microbenchmark](figures/project3/PNG/05_kernel_combined.png)

Figure 4. PyTorch 및 Custom CUDA Gather + Restore의 Combined 시간 중앙값 (Padding 50%, L=64).

| Variant | B=8 (µs) | B=64 (µs) |
| --- | ---: | ---: |
| V3 (PyTorch) | **10.402** | 18.990 |
| V4-a | 16.246 | 18.325 |
| V4-b | 16.442 | 17.181 |
| V4-c | 14.599 | **14.464** |

B=8에서는 PyTorch 연산이 가장 빠르다. 작은 입력에서는 데이터 이동량이 적으므로 Python/Driver 호출, Kernel Launch 및 기타 고정 비용의 상대적 영향이 클 수 있다. V4-b의 Vectorization만으로 V4-a보다 빨라지지는 않았다. 이는 가능한 원인에 대한 해석이며 개별 Launch Overhead나 Occupancy를 직접 분리 측정하지 않았다.

B=64에서는 데이터 이동량이 커지고, Vectorization 및 Fused Restore의 효과가 성능 개선으로 나타났다. V4-c의 Combined 중앙값은 V3 대비 1.313× Speedup(약 23.8% 시간 감소)을 기록하였다. V4-c는 두 Batch Size 모두 Custom CUDA 계열 중 가장 빠르므로 이후 Application E2E 실험의 V4/V5에 공통으로 사용하였다.

주의: Combined는 Gather와 Restore를 연속 호출하여 별도로 측정한 값이다. 별도 측정한 Gather 중앙값과 Restore 중앙값을 단순 합산한 값은 아니다. 출력 Tensor 할당 및 기존 Zero Initialization은 포함되며 Index 준비·전송 비용은 제외된다.

**실험 근거:** [Raw CSV](results/project3/submission/2026-12-19T081223.800474_0000_e0fc9fbd/raw.csv) · [Summary](results/project3/submission/2026-12-19T081223.800474_0000_e0fc9fbd/summary.json) · [Figure Data](figures/project3/Data/05_kernel_combined.csv) · [Kernel Code](src/project3_kernels.cu).

### 5.2. End-to-End Inference Performance

![Application E2E Speedup](figures/project3/PNG/03_e2e_speedup.png)

Figure 5. 동일 Batch Size의 V0 대비 Application E2E Speedup (872 Samples, 조건별 20회, V2/V5는 W=872).

| Variant | B=8 E2E (ms) | Speedup | B=64 E2E (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| V0 | 324.092 | 1.000× | 240.365 | 1.000× |
| V1 | 264.032 | 1.227× | 197.217 | 1.219× |
| V2 | **205.417** | **1.578×** | 108.768 | 2.210× |
| V3 | 250.332 | 1.295× | 138.656 | 1.734× |
| V4 | 249.919 | 1.297× | 138.487 | 1.736× |
| V5 | 209.535 | 1.547× | **106.600** | **2.255×** |

#### Ablation Study — 각 최적화의 독립적인 효과

| 비교 | 적용한 최적화 | B=8 시간 감소 | B=64 시간 감소 |
| --- | --- | ---: | ---: |
| V0 → V1 | Dynamic Padding | 18.5% | 18.0% |
| V1 → V2 | Length Bucketing | 22.2% | 44.8% |
| V1 → V3 | FFN Compaction | 5.2% | 29.7% |
| V3 → V4 | Custom CUDA Kernel | 0.2% | 0.1% |
| V2 → V5 | Bucketing + 추가 CUDA Compaction | −2.0% | 2.0% |
| V4 → V5 | CUDA Compaction + 추가 Bucketing | 16.2% | 23.0% |

- **V0 → V1 → V2:** Batch의 Padding이 줄어들어 Attention과 FFN의 Dense 입력 크기가 감소한다. B=64에서는 V1의 Batch별 최대 길이가 길어지기 쉽고, 길이가 비슷한 Sample끼리 묶는 V2의 효과가 특히 크다.
- **V1 → V3:** Attention 입력은 그대로 유지하고 FFN에서만 Padding Token의 계산을 제거한다. B=64에서 Compaction으로 제거할 수 있는 FFN 입력 행 수가 많아 E2E 실행시간이 약 29.7% 감소하였다.
- **V3 → V4:** Custom Kernel의 최적화는 Gather/Restore에만 적용되므로 FFN 계산 자체의 양은 동일하다. 두 Batch 모두 중앙값 차이는 작으며 반복 실행의 사분위 범위가 겹친다. V4의 일관된 E2E 성능 우위를 주장하기 어렵다.
- **V2 → V5:** V2가 이미 대부분의 Padding을 제거하였다. B=8에서는 추가 Compaction의 이득이 데이터 이동 비용을 충분히 상쇄하지 못했고, B=64에서는 잔여 Padding이 더 많아 V5에서 약 2% 추가 감소가 관측되었다.

#### 실제 FFN 입력 Token 수

| Variant | B=8 Attention Slots | B=8 FFN Rows | B=64 Attention Slots | B=64 FFN Rows |
| --- | ---: | ---: | ---: | ---: |
| V0 | 55,808 | 55,808 | 55,808 | 55,808 |
| V1 | 35,472 | 35,472 | 44,448 | 44,448 |
| V2 | 22,128 | 22,128 | 23,512 | 23,512 |
| V3 / V4 | 35,472 | 21,943 | 44,448 | 21,943 |
| V5 | 22,128 | 21,943 | 23,512 | 21,943 |

행 수는 872개 Sample의 한 FFN Block에 해당하는 합계이다. 실제 Attention 연산비용은 Sequence Length와 Kernel 실행 효율 등의 영향도 받으므로 이 Slot 수와 정확히 비례한다고 가정하지 않는다.

B=8에서는 V2의 FFN 입력 22,128개 중 Padding이 185개(0.84%)뿐이다. B=64에서는 23,512개 중 Padding이 1,569개(6.67%)이다. 따라서 전체 정렬 조건에서 B=8의 V5는 Compaction을 적용해도 추가로 제거할 계산량이 적다.

**실험 근거:** [Raw CSV](results/project3/submission/2026-12-19T083304.987090_0000_06e6c5cb/raw.csv) · [Summary (Prepared / Application Median, IQR 포함)](results/project3/submission/2026-12-19T083304.987090_0000_06e6c5cb/summary.json) · [Figure Data](figures/project3/Data/03_e2e_speedup.csv) · [Benchmark Code](src/project3_m4_2.py).

### 5.3. GPU Operator Breakdown

![연산별 GPU 활동 시간](figures/project3/PNG/06_gpu_breakdown.png)

Figure 6. B=64, 대표 조건별 Kineto Profiling 1회에서 수집한 GPU 활동 시간 (V2/V5: W=872).

| Variant | FFN (ms) | Attention (ms) | Compaction (ms) | Other (ms) |
| --- | ---: | ---: | ---: | ---: |
| V1 | 116.73 | 64.19 | — | 5.92 |
| V2 | 61.34 | 37.83 | — | 3.52 |
| V3 | 59.88 | 65.01 | 1.52 | 5.99 |
| V4 | 59.85 | 65.04 | 1.00 | 6.27 |
| V5 | 58.02 | 37.81 | 0.73 | 3.56 |

- FFN: 두 Linear와 GELU
- Attention: QKV Projection, SDPA, Output Projection
- Compaction: Gather, Restore 및 해당 초기화 연산
- Other: Residual Add, LayerNorm 및 나머지 활동

V1 → V3에서 FFN GPU 시간은 116.73 → 59.88 ms로 약 48.7% 감소하였다. 순수 FFN GEMM 합계는 110.084 → 58.578 ms로 약 46.8% 감소하였다. Attention 시간은 거의 동일하므로 V3의 주요 개선은 FFN 입력 행 수 감소에서 발생했다는 해석과 일치한다.

V1 → V2에서는 FFN뿐 아니라 Attention GPU 시간도 64.19 → 37.83 ms(약 41.1% 감소)로 줄어들었다. V2의 FFN 시간은 V3와 비슷하지만 Attention 시간이 훨씬 짧기 때문에 전체 정렬에서는 V2가 V3보다 유리하였다.

Profiling의 ms 값은 GPU Kernel 및 Memset Duration 합계이며 Application E2E 시간과 동일한 값이 아니다. 각 조건의 단일 Trace를 사용하였으므로 이 값의 소수점 수준 차이를 통계적 개선으로 해석하지 않는다.

**실험 근거:** [Operator Breakdown](results/project3/submission/2026-12-19T091951.333176_0000_c02f2955/operator_breakdown.csv) · [Operator Time Table](results/project3/submission/2026-12-19T091951.333176_0000_c02f2955/table1_operator_time.csv) · [GEMM Input Shapes](results/project3/submission/2026-12-19T091951.333176_0000_c02f2955/gemm_shapes.csv) · [Figure Data](figures/project3/Data/06_gpu_breakdown.csv) · [Profiling Code](src/project3_m4_4.py).

### 5.4. Compaction Overhead Analysis

![Gather / Restore GPU 시간 비교](figures/project3/PNG/07_compaction_detail.png)

Figure 7. B=64, V3/V4의 Gather 및 Restore GPU 활동 시간 비교.

Compaction Overhead는 FFN에서 Padding 계산을 제외하기 위해 추가로 필요한 데이터 이동 비용이다. 이 Figure에서는 Gather/Restore에 해당하는 GPU 시간만 비교한다. 넓은 의미의 Overhead에는 CPU Index 생성, 전송, 메모리 할당 및 Host 제출 비용 등도 포함될 수 있다.

| Operation | V3 (ms) | V4 (ms) | 시간 감소 |
| --- | ---: | ---: | ---: |
| Gather | 0.432 | 0.415 | 3.8% |
| Restore | 1.092 | 0.583 | 46.6% |
| Total | 1.523 | 0.999 | **34.4%** |

V3 → V4에서 전체 Compaction 시간은 약 34.4% 감소하였다. 특히 Restore 시간 감소가 개선 대부분을 설명한다. 이는 별도의 Zero Initialization과 중복 Write를 제거한 Fused Restore가 효과적이었다는 근거이다.

그런데 B=64의 V3 → V4 Application E2E 중앙값은 138.656 → 138.487 ms로 차이가 약 0.17 ms(0.12%)에 불과하다. 반복 측정 시 발생하는 성능 변동을 고려하면 뚜렷한 E2E 개선을 확인하기 어렵다.

V3의 Gather/Restore는 Profiling에서 Kernel, Memset, Memcpy를 합한 전체 GPU 활동 시간의 약 1.15%에 해당한다. Amdahl's Law 관점에서 작은 비중의 연산을 개선하더라도 시스템 전체 성능에 대한 효과는 제한적이다. 따라서 Kernel-level 최적화 자체는 효과가 관측되었지만 큰 E2E Speedup을 보장하지 않는다.

**실험 근거:** [Compaction Overhead Table](results/project3/submission/2026-12-19T091951.333176_0000_c02f2955/table2_compaction_overhead.csv) · [Profiling Summary](results/project3/submission/2026-12-19T091951.333176_0000_c02f2955/summary.json) · [Figure Data](figures/project3/Data/07_compaction_detail.csv) · [Fused Restore Kernel](src/project3_kernels.cu).

### 5.5. Sorting Window Sensitivity

![Sorting Window별 E2E Time](figures/project3/PNG/04_sorting_window.png)

Figure 8. B=64 고정, Sorting Window(W)에 따른 Application E2E 시간 중앙값 (별도의 M4-3 Session).

Batch Size(B)와 Sorting Window(W)는 서로 다른 Parameter이다. B는 GPU에서 한 번에 처리하는 Sample 수이며, W는 길이 기준으로 정렬 가능한 Sample 수이다. 예를 들어 B=64, W=128에서는 연속된 128개 Sample의 길이를 기준으로 정렬한 뒤 64개씩 두 Batch를 구성한다. W=872는 전체 Dataset을 먼저 정렬한다. W=B에서는 Batch 사이의 Sample 재배치가 없으므로 Length Bucketing으로 Padding을 추가 감소시키는 효과가 없다.

| Sorting Window | V2 Padding 비율 | V2 (ms) | V4 (ms) | V5 (ms) | V2/V5 Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 50.6% | 196.021 | 137.610 | 137.741 | 1.423× |
| 128 | 34.7% | 150.651 | 137.610 | 121.420 | 1.241× |
| 256 | 23.1% | 129.607 | 137.610 | 113.769 | 1.139× |
| 512 | 12.7% | 114.560 | 137.610 | 108.454 | 1.056× |
| 872 | 6.7% | 107.835 | 137.610 | 105.844 | 1.019× |

V4에는 Length Bucketing이 적용되지 않으므로 한 번 측정한 기준 중앙값을 수평선으로 표시한다. W는 정렬 가능한 범위이며 하나의 Batch 크기가 증가하는 것이 아니다.

#### V2와 V4의 성능 우위 변화

W=128에서는 V4가 V2보다 빠르고, W=256에서는 V2가 V4보다 빠르다. 따라서 측정한 조건에서 상대적 성능 우위가 바뀌는 범위는 W=128–256이다. 정확한 Crossover Point를 실험으로 특정한 것은 아니다.

W가 작을 때에는 Length Bucketing이 제거하지 못한 Padding이 많이 남아 있다. Compaction은 정렬 없이도 불필요한 FFN 연산을 제거할 수 있어 상대적으로 유리하다. W가 증가하면 Batch마다 유사한 길이의 문장을 묶기가 쉬워지고, V2의 Attention 및 FFN 계산량이 모두 줄어든다.

#### Hybrid의 추가 효과

V5는 측정한 모든 W에서 V2보다 짧은 중앙값을 보였다. 그러나 W가 증가함에 따라 V2 자체에서 제거되는 Padding이 많아지므로 V5의 추가적인 Speedup은 1.423× → 1.019×로 감소하였다. W=64에서는 V4와 V5의 시간이 거의 동일하다.

#### Online Inference에서의 활용 가능성

실제 Online Inference에서는 요청이 순차적으로 도착한다. Length Bucketing으로 비슷한 길이의 요청을 함께 처리하려면 충분한 요청이 확보되어야 하므로, 상황에 따라 요청의 대기시간이 증가할 수 있다. 반면 V4는 이미 구성된 Batch에서 유효 Token만 FFN 연산에 참여시키므로 추가적인 정렬 범위가 필요하지 않다.

따라서 요청을 충분히 모으기 어려운 환경이나 제한된 Sorting Window 조건에서는 FFN Compaction 또는 작은 Window의 Hybrid 방식이 유리할 가능성이 있다. 다만 본 실험은 준비된 SST-2 Dataset의 Offline Replay이며, 실제 Online Request Arrival, Queueing Latency, SLA 등의 성능은 측정하지 않았다.

**실험 근거:** [Raw CSV](results/project3/submission/2026-12-19T085748.847251_0000_b97a50eb/raw.csv) · [Summary](results/project3/submission/2026-12-19T085748.847251_0000_b97a50eb/summary.json) · [Correctness](results/project3/submission/2026-12-19T085748.847251_0000_b97a50eb/correctness.json) · [Window Profiling](results/project3/submission/2026-12-19T091951.333176_0000_c02f2955/table3_window_crossover.csv) · [Figure Data](figures/project3/Data/04_sorting_window.csv) · [Window Benchmark Code](src/project3_m4_3.py) · [Batch Planning Code](src/project3_protocol.py).

## 6. Conclusion

- Dynamic Padding, Length Bucketing 및 FFN Compaction을 구현하여 DistilBERT Inference에서 발생하는 불필요한 Padding 계산을 감소시켰다.
- 기존 PyTorch Gather/Restore를 대체하는 CUDA Kernel을 직접 구현하고, Coalesced Memory Access, Vectorization 및 Fused Restore를 비교하였다. B=64의 Kernel Microbenchmark에서 최적 CUDA 구현은 PyTorch 대비 1.313× Speedup을 기록하였다.
- Profiling에서 FFN 계산량 감소 및 Gather/Restore 실행시간 감소를 확인하였다. Custom Kernel의 국소적인 개선은 확인되었지만, 전체 실행에서 차지하는 비중이 작아 E2E 개선은 제한적이었다.
- Application E2E 실험에서 B=8의 V2는 V0 대비 1.578×, B=64의 V5는 최대 2.255× Speedup을 달성하였다. 모든 조건에서 SST-2 Accuracy 91.06% 및 Baseline 대비 Prediction Agreement 100%를 유지하였다.
- Sorting Window가 제한될 때 FFN Compaction의 상대적 이점이 증가하였다. 충분한 정렬 범위가 확보되면 Length Bucketing의 효과가 커져 추가 Compaction의 이득은 감소하였다.

본 프로젝트를 통해 개별 CUDA Kernel의 실행 효율뿐 아니라 **전체 계산량과 실제 실행 병목을 함께 고려하는 최적화의 중요성**을 확인하였다. 평가 범위는 단일 GPU, 단일 Model/Dataset, FP32 추론에 한정되며, 실제 Online Serving에서의 성능은 후속 검증이 필요하다.

## 7. Source Code & Reproduction

### 7.1. 핵심 구현 파일

| File | 주요 기능 |
| --- | --- |
| [project3_protocol.py](src/project3_protocol.py) | Batch Planning, Dynamic Padding, Length Bucketing, Coverage 및 순서 복원 |
| [project3_pipeline.py](src/project3_pipeline.py) | Workload / Model 로딩, Pinned Tensor 및 CUDA 실행 경로 |
| [project3_compaction.py](src/project3_compaction.py) | CPU Valid Index 생성, V3 PyTorch Gather/Restore, FFN Wrapper |
| [project3_kernels.cu](src/project3_kernels.cu) | V4-a/b/c Gather 및 Restore CUDA C++ Kernel |
| [project3_cuda.py](src/project3_cuda.py) | NVRTC Build, CUDA Driver Launch, Inverse Index 및 CUDA FFN Wrapper |
| [project3_m4_1.py](src/project3_m4_1.py) | Gather/Restore Correctness 및 CUDA Event Microbenchmark |
| [project3_m4_2.py](src/project3_m4_2.py) | V0–V5 전체 Correctness, Prepared/Application E2E Benchmark |
| [project3_m4_3.py](src/project3_m4_3.py) | Sorting Window별 Correctness 및 Application E2E Benchmark |
| [project3_m4_4.py](src/project3_m4_4.py) | Kineto Profiling, Operator Breakdown 및 GEMM 입력 Shape 기록 |

### 7.2. 서버에서 실험 재현

실험은 기존 `cuda-project2` Python 환경과 Hugging Face Offline Cache를 활용하였다. 저장소 루트에서 호환되는 Python 환경과 고정 Revision의 Cache를 준비한 뒤 실행한다. 각 Script는 현재 `PATH`의 `python`을 사용하며 `PROJECT3_PYTHON`으로 기존 Interpreter를 지정할 수 있다. [재현 안내](docs/project3/REPRODUCE.md) · [패키지 버전](docs/project3/requirements.txt)

```bash
# M4-1: Custom CUDA Kernel Microbenchmark
bash scripts/project3_m4_1.sh

# M4-2: 전체 Correctness
bash scripts/project3_m4_2.sh correctness
```

M4-2 Correctness가 통과하면 출력된 `SESSION_DIR`의 마지막 경로 요소로 `NEW_CORRECTNESS_SESSION_ID`를 교체한다. Benchmark는 그 Session과 코드, 입력 및 실행 환경이 일치하는지 검사한다. M4-3은 자체적으로 B=64의 Correctness를 먼저 검증한 뒤 Sorting Window별 시간을 측정한다.

```bash
bash scripts/project3_m4_2.sh benchmark --validation-session NEW_CORRECTNESS_SESSION_ID
bash scripts/project3_m4_3.sh
```

M4-4는 원래 M4-2 및 M4-3 Session의 검증 기록과 Profiling 입력을 대조한다. 새 Clone에서는 실행 전에 공개된 `metadata.json`과 `correctness.json`을 Profiler가 찾는 로컬 경로에 복사한다. [M4-4 참조 기록 준비 명령](docs/project3/REPRODUCE.md#m4-4-profiling)

```bash
bash scripts/project3_m4_4.sh
```

각 실행은 `SESSION_DIR`에 표시된 `results/project3/` 아래의 새 Session에 저장된다.

### 7.3. 결과 파일과 Figure

최종 평가에 사용한 원본 측정값과 집계, Correctness 및 공개용 Environment/Metadata는 [최종 결과 인덱스](results/project3/submission/README.md)에서 확인할 수 있다.

Figure 1~3은 동작 원리 설명용 개념도이며, Figure 4~8은 실제 실험 데이터에 기반한다. [PNG](figures/project3/PNG/) · [SVG](figures/project3/SVG/) · [Figure Data](figures/project3/Data/) · [Figure Notes](figures/project3/Notes.txt)
