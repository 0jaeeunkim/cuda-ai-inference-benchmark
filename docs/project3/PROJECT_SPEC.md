# CUDA Project 3 실험 명세

**Batch-Level vs. Kernel-Level Optimization for Variable-Length Transformer Inference**

DistilBERT의 짧은 문장 분류에서 Length Bucketing과 FFN Token Compaction을 비교한다. 입력을 재배치할 수 있는 범위와 padding 비율에 따라 Gather/Scatter 비용을 회수할 수 있는 조건을 찾는다. 실행 명령과 공개 결과는 [Project 3 README](README.md)에서 확인할 수 있다.

## 공통 조건

- Project 2의 고정 revision을 `src/project2_protocol.py`에서 확인한다. DistilBERT SST-2 분류 모델, GLUE SST-2 validation 공개 순서 872개, right padding, special token 포함 최대 길이 64, FP32, TF32 off, eval, inference_mode, 동일한 SDPA 경로를 사용한다.
- 기존 토큰 파일 `results/cold_start_inputs.pt`는 Project 2 입력과 같은지 shape, dtype, hash로 확인한 뒤 읽기 전용으로 재사용할 수 있다. Project 2 방식의 전체 입력 hash는 `58108894272e279e504ae31916419b9167a105bbefcb7ee068ed8065888be6b1`이다. 파일을 읽을 때는 CPU에서 weights_only=True를 사용한다. 필요 시 고정 revision의 로컬 캐시로 재생성한다. labels는 동일한 SST-2 순서로 대응시킨다.
- 결과는 CPU에서 원래 순서로 복원한 FP32 logits [N,2]다. 모든 sample ID는 정확히 한 번 처리한다. 마지막 partial batch도 유지한다. 모든 경로는 pinned Host, non-blocking copy, 단일 CUDA Stream과 동일한 완료 조건을 사용한다.
- 검증은 동일 입력의 V0에 대해 finite, shape, dtype, coverage, logits, argmax 일치와 최대 오차를 확인한다. FP32 초기 기준은 atol=1e-5, rtol=1e-4다. 실패하면 첫 불일치와 오차를 남기고 성능 실험과 분리한다. 허용오차를 자동 완화하지 않는다. 전체 실험에서는 SST-2 accuracy도 기록한다.
- 사용자 실행마다 고유한 `results/project3/<session_id>/`를 만들고 환경, 명령, 코드 버전과 로컬 변경 식별값, 입력 정보, 실행 상태·오류, 검증 근거를 기록한다. 이전 실행은 보존한다.

## M1 — Dense 경로

| 경로 | 순서 | batch 내 길이 | FFN |
|---|---|---|---|
| V0 | 원본 | 64 | Dense |
| V1 | 원본 | 해당 batch의 최대 유효 길이 | Dense |
| V2 | 연속 W개씩 묶어 길이 오름차순 안정 정렬 | 해당 batch의 최대 유효 길이 | Dense |

- 정렬은 sample ID를 동반한다. W는 B의 배수 또는 전체 입력 수다. 마지막 window는 그대로 처리한다. W=B에서는 batch 구성과 token slots가 V1과 동일해야 한다. 전체 정렬도 별도 조건으로 지원한다.
- 유효 길이는 원본 attention mask의 합이다. V1/V2는 오른쪽 padding만 잘라 낸다. 잘린 view의 stride에 주의하고 실제 전송하는 tensor의 연속성과 pinning을 확인한다. 복원 전 CPU 출력의 전송 완료를 보장한다.
- 첫 smoke는 원본 앞 N=19개, B=8, V2는 W=19로 한다. V0/V1/V2 각각 [8,8,3]을 확인한다. 작은 CPU 테스트 코드에는 순서 역변환, 동률, W=B, B=1, partial batch, 잘못된 mask 검사를 포함한다. 전체 실험과 Custom Kernel은 이 단계에서 구현하지 않는다.
- 사용자가 결과 파일만 알려줄 수 있게 짧은 검증 요약을 저장한다. 입력 길이, batch별 slots, coverage, variant별 오차·일치 여부, 상태와 실패 이유를 포함한다.

## M2 — V3 Framework Compaction

V1과 같은 batch에서 각 Transformer Block의 FFN 입력을 [B·L,768]로 보고 유효 행만 모아 [Nvalid,768]로 만든다. 원본 FFN을 적용하고 같은 위치로 복원한다. Attention과 residual 경계는 유지한다. padding 출력은 유한값으로 초기화한다. 입력별 index는 한 번 준비해 여섯 block에서 재사용한다. 매 layer의 GPU nonzero, item, 암묵적 host 동기화를 피한다. 유효 위치의 hidden state만 비교하고, 최종 logits는 모두 비교한다.

## M3 — V4/V5 CUDA

- V4는 V3의 index, mask, GEMM, 출력 초기화 및 batch 조건을 고정하고 Gather/Scatter 구현만 CUDA로 바꾼다. V5는 V2의 순서·길이에 V4를 적용한다. 원본 모델 경로를 복원할 수 있게 한다.
- 직접 작성한 CUDA C++의 기본형과 coalescing 또는 정렬된 float4 접근을 활용한 최적화형을 분리한다. CUDA Extension, CuPy RawKernel과 DLPack, NVRTC 중 기존 설치 환경에 맞는 방식을 택한다. 별도 설치·빌드는 사용자에게 명령으로 전달한다.
- 현재 device와 PyTorch stream을 존중하고 buffer 수명, 자료형, 연속성, 정렬, 경계, 중복·범위 밖 index를 확인한다. 빈 index는 kernel 단위에서 검사한다. 정상 모델 입력에는 최소한 유효한 special token이 있어야 한다.
- Gather/Scatter는 독립 reference와 원소 단위로 일치해야 한다. 모델에서 실제 여섯 block의 custom 경로가 호출되었는지 timing 밖에서 확인한다. fallback을 custom 결과로 표시하지 않는다.

## M4-1 — Custom CUDA Kernel Microbenchmark

- V3, V4-a/b/c를 B=8·64, L=64, H=768, FP32에서 비교한다. 고정 seed의 서로 다른 길이와 right padding으로 정확히 50% padding을 맞추고 동일 입력·valid index를 공유한다. 기존 192-thread CUDA 구성을 사용한다.
- 모델 실행 없이 실험 입력의 Gather·Restore를 PyTorch 기준과 정확히 대조한다. Gather, Restore, 연속 Gather+Restore를 각각 CUDA Event로 측정한다. 출력 할당과 V3/V4-a/V4-b의 Restore 초기화는 포함한다. 공통 준비, index 생성·전송, NVRTC와 예열은 측정 전에 완료한다.
- 초기 설정은 warm-up 20회, 측정 구간당 호출 100회, 조건별 30회다. 경로 실행 순서를 균형 있게 바꾸고 raw 측정값과 μs 단위의 median·Q1·Q3를 저장한다. speedup 기준은 동일 B의 V3 Combined median이다. Python 제출 지연으로 생기는 빈 구간도 Event 시간에 포함될 수 있다.

## M4-2 — End-to-End Inference Performance

- B=8·64에서 V0–V5를 측정한다. V2/V5의 W는 872이며 V4/V5는 V4-c로 고정한다. 모든 조건에서 동일 B의 V0 대비 872개 전체 correctness를 통과한 세션이 있어야 성능 실험을 시작한다.
- Prepared 구간은 준비된 CPU batch의 H2D부터 forward, D2H, 마지막 완료 대기까지다. 추가 index의 H2D도 포함한다. 사전 정렬·index 생성, 출력 순서 복원은 구간 밖에서 처리하고 그 사실을 기록한다.
- Application 구간은 같은 tokenized CPU 입력에서 시작해 정렬, batch 준비, index 생성, 필요한 buffer 준비와 전송, 모델 실행, D2H, 원래 순서의 CPU logits 완료까지 포함한다. 공통 모델 로딩, 다운로드, tokenization, JIT, warm-up과 correctness 판정은 두 측정에서 제외한다.
- 반복마다 전체 872개를 한 번 처리한다. 조건별 3회 예열 후 두 구간에서 각 조건을 20회씩 측정하고 variant 순서를 균형 있게 바꾼다. 측정 전 CUDA 동기화 후 `perf_counter_ns()`로 구간을 시작하고 완료 동기화 이후에 종료한다. Application E2E가 주 지표다.
- 480개 raw 측정값과 조건별 median·Q1·Q3, samples/s, V0·V1 대비 speedup, attention slots, FFN 입력 token, padding 비율을 저장한다. Token count는 전체 정합성 검증에서 첫 Transformer layer의 실제 입력으로 확인한다. V0→V1, V1→V2, V1→V3, V3→V4, V2→V5, V4→V5는 동일 B·구간에서 비교한다.

## M4-3 — Sorting Window Sensitivity

- SST-2 validation 872개를 B=64의 Offline Replay로 처리한다. V1/V4는 각 한 조건, V2/V5는 W=64·128·256·512·872별로 처리한다. V4/V5는 V4-c를 사용한다. W=64에서도 창 안 안정 정렬과 출력 복원을 포함한다.
- 같은 B의 V0 기준 전체 정합성 12개 조건과 각 창의 V2/V5 실제 배치·입력 일치가 통과해야 측정한다. 실제 dense slots, valid tokens, padding 비율을 기록하고 사전 분석 토큰 수와 대조한다.
- M4-2 Application E2E 구간에서 조건별 예열 3회, 측정 20회로 240개 원시 측정값을 저장한다. 중앙값·사분위수·throughput·V1 대비 speedup과 V4/V2, V2/V5 중앙값 비율을 기록한다. 우위가 바뀌면 관측한 창 범위를 남긴다.

## M4-4 — Representative Profiling

- SST-2 validation 전체 872개, B=64, FP32·TF32 off·SDPA, V4-c에서 P1–P7을 프로파일링한다. V1, V2(W=872), V3, V4, V5(W=872), V2(W=128), V2(W=256)를 조건별 3회 예열하고 전체 입력을 한 번씩 PyTorch Profiler CPU·CUDA activity로 수집한다.
- CPU 마커와 launch correlation으로 GPU 이벤트를 귀속한다. CUDA kernel, memset 및 복사 duration을 구분하고 Restore zero-init과 미분류 비중을 기록한다. 실제 배치와 GEMM 입력을 M4-2·M4-3에 대조한다.
- GPU 이벤트 합계로 FFN 및 compaction 비용과 창별 차이를 비교한다. Application E2E는 기존 benchmark의 지표이며 trace의 GPU 합계로 확인할 수 없는 비용은 미확인으로 기록한다.
