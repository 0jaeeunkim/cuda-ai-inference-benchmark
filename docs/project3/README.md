# Project 3 · Padding-aware DistilBERT inference with CUDA

DistilBERT processes a batch at a shared sequence length. Padding therefore adds work to the attention path and the feed-forward networks (FFNs) even though padded positions are masked in attention. This project compares shortening the batch, grouping similarly sized inputs, and removing padded rows from the FFN computation.

| Variant | Batch preparation | Transformer FFN |
|---|---|---|
| V0 | Original order, right-pad to 64 | Dense |
| V1 | Original order, pad to each batch's maximum length | Dense |
| V2 | Stable length sort within a window, then dynamic padding | Dense |
| V3 | Same batches as V1 | PyTorch gather, pretrained FFN, scatter |
| V4 | Same batches as V1 | CUDA gather and restore around the pretrained FFN |
| V5 | Same batches as V2 | CUDA gather and restore around the pretrained FFN |

Each of the six DistilBERT blocks shares the same batch index. The FFN processes only valid rows, then restores the dense shape before the residual and layer normalization. Attention, classifier, and pretrained weights are shared across paths. The CUDA C++ implementation uses NVRTC and the CUDA Driver API on the current PyTorch stream. V4-a uses coalesced scalar copies and V4-b uses aligned `float4` copies. The selected V4-c uses a vectorized gather and an inverse index to restore valid rows and write zeroes to padding in one kernel. Each row-copy block has 192 threads for a width of 768. [CUDA kernels](../../src/project3_kernels.cu) · [PyTorch compaction](../../src/project3_compaction.py) · [CUDA bindings](../../src/project3_cuda.py)

The recorded environment used Linux x86-64, Python 3.10.20, an RTX 5070 Ti (compute capability 12.0), driver 595.112.07, PyTorch 2.12.0+cu130, and Transformers 5.16.1. Runs use FP32 with TF32 disabled, SDPA, one explicit CUDA stream, pinned CPU buffers and non-blocking copies. Inputs come from 872 SST-2 validation examples with a maximum sequence length of 64. Use the pinned model and dataset cache described in the reproduction guide. [Environment snapshot](../../results/project3/submission/2026-12-19T091951.333176_0000_c02f2955/environment.json) · [Dependencies and cache setup](REPRODUCE.md)

From the repository root with the environment and offline cache ready, the small demo runs CPU unit tests and a B=8 smoke check on 19 examples with a three-example tail batch. For PyTorch FFN compaction or the custom CUDA demo, the same reproduction guide lists M2 and M3. [Commands for all experiments](REPRODUCE.md)

```bash
bash scripts/project3_m1.sh
```

Correctness checks cover exactly-once sample coverage, restoration of original sample order, finite CPU FP32 logits, and matching predictions. Full M4-2 validation compares V0–V5 against the same-batch V0 with `atol=1e-5`, `rtol=1e-4`. All 12 B=8/B=64 conditions passed with 100% prediction agreement and 91.06% SST-2 accuracy. CUDA copy checks use exact elementwise comparison. [Specification](PROJECT_SPEC.md) · [Full correctness](../../results/project3/submission/2026-12-19T082508.343669_0000_3f4e54e4/correctness.json)

| Experiment | Recorded observation |
|---|---|
| M4-1, copy microbenchmark | V4-c combined gather/restore at B=64 was 14.464 µs versus 18.990 µs for V3 (1.313×). At B=8, V3 was faster. |
| M4-2, full Application E2E | At B=8, V2 led at 205.417 ms (1.578× V0). At B=64, V5 led at 106.600 ms (2.255× V0). V3 and V4 had overlapping Application E2E interquartile ranges at both batch sizes. |
| M4-3, offline sorting windows | At B=64, V4 led V2 at W=128 and V2 led V4 at W=256. V5 was faster than V2 at all five measured windows. |
| M4-4, representative profiling | At B=64, V1→V3 reduced FFN GEMM GPU activity from 110.084 to 58.578 ms. V3→V4 reduced compaction GPU activity from 1.523 to 0.999 ms. |

The selected results include raw measurements, summaries, correctness records, per-operator profiling tables and GEMM input shapes. The data index maps each file to its experiment and timing unit. [Result index](../../results/project3/submission/README.md)

These results cover one GPU, one model and dataset, and FP32. Sorting windows model offline replay, so the measured times exclude request waiting. The observed ranking changes between tested windows 128 and 256 and gives a bracket for this run. CUDA Event microbenchmark spans can include launch submission gaps. The one-pass diagnostic profiles sum GPU activity durations, while full Application E2E includes CPU preparation, transfer, synchronization and output reordering. Compare measurements within their stated timing boundaries.
