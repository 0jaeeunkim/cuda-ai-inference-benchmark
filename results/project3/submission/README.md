# Selected Project 3 results

The folders retain the original session IDs. Measurement CSVs, summary JSON and correctness reports are byte-for-byte copies. Published environment and execution metadata contain only the experiment settings and hardware/software information needed to interpret the results.

| Stage | Session | Evidence |
|---|---|---|
| M4-1 microbenchmark | [2026-12-19T081223.800474_0000_e0fc9fbd](2026-12-19T081223.800474_0000_e0fc9fbd/) | 720 CUDA Event measurements in µs per call, exact copy checks, median and quartiles |
| M4-2 correctness | [2026-12-19T082508.343669_0000_3f4e54e4](2026-12-19T082508.343669_0000_3f4e54e4/) | 12 full-dataset conditions, token counts, accuracy and agreement |
| M4-2 E2E | [2026-12-19T083304.987090_0000_06e6c5cb](2026-12-19T083304.987090_0000_06e6c5cb/) | 480 latency measurements in ms per 872 samples, Prepared and Application summaries |
| M4-3 window sensitivity | [2026-12-19T085748.847251_0000_b97a50eb](2026-12-19T085748.847251_0000_b97a50eb/) | 240 Application E2E measurements in ms, window tables and correctness |
| M4-4 profiling | [2026-12-19T091951.333176_0000_c02f2955](2026-12-19T091951.333176_0000_c02f2955/) | GPU activity durations in ms, operator breakdown, three analysis tables and GEMM input shapes |

The trace paths in the profiling summary identify the original local captures. The published profiling evidence is the derived tables and counts.

[Project 3 README](../../../docs/project3/README.md) · [Reproduction guide](../../../docs/project3/REPRODUCE.md)
