# Reproduce Project 3

Run these commands from the repository root on a CUDA-capable Linux host. With an existing `cuda-project2` environment, activate it first. All Project 3 shell entry points use `python` on PATH, or the interpreter supplied in `PROJECT3_PYTHON`.

For a fresh environment using the recorded Python/CUDA package selections:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu130 'torch==2.12.0+cu130'
python -m pip install -r docs/project3/requirements.txt
```

Use a driver compatible with the CUDA 13.0 PyTorch wheel and the target device. The recorded GPU was an RTX 5070 Ti with driver 595.112.07. V4/V5 use the NVRTC runtime supplied with the CUDA environment and `cuda-bindings`. A separate `nvcc` build is unnecessary for these entry points.

## Offline inputs

Project 3 defaults to `.cache/huggingface` relative to the repository root and sets Hub and datasets access to offline. To reuse an existing cache at a different location, set `HF_HOME` plus `HF_HUB_CACHE` and `HF_DATASETS_CACHE` if those are stored separately. The model, tokenizer, and SST-2 validation split must already be available at the revisions in [the shared protocol](../../src/project2_protocol.py).

On a connected host with the same environment, populate an empty cache once using the existing Project 2 prepare mode. It downloads the pinned workload and writes a cache preparation record under `results/project2/`. The cache can then be reused by Project 3 on the same host or transferred to the offline host using the same cache layout.

```bash
python src/project2_pipeline.py --mode prepare
```

## Smoke checks

```bash
bash scripts/project3_m1.sh
bash scripts/project3_m2.sh
bash scripts/project3_m3.sh
```

M1 runs the CPU tests and checks V0/V1/V2 at B=8, N=19 and W=19. M2 checks V3 against V1 and verifies valid hidden states at all six layers. M3 builds the CUDA kernels, checks exact gather/restore results, and verifies CUDA Driver API launch counts in its model smoke. `--v5-kernel c` limits V5 in the M3 smoke to the kernel selected for the final experiments. V4 still covers a, b and c.

## Final experiments

All new Project 3 runs create a session under `results/project3/`. Read the `SESSION_DIR=` line for the new session path.

```bash
bash scripts/project3_m4_1.sh
bash scripts/project3_m4_2.sh correctness
```

After M4-2 correctness passes, replace `NEW_CORRECTNESS_SESSION_ID` with the basename of that run's `SESSION_DIR`. The benchmark gate checks that its code, inputs and environment match that validation run.

```bash
bash scripts/project3_m4_2.sh benchmark --validation-session NEW_CORRECTNESS_SESSION_ID
bash scripts/project3_m4_3.sh
```

### M4-4 Profiling

M4-4 compares the profiled batch layout against the validation records for the original M4-2 and M4-3 sessions. On a fresh clone, copy the published reference records to the paths expected by the existing profiler. The command preserves any local copies already there.

```bash
for project3_reference in 2026-12-19T082508.343669_0000_3f4e54e4 2026-12-19T085748.847251_0000_b97a50eb; do
  mkdir -p "results/project3/$project3_reference"
  for project3_file in metadata.json correctness.json; do
    if [ ! -e "results/project3/$project3_reference/$project3_file" ]; then
      cp "results/project3/submission/$project3_reference/$project3_file" "results/project3/$project3_reference/$project3_file"
    fi
  done
done
bash scripts/project3_m4_4.sh
```

M4-1 measures repeated CUDA Event spans in µs per call. M4-2 compares two wall-clock boundaries, Prepared and Application E2E, in ms per 872 samples. M4-3 uses Application E2E for an offline window sweep. M4-4 captures seven separate Kineto traces and sums GPU activity duration in ms per profiled pass. The profiler's raw traces and per-event CSV stay local.

[Published results and timing units](../../results/project3/submission/README.md)
