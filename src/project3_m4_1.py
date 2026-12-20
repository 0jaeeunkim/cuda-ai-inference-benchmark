"""Time the existing V3 and V4 copies on a single CUDA stream."""

import argparse
import csv
import importlib.metadata
import math
import random
import statistics
import sys
import traceback
from functools import partial
from pathlib import Path

import project3_protocol as p
from project3_pipeline import configure, environment_base


BATCH_SIZES = (8, 64)
LENGTH, HIDDEN = 64, 768
SEED = 20261219
REPEATS = 30
VARIANTS = ("V3", "V4-a", "V4-b", "V4-c")
OPERATIONS = ("gather", "restore", "combined")


def prepare_inputs(torch, batch_size):
    from project3_compaction import valid_token_index
    from project3_cuda import BatchRows

    seed = SEED + batch_size
    rng = random.Random(seed)
    candidates = list(range(2, LENGTH // 2))
    rng.shuffle(candidates)
    shorter = [candidates[i % len(candidates)] for i in range(batch_size // 2)]
    # Each pair occupies 64 valid positions across two length-64 sequences.
    lengths = shorter + [LENGTH - n for n in shorter]
    rng.shuffle(lengths)
    mask = torch.arange(LENGTH)[None, :] < torch.tensor(lengths)[:, None]
    slots = batch_size * LENGTH
    rows = BatchRows(valid_token_index(mask), slots, need_inverse=True)
    if rows.host_valid.numel() != slots // 2:
        raise RuntimeError("Expected exactly 50% padding")
    rows.upload()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    host = torch.randn((batch_size, LENGTH, HIDDEN), dtype=torch.float32, device="cpu",
                       generator=generator, pin_memory=True)
    return host.to("cuda", non_blocking=True), rows, lengths


def gather_restore(gather, restore):
    return restore(gather())


def prepare_condition(torch, kernels, batch_size, stream):
    from project3_compaction import gather_tokens, scatter_tokens
    from project3_m3 import copy_reference, exact_copy_flags, read_copy_flags

    hidden, rows, lengths = prepare_inputs(torch, batch_size)
    expected_gather, compact, expected_restore = copy_reference(hidden, rows.valid)
    functions, flags = {}, {}
    for variant in VARIANTS:
        if variant == "V3":
            gather = partial(gather_tokens, hidden, rows.valid)
            restore = partial(scatter_tokens, index=rows.valid, shape=hidden.shape)
        else:
            mode = variant[-1]
            gather = partial(kernels.gather, hidden, rows, mode)
            restore = partial(kernels.scatter, rows=rows, shape=hidden.shape, mode=mode)
        functions[variant] = {"gather": gather, "restore": partial(restore, compact),
                              "combined": partial(gather_restore, gather, restore)}
        exact = exact_copy_flags(expected_gather, expected_restore, gather, functions[variant]["restore"])
        flags.update({f"{variant}/{op}": flag for op, flag in exact.items()})

    checks = read_copy_flags(flags, stream)
    condition = {"batch_size": batch_size, "seed": SEED + batch_size, "lengths": lengths,
                 "token_slots": rows.slots, "valid_tokens": rows.valid.numel(), "padding_ratio": 0.5,
                 "inverse_index_bytes": rows.host_inverse.nbytes}
    return functions, condition, {"passed": all(checks.values()), "exact": checks}


def balanced_orders(batch_size, operation):
    # Four Williams orders balance positions and immediate predecessors per block of four.
    # The last two orders leave each variant with seven or eight visits to each position.
    base = (0, 1, 3, 2)
    rng = random.Random(SEED + 10 * batch_size + OPERATIONS.index(operation))
    orders = []
    while len(orders) < REPEATS:
        block = [tuple(VARIANTS[(i + offset) % 4] for i in base) for offset in range(4)]
        rng.shuffle(block)
        orders.extend(block)
    return orders[:REPEATS]


def measure_condition(torch, stream, functions, condition, args, session_id, raw, writer):
    batch_size = condition["batch_size"]
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    for variant in VARIANTS:
        for operation in OPERATIONS:
            func = functions[variant][operation]
            for _ in range(args.warmup):
                func()
    # Materialize the events and finish all warm-up work before the first trial.
    start.record(stream)
    stop.record(stream)
    stop.synchronize()
    orders = {op: balanced_orders(batch_size, op) for op in OPERATIONS}
    samples = {v: {op: [] for op in OPERATIONS} for v in VARIANTS}
    for repeat in range(REPEATS):
        for operation_offset in range(len(OPERATIONS)):
            operation = OPERATIONS[(repeat + operation_offset) % len(OPERATIONS)]
            for position, variant in enumerate(orders[operation][repeat], 1):
                func = functions[variant][operation]
                start.record(stream)
                for _ in range(args.calls_per_trial):
                    func()
                stop.record(stream)
                stop.synchronize()
                elapsed_us = start.elapsed_time(stop) * 1000
                if not math.isfinite(elapsed_us) or elapsed_us <= 0:
                    raise RuntimeError("Invalid CUDA Event duration. Increase --calls-per-trial and rerun.")
                us_per_call = elapsed_us / args.calls_per_trial
                samples[variant][operation].append(us_per_call)
                writer.writerow((session_id, batch_size, operation, repeat + 1, operation_offset + 1,
                                 position, variant, args.calls_per_trial, elapsed_us, us_per_call))
                raw.flush()
    return samples


def summarize(condition, samples):
    rows = {}
    for variant, by_operation in samples.items():
        rows[variant] = {}
        for operation, values in by_operation.items():
            q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
            rows[variant][operation] = {"median_us": statistics.median(values), "q1_us": q1,
                                       "q3_us": q3, "samples": len(values)}
    baseline = rows["V3"]["combined"]["median_us"]
    for row in rows.values():
        row["speedup_vs_v3_combined"] = baseline / row["combined"]["median_us"]
    comparisons = []
    for before, after, effect, operations in (
        ("V3", "V4-a", "Custom CUDA", OPERATIONS),
        ("V4-a", "V4-b", "Vectorization", OPERATIONS),
        ("V4-b", "V4-c", "Fused Restore", ("restore", "combined")),
    ):
        speedups = {op: rows[before][op]["median_us"] / rows[after][op]["median_us"] for op in operations}
        comparisons.append({"before": before, "after": after, "effect": effect, "speedup": speedups})
    return {**condition, "variants": rows, "comparisons": comparisons}


def print_table(report):
    print(f"\nB={report['batch_size']}  (median μs per call)")
    print(f"{'Variant':<8} {'Gather (μs)':>13} {'Restore (μs)':>13} {'Combined (μs)':>14} {'Speedup':>9}")
    for variant, row in report["variants"].items():
        times = " ".join(f"{row[op]['median_us']:13.3f}" for op in OPERATIONS)
        print(f"{variant:<8} {times} {row['speedup_vs_v3_combined']:8.3f}x")
    for comparison in report["comparisons"]:
        speedups = ", ".join(f"{op} {ratio:.3f}x" for op, ratio in comparison["speedup"].items())
        print(f"{comparison['before']} → {comparison['after']} ({comparison['effect']})  {speedups}")


def run(args):
    session = p.start_session()
    metadata = {
        "session_id": session.name, "milestone": "M4-1", "status": "running", "stage": "environment",
        "started_at_utc": p.now(), "command": [sys.executable, *sys.argv], "working_directory": str(Path.cwd()),
        "batch_sizes": BATCH_SIZES, "sequence_length": LENGTH, "hidden_dimension": HIDDEN,
        "dtype": "float32", "padding_ratio": 0.5, "padding_layout": "right", "seed_base": SEED,
        "variants": VARIANTS, "operations": OPERATIONS, "repeats": REPEATS,
        "warmup_calls_per_condition": args.warmup, "calls_per_trial": args.calls_per_trial,
        "trial_order": "seeded Williams orders in blocks of four, rotating operation order",
        "timing": "CUDA Event span on one stream divided by calls, in microseconds",
        "timing_excludes": ["input and common buffer preparation", "valid and inverse index preparation and H2D",
                            "NVRTC compilation", "correctness checks", "warm-up", "FFN"],
        "timing_includes": ["existing calls and output allocation", "V3/V4-a/V4-b restore zero initialization"],
        "timing_limit": "Python overhead can leave gaps on the device timeline",
        "application_e2e_includes": "inverse index generation and transfer",
        "quartiles": "inclusive linear interpolation", "speedup_baseline": "same-batch V3 Combined median",
    }
    correctness = {"passed": False, "batches": {}}
    environment, reports = {}, []
    p.write_json(session / "metadata.json", metadata)
    try:
        environment = environment_base()
        torch = configure(environment)
        metadata["source"] = p.provenance()
        metadata["stage"] = "build"
        p.write_json(session / "metadata.json", metadata)
        environment["packages"]["cuda-bindings"] = importlib.metadata.version("cuda-bindings")
        from project3_cuda import compile_kernels

        # Create the PyTorch CUDA context before the driver loads the compiled module.
        stream = torch.cuda.Stream()
        metadata["stream_id"] = stream.cuda_stream
        kernels, metadata["build"] = compile_kernels()
        kernels.record_calls = False
        metadata.update({"stage": "correctness", "conditions": []})
        p.write_json(session / "metadata.json", metadata)
        prepared = []
        with torch.inference_mode(), torch.cuda.stream(stream):
            for batch_size in BATCH_SIZES:
                functions, condition, batch_checks = prepare_condition(torch, kernels, batch_size, stream)
                correctness["batches"][str(batch_size)] = batch_checks
                metadata["conditions"].append(condition)
                prepared.append((functions, condition))
            correctness["passed"] = all(item["passed"] for item in correctness["batches"].values())
            p.write_json(session / "correctness.json", correctness)
            if not correctness["passed"]:
                raise RuntimeError("Gather or Restore failed exact comparison. See correctness.json.")

            metadata["stage"] = "measurement"
            p.write_json(session / "metadata.json", metadata)
            with (session / "raw.csv").open("x", encoding="utf-8", newline="") as raw:
                writer = csv.writer(raw)
                writer.writerow(("session_id", "batch_size", "operation", "repeat", "operation_position",
                                 "variant_position", "variant", "calls", "elapsed_us", "us_per_call"))
                raw.flush()
                for functions, condition in prepared:
                    print(f"Measuring B={condition['batch_size']} ({REPEATS} repeats per condition)", flush=True)
                    samples = measure_condition(torch, stream, functions, condition, args, session.name, raw, writer)
                    report = summarize(condition, samples)
                    reports.append(report)
                    print_table(report)
                    p.write_json(session / "summary.json", {"status": "running", "batches": reports})

        p.write_json(session / "summary.json", {"status": "passed", "batches": reports})
        metadata.update({"stage": "complete", "status": "passed"})
        environment["status"] = "benchmark_passed"
        print("M4-1 microbenchmark passed", flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        metadata.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        p.write_json(session / "summary.json", {"status": "failed", "batches": reports,
                                                "error": metadata["error"]})
        (session / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print(f"M4-1 failed during {metadata['stage']}: {exc}\nEvidence: {session}", file=sys.stderr, flush=True)
        return 1
    finally:
        metadata["ended_at_utc"] = p.now()
        p.write_json(session / "correctness.json", correctness)
        p.write_json(session / "metadata.json", metadata)
        p.write_json(session / "environment.json", environment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=20, help="Warm-up calls per condition (default: 20)")
    parser.add_argument("--calls-per-trial", type=int, default=100, help="Calls per CUDA Event span (default: 100)")
    args = parser.parse_args()
    if args.warmup < 1 or args.calls_per_trial < 2:
        parser.error("Use at least one warm-up and two calls per trial")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
