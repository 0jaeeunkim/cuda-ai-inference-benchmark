"""Offline replay of bounded sorting windows on the M4-2 Application E2E path."""

import csv
import importlib.metadata
import sys
import traceback
from pathlib import Path

import project3_protocol as p
from project3_m4_2 import (
    KERNEL, ORDER_SEED, REPEATS, WARMUPS, balanced_orders, check_condition, elapsed_ms,
    gpu_processes, latency_stats, make_wrappers,
)
from project3_pipeline import configure, environment_base, load_workload


BATCH_SIZE = 64
WINDOWS = (64, 128, 256, 512, 872)
CONDITIONS = (("V1", None), ("V4", None)) + tuple(
    (variant, window) for window in WINDOWS for variant in ("V2", "V5")
)
# Prior analysis for comparison. Actual slots and valid tokens come from correctness.
REFERENCE_SLOTS = dict(zip(WINDOWS, (44448, 33584, 28528, 25136, 23512)))
REFERENCE_VALID = 21943
LAYOUT_FIELDS = ("processing_order", "batch_sizes", "attention_slots_per_batch",
                 "packed_input_hashes", "valid_tokens")


def condition_id(variant, window):
    return variant if window is None else f"{variant}/w{window}"


def validate(torch, model, tokens, labels, lengths, stream, wrappers, report, session):
    labels = torch.tensor(labels, dtype=torch.int64)
    report["active_condition"] = "V0"
    reference, report["reference"] = check_condition(
        torch, model, tokens, labels, BATCH_SIZE, "V0", stream, wrappers["V0"], None, lengths)
    if not report["reference"]["passed"]:
        raise RuntimeError("The B=64 V0 reference failed correctness")
    for variant, window in CONDITIONS:
        key = condition_id(variant, window)
        report["active_condition"] = key
        p.write_json(session / "correctness.json", report)
        _, result = check_condition(torch, model, tokens, labels, BATCH_SIZE, variant, stream,
                                    wrappers[variant], reference, lengths, window=window)
        report["conditions"][key] = {"variant": variant, "window": window, **result}
        status = "passed" if result["passed"] else "failed"
        print(f"{key} {status}  dense slots {result['attention_token_slots']}  "
              f"valid tokens {result['valid_tokens']}", flush=True)

    for window in WINDOWS:
        dense = report["conditions"][condition_id("V2", window)]
        compact = report["conditions"][condition_id("V5", window)]
        differences = [field for field in LAYOUT_FIELDS if dense[field] != compact[field]]
        slots = dense["attention_token_slots"]
        valid = dense["valid_tokens"]
        report["windows"][str(window)] = {
            "same_layout_and_inputs": not differences, "different_fields": differences,
            "dense_token_slots": slots, "reference_dense_token_slots": REFERENCE_SLOTS[window],
            "dense_slots_match_reference": slots == REFERENCE_SLOTS[window],
            "valid_tokens": valid, "reference_valid_tokens": REFERENCE_VALID,
            "valid_tokens_match_reference": valid == REFERENCE_VALID,
        }
        if slots != REFERENCE_SLOTS[window] or valid != REFERENCE_VALID:
            print(f"W={window} differs from prior token-count analysis  "
                  f"slots {slots}/{REFERENCE_SLOTS[window]}, valid {valid}/{REFERENCE_VALID}", flush=True)
    report.pop("active_condition")
    report["passed"] = (all(result["passed"] for result in report["conditions"].values())
                        and all(result["same_layout_and_inputs"] for result in report["windows"].values()))
    report["status"] = "passed" if report["passed"] else "failed"
    p.write_json(session / "correctness.json", report)
    if not report["passed"]:
        raise RuntimeError("M4-3 requires all 12 conditions and all V2/V5 input comparisons to pass")
    print("M4-3 correctness passed", flush=True)


def benchmark(torch, model, tokens, stream, wrappers, validation, session):
    def measure(variant, window):
        return elapsed_ms(torch, model, tokens, BATCH_SIZE, variant, stream, wrappers[variant], None,
                          window=window)

    orders = balanced_orders(BATCH_SIZE, "application", CONDITIONS)
    samples = {condition_id(*condition): [] for condition in CONDITIONS}
    with torch.inference_mode(), (session / "raw.csv").open("x", encoding="utf-8", newline="") as raw:
        writer = csv.writer(raw)
        writer.writerow(("session_id", "batch_size", "scope", "repeat", "condition_position", "variant",
                         "window", "samples", "elapsed_ms", "throughput_samples_s", "dense_token_slots",
                         "valid_tokens", "padding_ratio"))
        raw.flush()
        for order in orders[:WARMUPS]:
            for variant, window in order:
                measure(variant, window)
        print(f"Measuring {len(CONDITIONS)} window conditions ({REPEATS} repetitions each)", flush=True)
        for repeat, order in enumerate(orders, 1):
            for position, (variant, window) in enumerate(order, 1):
                ms = measure(variant, window)
                key = condition_id(variant, window)
                samples[key].append(ms)
                checked = validation["conditions"][key]
                writer.writerow((session.name, BATCH_SIZE, "application", repeat, position, variant,
                                 window, p.TOTAL, ms, p.TOTAL * 1000 / ms,
                                 checked["attention_token_slots"], checked["valid_tokens"],
                                 checked["padding_ratio"]))
                raw.flush()
    return samples


def summarize(validation, samples):
    summary = {"status": "passed", "scope": "application", "batch_size": BATCH_SIZE, "conditions": {},
               "latency_by_window": [], "speedup_by_window": [], "observed_reversals": {}}
    rows = summary["conditions"]
    stats = {key: latency_stats(values) for key, values in samples.items()}
    baseline = stats["V1"]["median_ms"]
    for key, measured in stats.items():
        checked = validation["conditions"][key]
        rows[key] = {
            **measured, "variant": checked["variant"], "window": checked["window"],
            "dense_token_slots": checked["attention_token_slots"], "valid_tokens": checked["valid_tokens"],
            "padding_ratio": checked["padding_ratio"], "speedup_over_v1": baseline / measured["median_ms"],
        }
    for window in WINDOWS:
        v2, v5 = (rows[condition_id(variant, window)] for variant in ("V2", "V5"))
        ms = {"V1": baseline, "V2": v2["median_ms"], "V4": rows["V4"]["median_ms"], "V5": v5["median_ms"]}
        summary["latency_by_window"].append({"window": window, "padding_ratio": v2["padding_ratio"],
                                              "median_ms": ms})
        summary["speedup_by_window"].append({"window": window, "v4_over_v2": ms["V4"] / ms["V2"],
                                              "v2_over_v5": ms["V2"] / ms["V5"]})

    for before, after, field in (("V4", "V2", "v4_over_v2"), ("V2", "V5", "v2_over_v5")):
        ranges = []
        previous = None
        for item in summary["speedup_by_window"]:
            ratio = item[field]
            if ratio == 1:
                continue
            faster = after if ratio > 1 else before
            if previous is not None and previous[1] != faster:
                ranges.append({"lower_window": previous[0], "upper_window": item["window"],
                               "faster_at_lower": previous[1], "faster_at_upper": faster})
            previous = (item["window"], faster)
        summary["observed_reversals"][field] = ranges
    return summary


def print_tables(summary):
    print("\nApplication E2E medians for 872 samples, B=64")
    print(f"{'Window':>6} {'Padding':>9} {'V1 (ms)':>11} {'V2 (ms)':>11} {'V4 (ms)':>11} {'V5 (ms)':>11}")
    for row in summary["latency_by_window"]:
        times = " ".join(f"{ms:11.3f}" for ms in row["median_ms"].values())
        print(f"{row['window']:>6} {row['padding_ratio']:9.2%} {times}")
    print(f"\n{'Window':>6} {'V4/V2 Speedup':>15} {'V2/V5 Speedup':>15}")
    for row in summary["speedup_by_window"]:
        print(f"{row['window']:>6} {row['v4_over_v2']:14.3f}x {row['v2_over_v5']:14.3f}x")
    for field, ranges in summary["observed_reversals"].items():
        for item in ranges:
            print(f"{field} reverses between observed windows {item['lower_window']} and {item['upper_window']} "
                  f"({item['faster_at_lower']} → {item['faster_at_upper']})")


def main():
    session = p.start_session()
    metadata = {"milestone": "M4-3", "session_id": session.name, "status": "running", "stage": "environment",
                "started_at_utc": p.now(), "working_directory": str(Path.cwd()), "command": [sys.executable, *sys.argv],
                "batch_size": BATCH_SIZE, "windows": WINDOWS, "conditions": CONDITIONS, "custom_kernel": f"V4-{KERNEL}",
                "scope": "application", "replay": "offline", "warmups": WARMUPS,
                "repetitions": REPEATS, "order_seed": ORDER_SEED,
                "policy": {**p.POLICY, "milestone": "M4-3", "timing": "perf_counter_ns with CUDA synchronization"}}
    environment = {}
    correctness = {"status": "running", "passed": False, "conditions": {}, "windows": {}}
    p.write_json(session / "metadata.json", metadata)
    try:
        environment = environment_base()
        torch = configure(environment)
        environment["gpu_processes_at_start"] = gpu_processes(environment["gpu_uuid"])
        environment["packages"]["cuda-bindings"] = importlib.metadata.version("cuda-bindings")
        metadata.update({"source": p.provenance(), "stage": "build"})
        p.write_json(session / "metadata.json", metadata)
        from project3_cuda import compile_kernels

        stream = torch.cuda.Stream()
        kernels, metadata["build"] = compile_kernels()
        kernels.record_calls = False
        metadata.update({"stage": "workload", "stream_id": stream.cuda_stream})
        p.write_json(session / "metadata.json", metadata)
        model, tokens, labels, workload = load_workload(torch, count=p.TOTAL)
        model = model.to("cuda").eval()
        wrappers = make_wrappers(model, kernels)
        metadata.update({"workload": workload, "stage": "correctness"})
        p.write_json(session / "metadata.json", metadata)
        validate(torch, model, tokens, labels, workload["lengths"], stream, wrappers, correctness, session)
        metadata["stage"] = "measurement"
        p.write_json(session / "metadata.json", metadata)
        environment["gpu_processes_before_measurement"] = gpu_processes(environment["gpu_uuid"])
        samples = benchmark(torch, model, tokens, stream, wrappers, correctness, session)
        environment["gpu_processes_after_measurement"] = gpu_processes(environment["gpu_uuid"])
        summary = summarize(correctness, samples)
        p.write_json(session / "summary.json", summary)
        print_tables(summary)
        metadata.update({"stage": "complete", "status": "passed"})
        environment["status"] = "benchmark_passed"
        print("M4-3 benchmark passed", flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        error = f"{type(exc).__name__}: {exc}"
        metadata.update({"status": "failed", "error": error})
        if not correctness["passed"]:
            correctness.update({"status": "failed", "error": error})
        p.write_json(session / "correctness.json", correctness)
        p.write_json(session / "summary.json", {"status": "failed", "stage": metadata["stage"], "error": error})
        (session / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print(f"M4-3 failed during {metadata['stage']}: {exc}\nEvidence: {session}", file=sys.stderr, flush=True)
        return 1
    finally:
        metadata["ended_at_utc"] = p.now()
        p.write_json(session / "metadata.json", metadata)
        p.write_json(session / "environment.json", environment)


if __name__ == "__main__":
    raise SystemExit(main())
