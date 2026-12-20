"""Full Project 3 correctness and end-to-end latency for SST-2 validation."""

import argparse
import csv
import importlib.metadata
import json
import math
import os
import random
import statistics
import subprocess
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import project3_protocol as p
from project3_pipeline import DenseRunner, compare, configure, environment_base, load_workload, token_hash


BATCH_SIZES = (8, 64)
VARIANTS = (*p.VARIANTS, "V3", "V4", "V5")
PLAN_VARIANTS = {"V0": "V0", "V1": "V1", "V2": "V2", "V3": "V1", "V4": "V1", "V5": "V2"}
SCOPES = ("prepared", "application")
KERNEL = "c"
WARMUPS, REPEATS, ORDER_SEED = 3, 20, 20261219
ABLATIONS = (("V0", "V1", "Dynamic Padding"), ("V1", "V2", "Length Bucketing"),
             ("V1", "V3", "Token Compaction"), ("V3", "V4", "Custom CUDA"),
             ("V2", "V5", "Additional Compaction"), ("V4", "V5", "Additional Bucketing"))
TOKEN_METRICS = ("attention_token_slots", "ffn_input_tokens", "valid_tokens", "padding_ratio")
CONDITIONS = {f"b{batch}/{variant}" for batch in BATCH_SIZES for variant in VARIANTS}


@dataclass
class PreparedPass:
    runner: DenseRunner
    device_batches: list
    rows: list

    def forward(self, wrappers, *, inspect=False):
        def copy_batch_indices(batch):
            rows = self.rows[batch]
            rows.copy_to_device()
            for wrapper in wrappers:
                if rows.inverse is None:
                    wrapper.valid_index = rows.valid
                else:
                    wrapper.rows = rows

        return self.runner.forward_batches(copy_batch_indices if self.rows else None,
                                           self.device_batches, inspect=inspect)


def prepare_pass(torch, model, tokens, batch_size, variant, stream, *, window=None, inspect=False):
    from project3_compaction import valid_token_index
    from project3_cuda import BatchRows

    plan_variant = PLAN_VARIANTS[variant]
    mask = tokens["attention_mask"]
    # Static batching needs only the row count and width. Inspect mode also records its real lengths.
    lengths = ([p.WIDTH] * len(mask) if variant == "V0" and not inspect
               else mask.sum(dim=1).tolist())
    plan = p.make_plan(lengths, batch_size, plan_variant, window=window, inspect=inspect)
    runner = DenseRunner(torch, model, tokens, plan, stream, inspect=inspect)
    rows = []
    if variant in ("V3", "V4", "V5"):
        for host, _ in runner.batches:
            packed_mask = host["attention_mask"]
            rows.append(BatchRows(valid_token_index(packed_mask), packed_mask.numel(),
                                  need_inverse=variant != "V3", inspect=inspect))
    with torch.cuda.stream(stream):
        device_batches = runner.allocate_device_batches()
        for item in rows:
            item.allocate_device()
    return PreparedPass(runner, device_batches, rows)


def make_wrappers(model, kernels):
    from project3_compaction import CompactFFN
    from project3_cuda import CudaFFN

    blocks = model.distilbert.transformer.layer
    if len(blocks) != 6 or any(block.ffn.chunk_size_feed_forward != 0 for block in blocks):
        raise RuntimeError("Expected the six unchunked DistilBERT FFNs")
    wrappers = {variant: [] for variant in VARIANTS}
    wrappers["V3"] = [CompactFFN(block.ffn).eval() for block in blocks]
    for variant in ("V4", "V5"):
        wrappers[variant] = [CudaFFN(block.ffn, kernels, KERNEL, layer).eval()
                             for layer, block in enumerate(blocks, 1)]
    return wrappers


def check_condition(torch, model, tokens, labels, batch_size, variant, stream, wrappers, reference, lengths,
                    *, window=None):
    from project3_compaction import use_ffns

    prepared = prepare_pass(torch, model, tokens, batch_size, variant, stream, window=window, inspect=True)
    runner = prepared.runner
    first = model.distilbert.transformer.layer[0]
    attention, ffn = [], []

    def count_attention(_module, args):
        attention.append(math.prod(args[0].shape[:-1]))

    def count_ffn(_module, args):
        ffn.append(math.prod(args[0].shape[:-1]))

    handles = [first.attention.register_forward_pre_hook(count_attention),
               first.ffn.lin1.register_forward_pre_hook(count_ffn)]
    try:
        with use_ffns(model, wrappers):
            torch.cuda.synchronize()
            observed = prepared.forward(wrappers, inspect=True)
    finally:
        for handle in handles:
            handle.remove()
    bucketed = PLAN_VARIANTS[variant] == "V2"
    logits = runner.restore_output(force=bucketed)
    original = list(range(p.TOTAL))
    if bucketed:
        size = p.TOTAL if window is None else window
        expected_order = [i for start in range(0, len(original), size)
                          for i in sorted(original[start:start + size], key=lengths.__getitem__)]
    else:
        expected_order = original
    recovered = logits.index_select(0, torch.tensor(runner.ids, dtype=torch.int64))
    order_ok = runner.ids == expected_order and torch.equal(recovered, runner.output)
    executed_batch_sizes = [entry["logits_shape"][0] for entry in observed]
    expected_sizes = [min(batch_size, p.TOTAL - start) for start in range(0, p.TOTAL, batch_size)]
    expected_attention = [len(batch.sample_ids) * batch.padded_length for batch in runner.plan]
    expected_ffn = ([batch.valid_tokens for batch in runner.plan]
                    if variant in ("V3", "V4", "V5") else expected_attention)
    valid_tokens = sum(lengths)
    validation = compare(torch, logits, logits if reference is None else reference, runner.ids, p.TOTAL)
    target = logits if reference is None else reference
    accuracy = agreement = None
    if validation["shape_ok"] and validation["dtype_ok"] and validation["finite"]:
        predictions = logits.argmax(dim=1)
        accuracy = int((predictions == labels).sum().item()) / p.TOTAL
        agreement = int((predictions == target.argmax(dim=1)).sum().item()) / p.TOTAL
    failures = []
    if not validation["passed"]:
        failures.append(validation.get("failure_reason", "V0 comparison failed"))
    if not order_ok:
        failures.append("Sample order or CPU restoration mismatch")
    if executed_batch_sizes != expected_sizes:
        failures.append("Executed batch sizes or tail batch mismatch")
    if attention != expected_attention or ffn != expected_ffn:
        failures.append("Observed attention or FFN token counts differ from the batch plan")
    result = {
        "passed": not failures, "failures": failures, "reference": "V0", "validation": validation,
        "sample_order_restored": order_ok, "processing_order": runner.ids,
        "batch_sizes": executed_batch_sizes, "expected_batch_sizes": expected_sizes,
        "attention_slots_per_batch": attention, "ffn_tokens_per_batch": ffn,
        "attention_token_slots": sum(attention), "ffn_input_tokens": sum(ffn), "valid_tokens": valid_tokens,
        "padding_ratio": 1 - valid_tokens / sum(attention) if attention else None,
        "prediction_agreement": agreement, "sst2_accuracy": accuracy,
    }
    if window is not None:
        result["packed_input_hashes"] = [token_hash(host) for host, _ in runner.batches]
    return logits, result


def full_correctness(torch, model, tokens, labels, lengths, stream, wrappers, report, session):
    labels = torch.tensor(labels, dtype=torch.int64)
    outputs = {}
    for batch_size in BATCH_SIZES:
        reference = None
        for variant in VARIANTS:
            key = f"b{batch_size}/{variant}"
            report["active_condition"] = key
            p.write_json(session / "correctness.json", report)
            output, result = check_condition(torch, model, tokens, labels, batch_size, variant,
                                             stream, wrappers[variant], reference, lengths)
            if variant == "V0":
                reference = output
            outputs[key] = output
            report["conditions"][key] = result
            status = "passed" if result["passed"] else "failed"
            print(f"{key} {status}  attention {result['attention_token_slots']}  "
                  f"FFN {result['ffn_input_tokens']}  accuracy {result['sst2_accuracy']}", flush=True)
    torch.save({"labels": labels, "logits": outputs}, session / "logits.pt")
    report["passed"] = all(item["passed"] for item in report["conditions"].values())
    report["status"] = "passed" if report["passed"] else "failed"
    report.pop("active_condition")
    p.write_json(session / "correctness.json", report)
    if not report["passed"]:
        raise RuntimeError("Full correctness failed. See correctness.json for the failing conditions.")


def execution_identity(source, environment, workload, build):
    files = ("project3_m4_2.py", "project3_pipeline.py", "project3_protocol.py", "project3_compaction.py",
             "project3_cuda.py", "project3_kernels.cu", "project2_protocol.py")
    return p.json_hash({
        "code": {name: source["files_sha256"][f"src/{name}"] for name in files},
        "policy": p.POLICY, "batches": BATCH_SIZES, "variants": VARIANTS, "kernel": KERNEL,
        "inputs": workload["full_inputs_sha256"], "labels": workload["labels"],
        "model_weights": workload["model_files_sha256"], "build": build,
        "runtime": {key: environment[key] for key in ("python", "packages", "gpu_uuid", "cuda_runtime", "driver")},
    })


def load_validation(session_id):
    if not session_id or session_id in (".", "..") or Path(session_id).name != session_id:
        raise ValueError("Provide the full M4-2 correctness session ID")
    path = p.RESULTS / session_id
    metadata = json.loads((path / "metadata.json").read_text())
    report = json.loads((path / "correctness.json").read_text())
    if (metadata["milestone"] != "M4-2" or metadata["mode"] != "correctness"
            or metadata["status"] != "passed" or not report["passed"]
            or set(report["conditions"]) != CONDITIONS
            or not all(item["passed"] for item in report["conditions"].values())):
        raise RuntimeError("M4-2 requires all 12 correctness conditions to pass before benchmarking")
    return report


def gpu_processes(gpu_uuid):
    uuid_key = gpu_uuid.lower().removeprefix("gpu-")
    snapshot = {"recorded_at_utc": p.now(), "self_pid": os.getpid(), "gpu_uuid": gpu_uuid,
                "other_compute_processes_on_device": None}
    try:
        rows = p.command(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
                          "--format=csv,noheader,nounits"])
        processes = [{"gpu_uuid": uuid, "pid": int(pid), "name": name, "memory_mib": memory}
                     for uuid, pid, name, memory in csv.reader(rows.splitlines(), skipinitialspace=True)]
        snapshot["compute_processes"] = processes
        if uuid_key != "unknown":
            snapshot["other_compute_processes_on_device"] = [
                item for item in processes
                if item["pid"] != os.getpid() and item["gpu_uuid"].lower().removeprefix("gpu-") == uuid_key
            ]
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        snapshot["compute_query_error"] = str(exc)
    try:
        # Keep the driver process table as well, since it can show graphics workloads.
        snapshot["driver_status"] = p.command(["nvidia-smi"])
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        snapshot["driver_status_error"] = str(exc)
    return snapshot


def elapsed_ms(torch, model, tokens, batch_size, variant, stream, wrappers, prepared, *, window=None):
    from project3_compaction import use_ffns

    with use_ffns(model, wrappers):
        torch.cuda.synchronize()
        start = perf_counter_ns()
        if prepared is None:
            application = prepare_pass(torch, model, tokens, batch_size, variant, stream, window=window)
            application.forward(wrappers)
            logits = application.runner.restore_output(force=PLAN_VARIANTS[variant] == "V2")
        else:
            prepared.forward(wrappers)
        elapsed = (perf_counter_ns() - start) / 1_000_000
        # The Application output lives through the clock read. Release stale GPU index references here.
        if prepared is None:
            del logits
        for wrapper in wrappers:
            if variant == "V3":
                wrapper.valid_index = None
            else:
                wrapper.rows = None
    if elapsed <= 0:
        raise RuntimeError("Invalid inference timing")
    return elapsed


def balanced_orders(batch_size, scope, conditions=VARIANTS):
    # Williams design for the even condition counts used by M4-2 and M4-3.
    rng = random.Random(ORDER_SEED + 10 * batch_size + SCOPES.index(scope))
    count = len(conditions)
    base = [0]
    for offset in range(1, count // 2):
        base.extend((offset, count - offset))
    base.append(count // 2)
    orders = []
    while len(orders) < REPEATS:
        block = [tuple(conditions[(index + shift) % count] for index in base) for shift in range(count)]
        rng.shuffle(block)
        orders.extend(block)
    return orders[:REPEATS]


def latency_stats(values):
    median = statistics.median(values)
    q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return {"median_ms": median, "q1_ms": q1, "q3_ms": q3, "samples": len(values),
            "throughput_samples_s": p.TOTAL * 1000 / median}


def report_batch(batch_size, validation, samples):
    rows = {}
    for variant in VARIANTS:
        validated = validation["conditions"][f"b{batch_size}/{variant}"]
        row = {key: validated[key] for key in TOKEN_METRICS}
        for scope in SCOPES:
            stats = latency_stats(samples[scope, variant])
            median = stats["median_ms"]
            row[scope] = {**stats,
                          "speedup_over_v0": statistics.median(samples[scope, "V0"]) / median,
                          "speedup_over_v1": statistics.median(samples[scope, "V1"]) / median}
        rows[variant] = row
    ablations = []
    for before, after, effect in ABLATIONS:
        comparison = {"before": before, "after": after, "effect": effect}
        for scope in SCOPES:
            baseline, candidate = (rows[v][scope]["median_ms"] for v in (before, after))
            comparison[scope] = {"speedup": baseline / candidate,
                                 "time_reduction_percent": 100 * (baseline - candidate) / baseline}
        ablations.append(comparison)
    return {"batch_size": batch_size, "variants": rows, "ablations": ablations}


def print_table(report):
    print(f"\nB={report['batch_size']}  (medians, throughput and speedups from Application E2E)")
    print(f"{'Variant':<8} {'Prepared (ms)':>14} {'Application E2E (ms)':>22} "
          f"{'Samples/s':>12} {'vs V0':>9} {'vs V1':>9}")
    for variant, row in report["variants"].items():
        app = row["application"]
        print(f"{variant:<8} {row['prepared']['median_ms']:14.3f} {app['median_ms']:22.3f} "
              f"{app['throughput_samples_s']:12.1f} {app['speedup_over_v0']:8.3f}x "
              f"{app['speedup_over_v1']:8.3f}x")
    for item in report["ablations"]:
        ratios = ", ".join(f"{scope} {item[scope]['speedup']:.3f}x "
                           f"({item[scope]['time_reduction_percent']:+.1f}% time reduction)" for scope in SCOPES)
        print(f"{item['before']} → {item['after']} ({item['effect']})  {ratios}")


def benchmark(torch, model, tokens, stream, wrappers, validation, session, reports):
    fields = ("session_id", "batch_size", "scope", "repeat", "scope_position", "variant_position",
              "variant", "window", "samples", "elapsed_ms", "throughput_samples_s", *TOKEN_METRICS)
    with torch.inference_mode(), (session / "raw.csv").open("x", encoding="utf-8", newline="") as raw:
        writer = csv.writer(raw)
        writer.writerow(fields)
        raw.flush()
        for batch_size in BATCH_SIZES:
            print(f"Measuring B={batch_size} ({REPEATS} repetitions per condition)", flush=True)
            prepared = {v: prepare_pass(torch, model, tokens, batch_size, v, stream) for v in VARIANTS}
            for scope in SCOPES:
                for variant in VARIANTS:
                    plan = prepared[variant] if scope == "prepared" else None
                    for _ in range(WARMUPS):
                        elapsed_ms(torch, model, tokens, batch_size, variant, stream, wrappers[variant], plan)
            orders = {scope: balanced_orders(batch_size, scope) for scope in SCOPES}
            samples = {(scope, variant): [] for scope in SCOPES for variant in VARIANTS}
            for repeat in range(REPEATS):
                scopes = SCOPES if repeat % 2 == 0 else SCOPES[::-1]
                for scope_position, scope in enumerate(scopes, 1):
                    for position, variant in enumerate(orders[scope][repeat], 1):
                        plan = prepared[variant] if scope == "prepared" else None
                        ms = elapsed_ms(torch, model, tokens, batch_size, variant, stream,
                                        wrappers[variant], plan)
                        samples[scope, variant].append(ms)
                        validated = validation["conditions"][f"b{batch_size}/{variant}"]
                        writer.writerow((session.name, batch_size, scope, repeat + 1, scope_position, position,
                                         variant, p.TOTAL if variant in ("V2", "V5") else "", p.TOTAL, ms,
                                         p.TOTAL * 1000 / ms, *(validated[key] for key in TOKEN_METRICS)))
                        raw.flush()
            report = report_batch(batch_size, validation, samples)
            reports.append(report)
            p.write_json(session / "summary.json", {"status": "running", "batches": reports})
            print_table(report)


def run(args):
    session = p.start_session()
    metadata = {"milestone": "M4-2", "mode": args.mode, "session_id": session.name, "status": "running",
                "stage": "environment", "started_at_utc": p.now(), "working_directory": str(Path.cwd()),
                "command": [sys.executable, *sys.argv], "batch_sizes": BATCH_SIZES, "variants": VARIANTS,
                "window": p.TOTAL, "custom_kernel": "V4-c", "primary_scope": "application",
                "warmups": WARMUPS, "repetitions": REPEATS, "order_seed": ORDER_SEED,
                "policy": {**p.POLICY, "milestone": "M4-2", "timing": "perf_counter_ns with CUDA synchronization"},
                "timing_scopes": {"prepared": "Input/index H2D through logits D2H and final synchronization",
                                  "application": "Tokenized CPU input through CPU logits in original sample order"},
                "padding_ratio": "padding positions divided by attention input slots",
                "quartiles": "inclusive linear interpolation"}
    environment, reports = {}, []
    correctness = {"status": "running", "passed": False, "conditions": {}}
    p.write_json(session / "metadata.json", metadata)
    try:
        validation = None
        if args.mode == "benchmark":
            metadata.update({"stage": "correctness_gate", "correctness_session": args.validation_session})
            validation = load_validation(args.validation_session)
        metadata["stage"] = "environment"
        environment = environment_base()
        torch = configure(environment)
        environment["gpu_processes_at_start"] = gpu_processes(environment["gpu_uuid"])
        environment["packages"]["cuda-bindings"] = importlib.metadata.version("cuda-bindings")
        metadata["source"] = p.provenance()
        metadata["stage"] = "build"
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
        identity = execution_identity(metadata["source"], environment, workload, metadata["build"])
        metadata.update({"workload": workload, "execution_identity": identity})
        if args.mode == "correctness":
            metadata["stage"] = "correctness"
            correctness["execution_identity"] = identity
            p.write_json(session / "metadata.json", metadata)
            full_correctness(torch, model, tokens, labels, workload["lengths"], stream, wrappers, correctness, session)
        else:
            metadata["stage"] = "correctness_gate"
            if validation["execution_identity"] != identity:
                raise RuntimeError("Benchmark inputs, executable source, or runtime differ from the correctness session")
            metadata["stage"] = "measurement"
            p.write_json(session / "metadata.json", metadata)
            environment["gpu_processes_before_measurement"] = gpu_processes(environment["gpu_uuid"])
            benchmark(torch, model, tokens, stream, wrappers, validation, session, reports)
            environment["gpu_processes_after_measurement"] = gpu_processes(environment["gpu_uuid"])
            p.write_json(session / "summary.json", {"status": "passed", "batches": reports})
        metadata.update({"stage": "complete", "status": "passed"})
        environment["status"] = f"{args.mode}_passed"
        print(f"M4-2 {args.mode} passed", flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        error = f"{type(exc).__name__}: {exc}"
        metadata.update({"status": "failed", "error": error})
        if args.mode == "correctness":
            correctness.update({"status": "failed", "passed": False, "error": error})
            p.write_json(session / "correctness.json", correctness)
        else:
            p.write_json(session / "summary.json", {"status": "failed", "batches": reports, "error": error})
        (session / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print(f"M4-2 failed during {metadata['stage']}: {exc}\nEvidence: {session}", file=sys.stderr, flush=True)
        return 1
    finally:
        metadata["ended_at_utc"] = p.now()
        p.write_json(session / "metadata.json", metadata)
        p.write_json(session / "environment.json", environment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("correctness", "benchmark"))
    parser.add_argument("--validation-session", help="Session ID of the passed full correctness run")
    args = parser.parse_args()
    if (args.mode == "benchmark") != bool(args.validation_session):
        parser.error("Supply --validation-session for benchmark mode only")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
