"""Capture one CUDA profile per representative M4-4 condition."""

import csv
import importlib.metadata
import json
import math
import sys
import traceback
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import project3_protocol as p
from project3_m4_2 import elapsed_ms, gpu_processes, make_wrappers, prepare_pass
from project3_pipeline import configure, environment_base, load_workload
from project3_profile_report import analysis_tables, observed_deltas, write_tables
from project3_profile_trace import TRACE_FIELDS, read_trace, summarize_trace


BATCH_SIZE, WARMUPS = 64, 3
M42 = "2026-12-19T082508.343669_0000_3f4e54e4"
M43 = "2026-12-19T085748.847251_0000_b97a50eb"
PROFILES = (
    ("P1", "V1", None, M42, "b64/V1"),
    ("P2", "V2", 872, M42, "b64/V2"),
    ("P3", "V3", None, M42, "b64/V3"),
    ("P4", "V4", None, M42, "b64/V4"),
    ("P5", "V5", 872, M42, "b64/V5"),
    ("P6", "V2", 128, M43, "V2/w128"),
    ("P7", "V2", 256, M43, "V2/w256"),
)


def read_references(workload):
    evidence = {}
    for name in (M42, M43):
        session = p.RESULTS / name
        metadata = json.loads((session / "metadata.json").read_text())
        correctness = json.loads((session / "correctness.json").read_text())
        if metadata["status"] != "passed" or not correctness["passed"]:
            raise RuntimeError(f"Expected a passed correctness reference in {session}")
        for field in ("full_inputs_sha256", "labels", "model_files_sha256", "attention_implementation"):
            if metadata["workload"][field] != workload[field]:
                raise RuntimeError(f"{field} differs from the passed reference in {session}")
        evidence[name] = correctness["conditions"]
    return evidence


@contextmanager
def mark_model(torch, model, wrappers, kernels, variant, shapes):
    import project3_compaction as compact

    def mark_call(function, tag):
        @wraps(function)
        def marked(*args, **kwargs):
            with torch.profiler.record_function(f"p3/{tag}"):
                return function(*args, **kwargs)
        return marked

    with ExitStack() as cleanup:
        def mark_module(module, tag, layer, linear=None):
            ranges = []
            batches = 0

            def enter(_module, args):
                nonlocal batches
                annotation = torch.profiler.record_function(f"p3/{tag}/{layer}")
                annotation.__enter__()
                ranges.append(annotation)
                if linear is not None:
                    shape = list(args[0].shape)
                    shapes.append({"layer": layer, "batch": batches, "module": linear,
                                   "input_shape": shape, "m": math.prod(shape[:-1]),
                                   "k": module.in_features, "n": module.out_features})
                    batches += 1

            def leave(_module, _args, _output):
                if ranges:
                    ranges.pop().__exit__(None, None, None)

            cleanup.callback(module.register_forward_pre_hook(enter).remove)
            cleanup.callback(module.register_forward_hook(leave, always_call=True).remove)

        for layer, block in enumerate(model.distilbert.transformer.layer, 1):
            attention, ffn = block.attention, block.ffn
            mark_module(block, "block", layer)
            mark_module(attention, "attention_context", layer)
            mark_module(wrappers[layer - 1] if wrappers else ffn, "ffn_context", layer)
            for name in ("q_lin", "k_lin", "v_lin"):
                mark_module(getattr(attention, name), "qkv", layer, name)
            mark_module(attention.out_lin, "projection", layer, "out_lin")
            mark_module(ffn.lin1, "linear1", layer, "lin1")
            mark_module(ffn.activation, "gelu", layer)
            mark_module(ffn.lin2, "linear2", layer, "lin2")
            mark_module(block.sa_layer_norm, "residual", layer)
            mark_module(block.output_layer_norm, "residual", layer)

        if variant == "V3":
            cleanup.enter_context(patch.object(compact, "gather_tokens", mark_call(compact.gather_tokens, "gather")))
            cleanup.enter_context(patch.object(compact, "scatter_tokens", mark_call(compact.scatter_tokens, "restore")))
        elif variant in ("V4", "V5"):
            cleanup.enter_context(patch.object(kernels, "gather", mark_call(kernels.gather, "gather")))
            cleanup.enter_context(patch.object(kernels, "scatter", mark_call(kernels.scatter, "restore")))
        yield


def capture(torch, model, tokens, stream, wrappers, kernels, variant, window, trace):
    from project3_compaction import use_ffns

    shapes = []
    for _ in range(WARMUPS):
        elapsed_ms(torch, model, tokens, BATCH_SIZE, variant, stream, wrappers, None, window=window)
    kernels.calls.clear()
    with torch.inference_mode(), mark_model(torch, model, wrappers, kernels, variant, shapes):
        with use_ffns(model, wrappers), patch.object(kernels, "record_calls", True):
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as prof:
                with torch.profiler.record_function("p3/application"):
                    prepared = prepare_pass(torch, model, tokens, BATCH_SIZE, variant, stream, window=window)
                    prepared.forward(wrappers)
                    logits = prepared.runner.restore_output(force=window is not None)
            prof.export_chrome_trace(str(trace))
    submitted = Counter(name for _, name, _, _ in kernels.calls)
    kernels.calls.clear()
    if (logits.device.type != "cpu" or logits.dtype != torch.float32
            or logits.shape != (p.TOTAL, 2) or not bool(torch.isfinite(logits).all())):
        raise RuntimeError("Profiled output does not satisfy the CPU FP32 logits contract")
    return prepared, shapes, submitted


def verify_workload(prepared, shapes, reference):
    runner = prepared.runner
    valid_per_batch = [int(host["attention_mask"].sum()) for host, _ in runner.batches]
    sizes = [len(batch.sample_ids) for batch in runner.plan]
    attention = [size * batch.padded_length for size, batch in zip(sizes, runner.plan)]
    ffn = valid_per_batch if prepared.rows else attention
    if (runner.ids != reference["processing_order"] or sizes != reference["batch_sizes"]
            or attention != reference["attention_slots_per_batch"] or ffn != reference["ffn_tokens_per_batch"]
            or sum(valid_per_batch) != reference["valid_tokens"]):
        raise RuntimeError("Profiled batch layout or token counts differ from the passed experiment")
    observed = {}
    for item in shapes:
        key = (item["layer"], item["batch"], item["module"])
        if key in observed:
            raise RuntimeError(f"Repeated GEMM input marker {key}")
        observed[key] = item["m"]
    expected = {(layer, batch, name): (ffn if name in ("lin1", "lin2") else attention)[batch]
                for layer in range(1, 7) for batch in range(len(sizes))
                for name in ("q_lin", "k_lin", "v_lin", "out_lin", "lin1", "lin2")}
    if observed != expected:
        raise RuntimeError("Actual GEMM input rows do not match the benchmark batch layout")
    return {"matches_reference": True, "batch_sizes": sizes, "valid_tokens": sum(valid_per_batch),
            "attention_slots": sum(attention), "ffn_input_tokens": sum(ffn),
            "attention_slots_per_batch": attention, "ffn_tokens_per_batch": ffn}


def issues_for(variant, metrics, batch_count):
    required = ["qkv", "attention", "projection", "linear1", "gelu", "linear2", "residual"]
    if variant in ("V3", "V4", "V5"):
        required.extend(("gather", "restore"))
    categories = metrics["categories"]
    issues = [f"No attributed {tag} GPU activity" for tag in required if categories[tag]["gpu_ms"] <= 0]
    if any(categories[tag]["gemm_kernel_count"] == 0 for tag in ("linear1", "linear2")):
        issues.append("FFN GEMM launches could not be identified for both linear layers")
    if variant == "V3" and sum(metrics["restore_initialization"].values()) == 0:
        issues.append("V3 Restore zero initialization could not be attributed")
    if any(metrics["transfers"][key]["count"] < batch_count for key in ("H2D", "D2H")):
        issues.append("Missing input or output CUDA copy activities")
    if variant in ("V4", "V5"):
        expected = {"gather_float4": 6 * batch_count, "restore_float4": 6 * batch_count}
        metrics["custom_cuda"]["expected"] = expected
        if any(metrics["custom_cuda"][key] != expected
               for key in ("submitted", "seen_in_trace", "attributed_in_trace")):
            issues.append("Custom CUDA submission, trace or correlation count is incomplete")
    return issues


def run_profiles(torch, model, tokens, stream, kernels, session, wrappers, references, summary, metadata):
    traces = session / "traces"
    traces.mkdir()
    shape_fields = ("profile", "layer", "batch", "module", "input_shape", "m", "k", "n")
    with (session / "kernel_events.csv").open("x", encoding="utf-8", newline="") as raw, \
         (session / "gemm_shapes.csv").open("x", encoding="utf-8", newline="") as shape_file:
        events, shape_rows = csv.DictWriter(raw, TRACE_FIELDS), csv.DictWriter(shape_file, shape_fields)
        events.writeheader()
        shape_rows.writeheader()
        for profile, variant, window, source, key in PROFILES:
            metadata.update({"stage": "capture", "active_profile": profile})
            p.write_json(session / "metadata.json", metadata)
            print(f"{profile} {variant} W={window if window is not None else 'n/a'}  capturing one 872-sample pass",
                  flush=True)
            trace = traces / f"{profile}.json"
            prepared, shapes, submitted = capture(torch, model, tokens, stream, wrappers[variant],
                                                  kernels, variant, window, trace)
            layout = verify_workload(prepared, shapes, references[source][key])
            del prepared
            metadata["stage"] = "trace_analysis"
            p.write_json(session / "metadata.json", metadata)
            records = read_trace(trace, profile)
            events.writerows(records)
            raw.flush()
            shape_rows.writerows({"profile": profile, **row} for row in shapes)
            shape_file.flush()
            metrics = summarize_trace(records, submitted)
            del records
            issues = issues_for(variant, metrics, len(layout["batch_sizes"]))
            summary["profiles"][profile] = {"variant": variant, "window": window, "reference_session": source,
                                             "reference_condition": key, "trace": str(trace.relative_to(session)),
                                             "layout": layout, "issues": issues, **metrics}
            p.write_json(session / "summary.json", summary)
            print(f"{profile}  {metrics['kernel_count']} kernels, "
                  f"{metrics['unclassified_pct']:.2f}% Others / Unclassified", flush=True)
            for issue in issues:
                print(f"{profile}  {issue}", flush=True)


def main():
    session = p.start_session()
    metadata = {"milestone": "M4-4", "session_id": session.name, "status": "running", "stage": "environment",
                "started_at_utc": p.now(), "working_directory": str(Path.cwd()), "command": [sys.executable, *sys.argv],
                "batch_size": BATCH_SIZE, "warmups": WARMUPS, "profiled_passes_per_condition": 1,
                "activities": ["CPU", "CUDA"], "custom_kernel": "V4-c", "conditions": PROFILES,
                "policy": {**p.POLICY, "milestone": "M4-4", "timing": "Kineto device activity durations"}}
    environment = {}
    summary = {"status": "running", "profiles": {},
               "ratio_denominator": "sum of kernel and memset durations within one captured Application pass",
               "application_e2e_ms": None,
               "interpretation": "Device duration sums are diagnostic. CPU preparation, launch gaps and other "
                                 "unattributed E2E costs cannot be inferred from these sums."}
    p.write_json(session / "metadata.json", metadata)
    try:
        environment = environment_base()
        torch = configure(environment)
        environment["gpu_processes_at_start"] = gpu_processes(environment["gpu_uuid"])
        if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
            raise RuntimeError("PyTorch Profiler CUDA activity is unavailable")
        environment["packages"]["cuda-bindings"] = importlib.metadata.version("cuda-bindings")
        metadata.update({"source": p.provenance(), "stage": "build"})
        p.write_json(session / "metadata.json", metadata)
        from project3_cuda import compile_kernels

        stream = torch.cuda.Stream()
        kernels, metadata["build"] = compile_kernels()
        kernels.record_calls = False
        metadata.update({"stage": "workload", "stream_id": stream.cuda_stream})
        p.write_json(session / "metadata.json", metadata)
        model, tokens, _, workload = load_workload(torch, count=p.TOTAL)
        model = model.to("cuda").eval()
        metadata["workload"] = workload
        references = read_references(workload)
        wrappers = make_wrappers(model, kernels)
        run_profiles(torch, model, tokens, stream, kernels, session, wrappers, references, summary, metadata)
        metadata["stage"] = "report"
        summary["tables"] = analysis_tables(summary["profiles"])
        summary["observed_deltas"] = observed_deltas(summary["profiles"], summary["tables"])
        write_tables(session, summary["profiles"], summary["tables"])
        if any(profile["issues"] for profile in summary["profiles"].values()):
            summary["status"] = "incomplete"
            raise RuntimeError("One or more required GPU measurements are incomplete. See summary.json.")
        summary["status"] = "passed"
        metadata.update({"stage": "complete", "status": "passed"})
        environment["status"] = "profiling_passed"
        print("M4-4 profiling passed", flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        error = f"{type(exc).__name__}: {exc}"
        status = "incomplete" if summary["status"] == "incomplete" else "failed"
        summary.update({"status": status, "error": error})
        metadata.update({"status": status, "error": error})
        (session / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print(f"M4-4 {status} during {metadata['stage']}: {exc}\nEvidence: {session}", file=sys.stderr, flush=True)
        return 1
    finally:
        metadata["ended_at_utc"] = p.now()
        p.write_json(session / "summary.json", summary)
        p.write_json(session / "metadata.json", metadata)
        p.write_json(session / "environment.json", environment)


if __name__ == "__main__":
    raise SystemExit(main())
