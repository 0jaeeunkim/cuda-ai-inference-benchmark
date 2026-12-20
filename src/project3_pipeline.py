"""Project 3 offline correctness smokes, with no timing."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import math
import os
import platform
import subprocess
import sys
import traceback
from pathlib import Path

import project3_protocol as p


def cache_policy():
    os.environ.setdefault("HF_HOME", str(p.ROOT / ".cache/huggingface"))
    os.environ.setdefault("HF_HUB_CACHE", str(Path(os.environ["HF_HOME"]) / "hub"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(Path(os.environ["HF_HOME"]) / "datasets"))
    # These must be set before any HF import. No smoke permits a download.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return {key: os.environ[key] for key in (
        "HF_HOME", "HF_HUB_CACHE", "HF_DATASETS_CACHE", "HF_HUB_OFFLINE",
        "HF_DATASETS_OFFLINE", "TOKENIZERS_PARALLELISM")}


def environment_base():
    packages = {}
    for name in ("torch", "transformers", "datasets", "tokenizers", "huggingface-hub"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"recorded_at_utc": p.now(), "status": "not_checked",
            "python": sys.version, "python_executable": sys.executable,
            "platform": platform.platform(), "packages": packages, "cache": cache_policy(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "conda_prefix": os.environ.get("CONDA_PREFIX")}


def configure(environment):
    import torch

    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use the existing cuda-project2 Python environment")
    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    try:
        driver = p.command(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        driver = f"unavailable: {exc}"
    environment.update({
        "cuda_runtime": torch.version.cuda, "driver": driver,
        "gpu_name": gpu.name, "gpu_uuid": str(getattr(gpu, "uuid", "unknown")),
        "compute_capability": list(torch.cuda.get_device_capability()),
        "gpu_memory_bytes": gpu.total_memory, "cuda_arch_list": torch.cuda.get_arch_list(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cpu_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
    })
    if (environment["float32_matmul_precision"] != "highest"
            or environment["cuda_matmul_allow_tf32"] or environment["cudnn_allow_tf32"]):
        raise RuntimeError("FP32 / TF32-off policy mismatch")
    environment["status"] = "cuda_ready"
    return torch


def tensor_hash(tensor):
    return p.digest(tensor.detach().cpu().contiguous().numpy().tobytes())


def token_hash(tokens):
    # Exact Project 2 hash scheme, applied to all 872 rows before selecting N=19.
    return p.json_hash({key: tensor_hash(value) for key, value in sorted(tokens.items())})


def load_workload(torch, count=p.SMOKE_COUNT):
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    pool = load_dataset(p.DATASET_ID, "sst2", split="validation", revision=p.DATASET_REVISION)
    if len(pool) != p.TOTAL or list(pool["idx"]) != list(range(p.TOTAL)):
        raise RuntimeError("SST-2 published sample count/order mismatch")
    labels = list(pool["label"])
    if any(label not in (0, 1) for label in labels):
        raise RuntimeError("Invalid SST-2 labels")
    tokenizer = AutoTokenizer.from_pretrained(
        p.MODEL_ID, revision=p.MODEL_REVISION, use_fast=True, local_files_only=True)
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "right"
    encoded = tokenizer(list(pool["sentence"]), padding="max_length", truncation=True,
                        max_length=p.WIDTH, add_special_tokens=True,
                        return_token_type_ids=False, return_tensors="pt")
    tokens = {key: encoded[key].contiguous() for key in ("input_ids", "attention_mask")}
    if any(value.shape != (p.TOTAL, p.WIDTH) or value.dtype != torch.int64
           or value.device.type != "cpu" for value in tokens.values()):
        raise RuntimeError("Expected CPU int64 [872,64] inputs")
    lengths = p.mask_lengths(tokens["attention_mask"].tolist())
    for i, length in enumerate(lengths):
        ids = tokens["input_ids"][i]
        if (length < 2 or ids[0].item() != tokenizer.cls_token_id
                or ids[length - 1].item() != tokenizer.sep_token_id
                or not bool((ids[length:] == tokenizer.pad_token_id).all())):
            raise RuntimeError(f"Special token / right-padding mismatch at sample {i}")
    full_hash = token_hash(tokens)
    if full_hash != p.INPUT_HASH:
        raise RuntimeError(f"Project 2 full-input hash mismatch: {full_hash}; expected {p.INPUT_HASH}")
    # Recreate from the pinned local cache; do not read or rewrite legacy .pt inputs.
    model = AutoModelForSequenceClassification.from_pretrained(
        p.MODEL_ID, revision=p.MODEL_REVISION, local_files_only=True,
        attn_implementation="sdpa").float().eval()
    if (getattr(model.config, "_commit_hash", None) != p.MODEL_REVISION
            or getattr(model.config, "_attn_implementation", None) != "sdpa"
            or model.config.model_type != "distilbert" or model.config.num_labels != 2
            or model.training or any(value.dtype != torch.float32 for value in model.parameters())):
        raise RuntimeError("Pinned DistilBERT / SDPA / eval / FP32 policy mismatch")
    snapshot = Path(snapshot_download(p.MODEL_ID, revision=p.MODEL_REVISION, local_files_only=True))
    model_files = {}
    for path in sorted(snapshot.iterdir()):
        if path.is_file():
            # Stream large weights instead of allocating another model-sized byte array.
            hasher = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    hasher.update(chunk)
            model_files[path.name] = hasher.hexdigest()
    selected = {key: value[:count].contiguous() for key, value in tokens.items()}
    identity = {
        "model_id": p.MODEL_ID, "model_revision": p.MODEL_REVISION,
        "model_snapshot": str(snapshot), "model_files_sha256": model_files,
        "attention_implementation": model.config._attn_implementation,
        "tokenizer_class": type(tokenizer).__name__, "tokenizer_is_fast": tokenizer.is_fast,
        "tokenizer_requested_revision": p.MODEL_REVISION, "padding_side": tokenizer.padding_side,
        "tokenizer_reported_revision": tokenizer.init_kwargs.get("_commit_hash"),
        "dataset_id": p.DATASET_ID, "dataset_revision": p.DATASET_REVISION,
        "dataset_fingerprint": pool._fingerprint,
        "dataset_content_sha256": p.json_hash([
            {key: pool[i][key] for key in ("idx", "sentence", "label")} for i in range(p.TOTAL)]),
        "full_inputs_sha256": full_hash, "expected_full_inputs_sha256": p.INPUT_HASH,
        "full_shapes": {key: list(value.shape) for key, value in tokens.items()},
        "input_dtype": "int64", "source": "pinned local cache, retokenized all 872 rows",
        "selected_sample_ids": list(range(count)),
        "selected_inputs_sha256": full_hash if count == p.TOTAL else token_hash(selected),
        "lengths": lengths[:count], "labels": labels[:count],
    }
    return model, selected, labels[:count], identity


class DenseRunner:
    """All variants use one supplied stream and persistent contiguous pinned batches.

    H2D -> forward -> D2H are queued on that stream. Host inputs, device inputs,
    and device logits remain referenced until the final device sync, including
    error paths. CPU restoration cannot read the pinned output before that sync.
    """

    def __init__(self, torch, model, tokens, plan, stream, *, inspect=True):
        self.torch, self.model, self.plan, self.stream = torch, model, plan, stream
        self.count = len(tokens["input_ids"])
        self.ids = [i for batch in plan for i in batch.sample_ids]
        self.original_order = self.ids == list(range(self.count))
        if inspect:
            p.inverse_order(self.ids, self.count)
        self.output = torch.empty((self.count, 2), dtype=torch.float32, device="cpu", pin_memory=True)
        if inspect:
            self.output.fill_(float("nan"))
        self.batches, self.layouts = [], []
        offset = 0
        for batch in plan:
            shape = (len(batch.sample_ids), batch.padded_length)
            index = None if self.original_order else torch.tensor(batch.sample_ids, dtype=torch.int64)
            host = {}
            for key, value in tokens.items():
                # A [:,:L] view has stride 64. Explicitly pack into pinned [B,L].
                selected = value[offset:offset + shape[0]] if index is None else value.index_select(0, index)
                source = selected[:, :batch.padded_length]
                packed = torch.empty(shape, dtype=torch.int64, device="cpu", pin_memory=True)
                packed.copy_(source)
                if inspect and (not packed.is_contiguous() or not packed.is_pinned()
                                or not torch.equal(packed, source)):
                    raise RuntimeError("Packed H2D input lost contiguity, pinning or token values")
                host[key] = packed
            destination = self.output[offset:offset + shape[0]]
            if inspect and (not destination.is_contiguous() or not destination.is_pinned()):
                raise RuntimeError("D2H destination must be contiguous and pinned")
            self.batches.append((host, destination))
            if inspect:
                self.layouts.append({**batch.record(), "inputs": {
                    key: {"shape": list(value.shape), "stride": list(value.stride()),
                          "contiguous": value.is_contiguous(), "pinned": value.is_pinned(),
                          "dtype": str(value.dtype)} for key, value in host.items()},
                    "output_pinned": destination.is_pinned(), "output_shape": list(destination.shape)})
            offset += shape[0]

    def allocate_device_batches(self):
        torch = self.torch
        return [{key: torch.empty(value.shape, dtype=value.dtype, device="cuda")
                 for key, value in host.items()} for host, _ in self.batches]

    def forward_batches(self, before_forward=None, device_batches=None, *, inspect=False):
        """Run H2D, forward and D2H, then make the processing-order output visible to the CPU."""
        torch = self.torch
        retained, observed = [], []
        try:
            with torch.inference_mode(), torch.cuda.stream(self.stream):
                for batch_index, (host, destination) in enumerate(self.batches):
                    if device_batches is None:
                        device = {key: torch.empty(value.shape, dtype=value.dtype, device="cuda")
                                  for key, value in host.items()}
                        retained.append(device)
                    else:
                        device = device_batches[batch_index]
                    for key, value in host.items():
                        device[key].copy_(value, non_blocking=True)
                    if before_forward is not None:
                        before_forward(batch_index)
                    logits = self.model(**device).logits
                    retained.append(logits)
                    if inspect:
                        if logits.dtype != torch.float32 or tuple(logits.shape) != tuple(destination.shape):
                            raise RuntimeError("Model output must be FP32 [actual_batch,2]")
                        observed.append({"input_shape": list(device["input_ids"].shape),
                                         "logits_shape": list(logits.shape),
                                         "stream_id": self.stream.cuda_stream})
                    destination.copy_(logits, non_blocking=True)
        finally:
            # Device references and pinned buffers live until this completes.
            torch.cuda.synchronize()
        return observed

    def restore_output(self, *, force=False):
        if self.original_order and not force:
            return self.output
        ids = self.torch.tensor(self.ids, dtype=self.torch.int64)
        return self.output.new_empty(self.output.shape).index_copy_(0, ids, self.output)

    def run(self, before_forward=None):
        torch = self.torch
        torch.cuda.synchronize()
        observed = self.forward_batches(before_forward, inspect=True)
        inverse = torch.tensor(p.inverse_order(self.ids, self.count), dtype=torch.int64)
        restored = self.output.index_select(0, inverse).contiguous()
        return restored, {"processing_order": self.ids, "coverage": p.coverage(self.ids, self.count),
                          "batches": self.layouts, "observed": observed,
                          "batch_sizes": [len(batch.sample_ids) for batch in self.plan],
                          "token_slots": sum(len(batch.sample_ids) * batch.padded_length
                                             for batch in self.plan),
                          "completion": "device synchronized before CPU restoration"}


def compare(torch, output, reference, ids, count):
    result = {"passed": False, "shape": list(output.shape), "dtype": str(output.dtype),
              "device": output.device.type, "coverage": p.coverage(ids, count),
              "atol": p.ATOL, "rtol": p.RTOL, "first_mismatch": None,
              "max_abs_error": None, "max_relative_error": None,
              "finite": False, "logits_allclose": False, "prediction_match": False}
    shape_ok = tuple(output.shape) == tuple(reference.shape) == (count, 2)
    dtype_ok = output.dtype == reference.dtype == torch.float32
    cpu_ok = output.device.type == reference.device.type == "cpu"
    result.update({"shape_ok": shape_ok, "dtype_ok": dtype_ok, "cpu_ok": cpu_ok})
    if not (shape_ok and dtype_ok and cpu_ok and result["coverage"]):
        result["failure_reason"] = "Shape, dtype, device or coverage mismatch"
        return result
    finite = torch.isfinite(output) & torch.isfinite(reference)
    close = torch.isclose(output, reference, atol=p.ATOL, rtol=p.RTOL)
    predicted, expected = output.argmax(-1), reference.argmax(-1)
    prediction_ok = predicted == expected
    result.update({"finite": bool(finite.all()), "logits_allclose": bool(close.all()),
                   "prediction_match": bool(prediction_ok.all()),
                   "output_sha256": tensor_hash(output)})
    if result["finite"]:
        error = (output - reference).abs()
        result["max_abs_error"] = float(error.max())
        result["max_relative_error"] = float((error / reference.abs().clamp_min(
            torch.finfo(torch.float32).tiny)).max())
        # Avoid non-finite JSON even for extreme finite FP32 test values.
        for key in ("max_abs_error", "max_relative_error"):
            if not math.isfinite(result[key]):
                result[key] = None
    bad = (~finite) | (~close) | (~prediction_ok[:, None])
    if bool(bad.any()):
        sample_id, column = bad.nonzero()[0].tolist()
        actual, expected_value = float(output[sample_id, column]), float(reference[sample_id, column])
        result["first_mismatch"] = {
            "sample_id": sample_id, "logit_column": column,
            "actual": actual if math.isfinite(actual) else None,
            "expected": expected_value if math.isfinite(expected_value) else None,
            "actual_repr": repr(actual), "expected_repr": repr(expected_value),
            "actual_prediction": int(predicted[sample_id]),
            "expected_prediction": int(expected[sample_id]),
        }
    result["passed"] = result["finite"] and result["logits_allclose"] and result["prediction_match"]
    if not result["passed"]:
        result["failure_reason"] = "Non-finite logits, tolerance failure or argmax mismatch"
    return result


def run_smoke(args):
    milestone = {"smoke": "M1", "m2-smoke": "M2", "m3-smoke": "M3"}[args.mode]
    session = p.start_session()
    metadata = {"session_id": session.name, "started_at_utc": p.now(), "status": "running",
                "command": [sys.executable, *sys.argv], "working_directory": str(Path.cwd()),
                "mode": args.mode, "policy": {**p.POLICY, "milestone": milestone},
                "stage": "environment"}
    environment = {}
    summary = {"status": "running", "passed": False, "sample_count": p.SMOKE_COUNT,
               "batch_size": p.SMOKE_BATCH, "variants": {}, "failure_reason": None}
    if milestone == "M2":
        metadata["policy"].update({"reference": "V1", "variants": ["V1", "V3"]})
    if milestone == "M3":
        metadata["policy"].update({"references": {"V4": "V3", "V5": "V2"},
                                   "v5_kernel": args.v5_kernel, "window": p.SMOKE_COUNT})
        summary["milestone"] = milestone
    p.write_json(session / "metadata.json", metadata)
    p.write_json(session / "summary.json", summary)
    try:
        environment.update(environment_base())
        p.write_json(session / "environment.json", environment)
        metadata["source"] = p.provenance()
        torch = configure(environment)
        p.write_json(session / "environment.json", environment)
        if milestone == "M3":
            metadata["stage"] = "build"
            p.write_json(session / "metadata.json", metadata)
            environment["packages"]["cuda-bindings"] = importlib.metadata.version("cuda-bindings")
            from project3_cuda import compile_kernels
            from project3_m3 import check_copies, check_m3

            stream = torch.cuda.Stream()
            metadata["stream_id"] = stream.cuda_stream
            print("M3: compiling CUDA C++ with NVRTC", flush=True)
            kernels, metadata["build"] = compile_kernels()
            metadata["stage"] = "kernel_checks"
            p.write_json(session / "metadata.json", metadata)
            summary["kernel_checks"] = check_copies(kernels, stream)
            p.write_json(session / "summary.json", summary)
            if not summary["kernel_checks"]["passed"]:
                raise RuntimeError("CUDA copy mismatch; inspect kernel_checks in summary.json")
            print("M3: exact kernel copies and input guards passed", flush=True)
        metadata["stage"] = "workload"
        p.write_json(session / "metadata.json", metadata)
        model, tokens, labels, workload = load_workload(torch)
        metadata["workload"] = workload
        if milestone == "M3":
            metadata["stage"] = "smoke"
            p.write_json(session / "metadata.json", metadata)
            check_m3(model.to("cuda").eval(), tokens, workload["lengths"], stream,
                     session, summary, kernels, args.v5_kernel)
            environment["status"] = "smoke_passed"
            metadata.update({"status": "passed", "stage": "complete"})
            print("M3 smoke passed: kernel copies, model launches, logits and predictions", flush=True)
            return 0
        if args.mode == "m2-smoke":
            from project3_m2 import check_m2

            metadata["stage"] = "smoke"
            p.write_json(session / "metadata.json", metadata)
            model = model.to("cuda").eval()
            stream = torch.cuda.Stream()
            metadata["stream_id"] = stream.cuda_stream
            check_m2(torch, model, tokens, workload["lengths"], stream, session, summary)
            if not summary["passed"]:
                raise RuntimeError("M2 correctness failed; inspect summary.json")
            environment["status"] = "smoke_passed"
            metadata.update({"status": "passed", "stage": "complete"})
            print("M2 smoke passed: V1/V3 logits, six valid hidden states and FFN token counts", flush=True)
            return 0
        window = p.SMOKE_COUNT if args.window == "full" else int(args.window)
        plans = {variant: p.make_plan(workload["lengths"], p.SMOKE_BATCH, variant,
                                     window if variant == "V2" else None) for variant in p.VARIANTS}
        summary.update({"window": window, "lengths": workload["lengths"], "labels": labels,
                        "input_hash_matches_project2": workload["full_inputs_sha256"] == p.INPUT_HASH})
        summary["variants"] = {
            variant: {"status": "not_run", "passed": False,
                      "batch_sizes": [len(batch.sample_ids) for batch in plan],
                      "batches": [batch.record() for batch in plan],
                      "token_slots": sum(batch.record()["token_slots"] for batch in plan),
                      "processing_order": [i for batch in plan for i in batch.sample_ids],
                      "coverage": p.coverage([i for batch in plan for i in batch.sample_ids],
                                             p.SMOKE_COUNT)} for variant, plan in plans.items()}
        metadata["stage"] = "smoke"
        p.write_json(session / "metadata.json", metadata)
        p.write_json(session / "summary.json", summary)
        model = model.to("cuda").eval()
        stream = torch.cuda.Stream()
        metadata["stream_id"] = stream.cuda_stream
        outputs = {}
        for variant in p.VARIANTS:
            metadata["active_variant"] = variant
            summary["variants"][variant]["status"] = "running"
            p.write_json(session / "metadata.json", metadata)
            p.write_json(session / "summary.json", summary)
            runner = DenseRunner(torch, model, tokens, plans[variant], stream)
            output, evidence = runner.run()
            outputs[variant] = output
            reference = outputs["V0"]
            validation = compare(torch, output, reference, evidence["processing_order"], p.SMOKE_COUNT)
            evidence["validation"] = validation
            evidence["expected_batch_sizes"] = [8, 8, 3]
            evidence["batch_sizes_match"] = evidence["batch_sizes"] == [8, 8, 3]
            evidence["passed"] = validation["passed"] and evidence["batch_sizes_match"]
            evidence["status"] = "passed" if evidence["passed"] else "failed"
            summary["variants"][variant] = evidence
            p.write_json(session / "summary.json", summary)
            torch.save({"sample_ids": list(range(p.SMOKE_COUNT)), "labels": labels,
                        "logits": outputs}, session / "logits.pt")
            if not evidence["passed"]:
                raise RuntimeError(f"{variant} correctness failed; inspect summary.json")
        summary.update({"status": "passed", "passed": True})
        environment["status"] = "smoke_passed"
        metadata.update({"status": "passed", "stage": "complete"})
        print("M1 smoke passed: V0/V1/V2; batches [8,8,3]; no performance measurements", flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        status = "blocked" if metadata["stage"] in ("environment", "build", "workload") else "failed"
        reason = f"{type(exc).__name__}: {exc}"
        metadata.update({"status": status, "error": reason})
        summary.update({"status": status, "passed": False, "failure_reason": reason})
        active = metadata.get("active_variant")
        if active is not None:
            summary["variants"][active].update({"status": "failed", "passed": False,
                                                "failure_reason": reason})
        environment.update({"status": status, "error": reason})
        (session / "error.txt").write_text(traceback.format_exc())
        print(f"{milestone} {status}: {reason}\nEvidence: {session}", file=sys.stderr, flush=True)
        return 1
    finally:
        metadata["ended_at_utc"] = p.now()
        p.write_json(session / "environment.json", environment)
        p.write_json(session / "summary.json", summary)
        p.write_json(session / "metadata.json", metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "m2-smoke", "m3-smoke"), default="smoke")
    parser.add_argument("--v5-kernel", choices=("a", "b", "c", "all"), default=None,
                        help="M3 only: V5 CUDA variant to validate (default: all)")
    parser.add_argument("--window", default="full", help="V2 W: full (19) or a positive multiple of B=8")
    args = parser.parse_args()
    if args.mode != "m3-smoke" and args.v5_kernel is not None:
        parser.error("--v5-kernel applies to M3 only")
    args.v5_kernel = args.v5_kernel or "all"
    if args.mode != "smoke" and args.window != "full":
        parser.error("--window applies to M1 smoke only")
    if args.window != "full":
        try:
            window = int(args.window)
        except ValueError:
            parser.error("--window must be full or an integer")
        if window <= 0 or (window != p.SMOKE_COUNT and window % p.SMOKE_BATCH):
            parser.error("--window must equal 19 or be a positive multiple of 8")
    return run_smoke(args)


if __name__ == "__main__":
    raise SystemExit(main())
