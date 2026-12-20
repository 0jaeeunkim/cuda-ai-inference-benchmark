"""M3 kernel copies and the B=8, N=19 model smoke. No timing."""

import torch

import project3_protocol as p
from project3_compaction import CompactFFN, run_with_ffns, valid_token_index
from project3_cuda import BatchRows, CudaFFN, KERNELS
from project3_pipeline import DenseRunner, compare


def expect_rejection(operation, reason):
    try:
        operation()
    except ValueError as exc:
        if reason in str(exc):
            return
        raise
    raise RuntimeError(f"Missing input guard: {reason}")


def copy_reference(hidden, valid):
    # Independent PyTorch oracle. Distinct, negated values isolate the Scatter check.
    flat = hidden.flatten(0, 1)
    gathered = flat[valid]
    compact = -gathered
    restored = torch.zeros_like(flat)
    restored[valid] = compact
    return gathered, compact, restored.view_as(hidden)


def exact_copy_flags(expected_gather, expected_restore, gather, restore):
    flags = {}
    for name, actual, expected in (("gather", gather(), expected_gather),
                                   ("scatter_and_padding", restore(), expected_restore)):
        if actual.shape != expected.shape or actual.dtype != expected.dtype or actual.device != expected.device:
            flags[name] = expected.new_zeros((), dtype=torch.bool)
        else:
            flags[name] = (actual == expected).all()
    return flags


def read_copy_flags(flags, stream):
    with torch.cuda.stream(stream):
        host_flags = torch.empty(len(flags), dtype=torch.bool, pin_memory=True)
        host_flags.copy_(torch.stack(list(flags.values())), non_blocking=True)
    stream.synchronize()
    return dict(zip(flags, host_flags.tolist()))


@torch.inference_mode()
def check_copies(kernels, stream):
    cases = {"all_valid": (8, list(range(8))), "high_padding": (128, [0, 1, 64, 65]),
             "edges": (9, [8, 0, 3]), "one": (1, [0]), "empty": (5, [])}
    for values in ([0, 0], [-1], [2]):
        expect_rejection(lambda: BatchRows(torch.tensor(values), 2, True), "Duplicate or out-of-range")

    flags = {}
    prepared = {name: BatchRows(torch.tensor(values, dtype=torch.int64), slots, True)
                for name, (slots, values) in cases.items()}
    with torch.cuda.stream(stream):
        for name, rows in prepared.items():
            rows.upload()
            slots = rows.slots
            x = torch.arange(1, slots * 768 + 1, dtype=torch.float32, device="cuda").view(1, slots, 768)
            expected_gather, compact, expected_scatter = copy_reference(x, rows.valid)
            for mode in KERNELS:
                exact = exact_copy_flags(
                    expected_gather, expected_scatter,
                    lambda: kernels.gather(x, rows, mode),
                    lambda: kernels.scatter(compact, rows, x.shape, mode))
                flags.update({f"{name}/{mode}/{op}": flag for op, flag in exact.items()})

        rows = prepared["one"]
        offset = torch.empty(769, device="cuda", dtype=torch.float32)[1:].view(1, 1, 768)
        expect_rejection(lambda: kernels.gather(offset, rows, "b"), "16-byte alignment")
        for mode in ("b", "c"):
            expect_rejection(lambda: kernels.scatter(offset[0], rows, offset.shape, mode), "16-byte alignment")
        strided = torch.empty(1536, device="cuda", dtype=torch.float32)[::2].view(1, 1, 768)
        expect_rejection(lambda: kernels.gather(strided, rows, "a"), "contiguous")
        expect_rejection(lambda: kernels.gather(offset[:, :, :-1], rows, "a"), "[B,L,768]")
    checks = read_copy_flags(flags, stream)
    return {"passed": all(checks.values()), "exact": checks,
            "invalid_indices_rejected": True, "misaligned_float4_rejected": True,
            "wrong_width_and_stride_rejected": True}


def run_compact(runner, rows, kernels, mode):
    blocks = runner.model.distilbert.transformer.layer
    if mode is None:  # V3 reference
        wrappers = [CompactFFN(block.ffn).eval() for block in blocks]
    else:
        wrappers = [CudaFFN(block.ffn, kernels, mode, layer).eval()
                    for layer, block in enumerate(blocks, 1)]

    def before_forward(batch):
        for wrapper in wrappers:
            if mode is None:
                wrapper.valid_index = rows[batch].valid
            else:
                wrapper.rows = rows[batch]

    return run_with_ffns(runner, wrappers, before_forward)


def check_launches(calls, plan, mode, stream):
    # Each of the six actual FFN wrappers must submit the expected pair per batch.
    gather, restore = KERNELS[mode]
    expected = []
    for batch in plan:
        restore_grid = batch.record()["token_slots"] if mode == "c" else batch.valid_tokens
        for layer in range(1, 7):
            expected.append((layer, gather, batch.valid_tokens, stream.cuda_stream))
            expected.append((layer, restore, restore_grid, stream.cuda_stream))
    return {"passed": calls == expected, "count": len(calls),
            "columns": ["block", "kernel", "grid_x", "stream"], "calls": calls}


def check_m3(model, tokens, lengths, stream, session, summary, kernels, v5_kernel):
    blocks = model.distilbert.transformer.layer
    if len(blocks) != 6 or any(block.ffn.chunk_size_feed_forward != 0 for block in blocks):
        raise RuntimeError("Expected the six unchunked DistilBERT FFNs")
    summary.update({"lengths": lengths, "window": p.SMOKE_COUNT, "v5_kernel": v5_kernel})
    outputs = {}
    for family, reference in (("V4", "V3"), ("V5", "V2")):
        modes = tuple(KERNELS) if family == "V4" or v5_kernel == "all" else (v5_kernel,)
        plan = (p.make_plan(lengths, p.SMOKE_BATCH, "V1") if family == "V4"
                else p.make_plan(lengths, p.SMOKE_BATCH, "V2", window=p.SMOKE_COUNT))
        runner = DenseRunner(torch, model, tokens, plan, stream)
        # One CPU preparation and upload per batch. V3 and all V4 modes use the same indices.
        rows = [BatchRows(valid_token_index(host["attention_mask"]), host["attention_mask"].numel(),
                          need_inverse="c" in modes) for host, _ in runner.batches]
        with torch.cuda.stream(stream):
            for row in rows:
                row.upload()

        for mode in (None, *modes):
            name = reference if mode is None else f"{family}-{mode}"
            summary["active_variant"] = name
            p.write_json(session / "summary.json", summary)
            runner.output.fill_(float("nan"))  # previous pass is synchronized and restored
            kernels.calls.clear()
            if name == "V2":
                output, evidence = runner.run()
            else:
                output, evidence = run_compact(runner, rows, kernels, mode)
            outputs[name] = output
            validation = compare(torch, output, outputs[reference], evidence["processing_order"], p.SMOKE_COUNT)
            record = {"reference": reference, "validation": validation,
                      "batch_sizes": evidence["batch_sizes"], "processing_order": evidence["processing_order"],
                      "passed": validation["passed"] and evidence["batch_sizes"] == [8, 8, 3]}
            if mode is None:
                record["batches"] = [batch.record() for batch in plan]
                record["passed"] &= not kernels.calls
            else:
                record["launches"] = check_launches(kernels.calls.copy(), plan, mode, stream)
                record["passed"] &= record["launches"]["passed"]
                if mode == "c":
                    record["inverse_bytes_per_batch"] = [r.inverse.nbytes for r in rows]
            summary["variants"][name] = record
            p.write_json(session / "summary.json", summary)
            torch.save({"sample_ids": list(range(p.SMOKE_COUNT)), "logits": outputs}, session / "logits.pt")
            if not record["passed"]:
                raise RuntimeError(f"{name} correctness or launch check failed against {reference}")
            print(f"{name} passed (reference {reference}, custom launches {len(kernels.calls)})", flush=True)
    summary.update({"status": "passed", "passed": True})
