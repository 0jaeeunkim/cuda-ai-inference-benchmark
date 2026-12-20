"""Small V1/V3 checks using M1 batches, copies, completion and logits validation."""

from functools import partial
from math import prod

import project3_protocol as p
from project3_compaction import CompactFFN, run_with_ffns, valid_token_index
from project3_pipeline import DenseRunner, compare


def run_variant(torch, model, runner, indices, compact):
    blocks = model.distilbert.transformer.layer
    originals = [block.ffn for block in blocks]
    wrappers = [CompactFFN(ffn).eval() for ffn in originals] if compact else []
    hidden = [[torch.empty((index.numel(), model.config.dim), dtype=torch.float32,
                           device="cpu", pin_memory=True) for _ in range(6)] for index in indices]
    ffn_shapes = [[None] * 6 for _ in runner.plan]
    reused = [[False] * 6 for _ in runner.plan]
    retained, handles = [], []
    current_batch = 0

    def before_forward(batch_index):
        nonlocal current_batch
        current_batch = batch_index
        for wrapper in wrappers:
            wrapper.valid_index = indices[batch_index]  # same tensor for all six blocks

    def capture_input(layer, module, args):
        # Observe the real first Linear input, after V3 gather. Shape reads do not sync CUDA.
        ffn_shapes[current_batch][layer] = list(args[0].shape)

    def capture_hidden(layer, module, args, output):
        # Installed DistilBERT blocks return the tensor after residual + LayerNorm.
        valid = output.flatten(0, 1).index_select(0, indices[current_batch])
        hidden[current_batch][layer].copy_(valid, non_blocking=True)
        retained.append(valid)  # keep D2H source alive through DenseRunner's final sync
        if compact:
            reused[current_batch][layer] = wrappers[layer].valid_index is indices[current_batch]

    try:
        for layer, (block, original) in enumerate(zip(blocks, originals)):
            handles.append(original.lin1.register_forward_pre_hook(partial(capture_input, layer)))
            handles.append(block.register_forward_hook(partial(capture_hidden, layer)))
        output, evidence = run_with_ffns(runner, wrappers, before_forward)
    finally:
        for handle in handles:
            handle.remove()
    evidence.update({"ffn_input_shapes": ffn_shapes, "shared_index_per_layer": reused if compact else None})
    return output, evidence, hidden


def compare_hidden(torch, actual, reference, cpu_index, batch):
    shape_ok = actual.shape == reference.shape and actual.shape[0] == cpu_index.numel()
    result = {"passed": False, "shape_ok": shape_ok, "finite": False,
              "atol": p.ATOL, "rtol": p.RTOL, "max_abs_error": None, "first_mismatch": None}
    if not shape_ok:
        return result
    finite = torch.isfinite(actual) & torch.isfinite(reference)
    close = torch.isclose(actual, reference, atol=p.ATOL, rtol=p.RTOL)
    result["finite"] = bool(finite.all())
    result["passed"] = result["finite"] and bool(close.all())
    if result["finite"]:
        result["max_abs_error"] = float((actual.double() - reference.double()).abs().max())
    bad = (~finite) | (~close)
    if bool(bad.any()):
        row, channel = bad.nonzero()[0].tolist()
        flat = int(cpu_index[row])  # CPU only, after the final device sync
        result["first_mismatch"] = {
            "sample_id": batch.sample_ids[flat // batch.padded_length],
            "token_position": flat % batch.padded_length, "hidden_channel": channel,
            "actual": repr(float(actual[row, channel])),
            "expected": repr(float(reference[row, channel])),
        }
    return result


def check_case(torch, model, tokens, lengths, batch_size, stream):
    # V3 uses the V1 plan directly: original order and per-batch dynamic padding.
    plan = p.make_plan(lengths, batch_size, "V1")
    runners = {variant: DenseRunner(torch, model, tokens, plan, stream) for variant in ("V1", "V3")}
    cpu_indices = [valid_token_index(host["attention_mask"]).pin_memory()
                   for host, _ in runners["V1"].batches]
    with torch.cuda.stream(stream):
        indices = [index.to(device="cuda", non_blocking=True) for index in cpu_indices]
    # Index construction/upload happens once per batch, not once per layer or variant.
    outputs, evidence, states = {}, {}, {}
    for variant in ("V1", "V3"):
        outputs[variant], evidence[variant], states[variant] = run_variant(
            torch, model, runners[variant], indices, compact=variant == "V3")
    count = len(lengths)
    logits = compare(torch, outputs["V3"], outputs["V1"], evidence["V3"]["processing_order"], count)
    hidden_checks, token_checks = [], []
    for i, batch in enumerate(plan):
        hidden_checks.append([
            {"block": layer + 1, **compare_hidden(torch, states["V3"][i][layer],
                                                  states["V1"][i][layer], cpu_indices[i], batch)}
            for layer in range(6)])
        dense = [prod(shape[:-1]) for shape in evidence["V1"]["ffn_input_shapes"][i]]
        compact = [prod(shape[:-1]) for shape in evidence["V3"]["ffn_input_shapes"][i]]
        slots, valid = batch.record()["token_slots"], batch.valid_tokens
        shared = all(evidence["V3"]["shared_index_per_layer"][i])
        token_checks.append({
            "dense_tokens_per_layer": dense, "compact_tokens_per_layer": compact,
            "expected_dense_tokens": slots, "expected_valid_tokens": valid,
            "index_count": cpu_indices[i].numel(), "shared_index_all_six_blocks": shared,
            "reduction_required": valid < slots, "reduction_observed": all(c < d for c, d in zip(compact, dense)),
            "passed": dense == [slots] * 6 and compact == [valid] * 6
                      and cpu_indices[i].numel() == valid and shared,
        })
    expected_sizes = [len(batch.sample_ids) for batch in plan]
    contract_ok = all(evidence[v]["coverage"] and evidence[v]["batch_sizes"] == expected_sizes
                      and evidence[v]["processing_order"] == list(range(count)) for v in ("V1", "V3"))
    report = {"passed": logits["passed"] and contract_ok
                        and all(check["passed"] for checks in hidden_checks for check in checks)
                        and all(check["passed"] for check in token_checks),
              "sample_count": count, "batch_size": batch_size, "lengths": lengths,
              "batch_sizes": expected_sizes, "input_order_preserved": contract_ok,
              "variants": evidence, "logits_v3_vs_v1": logits,
              "valid_hidden_states": hidden_checks, "ffn_tokens": token_checks}
    return report, outputs


def boundary_inputs(torch, tokens, first_length, lengths):
    # Synthetic valid BERT IDs: [CLS], repeated real token, [SEP], then right padding.
    ids = torch.zeros((len(lengths), p.WIDTH), dtype=torch.int64)
    mask = torch.zeros_like(ids)
    for row, length in enumerate(lengths):
        ids[row, :length] = tokens["input_ids"][0, 1]
        ids[row, 0] = tokens["input_ids"][0, 0]
        ids[row, length - 1] = tokens["input_ids"][0, first_length - 1]
        mask[row, :length] = 1
    return {"input_ids": ids, "attention_mask": mask}


def check_m2(torch, model, tokens, lengths, stream, session, summary):
    blocks = model.distilbert.transformer.layer
    if len(blocks) != 6 or any(block.ffn.chunk_size_feed_forward != 0 for block in blocks):
        raise RuntimeError("M2 expects the pinned six-block DistilBERT with unchunked FFNs")
    cases = [("sst2_n19", tokens, lengths, p.SMOKE_BATCH)]
    for name, boundary_lengths, batch_size in (("no_padding_b1", [64], 1),
                                                ("mixed_min_max", [2, 64], 2)):
        cases.append((name, boundary_inputs(torch, tokens, lengths[0], boundary_lengths),
                      boundary_lengths, batch_size))
    summary.update({"milestone": "M2", "reference": "V1", "variants": ["V1", "V3"], "cases": {}})
    saved = {}
    for name, inputs, case_lengths, batch_size in cases:
        summary["active_case"] = name
        p.write_json(session / "summary.json", summary)
        report, outputs = check_case(torch, model, inputs, case_lengths, batch_size, stream)
        summary["cases"][name] = report
        saved[name] = outputs
        torch.save({"cases": saved}, session / "logits.pt")
        p.write_json(session / "summary.json", summary)
        if not report["passed"]:
            raise RuntimeError(f"M2 case {name} failed; inspect summary.json")
    summary.update({"status": "passed", "passed": True, "failure_reason": None})
