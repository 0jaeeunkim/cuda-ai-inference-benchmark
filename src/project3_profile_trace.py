"""Associate Kineto GPU activities with annotated host launches."""

import json
import math
import re
from collections import Counter, defaultdict


LABELS = {
    "qkv": "QKV Projection", "attention": "Attention / SDPA", "projection": "Output Projection",
    "linear1": "FFN Linear 1", "gelu": "GELU", "linear2": "FFN Linear 2",
    "residual": "Residual Add + LayerNorm", "gather": "Gather",
    "restore": "Restore / Scatter / Zero Initialization", "other": "Others / Unclassified",
}
GPU_KINDS = {"kernel", "gpu_memcpy", "gpu_memset"}
HOST_KINDS = {"cuda_runtime", "cuda_driver"}
SDPA = {"aten::scaled_dot_product_attention"}
ADD = {"aten::add", "aten::add_"}
ZERO = {"aten::zero_", "aten::fill_", "aten::new_zeros", "aten::zeros", "aten::zeros_like"}
GEMM = {"aten::mm", "aten::addmm", "aten::matmul", "aten::bmm", "aten::_addmm_activation"}
TRACE_FIELDS = ("profile", "kind", "category", "component", "attribution", "marker", "host_event",
                "correlation", "external_id", "device", "stream", "start_us", "duration_us", "bytes", "name")
CUSTOM_KERNEL = re.compile(r"\b(gather_float4|restore_float4)\b")


def scope(event):
    name = event["name"]
    if event["cat"] == "user_annotation" and name.startswith("p3/"):
        return name.split("/", 2)[1]
    if event["cat"] == "cpu_op":
        if name in SDPA:
            return "sdpa_op"
        if name in ADD:
            return "add_op"
        if name in ZERO:
            return "zero_op"
        if name in GEMM:
            return "gemm_op"
    return None


def classify(active):
    tags = {tag for _, tag, _ in active}
    explicit = [(tag, marker) for _, tag, marker in active if tag in LABELS and tag != "other"]
    if len({tag for tag, _ in explicit}) > 1:
        return "other", "ambiguous_scope", ""
    if explicit:
        category, marker = explicit[-1]
        component = ""
        if category == "restore" and "zero_op" in tags:
            component = "restore_zero"
        if category in ("qkv", "projection", "linear1", "linear2") and "gemm_op" in tags:
            component = "gemm_op"
        return category, component, marker
    if {"attention_context", "sdpa_op"} <= tags:
        return "attention", "", "aten::scaled_dot_product_attention"
    if {"block", "add_op"} <= tags and not tags.intersection(("attention_context", "ffn_context")):
        return "residual", "", "aten::add within Transformer block"
    return "other", "outside_marked_operator", ""


def event_id(event, field):
    value = (event.get("args") or {}).get(field)
    return str(value) if value not in (None, 0, "0", -1, "-1", "") else None


def host_sites(events):
    """Collect active markers on the launch or operator's own CPU thread."""
    scopes, probes = defaultdict(list), defaultdict(list)
    for event in events:
        if event["cat"] not in HOST_KINDS | {"cpu_op", "user_annotation"}:
            continue
        thread = (event["pid"], event["tid"])
        tag = scope(event)
        if tag:
            scopes[thread].append((event["ts"], event["ts"] + event["dur"], tag, event["name"]))
        if event["cat"] in HOST_KINDS or event_id(event, "External id") is not None:
            probes[thread].append(event)

    by_correlation, by_external = defaultdict(list), defaultdict(list)
    for thread, events in probes.items():
        marks = sorted(scopes[thread], key=lambda mark: (mark[0], -mark[1]))
        active, next_mark = [], 0
        for event in sorted(events, key=lambda item: item["ts"]):
            ts = event["ts"]
            while next_mark < len(marks) and marks[next_mark][0] <= ts:
                _, end, tag, marker = marks[next_mark]
                active.append((end, tag, marker))
                next_mark += 1
            active = [mark for mark in active if ts < mark[0]]
            if not any(tag == "application" for _, tag, _ in active):
                continue
            category, component, marker = classify(active)
            site = (category, component, marker, event["name"])
            correlation = event_id(event, "correlation")
            external = event_id(event, "External id")
            if event["cat"] in HOST_KINDS and correlation is not None:
                by_correlation[correlation].append(site)
            if event["cat"] in ("cpu_op", "user_annotation") and external is not None:
                by_external[external].append(site)
    return by_correlation, by_external


def resolve(event, by_correlation, by_external):
    correlation, external = event_id(event, "correlation"), event_id(event, "External id")
    for method, candidates in (("correlation", by_correlation.get(correlation)),
                               ("external_id", by_external.get(external))):
        if not candidates:
            continue
        if len({site[:2] for site in candidates}) == 1:
            category, component, marker, host = candidates[0]
            return category, component, method, marker, host
        return "other", "ambiguous_link", method, "", ""
    return "other", "unlinked_gpu_activity", "none", "", ""


def read_trace(path, profile):
    with path.open(encoding="utf-8") as handle:
        events = [event for event in json.load(handle)["traceEvents"]
                  if event.get("ph") == "X" and "dur" in event and "cat" in event]
    scopes = [event for event in events if event["cat"] == "user_annotation"
              and event["name"] == "p3/application"]
    if len(scopes) != 1:
        raise RuntimeError("Expected one Application range and real CUDA kernel activity in the trace")
    origin, end = scopes[0]["ts"], scopes[0]["ts"] + scopes[0]["dur"]
    gpu = [event for event in events if event["cat"] in GPU_KINDS and origin <= event["ts"] < end]
    if not any(event["cat"] == "kernel" for event in gpu):
        raise RuntimeError("No CUDA kernels captured inside the Application range")
    by_correlation, by_external = host_sites(events)
    records = []
    for event in sorted(gpu, key=lambda item: item["ts"]):
        category, component, attribution, marker, host = resolve(event, by_correlation, by_external)
        duration = event["dur"]
        if not math.isfinite(duration) or duration < 0:
            raise RuntimeError("Found an invalid GPU activity duration")
        kind, name = event["cat"], event["name"]
        if kind == "gpu_memset" and category == "restore":
            component = "restore_zero"
        if kind == "gpu_memcpy":
            component = "H2D" if "HtoD" in name else "D2H" if "DtoH" in name else "other_copy"
        args = event.get("args") or {}
        records.append({
            "profile": profile, "kind": kind, "category": category, "component": component,
            "attribution": attribution, "marker": marker, "host_event": host,
            "correlation": event_id(event, "correlation"), "external_id": event_id(event, "External id"),
            "device": args.get("device", event["pid"]), "stream": args.get("stream", event["tid"]),
            "start_us": event["ts"] - origin, "duration_us": duration, "bytes": args.get("bytes"),
            "name": name,
        })
    return records


def summarize_trace(records, submitted_custom):
    categories = {key: {"kernel_count": 0, "kernel_ms": 0.0, "memset_count": 0, "memset_ms": 0.0,
                        "gemm_kernel_count": 0, "gemm_kernel_ms": 0.0}
                  for key in LABELS}
    copies = {key: {"count": 0, "ms": 0.0} for key in ("H2D", "D2H", "other_copy")}
    compaction_copy_ms = {"gather": 0.0, "restore": 0.0}
    initialization = {"kernel_ms": 0.0, "memset_ms": 0.0}
    seen, attributed = Counter(), Counter()
    attribution = Counter()
    streams = set()
    uncertain_ms = 0.0
    for record in records:
        category, kind, part = record["category"], record["kind"], record["component"]
        ms = record["duration_us"] / 1000
        attribution[record["attribution"]] += 1
        if kind == "gpu_memcpy":
            copies[part]["count"] += 1
            copies[part]["ms"] += ms
            if part == "other_copy" and category in compaction_copy_ms:
                compaction_copy_ms[category] += ms
            continue
        entry = categories[category]
        device_kind = "kernel" if kind == "kernel" else "memset"
        entry[f"{device_kind}_count"] += 1
        entry[f"{device_kind}_ms"] += ms
        if part == "restore_zero":
            initialization[f"{device_kind}_ms"] += ms
        if part in ("ambiguous_scope", "ambiguous_link", "unlinked_gpu_activity"):
            uncertain_ms += ms
        if kind == "kernel":
            if part == "gemm_op":
                entry["gemm_kernel_count"] += 1
                entry["gemm_kernel_ms"] += ms
            streams.add((record["device"], record["stream"]))
            match = CUSTOM_KERNEL.search(record["name"])
            if match:
                name = match[1]
                seen[name] += 1
                expected = "gather" if name == "gather_float4" else "restore"
                if category == expected:
                    attributed[name] += 1

    kernel_ms = sum(t["kernel_ms"] for t in categories.values())
    memset_ms = sum(t["memset_ms"] for t in categories.values())
    denominator = kernel_ms + memset_ms
    if denominator <= 0:
        raise RuntimeError("GPU kernel and memset durations did not yield a positive denominator")
    for item in categories.values():
        item["gpu_ms"] = item["kernel_ms"] + item["memset_ms"]
        item["gpu_ratio_pct"] = 100 * item["gpu_ms"] / denominator
    return {
        "categories": categories, "kernel_count": sum(t["kernel_count"] for t in categories.values()),
        "total_kernel_ms": kernel_ms, "total_memset_ms": memset_ms, "ratio_denominator_ms": denominator,
        "transfers": copies, "compaction_device_copy_ms": compaction_copy_ms,
        "restore_initialization": initialization,
        "unclassified_ms": categories["other"]["gpu_ms"], "unclassified_pct": categories["other"]["gpu_ratio_pct"],
        "uncertain_attribution_ms": uncertain_ms, "uncertain_attribution_pct": 100 * uncertain_ms / denominator,
        "attribution_counts": dict(attribution), "kernel_streams": sorted(streams, key=str),
        "custom_cuda": {"submitted": dict(submitted_custom), "seen_in_trace": dict(seen),
                        "attributed_in_trace": dict(attributed)},
    }
