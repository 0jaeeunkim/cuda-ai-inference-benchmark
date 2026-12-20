"""M4-4 result tables derived only from attributed GPU activity."""

import csv

from project3_profile_trace import LABELS


NAMES = {"P1": "V1", "P2": "V2 (W872)", "P3": "V3", "P4": "V4",
         "P5": "V5 (W872)", "P6": "V2 (W128)", "P7": "V2 (W256)"}


def total(*values):
    return None if any(value is None for value in values) else sum(values)


def difference(before, after):
    return None if before is None or after is None else before - after


def attributed_ms(profile, category):
    ms = profile["categories"][category]["gpu_ms"]
    return ms if ms > 0 or category == "other" else None


def ffn_gpu_ms(profile):
    return total(*(attributed_ms(profile, key) for key in ("linear1", "gelu", "linear2")))


def ffn_gemm_ms(profile):
    return total(*(profile["categories"][key]["gemm_kernel_ms"] or None for key in ("linear1", "linear2")))


def compaction(profile):
    if profile["variant"] not in ("V3", "V4", "V5"):
        return 0.0, 0.0
    if any(issue.startswith("Custom CUDA submission") for issue in profile["issues"]):
        return None, None
    gather = total(attributed_ms(profile, "gather"), profile["compaction_device_copy_ms"]["gather"])
    restore = total(attributed_ms(profile, "restore"), profile["compaction_device_copy_ms"]["restore"])
    if any(issue.startswith("V3 Restore zero") for issue in profile["issues"]):
        restore = None
    return gather, restore


def breakdown_cell(profile, key):
    entry = profile["categories"][key]
    if key in ("gather", "restore"):
        gather, restore = compaction(profile)
        part = gather if key == "gather" else restore
        if part is None:
            return "unconfirmed"
        value = entry["gpu_ms"]
    elif entry["gpu_ms"] == 0 and key != "other":
        return "unconfirmed"
    else:
        value = entry["gpu_ms"]
    return f"{value:.3f} ({entry['gpu_ratio_pct']:.2f}%)"


def analysis_tables(profiles):
    baseline_ffn = ffn_gpu_ms(profiles["P1"])
    baseline_gemm = ffn_gemm_ms(profiles["P1"])
    first = [{"Category": label, **{NAMES[key]: breakdown_cell(profiles[key], category)
                                  for key in ("P1", "P2", "P3", "P4", "P5")}}
             for category, label in LABELS.items()]
    overhead = {}
    for key in ("P3", "P4"):
        profile = profiles[key]
        ffn, gemm = ffn_gpu_ms(profile), ffn_gemm_ms(profile)
        gelu = attributed_ms(profile, "gelu")
        gather, restore = compaction(profile)
        copies = sum(data["ms"] for data in profile["transfers"].values())
        compaction_ms = total(gather, restore)
        initialization = sum(profile["restore_initialization"].values())
        overhead[key] = {
            "FFN GEMM dispatch (ms)": gemm, "FFN GEMM + GELU (ms)": total(gemm, gelu),
            "FFN Linear 1 + GELU + Linear 2 (ms)": ffn,
            "Gather (ms)": gather, "Restore incl. initialization (ms)": restore,
            "Restore initialization outside restore kernel (ms)": initialization if restore is not None else None,
            "Total Compaction (ms)": compaction_ms,
            "Compaction / (kernel + memset + memcpy) (%)": (
                None if compaction_ms is None else 100 * compaction_ms / (profile["ratio_denominator_ms"] + copies)
            ),
            "FFN GEMM Savings vs V1 (ms)": difference(baseline_gemm, gemm),
            "FFN Linear + GELU Savings vs V1 (ms)": difference(baseline_ffn, ffn),
            "Net FFN + Compaction GPU Savings vs V1 (ms)": difference(baseline_ffn, total(ffn, compaction_ms)),
        }
    second = [{"Metric": metric, **{NAMES[key]: overhead[key][metric] for key in overhead}}
              for metric in overhead["P3"]]
    crossover = {}
    for key in ("P6", "P7", "P4"):
        profile = profiles[key]
        crossover[key] = {
            "QKV Projection (ms)": attributed_ms(profile, "qkv"),
            "Attention (ms)": attributed_ms(profile, "attention"),
            "Output Projection (ms)": attributed_ms(profile, "projection"),
            "FFN GEMM + GELU (ms)": total(ffn_gemm_ms(profile), attributed_ms(profile, "gelu")),
            "Compaction incl. Restore Initialization (ms)": total(*compaction(profile)),
            "Others incl. Residual Add + LayerNorm (ms)": total(attributed_ms(profile, "residual"),
                                                              attributed_ms(profile, "other")),
            "Total GPU Kernel Time (ms)": profile["total_kernel_ms"],
        }
    third = [{"Category": category, **{NAMES[key]: crossover[key][category] for key in crossover}}
             for category in crossover["P6"]]
    return {"operator_time": first, "compaction_overhead": second, "crossover": third}


def observed_deltas(profiles, tables):
    p1, p2, p3, p4 = (profiles[key] for key in ("P1", "P2", "P3", "P4"))
    compaction_saved = {"gpu_ms_saved": difference(total(*compaction(p3)), total(*compaction(p4))),
                        "kernel_ms_saved": p3["total_kernel_ms"] - p4["total_kernel_ms"]}
    attention_saved = {}
    for category in ("qkv", "attention", "projection"):
        before = attributed_ms(p1, category)
        after = attributed_ms(p2, category)
        saved = difference(before, after)
        attention_saved[category] = {"saved_ms": saved,
                                     "saved_pct": None if saved is None else 100 * saved / before}
    return {
        "ffn_gemm_ms_saved_vs_v1": {
            key: difference(ffn_gemm_ms(p1), ffn_gemm_ms(profiles[key])) for key in ("P3", "P4")
        },
        "v3_to_v4_compaction": compaction_saved,
        "v1_to_v2_w872_attention_and_projection": attention_saved,
        "window_gpu_ms_delta_vs_v4": {
            name: {row["Category"]: difference(row[name], row["V4"]) for row in tables["crossover"]}
            for name in (NAMES["P6"], NAMES["P7"])
        },
        "unexplained_e2e_cost_ms": None,
    }


def write_tables(session, profiles, tables):
    breakdown = [{"profile": key, "variant": profile["variant"], "window": profile["window"],
                  "category": LABELS[category], **stats}
                 for key, profile in profiles.items() for category, stats in profile["categories"].items()]
    for filename, rows in (
        ("operator_breakdown.csv", breakdown),
        ("table1_operator_time.csv", tables["operator_time"]),
        ("table2_compaction_overhead.csv", tables["compaction_overhead"]),
        ("table3_window_crossover.csv", tables["crossover"]),
    ):
        with (session / filename).open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
