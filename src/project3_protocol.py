"""M1 batch planning and provenance. Importing this module never runs a workload."""

from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from project2_protocol import DATASET_ID, DATASET_REVISION, MODEL_ID, MODEL_REVISION

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/project3"
VARIANTS = ("V0", "V1", "V2")
WIDTH, TOTAL, SMOKE_COUNT, SMOKE_BATCH = 64, 872, 19, 8
ATOL, RTOL = 1e-5, 1e-4
INPUT_HASH = "58108894272e279e504ae31916419b9167a105bbefcb7ee068ed8065888be6b1"
POLICY = {
    "milestone": "M1", "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
    "dataset_id": DATASET_ID, "dataset_revision": DATASET_REVISION,
    "split": "validation", "total_samples": TOTAL, "max_length": WIDTH,
    "padding_side": "right", "special_tokens": True, "input_dtype": "int64",
    "output_dtype": "float32", "attention": "sdpa", "tf32": False,
    "eval": True, "inference_mode": True, "host_memory": "pinned",
    "copies": "non_blocking", "cuda_streams": 1,
    "completion": "device synchronize before CPU order restoration",
    "atol": ATOL, "rtol": RTOL, "timing": "none: correctness smoke only",
}


def now():
    return datetime.now(timezone.utc).isoformat()


def start_session():
    session_id = now().replace(":", "").replace("+", "_") + "_" + uuid.uuid4().hex[:8]
    session = RESULTS / session_id
    session.mkdir(parents=True, exist_ok=False)
    print(f"SESSION_DIR={session}", flush=True)
    return session


def digest(value: bytes):
    return hashlib.sha256(value).hexdigest()


def json_hash(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def write_json(path: Path, value):
    # Strict JSON keeps non-finite failure evidence portable (store null instead).
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def command(args):
    result = subprocess.run(args, cwd=ROOT, text=True, capture_output=True, timeout=15)
    if result.returncode:
        raise RuntimeError(f"Command failed: {args[0]}: {result.stderr.strip()}")
    return result.stdout.strip()


def provenance():
    # Include untracked source bytes, including the CUDA C++ input to NVRTC.
    paths = [ROOT / "AGENTS.md", ROOT / "src/project2_protocol.py"]
    for pattern in ("src/project3_*.py", "src/project3_*.cu", "tests/test_project3_*.py",
                    "scripts/project3_*", "docs/project3/*.md"):
        paths.extend(sorted(ROOT.glob(pattern)))
    hashes = {str(path.relative_to(ROOT)): digest(path.read_bytes())
              for path in paths if path.is_file()}
    diff = command(["git", "diff", "--binary", "HEAD", "--", ".", ":(exclude)results"])
    return {
        "branch": command(["git", "branch", "--show-current"]),
        "head": command(["git", "rev-parse", "HEAD"]),
        "status": command(["git", "status", "--short", "--untracked-files=all",
                           "--", ".", ":(exclude)results"]),
        "tracked_diff_sha256": digest(diff.encode()), "files_sha256": hashes,
        "local_source_identity": json_hash({"files": hashes, "tracked_diff": diff}),
    }


def mask_lengths(rows, width=WIDTH):
    """Reject empty, nonbinary, all-padding and non-right-padded masks."""
    if not rows:
        raise ValueError("Attention mask is empty")
    lengths = []
    for sample_id, row in enumerate(rows):
        if len(row) != width or any(type(x) is not int or x not in (0, 1) for x in row):
            raise ValueError(f"Invalid binary mask/width at sample {sample_id}")
        length = sum(row)
        if length == 0 or row != [1] * length + [0] * (width - length):
            raise ValueError(f"Mask must contain tokens followed by right padding: sample {sample_id}")
        lengths.append(length)
    return lengths


def coverage(ids, count):
    counts = Counter(ids)
    return len(ids) == count and counts == Counter(range(count))


def inverse_order(ids, count):
    """For each original sample ID, return its row in processing order."""
    if not coverage(ids, count):
        raise ValueError("Sample IDs must cover the input exactly once")
    inverse = [0] * count
    for position, sample_id in enumerate(ids):
        inverse[sample_id] = position
    return inverse


@dataclass(frozen=True)
class Batch:
    sample_ids: tuple[int, ...]
    padded_length: int
    valid_tokens: int

    def record(self):
        return {**asdict(self), "batch_size": len(self.sample_ids),
                "token_slots": len(self.sample_ids) * self.padded_length}


def make_plan(lengths, batch_size, variant, window=None, *, inspect=True):
    if inspect and (type(batch_size) is not int or batch_size <= 0 or not 0 < len(lengths) <= TOTAL
                    or any(type(x) is not int or not 1 <= x <= WIDTH for x in lengths)):
        raise ValueError("Invalid batch size, sample count or token lengths")
    if variant not in VARIANTS:
        raise ValueError("M1 supports V0/V1/V2 only")
    ids = list(range(len(lengths)))
    if variant == "V2":
        window = len(ids) if window is None else window
        if (type(window) is not int or window <= 0
                or (window != len(ids) and window % batch_size != 0)):
            raise ValueError("W must be a positive multiple of B or the full sample count")
        ids = [sample_id for start in range(0, len(ids), window)
               for sample_id in sorted(ids[start:start + window], key=lengths.__getitem__)]
    elif window is not None:
        raise ValueError("Window applies to V2 only")
    plan = []
    for start in range(0, len(ids), batch_size):
        group = tuple(ids[start:start + batch_size])
        width = WIDTH if variant == "V0" else max(lengths[i] for i in group)
        plan.append(Batch(group, width, sum(lengths[i] for i in group)))
    if inspect and not coverage([i for batch in plan for i in batch.sample_ids], len(lengths)):
        raise RuntimeError("Batch plan has duplicate or missing samples")
    return plan
