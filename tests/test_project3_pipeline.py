"""CPU-only output validation tests; no model or CUDA execution."""

import json
import contextlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import project3_protocol as p
from project3_pipeline import DenseRunner, cache_policy, compare, tensor_hash, token_hash


class RunnerTests(unittest.TestCase):
    def test_real_runner_restores_full_and_partial_rows_on_one_stream(self):
        # Map allocations to CPU and observe stream/sync boundaries. This tests
        # Python dispatch/restoration, not pinned allocation or CUDA correctness.
        for variant in p.VARIANTS:
            with self.subTest(variant=variant):
                events = []
                stream = SimpleNamespace(cuda_stream=123)

                @contextlib.contextmanager
                def use_stream(actual):
                    self.assertIs(actual, stream)
                    events.append("enter")
                    yield
                    events.append("exit")

                def allocate(shape, dtype, device):
                    self.assertEqual(device, "cuda")
                    return torch.empty(shape, dtype=dtype, device="cpu")

                facade = SimpleNamespace(
                    cuda=SimpleNamespace(stream=use_stream, synchronize=lambda: events.append("sync")),
                    empty=allocate, inference_mode=torch.inference_mode,
                    tensor=torch.tensor, int64=torch.int64, float32=torch.float32)

                def model(**inputs):
                    self.assertEqual(events[-1], "enter")
                    ids = inputs["input_ids"][:, 0].float()
                    return SimpleNamespace(logits=torch.stack((ids, -ids), dim=1))

                plan = p.make_plan([15, 3, 4, 11, 2, 9, 7, 4, 5, 3, 8, 6, 2, 7, 9, 10, 3, 8, 6],
                                   8, variant)
                runner = DenseRunner.__new__(DenseRunner)
                runner.torch, runner.model, runner.plan, runner.stream = facade, model, plan, stream
                runner.count = 19
                runner.ids = [i for batch in plan for i in batch.sample_ids]
                runner.output = torch.full((19, 2), float("nan"), dtype=torch.float32)
                runner.batches, runner.layouts = [], []
                offset = 0
                for batch in plan:
                    size = len(batch.sample_ids)
                    ids = torch.tensor(batch.sample_ids, dtype=torch.int64)
                    host = {"input_ids": ids[:, None].expand(size, batch.padded_length).contiguous(),
                            "attention_mask": torch.ones((size, batch.padded_length), dtype=torch.int64)}
                    runner.batches.append((host, runner.output[offset:offset + size]))
                    runner.layouts.append(batch.record())
                    offset += size
                restored, evidence = runner.run()
                self.assertEqual(restored.tolist(), [[float(i), -float(i)] for i in range(19)])
                self.assertEqual(events, ["sync", "enter", "exit", "sync"])
                self.assertEqual(evidence["batch_sizes"], [8, 8, 3])
                self.assertTrue(evidence["coverage"])
                self.assertEqual([item["input_shape"] for item in evidence["observed"]],
                                 [[len(batch.sample_ids), batch.padded_length] for batch in plan])


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.reference = torch.tensor([[1.0, -1.0], [-0.5, 0.5], [0.1, 0.2]], dtype=torch.float32)

    def validate(self, output, ids=(0, 1, 2)):
        return compare(torch, output, self.reference, ids, 3)

    def test_identical_output_passes(self):
        result = self.validate(self.reference.clone())
        self.assertTrue(result["passed"])
        self.assertEqual(result["max_abs_error"], 0.0)
        self.assertIsNone(result["first_mismatch"])

    def test_tolerance_failure_records_first_original_sample(self):
        output = self.reference.clone()
        output[1, 0] += 0.02
        result = self.validate(output)
        self.assertFalse(result["passed"])
        self.assertTrue(result["prediction_match"])
        self.assertEqual(result["first_mismatch"]["sample_id"], 1)
        self.assertEqual(result["first_mismatch"]["logit_column"], 0)
        self.assertGreater(result["max_abs_error"], 0.01)

    def test_argmax_failure_even_inside_logit_tolerance(self):
        reference = torch.tensor([[0.0, 1e-7]], dtype=torch.float32)
        output = torch.tensor([[1e-7, 0.0]], dtype=torch.float32)
        result = compare(torch, output, reference, [0], 1)
        self.assertTrue(result["logits_allclose"])
        self.assertFalse(result["prediction_match"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["first_mismatch"]["sample_id"], 0)

    def test_nonfinite_fails_and_serializes_as_strict_json(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                output = self.reference.clone()
                output[2, 1] = value
                result = self.validate(output)
                self.assertFalse(result["passed"])
                self.assertFalse(result["finite"])
                self.assertEqual(result["first_mismatch"]["sample_id"], 2)
                json.dumps(result, allow_nan=False)

    def test_shape_dtype_and_coverage_fail_without_broadcasting(self):
        for output, ids in ((self.reference[:2], [0, 1, 2]),
                            (self.reference.double(), [0, 1, 2]),
                            (self.reference, [0, 0, 2]), (self.reference, [0, 1])):
            with self.subTest(shape=output.shape, dtype=output.dtype, ids=ids):
                self.assertFalse(self.validate(output, ids)["passed"])

    def test_hash_is_project2_compatible_and_sensitive_to_order(self):
        tokens = {"input_ids": torch.tensor([[1, 2], [3, 4]], dtype=torch.int64),
                  "attention_mask": torch.ones((2, 2), dtype=torch.int64)}
        expected = p.json_hash({key: p.digest(value.numpy().tobytes())
                                for key, value in sorted(tokens.items())})
        self.assertEqual(token_hash(tokens), expected)
        self.assertEqual(token_hash(dict(reversed(list(tokens.items())))), expected)
        self.assertNotEqual(tensor_hash(tokens["input_ids"]),
                            tensor_hash(tokens["input_ids"].flip(0)))

    def test_cache_is_forced_offline_with_explicit_paths_preserved(self):
        with patch.dict("os.environ", {"HF_HOME": "/tmp/project3-test-cache",
                                       "HF_HUB_CACHE": "/tmp/project3-test-hub",
                                       "HF_HUB_OFFLINE": "0", "HF_DATASETS_OFFLINE": "0"}, clear=True):
            result = cache_policy()
        self.assertEqual(result["HF_HUB_OFFLINE"], "1")
        self.assertEqual(result["HF_DATASETS_OFFLINE"], "1")
        self.assertEqual(result["HF_HUB_CACHE"], "/tmp/project3-test-hub")
        self.assertEqual(result["HF_DATASETS_CACHE"], "/tmp/project3-test-cache/datasets")

    def test_summary_write_preserves_failure_evidence(self):
        output = self.reference.clone()
        output[0, 0] = float("nan")
        result = self.validate(output)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            p.write_json(path, result)
            loaded = json.loads(path.read_text())
        self.assertFalse(loaded["passed"])
        self.assertIsNone(loaded["first_mismatch"]["actual"])


if __name__ == "__main__":
    unittest.main()
