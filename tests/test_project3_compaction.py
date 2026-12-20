"""Small CPU checks for the new gather/FFN/scatter path; no model downloads."""

import sys
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import project3_protocol as p
from project3_compaction import CompactFFN, gather_tokens, valid_token_index
from project3_m2 import compare_hidden


class CompactionTests(unittest.TestCase):
    def test_valid_rows_match_dense_ffn_and_padding_is_zero(self):
        # Mixed lengths, no padding, and a single shortest sequence.
        for lengths in ([2, 4], [4], [2]):
            with self.subTest(lengths=lengths):
                width = max(lengths)
                mask = torch.tensor([[1] * length + [0] * (width - length) for length in lengths])
                index = valid_token_index(mask)
                expected = [row * width + position for row, length in enumerate(lengths)
                            for position in range(length)]
                self.assertEqual(index.tolist(), expected)
                self.assertEqual(index.dtype, torch.int64)
                hidden = torch.arange(len(lengths) * width * 8, dtype=torch.float32).view(
                    len(lengths), width, 8) / 10
                ffn = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 8)).eval()
                compact = CompactFFN(ffn).eval()
                compact.valid_index = index
                shapes = []
                with torch.inference_mode():
                    dense_output = ffn(hidden)
                    handle = ffn[0].register_forward_pre_hook(
                        lambda module, args: shapes.append(tuple(args[0].shape)))
                    try:
                        output = compact(hidden)
                    finally:
                        handle.remove()
                torch.testing.assert_close(gather_tokens(output, index), gather_tokens(dense_output, index),
                                           atol=p.ATOL, rtol=p.RTOL)
                self.assertEqual(shapes, [(sum(lengths), 8)])
                self.assertTrue(bool(torch.isfinite(output).all()))
                self.assertTrue(bool((output[mask == 0] == 0).all()))
                self.assertIs(compact.original, ffn)

    def test_hidden_failure_maps_to_sample_and_token_position(self):
        index = torch.tensor([0, 1, 4, 5])
        batch = p.Batch(sample_ids=(5, 8), padded_length=4, valid_tokens=4)
        reference = torch.zeros((4, 3), dtype=torch.float32)
        output = reference.clone()
        output[2, 1] = 0.1
        result = compare_hidden(torch, output, reference, index, batch)
        self.assertFalse(result["passed"])
        self.assertEqual(result["first_mismatch"]["sample_id"], 8)
        self.assertEqual(result["first_mismatch"]["token_position"], 0)
        self.assertEqual(result["first_mismatch"]["hidden_channel"], 1)


if __name__ == "__main__":
    unittest.main()
