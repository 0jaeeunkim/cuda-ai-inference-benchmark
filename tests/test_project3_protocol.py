"""M1 CPU planning tests. No Torch, model, CUDA or dataset dependency."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import project3_protocol as p


def sample_ids(plan):
    return [sample_id for batch in plan for sample_id in batch.sample_ids]


class MaskTests(unittest.TestCase):
    def test_lengths_include_special_tokens_and_allow_length_64(self):
        rows = [[1] * length + [0] * (64 - length) for length in (2, 13, 64)]
        self.assertEqual(p.mask_lengths(rows), [2, 13, 64])

    def test_rejects_invalid_masks(self):
        invalid = [[], [[0] * 64], [[0] + [1] * 63], [[1, 0, 1] + [0] * 61],
                   [[2] + [0] * 63], [[1] * 63], [[1] * 65], [[1.0] * 64],
                   [[True] * 64], [[-1] + [0] * 63]]
        for rows in invalid:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                p.mask_lengths(rows)


class PlanningTests(unittest.TestCase):
    lengths = [12, 4, 4, 64, 7, 3, 22, 9, 8, 10, 5, 6, 13, 14, 2, 18, 2, 30, 11]

    def test_smoke_all_variants_keep_partial_batch(self):
        for variant in p.VARIANTS:
            with self.subTest(variant=variant):
                plan = p.make_plan(self.lengths, 8, variant)
                self.assertEqual([len(batch.sample_ids) for batch in plan], [8, 8, 3])
                self.assertTrue(p.coverage(sample_ids(plan), 19))
                self.assertEqual(sum(batch.valid_tokens for batch in plan), sum(self.lengths))
                if variant == "V0":
                    self.assertEqual([batch.padded_length for batch in plan], [64, 64, 64])
                    self.assertEqual(sum(batch.record()["token_slots"] for batch in plan), 19 * 64)
                else:
                    for batch in plan:
                        self.assertEqual(batch.padded_length,
                                         max(self.lengths[i] for i in batch.sample_ids))
                if variant in ("V0", "V1"):
                    self.assertEqual(sample_ids(plan), list(range(19)))

    def test_full_sort_is_stable_and_restores_original_order(self):
        plan = p.make_plan(self.lengths, 8, "V2", window=19)
        ids = sample_ids(plan)
        expected = sorted(range(19), key=self.lengths.__getitem__)
        self.assertEqual(ids, expected)
        self.assertLess(ids.index(1), ids.index(2))  # tied length 4
        self.assertLess(ids.index(14), ids.index(16))  # tied length 2
        processed = [(sample_id, -sample_id) for sample_id in ids]
        restored = [processed[i] for i in p.inverse_order(ids, 19)]
        self.assertEqual(restored, [(i, -i) for i in range(19)])

    def test_window_equals_batch_preserves_membership_and_slots(self):
        dense = p.make_plan(self.lengths, 8, "V1")
        bucket = p.make_plan(self.lengths, 8, "V2", window=8)
        for original, sorted_batch in zip(dense, bucket):
            self.assertEqual(set(original.sample_ids), set(sorted_batch.sample_ids))
            self.assertEqual(original.record()["token_slots"], sorted_batch.record()["token_slots"])
            self.assertEqual(original.padded_length, sorted_batch.padded_length)

    def test_window_boundaries_and_final_window(self):
        ids = sample_ids(p.make_plan(self.lengths, 8, "V2", window=16))
        self.assertEqual(ids[:16], sorted(range(16), key=self.lengths.__getitem__))
        self.assertEqual(ids[16:], sorted(range(16, 19), key=self.lengths.__getitem__))
        self.assertEqual(set(ids[16:]), {16, 17, 18})

    def test_batch_one(self):
        for variant in p.VARIANTS:
            plan = p.make_plan(self.lengths, 1, variant)
            self.assertEqual([len(batch.sample_ids) for batch in plan], [1] * 19)
            self.assertTrue(p.coverage(sample_ids(plan), 19))
        v1 = p.make_plan(self.lengths, 1, "V1")
        v2 = p.make_plan(self.lengths, 1, "V2", window=1)
        self.assertEqual(v1, v2)

    def test_all_ties_preserve_order_and_one_sample_tail(self):
        self.assertEqual(sample_ids(p.make_plan([5] * 19, 8, "V2")), list(range(19)))
        self.assertEqual([len(batch.sample_ids) for batch in p.make_plan([5] * 17, 8, "V2")],
                         [8, 8, 1])
        for variant in p.VARIANTS:
            plan = p.make_plan([2], 8, variant)
            self.assertEqual(plan[0].sample_ids, (0,))

    def test_invalid_plans(self):
        invalid = [([], 8, "V0", None), ([0], 8, "V1", None), ([65], 8, "V1", None),
                   ([2.0], 8, "V1", None), ([2], 0, "V0", None), ([2], -1, "V0", None),
                   ([2], 1, "V3", None), ([2] * 873, 8, "V0", None),
                   ([2] * 19, 8, "V2", 7), ([2] * 19, 8, "V2", 0),
                   ([2] * 19, 8, "V2", -8), ([2] * 19, 8, "V1", 8)]
        for args in invalid:
            with self.subTest(args=args), self.assertRaises(ValueError):
                p.make_plan(*args)

    def test_inverse_rejects_duplicates_missing_and_out_of_range(self):
        for ids in ([0, 0, 2], [0, 1], [0, 1, 3], [-1, 1, 2]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                p.inverse_order(ids, 3)


if __name__ == "__main__":
    unittest.main()
