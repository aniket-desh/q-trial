import importlib.util
import pathlib
import unittest

import torch


PATH = pathlib.Path(__file__).with_name("functional_patch_codec_v1.py")
SPEC = importlib.util.spec_from_file_location("functional_patch_codec_v1", PATH)
codec = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(codec)


class FunctionalPatchCodecTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        generator = torch.Generator().manual_seed(7)
        cls.deltas = {
            "a": torch.randn(5, 3, generator=generator),
            "b": torch.randn(7, 5, generator=generator),
        }
        cls.specs, cls.factors = codec.factorize(cls.deltas, max_rank=5)

    def test_canonical_svd_and_prefix(self):
        for name, delta in self.deltas.items():
            left, right = self.factors[name]
            pivot = left.abs().argmax(dim=0)
            self.assertTrue(torch.all(left[pivot, torch.arange(left.shape[1])] >= 0))
            self.assertTrue(torch.allclose(left @ right, delta, atol=2e-5, rtol=2e-5))
            short = codec.truncate(left, right, 2)
            self.assertTrue(torch.equal(short[0], left[:, :2]))
            self.assertTrue(torch.equal(short[1], right[:2]))

    def test_all_precisions_round_trip_and_hash(self):
        errors = {}
        for qbits in codec.QBITS:
            program = codec.encode(self.factors, self.specs, rank=2, qbits=qbits)
            replay = codec.decode(program["payload"], self.specs)
            self.assertEqual(program["bits"], 8 * len(program["payload"]))
            self.assertEqual(program["sha256"], replay["sha256"])
            self.assertEqual((replay["rank"], replay["qbits"]), (2, qbits))
            again = codec.encode(self.factors, self.specs, rank=2, qbits=qbits)
            self.assertEqual(program["payload"], again["payload"])
            errors[qbits] = sum(
                (replay["deltas"][name] - self.deltas[name]).square().sum().item()
                for name in self.deltas
            )
        self.assertLess(errors[8], errors[4])
        self.assertLess(errors[16], errors[8])

    def test_real_four_bit_padding(self):
        specs = (("odd", 5, 3),)
        factors = {"odd": codec.canonical_svd(torch.randn(5, 3), 1)}
        program = codec.encode(factors, specs, rank=1, qbits=4)
        expected = 8 + 32 + 8 * 3 + 32 + 8 * 2
        self.assertEqual(program["bits"], expected)
        self.assertEqual(codec.decode(program["payload"], specs)["bits"], expected)

    def test_reverse_and_orientation_controls(self):
        aligned = codec.decode(
            codec.encode(self.factors, self.specs, 2, 8)["payload"], self.specs)
        reverse_program = codec.controlled_program(
            self.factors, self.specs, 2, 8, "reverse")
        reverse = codec.decode(reverse_program["payload"], self.specs)
        orientation_program = codec.controlled_program(
            self.factors, self.specs, 2, 8, "orientation", seed=11)
        orientation = codec.decode(orientation_program["payload"], self.specs)
        self.assertEqual(aligned["bits"], reverse["bits"])
        self.assertEqual(aligned["bits"], orientation["bits"])
        self.assertNotEqual(aligned["sha256"], orientation["sha256"])
        for name in self.deltas:
            self.assertTrue(torch.allclose(
                reverse["deltas"][name], -aligned["deltas"][name], atol=1e-6))
            self.assertTrue(torch.allclose(
                torch.linalg.svdvals(orientation["deltas"][name]),
                torch.linalg.svdvals(aligned["deltas"][name]),
                atol=2e-5, rtol=2e-5))
        repeat = codec.controlled_program(
            self.factors, self.specs, 2, 8, "random_orientation", seed=11)
        self.assertEqual(orientation_program["sha256"], repeat["sha256"])

    def test_truncation_and_reserved_header_fail(self):
        valid = codec.encode(self.factors, self.specs, 1, 4)["payload"]
        with self.assertRaises(ValueError):
            codec.decode(valid[:-1], self.specs)
        with self.assertRaises(ValueError):
            codec.decode(bytes((255,)), self.specs)


if __name__ == "__main__":
    unittest.main()
