import hashlib
import io
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

import confirm_score_v1 as score
from confirm_zoo_v1 import main_configs


class ConfirmScoreTests(unittest.TestCase):
    def _sealed_blob(self):
        rows = torch.arange(15).to(torch.uint16).reshape(3, 5)
        padded = torch.zeros(16, 5, dtype=torch.uint16)
        padded[:3] = rows
        payload = {
            "chunks": [padded.flatten()], "valid_counts": [3],
            "batch_size": 16, "sequence_size": 5,
        }
        handle = io.BytesIO()
        torch.save(payload, handle)
        return rows.long(), handle.getvalue()

    def test_synthetic_scores_use_64_models_and_16_cells(self):
        configs = tuple(main_configs())
        _, cells = score._grid()
        losses, values = {}, {}
        for index, config in enumerate(configs):
            h = config["cell"]
            base = (h["n_layer"] + 10 * h["lr"]
                    + h["total_batch_size"] / 100_000
                    + h["weight_decay"])
            value = base + index * 1e-7
            losses[config["id"]] = value
            values[config["id"]] = {name: value for name in score.PER_MODEL}
        pair = {"cells": {
            cell_id: {"value": -score._mean(losses[run] for run in cell["runs"])}
            for cell_id, cell in cells.items()}}
        results, cell_loss = score._score(configs, cells, values, pair, losses)
        for name in score.PER_MODEL:
            self.assertEqual(results[name]["kendall_units"], 64)
            self.assertEqual(results[name]["granulated_units"], 16)
            self.assertAlmostEqual(results[name]["kendall_tau"], 1)
            self.assertAlmostEqual(results[name]["granulated_tau"], 1)
        pair_result = results[score.replica.MEASURE_NAME]
        self.assertEqual(pair_result["kendall_units"], 16)
        self.assertAlmostEqual(pair_result["kendall_tau"], 1)
        self.assertAlmostEqual(pair_result["granulated_tau"], 1)
        self.assertEqual(len(cell_loss), 16)

    def test_synthetic_sealed_file_is_opened_once_and_resealed(self):
        expected_rows, blob = self._sealed_blob()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic_holdout.pt"
            path.write_bytes(blob)
            os.chmod(path, 0)
            metadata = path.stat()
            info = {
                "bytes": len(blob), "sha256_at_seal": hashlib.sha256(blob).hexdigest(),
                "rows": 3, "sequence_size": 5,
            }
            before = {
                "device": metadata.st_dev, "inode": metadata.st_ino,
                "size": metadata.st_size, "atime_ns": metadata.st_atime_ns,
            }
            real_open, count = os.open, 0

            def counted_open(*args, **kwargs):
                nonlocal count
                count += 1
                return real_open(*args, **kwargs)

            with mock.patch.object(score.os, "open", side_effect=counted_open):
                rows, digest = score._open_sealed_once(path, info, before)
            self.assertEqual(count, 1)
            self.assertTrue(torch.equal(rows, expected_rows))
            self.assertEqual(digest, info["sha256_at_seal"])
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0)

    def test_atime_change_fails_before_open(self):
        _, blob = self._sealed_blob()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic_holdout.pt"
            path.write_bytes(blob)
            os.chmod(path, 0)
            metadata = path.stat()
            before = {
                "device": metadata.st_dev, "inode": metadata.st_ino,
                "size": metadata.st_size, "atime_ns": metadata.st_atime_ns - 1,
            }
            info = {
                "bytes": len(blob), "sha256_at_seal": hashlib.sha256(blob).hexdigest(),
                "rows": 3, "sequence_size": 5,
            }
            with mock.patch.object(score.os, "open") as opened:
                with self.assertRaisesRegex(RuntimeError, "immediately before"):
                    score._open_sealed_once(path, info, before)
                opened.assert_not_called()

    def test_exclusive_receipt_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            score._write_json(path, {"attempt": 1}, exclusive=True)
            with self.assertRaises(FileExistsError):
                score._write_json(path, {"attempt": 2}, exclusive=True)


if __name__ == "__main__":
    unittest.main()
