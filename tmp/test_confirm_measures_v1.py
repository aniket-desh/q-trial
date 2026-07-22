import ast
import contextlib
import hashlib
import io
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import confirm_measures_v1 as c
import lock_confirm_v1 as locks
import measures as m
import replica_common_epiplexity_v1 as pair
import torch


FROZEN = {
    "_fr_": "e18e0c95e033c3aac776fccfe74ed0afce72f6906e6f80202c91bf69b11c4099",
    "_sp_": "f827f5d50c28618b6355afe720439c7151982a1c0be89f99e2289ef284d2f83c",
    "_sp2_": "841b8a92e87d919fd879378f149d1cc33b44aaaee2bd443a4004bfc80d3c840e",
    "_pc_": "80c5bb19b53ae1395c74e3c15c6f894e1388939ad54e9658522968c116a3d88f",
}


class ConfirmScopeTest(unittest.TestCase):
    @staticmethod
    def pool_manifest():
        pools = []
        for p, name in enumerate(("A", "B", "E")):
            start, stop = 2400 * p, 2400 * (p + 1)
            pools.append({"name": name, "row_start": start, "row_stop": stop,
                          "rows": 2400, "observer_rows": list(range(start, start + 64)),
                          "patch_rows": list(range(start, start + 128)),
                          "document_groups": 2,
                          "document_group_set_sha256": f"{p + 1:064x}"})
        return {"train_shards": [{"replica": 0, "measure_pools": pools}]}

    def test_restore_reentrant_and_wrong_path(self):
        names = c._Scope._CONSTANTS + c._Scope._FUNCTIONS
        before = {name: getattr(m, name) for name in names}
        train = m.paths.TRAIN_FILE
        m._FRT_CACHE["sentinel"] = 1
        with c._scope(0):
            self.assertTrue(m.paths.TRAIN_FILE.endswith("confirm_v1/train_d0.pt"))
            self.assertFalse(m._FRT_CACHE)
            with self.assertRaises(RuntimeError):
                with c._scope(0):
                    pass
            with self.assertRaises(RuntimeError):
                m.load_all_seqs("/tmp/wrong.pt", 1)
        self.assertEqual(m.paths.TRAIN_FILE, train)
        self.assertTrue(all(getattr(m, name) == value
                            for name, value in before.items()))
        self.assertEqual(m._FRT_CACHE.pop("sentinel"), 1)
        with self.assertRaisesRegex(ValueError, "boom"):
            with c._scope(1):
                raise ValueError("boom")
        self.assertEqual(m.paths.TRAIN_FILE, train)
        with c._scope(0):
            pass

    def test_concurrent_scope_fails(self):
        ready = threading.Event()
        release = threading.Event()

        def hold():
            with c._scope(0):
                ready.set()
                release.wait(2)

        thread = threading.Thread(target=hold)
        thread.start()
        self.assertTrue(ready.wait(2))
        with self.assertRaises(RuntimeError):
            with c._scope(1):
                pass
        release.set()
        thread.join()

    def test_frozen_measure_ast(self):
        with open(m.__file__) as f:
            tree = ast.parse(f.read())
        for prefix, expected in FROZEN.items():
            nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name.startswith(prefix)]
            payload = "\n".join(ast.dump(node, include_attributes=False)
                                for node in nodes)
            self.assertEqual(hashlib.sha256(payload.encode()).hexdigest(), expected)

    def test_summary_uses_replica_not_mtime_as_scope(self):
        model = os.path.join(c.ROOT, "runs", "confirm_v1",
                             "L16_lr0.15_bs32768_wd0.1_d1_s0", "model.pt")
        ckpt = {"confirm_protocol": 1, "hparams": {"data_replica": 1},
                "_model_path": model, "_run_dir": os.path.dirname(model)}
        fake_scope = contextlib.nullcontext(
            SimpleNamespace(paths={"frontier": "/tmp/frontier.pt"}))
        c._FRONTIER_CACHE.clear()
        with (mock.patch.object(c, "_all_pilot_protocols_gate", return_value={}),
              mock.patch.object(c, "_train_fleet_gate", return_value={}),
              mock.patch.object(c, "_predictor_protocol_gate", return_value={}),
              mock.patch.object(c, "_scope", return_value=fake_scope) as scope,
              mock.patch.object(c, "_gate_stamp"),
              mock.patch.object(c, "model_content_id",
                                return_value={"size": 123, "sha256": "abc"}),
              mock.patch.object(m, "_fr_protocol"),
              mock.patch.object(m, "_frontier_stats",
                                return_value={"frontier_distortion": 0.5})):
            self.assertEqual(c.frontier_summary(ckpt)["frontier_distortion"], 0.5)
        scope.assert_called_once_with(1)
        self.assertIn((1, "abc"), c._FRONTIER_CACHE)
        c._FRONTIER_CACHE.clear()

    def test_model_content_id_rehashes_same_size_same_mtime_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            path.write_bytes(b"aaa")
            first_stat = path.stat()
            c._MODEL_ID_CACHE.clear()
            first = c.model_content_id(path)
            path.write_bytes(b"bbb")
            os.utime(path, ns=(first_stat.st_atime_ns, first_stat.st_mtime_ns))
            second = c.model_content_id(path)
            self.assertEqual(first["size"], second["size"])
            self.assertNotEqual(first["sha256"], second["sha256"])
            c._MODEL_ID_CACHE.clear()

    def test_document_pool_rows_and_patch_horizon(self):
        manifest = json.dumps(self.pool_manifest())
        with mock.patch("builtins.open", return_value=io.StringIO(manifest)):
            indices = c._observer_pool_indices(0)
        self.assertEqual(set(indices), {"A", "B", "E"})
        self.assertTrue(all(len(indices[name]["observer"]) == 64
                            and len(indices[name]["patch"]) == 128
                            for name in indices))

        full = torch.arange(7200 * 4).view(-1, 1).repeat(1, 3)
        fake = {"A": {"observer": torch.arange(64), "patch": torch.arange(128),
                      "range": (0, 2400)},
                "B": {"observer": torch.arange(2400, 2464),
                      "patch": torch.arange(2400, 2528), "range": (2400, 4800)},
                "E": {"observer": torch.arange(4800, 4864),
                      "patch": torch.arange(4800, 4928), "range": (4800, 7200)}}
        with (mock.patch.object(m, "SEQ_LEN", 8), mock.patch.object(m, "PC_LEN", 2),
              mock.patch.object(m, "load_all_seqs", return_value=full),
              mock.patch.object(c, "_observer_pool_indices", return_value=fake)):
            with c._scope(0):
                a, b, receiver = m._pc_rows()
                self.assertEqual((len(a), len(b), len(receiver)), (128, 128, 28544))
                self.assertEqual(m._PC_TRAIN_TOKENS, full.numel())
                self.assertTrue(((receiver[:, 0] % 7200) >= 4800).all())
                self.assertTrue(((a[:, 0] % 7200) < 2400).all())
                self.assertTrue((((b[:, 0] % 7200) >= 2400)
                                 & ((b[:, 0] % 7200) < 4800)).all())

    def test_spectral_v3_ridge_free_energy_scaling(self):
        gates = c._spectral_v3_unit_gates()
        self.assertLess(gates["ridge_stationarity_error"], 1e-10)
        self.assertLess(gates["small_W_code_error"], 1e-6)
        self.assertLess(gates["residual_scaling_error"], 1e-12)
        self.assertLess(gates["matched_width_constant_error"], 1e-12)

    def test_spectral_v3_accepts_actual_fixed_margin(self):
        summary = {
            "spectral_v3_transfer_margin": m.SP_ALIGNED_GAIN_MIN,
            "spectral_v3_seed_delta": 0.0, "spectral_v3_fold_delta": 0.0,
            "spectral_v3_stat_mse_error": 0.0,
        }
        c._spectral_v3_accept(summary)
        summary["spectral_v3_transfer_margin"] = m.SP_ALIGNED_GAIN_MIN - 1e-12
        with self.assertRaisesRegex(RuntimeError, "transfer margin"):
            c._spectral_v3_accept(summary)

    def test_replica_common_paper_scaling_and_semantic_null(self):
        gates = pair._unit_gates()
        self.assertLess(gates["ridge_stationarity_error"], 1e-10)
        self.assertLess(gates["direct_stat_replay_error"], 1e-8)
        self.assertGreater(gates["synthetic_semantic_margin_bits"], 0)
        self.assertEqual(gates["permutation_inverse_error"], 0)
        self.assertEqual(gates["permutation_fixed_points"], 0)
        self.assertEqual(gates["permutation_block_escapes"], 0)

    def test_pilot_manifest_gate_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data" / "confirm_v1"
            run_root = root / "runs" / "confirm_v1"
            data_dir.mkdir(parents=True)
            run_root.mkdir(parents=True)
            for name in ("confirm_zoo_v1.py", "train_confirm_v1.py",
                         "train_common.py"):
                (root / name).write_text(name)
            train = (data_dir / "train_d0.pt")
            train.write_bytes(b"own TRAIN")
            (data_dir / "train_d1.pt").write_bytes(b"other TRAIN")
            shard = {"replica": 0, "rows": 7200, "sequence_size": 2049,
                     "sha256": c._file_id(train)["sha256"]}
            data_manifest = data_dir / "train_data_manifest.json"
            data_manifest.write_text(json.dumps({"train_shards": [shard]}))
            main = [{"id": "main"}]
            cell = {"n_layer": 18, "n_head": 18, "n_embd": 1152,
                    "lr": 0.2, "total_batch_size": 65536,
                    "weight_decay": 0.2}
            configs = []
            for s in range(2):
                run_id = f"pilot_L18_lr0.2_bs65536_wd0.2_d0_s{s}"
                configs.append({
                    "id": run_id, "excluded": True, "cell": cell,
                    "data_replica": 0, "init_replica": s,
                    "init_seed": (73101, 73102)[s],
                    "loader_seed": (74101, 74102)[s],
                    "input_bin": str(train), "out_dir": str(run_root / run_id),
                })
            rels = ("confirm_zoo_v1.py", "train_confirm_v1.py",
                    "train_common.py", "data/confirm_v1/train_data_manifest.json",
                    "data/confirm_v1/train_d0.pt", "data/confirm_v1/train_d1.pt")
            lock = {"version": 1, "scope": "TRAIN-only",
                    "files": {rel: c._file_id(root / rel)["sha256"] for rel in rels},
                    "grid_ids": ["main"]}
            lock_path = run_root / "train_frozen_hashes.json"
            lock_path.write_text(json.dumps(lock))
            lock_hash = c._file_id(lock_path)["sha256"]
            manifests = []
            for cfg in configs:
                out = Path(cfg["out_dir"])
                out.mkdir()
                model = out / "model.pt"
                model.write_bytes(cfg["id"].encode())
                h = cfg["cell"]
                manifest = {
                    "version": 1, "id": cfg["id"],
                    "hparams": {**h, "seed": cfg["init_seed"],
                                "loader_seed": cfg["loader_seed"],
                                "data_replica": 0,
                                "init_replica": cfg["init_replica"]},
                    "excluded_pilot": True, "train_loss": 3.0001,
                    "target_train_loss": 3.0, "loss_tolerance": 2e-4,
                    "schedule_epochs": 32, "hard_ceiling_epochs": 64,
                    "lr_floor": 0.08, "steps_per_epoch": 225,
                    "bracket": {"step": 10, "upper_ce": 3.1,
                                "lower_ce": 2.9, "alpha": 0.5},
                    "replay": {"tolerance": 1e-5, "coarse_error": 0.0,
                               "upper_error": 0.0, "lower_error": 0.0},
                    "data": {"replica": 0, "sha256": shard["sha256"],
                             "rows": 7200},
                    "train_frozen_hashes_sha256": lock_hash,
                    "model_sha256": c._file_id(model)["sha256"],
                    "wall_seconds": 1.0,
                }
                path = out / "train_manifest.json"
                path.write_text(json.dumps(manifest))
                manifests.append((path, manifest))

            with (mock.patch.object(c, "ROOT", str(root)),
                  mock.patch.object(c, "DATA_DIR", data_dir),
                  mock.patch.object(c, "main_configs", return_value=main),
                  mock.patch.object(c, "pilot_configs", return_value=configs)):
                c._PILOT_GATE_CACHE.clear()
                receipt = c._pilot_gate(0)
                self.assertEqual(len(receipt["excluded_pilots"]), 2)
                self.assertEqual(receipt, json.loads(json.dumps(receipt)))
                bad = dict(manifests[0][1], excluded_pilot=False)
                manifests[0][0].write_text(json.dumps(bad))
                c._PILOT_GATE_CACHE.clear()
                with self.assertRaisesRegex(RuntimeError, "manifest mismatch"):
                    c._pilot_gate(0)
            c._PILOT_GATE_CACHE.clear()

    def test_predictor_locks_are_ordered_and_write_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = root / "runs" / "confirm_v1"
            runs.mkdir(parents=True)
            source_lock = runs / "source.json"
            protocol_lock = runs / "protocol.json"
            pilot_model = runs / "pilot" / "model.pt"
            pilot_model.parent.mkdir()
            pilot_model.write_bytes(b"pilot")
            common = (mock.patch.object(locks, "ROOT", root),
                      mock.patch.object(locks, "RUN_DIR", runs),
                      mock.patch.object(locks, "PREDICTOR_SOURCE_LOCK", source_lock),
                      mock.patch.object(locks, "PREDICTOR_PROTOCOL_LOCK", protocol_lock))
            with common[0], common[1], common[2], common[3], \
                    mock.patch.object(locks, "_predictor_source_payload",
                                      return_value={"stage": "source"}):
                with self.assertRaisesRegex(RuntimeError, "before pilot/main"):
                    locks.freeze_predictor_sources()
                pilot_model.unlink()
                locks.freeze_predictor_sources()
                locks.freeze_predictor_sources()
                with mock.patch.object(locks, "_predictor_source_payload",
                                       return_value={"stage": "changed"}):
                    with self.assertRaisesRegex(RuntimeError, "refusing replacement"):
                        locks.freeze_predictor_sources()

            main = runs / "main" / "model.pt"
            main.parent.mkdir()
            main.write_bytes(b"main")
            common = (mock.patch.object(locks, "ROOT", root),
                      mock.patch.object(locks, "RUN_DIR", runs),
                      mock.patch.object(locks, "PREDICTOR_SOURCE_LOCK", source_lock),
                      mock.patch.object(locks, "PREDICTOR_PROTOCOL_LOCK", protocol_lock))
            with common[0], common[1], common[2], common[3], \
                    mock.patch.object(locks, "main_configs",
                                      return_value=[{"id": "main"}]), \
                    mock.patch.object(locks, "_protocol_payload",
                                      return_value={"stage": "protocol"}):
                with self.assertRaisesRegex(RuntimeError, "before main64/caches"):
                    locks.freeze_predictor_protocols()
                main.unlink()
                locks.freeze_predictor_protocols()
                locks.freeze_predictor_protocols()
                with mock.patch.object(locks, "_protocol_payload",
                                       return_value={"stage": "changed"}):
                    with self.assertRaisesRegex(RuntimeError, "refusing replacement"):
                        locks.freeze_predictor_protocols()


if __name__ == "__main__":
    unittest.main()
