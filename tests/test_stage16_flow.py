"""Cross-task checks for the public Stage 1.6 worker, release graph and fit artifacts."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import torch

from comor_v2 import stage16_io as io, stage16_pipeline as pipe
from comor_v2.runtime import write_json, file_hash, fingerprint
from test_stage16_routing import table
from test_stage15_flow import inputs


class Flow16Tests(unittest.TestCase):
    def setUp(self):
        io.ROOT.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=io.ROOT)
        self.addCleanup(temp.cleanup)
        self.spec = {"protocol_fixture":1}
        self.root = Path(temp.name)/fingerprint(self.spec)
        write_json(self.root/"protocol.json",self.spec)

    def save_result(self,key):
        path = self.root/"fixtures"/(key+".out")
        write_json(path,{"key":key})
        io.seal(self.root,key,[path])
        return path

    def test_explicit_release_requires_complete_untampered_valid_closure(self):
        root = self.root
        with patch.object(io,"source_protocol",return_value=self.spec), patch.object(pipe,"_execute") as execute:
            with self.assertRaises(PermissionError):
                pipe.run_task(root,"mosi/test/1111")
            with self.assertRaises(FileNotFoundError):
                pipe.run_task(root,"mosi/test/1111",unlock_test=True)
            execute.assert_not_called()
            for key in pipe.task_keys():
                path = self.save_result(key)
                if key=="sims/valid/3333":
                    predictions = path
            io.require_release(root,"mosi",True)
            self.assertEqual(set(io.dependencies("summary_test")),
                             {f"{d}/test/{s}" for d in io.DATASETS for s in io.SEEDS})
            with patch.object(io,"source_protocol",return_value={"protocol_fixture":2}):
                with self.assertRaises(ValueError):
                    io.require_release(root,"sims",True)
            predictions.write_text("tampered")
            with self.assertRaisesRegex(ValueError,"Changed output"):
                pipe.run_task(root,"mosi/test/1111",unlock_test=True)
            execute.assert_not_called()

    def test_queue_single_owner_retry_and_idempotence(self):
        root = self.root
        path = root/"claims"/"mosi/inner/0.claim"
        def generate(root,key,unlock_test):
            out = root/"result"
            out.write_text(key)
            return [out]
        with io.claim(path) as owner:
            self.assertTrue(owner)
            with ThreadPoolExecutor(max_workers=4) as pool:
                statuses = list(pool.map(lambda i:pipe.run_task(root,"mosi/inner/0"),range(4)))
            self.assertEqual(statuses,["busy"]*4)
        with patch.object(pipe,"_execute",side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError,"interrupted"):
                pipe.run_task(root,"mosi/inner/0")
        self.assertFalse(path.exists())
        self.assertFalse(io.receipt(root,"mosi/inner/0").exists())
        with patch.object(pipe,"_execute",side_effect=generate) as work:
            pipe.drain(root,["mosi/inner/0"])
            pipe.drain(root,iter(["mosi/inner/0"]))
            self.assertEqual(work.call_count,1)
            self.assertEqual(pipe.run_task(root,"mosi/T1/1"),"pending")
            with self.assertRaisesRegex(RuntimeError,"prerequisites"):
                pipe.drain(root,["mosi/T1/1"])

    def test_output_root_refuses_legacy_symlink_and_task_traversal(self):
        root = self.root
        (root/"alias").symlink_to(io.PROJECT/"outputs",target_is_directory=True)
        with self.assertRaises(ValueError):
            io.checked(root/"alias"/"cache"/"x")
        with self.assertRaises(ValueError):
            io.receipt(root,"mosi/T2/../../legacy")

    def test_context_reads_one_partition_and_matches_archived_loader(self):
        from comor_v2 import stage16_context as scoped
        from comor_v2.stage15_run import Context as Legacy
        with self.assertRaises(PermissionError):
            scoped.Context("mosi", labels=("test",), device="cpu")
        data, cache, base = inputs(self.root)
        options = dict(backbone=base, device="cpu", data=data, cache_path=cache)
        archived = Legacy("mosi", labels=("valid",), **options)
        with data.open("rb") as f:
            valid = pickle.load(f)["valid"]
        class OnePartition(dict):
            def __getitem__(self, key):
                if key != "valid":
                    raise AssertionError(f"Unrequested partition {key}")
                return valid
        with patch.object(scoped,"locked_recipe",return_value={"sources":archived.sources}), \
             patch.object(scoped.pickle,"load",return_value=OnePartition()):
            ctx = scoped.Context("mosi",labels=("valid",),**options)
        self.assertEqual(set(ctx.splits),{"valid"})
        self.assertEqual(set(ctx.cache["splits"]),{"valid"})
        a,b = ctx.splits["valid"],archived.splits["valid"]
        self.assertEqual(a.ids,b.ids)
        self.assertEqual(a.audit,b.audit)
        for key in ("labels","quality","text_mask"):
            self.assertTrue((getattr(a,key)==getattr(b,key)).all())
        for modality in a.sequences:
            for x,y in zip(a.sequences[modality],b.sequences[modality],strict=True):
                self.assertTrue((x==y).all())

    def test_fit_reload_checks_cover_mosi_protection_and_all_three_families(self):
        raw = table(40)
        folder = self.root/"oof"/"mosi"
        folder.mkdir(parents=True)
        payload = {k:torch.as_tensor(v) for k,v in raw.items() if k!="ids"}
        payload.update(ids=raw["ids"].tolist(),protocol=self.root.name,dataset="mosi",scale=3.)
        path = folder/"experts_train.pt"
        torch.save(payload,path)
        write_json(folder/"merge.json",dict(dataset="mosi",n=40,scale=3.,table_sha256=file_hash(path)))
        paths = pipe._fits(self.root,"mosi",True)
        fits = pipe._fits(self.root,"mosi",False)
        self.assertEqual(set(fits),set(pipe.cells("mosi")))
        self.assertTrue(all(track=="plain" for _,track,_ in pipe.cells("sims")))
        safe = fits["dual_7b","safe","C_pred"]
        self.assertEqual(safe["identity"]["train_sha256"],file_hash(path))
        self.assertIn("dual_bound",fits["single_7b","plain","C_pred"]["certificate"])
        item = io.read(paths[0])
        item["identity"]["dataset"]="sims"
        write_json(paths[0],item)
        with self.assertRaisesRegex(ValueError,"checkpoint"):
            pipe._fits(self.root,"mosi",False)
