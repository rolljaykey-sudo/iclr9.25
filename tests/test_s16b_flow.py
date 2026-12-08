"""Task-level checks using synthetic receipts and train-only video partitions."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from comor_v2.runtime import fingerprint,write_json
from comor_v2.stage16b import io,pipeline
from comor_v2.stage16b.context import Context
from comor_v2.stage16b.oof import paired_predictions


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        io.ROOT.mkdir(parents=True,exist_ok=True)
        temp=tempfile.TemporaryDirectory(dir=io.ROOT)
        self.addCleanup(temp.cleanup)
        self.spec={"fixture":1}
        self.root=Path(temp.name)/fingerprint(self.spec)
        write_json(self.root/"protocol.json",self.spec)

    def fixture(self,key):
        p=self.root/"synthetic"/(key+".out")
        write_json(p,dict(key=key))
        io.seal(self.root,key,[p])
        return p

    def test_explicit_test_gate_precedes_context_and_verifies_both_corpora(self):
        with patch.object(io,"source_protocol",return_value=self.spec):
            with self.assertRaises(PermissionError):
                Context("mosi",("test",),root=self.root,device="cpu")
            with self.assertRaises(FileNotFoundError):
                pipeline.drain(self.root,["mosi/test/1111"],unlock_test=True)
            for ds in io.DATASETS:
                for k in (f"{ds}/preflight/0",f"{ds}/pilot/0"):
                    self.fixture(k)
                cp=io.choice_path(self.root,ds)
                write_json(cp,dict(aux_vision_weight=0.))
                io.seal(self.root,f"{ds}/lock",[cp])
            for key in pipeline.full_keys(io.DATASETS):
                if key=="summary":
                    summary=self.root/"summary.json"
                    write_json(summary,dict(complete=True))
                    io.seal(self.root,key,[summary])
                else:
                    out=self.fixture(key)
                    if key=="sims/valid/3333":
                        last_valid=out
            io.require_release(self.root,"mosi",True)
            last_valid.write_text("changed")
            with self.assertRaisesRegex(ValueError,"Changed artifact"):
                Context("mosi",("test",),root=self.root,unlock_test=True,device="cpu")

    def test_atomic_owner_and_failure_retry(self):
        def fail(*args):
            raise RuntimeError("interrupted")
        key="mosi/preflight/0"
        path=self.root/"claims"/(key+".claim")
        with io.claim(path) as owner:
            self.assertTrue(owner)
            with io.claim(path) as another:
                self.assertFalse(another)
        with patch.object(pipeline,"execute",side_effect=fail):
            with self.assertRaisesRegex(RuntimeError,"interrupted"):
                pipeline.drain(self.root,[key])
        self.assertFalse(path.exists())
        self.assertFalse(io.receipt(self.root,key).exists())

    def test_ten_fits_and_deployment_reuses_pilot(self):
        keys=pipeline.full_keys(["mosi"])
        for role in ("inner","refit"):
            self.assertEqual(sum(k.startswith(f"mosi/{role}/") for k in keys),5)
        self.assertNotIn("mosi/deploy/1111",keys)
        self.assertIn("mosi/inner/2",io.dependencies(self.root,"mosi/refit/2"))
        self.assertIn("mosi/lock",io.dependencies(self.root,"mosi/valid/1111"))

    def test_paired_held_export_rejects_reordered_ids(self):
        class Toy(torch.nn.Module):
            def forward(self,batch):
                v=batch["labels"]
                return {"t":{"z_hat":v/3},"m":{"z_hat":v/3+.2}}
        y=torch.tensor([1.,-1.])
        b={"id":["s$_$a","s$_$b"],"labels":y}
        out=paired_predictions(Toy(),[b],b["id"],y,3)
        self.assertEqual(out["ids"],b["id"])
        torch.testing.assert_close(out["t"],y.double()/3)
        with self.assertRaises(ValueError):
            paired_predictions(Toy(),[b],b["id"][::-1],y,3)
