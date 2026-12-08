"""Exercise the real Stage 1.5 file formats and release protocol on a tiny offline Qwen."""
from contextlib import ExitStack
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast, Qwen2ForCausalLM

from comor_v2 import stage15_io as io, stage15_run as run, stage15_router as routing
from comor_v2 import stage15_teacher as teacher, stage15_summary as summary
from comor_v2.stage15_model import fit_feature_stats, routing_features15
from comor_v2.data import fit_statistics, load_splits, sha256_file
from comor_v2.oof_probe import CACHE_VERSION, SUBSETS, ProbeConfig, _code_identity, _digest, grouped_folds
from test_model import tiny_backbone
from test_probe import fixture


class GuardedTestFields(dict):
    opened = 0
    released = False

    def __getitem__(self, key):
        if key in ("regression_labels_T", "regression_labels_A", "regression_labels_V"):
            raise AssertionError("Manual annotations entered the training pipeline")
        if key == "regression_labels":
            if not type(self).released:
                raise AssertionError("Test labels accessed before release")
            type(self).opened += 1
        return super().__getitem__(key)


def inputs(root):
    base = root/"qwen-tiny"
    Qwen2ForCausalLM(tiny_backbone().config).save_pretrained(base)
    vocab = ["[UNK]", "[BOS]", "[EOS]", "<Multimodal>", "</Multimodal>", "The", "sentiment", "is", "text"]
    vocab += [str(i) for i in range(10)]
    tokenizer = Tokenizer(WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token="[UNK]"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", bos_token="[BOS]",
                            eos_token="[EOS]", pad_token="[EOS]").save_pretrained(base)
    data, cache_path = root/"fixture.pkl", root/"probe.pt"
    parts = {s:dict(fixture(s, 10 if s=="train" else 4)) for s in ("train","valid","test")}
    parts["test"] = GuardedTestFields(parts["test"])
    with data.open("wb") as stream:
        pickle.dump(parts, stream)
    splits = load_splits("mosi",data,label_splits=("train","valid"))
    config = {"probe":vars(ProbeConfig()), "dataset":"mosi", "version":CACHE_VERSION,
              "source_sha256":_code_identity(), "subsets":list(SUBSETS)}
    cache = {"config":config, "config_sha256":_digest(config), "data_sha256":sha256_file(data),
             "mask_audit":{s:x.audit for s,x in splits.items()}, "splits":{},
             "statistics":fit_statistics(splits["train"],range(10))}
    for name, part in splits.items():
        p = torch.rand(len(part.ids),3,7).softmax(-1)
        present = torch.tensor([[len(part.sequences[m][i])>0 for m in ("audio","vision")]
                                for i in range(len(part.ids))])
        cache["splits"][name] = dict(ids=part.ids, probabilities=p, presence=present)
    cache["splits"]["train"]["fold"] = torch.from_numpy(grouped_folds(splits["train"].ids, config["probe"]["seed"]))
    cache["payload_sha256"] = _digest(cache)
    torch.save(cache,cache_path)
    return data,cache_path,base


class FlowTests(unittest.TestCase):
    def test_installed_stage1_probe_caches_are_compatible(self):
        # Optional in a standalone checkout, mandatory for each locally installed cache.
        for dataset, n in (("mosi",1284), ("sims",1368)):
            path = io.PROJECT/"outputs"/"cache"/f"oof_cache_{dataset}.pt"
            if not path.is_file():
                self.skipTest(f"Archived Stage 1 input unavailable: {path}")
            with self.subTest(dataset=dataset):
                cache = torch.load(path, map_location="cpu", weights_only=True)
                self.assertEqual(cache["config"]["source_sha256"], _code_identity())
                self.assertEqual(cache["payload_sha256"], _digest({k:v for k,v in cache.items() if k!="payload_sha256"}))
                train = cache["splits"]["train"]
                folds, _ = teacher.fold_plan(train["ids"], cache)
                self.assertEqual(set(folds.tolist()),set(range(5)))
                prob, present = train["probabilities"], train["presence"]
                mean, scale = fit_feature_stats(prob, present)
                x = routing_features15(prob, torch.ones(n,2), present, mean, scale)
                self.assertEqual(x.shape,(n,2,10))
                self.assertTrue(torch.isfinite(x).all())

    def test_claim_and_output_boundaries(self):
        io.ROOT.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=io.ROOT) as tmp:
            path = Path(tmp)/"pilot.claim"
            with io.claim(path) as owner:
                self.assertTrue(owner)
                with io.claim(path) as competitor:
                    self.assertFalse(competitor)
                self.assertTrue(path.exists())
            self.assertFalse(path.exists())
            unsafe = Path(tmp)/"legacy"
            unsafe.symlink_to(io.PROJECT/"outputs",target_is_directory=True)
            with self.assertRaises(ValueError):
                io.checked(unsafe/"cache"/"oof_cache_mosi.pt")

    def test_pilots_confirmation_oof_and_paired_router_release(self):
        torch.set_num_threads(1)
        torch.manual_seed(41)
        io.ROOT.mkdir(exist_ok=True)
        with ExitStack() as stack:
            tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=io.ROOT)))
            stack.enter_context(patch.object(io,"ROOT",tmp))
            stack.enter_context(patch.object(teacher,"ROOT",tmp))
            stack.enter_context(patch.object(GuardedTestFields,"released",False))
            stack.enter_context(patch.object(GuardedTestFields,"opened",0))
            data,cache,base = inputs(tmp)
            real_context = run.Context

            def tiny_context(dataset, labels=("train",), backbone=None, device=None):
                return real_context(dataset, labels, base, device="cpu", data=data, cache_path=cache)

            stack.enter_context(patch.object(run,"Context",side_effect=tiny_context))
            for mode in io.MODES:
                for head in io.HEADS:
                    recipe = run.make_recipe(mode,head,epochs=1,patience=1,microbatch=5,accumulation=1)
                    self.assertEqual(run.run_cell("mosi",recipe,1111),"trained")
            lock = io.lock_winner("mosi")
            winner = lock["recipe"]
            self.assertEqual(min(lock["pilot_scores"].values()),
                             io.check_base("mosi",winner,1111)["best_valid_mae"])
            self.assertEqual(run.run_cell("mosi",winner,1111),"complete")
            with self.assertRaises(FileNotFoundError):
                run.unlock_base("mosi",1111)
            for seed in io.SEEDS[1:]:
                run.run_cell("mosi",winner,seed)
            for seed in io.SEEDS:
                run.run_cell("mosi",winner,seed,variant="T")
            self.assertEqual(summary.collect("mosi")["decision"]["status"],"pending")
            ctx = tiny_context("mosi")
            for fold in range(5):
                self.assertEqual(teacher.build_fold(ctx,lock,fold),"built")
            self.assertEqual(teacher.merge(ctx,lock),"merged")
            for seed in io.SEEDS:
                reports = routing.fit_and_validate("mosi",seed,device="cpu")
                self.assertEqual(reports["C"]["fit"]["joint_backbone_forwards"],0)
                self.assertEqual(reports["C"]["shuffles"],20)
            before = summary.write_summary()["mosi"]
            self.assertEqual(before["scores"]["test"],{})
            self.assertIn(before["decision"]["status"],("go","no-go"))
            self.assertEqual(GuardedTestFields.opened,0)
            self.assertFalse(list(tmp.rglob("test/report.json")))
            GuardedTestFields.released = True
            self.assertEqual(run.unlock_base("mosi",1111),"evaluated")
            self.assertEqual(run.unlock_base("mosi",1111),"complete")
            self.assertEqual(GuardedTestFields.opened,1)
            result = routing.unlock_test("mosi",1111,device="cpu")
            self.assertEqual(result["P"]["split"],"test")
            self.assertEqual(GuardedTestFields.opened,2)
            after = summary.write_summary()["mosi"]
            self.assertEqual(before["decision"],after["decision"])
            self.assertEqual(set(after["scores"]["test"]),{"G","P","C","G_cal"})
