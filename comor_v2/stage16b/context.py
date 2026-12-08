"""Use the immutable Stage 1.5 collator and recipe, with a separate 1.6B release boundary."""
import json
from pathlib import Path
import torch

from ..data import SPECS
from ..oof_probe import load_cache
from ..pipeline import require_gpu
from ..runtime import PROJECT, DEFAULT_BACKBONE, DEFAULT_OUTPUT, base_identity, file_hash
from ..stage15_io import locked_recipe
from ..stage15_run import Context as LegacyContext
from ..stage16_context import _read_partition
from . import io


class Context(LegacyContext):
    def __init__(self,dataset,splits,*,root=None,unlock_test=False,device=None,
                 data=None,cache_path=None,backbone=DEFAULT_BACKBONE):
        splits=tuple(splits)
        if not splits or len(set(splits))!=len(splits) or set(splits)-{"train","valid","test"}:
            raise ValueError("Invalid partition request")
        if "test" in splits:
            io.require_release(root,dataset,unlock_test)
            if splits!=("test",):
                raise ValueError("Test release must request exactly the test partition")
        self.dataset=dataset
        self.spec=SPECS[dataset]
        self.path=Path(data or self.spec.path)
        self.backbone=Path(backbone)
        self.device=require_gpu() if device is None else torch.device(device)
        self.cache=load_cache(dataset,self.path,cache_path or DEFAULT_OUTPUT/"cache"/f"oof_cache_{dataset}.pt")
        lock=locked_recipe(dataset)
        self.recipe=lock["recipe"]
        expected=lock["sources"]
        self.sources=dict(protocol="stage15-visible-null-01-v1",data_sha256=self.cache["data_sha256"],
                          probe_payload_sha256=self.cache["payload_sha256"],
                          probe_config_sha256=self.cache["config_sha256"],
                          base=json.loads(json.dumps(base_identity(self.backbone))),
                          source_sha256={s:file_hash(PROJECT/"comor_v2"/s) for s in expected["source_sha256"]})
        head="scalar" if dataset=="mosi" else "hl_gauss"
        if self.sources!=expected or (self.recipe["mode"],self.recipe["head"])!=("lora_full",head):
            raise ValueError("Invalid locked backbone, data or recipe")
        self.splits={}
        for split in splits:
            part=_read_partition(dataset,split,self.path)
            if (part.ids!=self.cache["splits"][split]["ids"] or part.audit!=self.cache["mask_audit"][split]):
                raise ValueError(f"Partition or frame audit differs on {split}")
            self.splits[split]=part
        self.cache["splits"]={s:self.cache["splits"][s] for s in splits}
        self.cache["mask_audit"]={s:self.cache["mask_audit"][s] for s in splits}
        self.collators={}
