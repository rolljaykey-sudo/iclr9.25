import importlib
from pathlib import Path
import sys
import torch

root = Path.cwd().resolve()
assert not torch.cuda.is_available()
for key in ('comor_v2.stage3_v3.model','p0v3.controls','acl_suppl_zero.interventions'):
    assert Path(importlib.import_module(key).__file__).is_relative_to(root)
count = 0
for pkg in ('comor_v2','p0v3','acl_p0','acl_suppl_zero','acl_revision_exp','no_ssd_ablation','mca_control','scripts'):
    for f in sorted(Path(pkg).rglob('*.py')):
        mod = f.parent if f.name=='__init__.py' else f.with_suffix('')
        obj = importlib.import_module('.'.join(mod.parts))
        assert Path(obj.__file__).resolve()==f.resolve(), f
        count+=1
print('Imported',count,'isolated package modules')
