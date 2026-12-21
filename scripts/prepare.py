"""Build ragged train and validation views from the registered feature pickles."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comor_v2.stage3 import data, protocol
from comor_v2.stage3_pure import STAGE3A

if __name__ == '__main__':
    for ds,spec in protocol.DATASETS.items():
        if protocol.file_hash(Path(spec['path'])) != spec['sha256']:
            raise ValueError('Unexpected feature archive for '+ds)
        for split in ('train','valid'):
            print(ds,split,data.prepare(STAGE3A,ds,split)['rows'])
