"""Run the archived static readout analysis for the two P0 datasets only."""
from .common import ROOT, check_base
from .scoring import original, putcsv

if __name__ == '__main__':
    check_base()
    subsets, corrections = [], []
    for dataset in ('mosi', 'sims'):
        (ROOT / 'baseline' / dataset).mkdir(parents=True, exist_ok=True)
        rows, rates = original(dataset)
        subsets.extend(rows)
        corrections.extend(rates)
    putcsv(ROOT / 'selected_subsets.csv', subsets)
    putcsv(ROOT / 'selected_correction.csv', corrections)
