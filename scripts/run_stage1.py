"""Train one Stage 1 variant and evaluate its validation-selected checkpoint."""
from _environment import local_runtime

local_runtime()
from comor_v2.pipeline import options, run


if __name__ == "__main__":
    parser = options(__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--evaluate-only", action="store_true",
                        help="Finish post-selection exports of a run with a completed training.json")
    run(parser.parse_args())
