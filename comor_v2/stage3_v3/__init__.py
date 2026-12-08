"""Four endogenous coalition forecasts from a single frozen Qwen decoder."""
from ..stage3_pure import DATASETS, check_source, datasets_arg, fit_role_statistics, grouped_plan
from ..stage3_pure import prepared as _prepared

ROLES = ("T", "TA", "TV", "TAV")


def prepared(dataset, split, view="G"):
    """Authorize the split before resolving or opening any corpus path."""
    check_source(dataset, split)
    return _prepared(dataset, split, view)
