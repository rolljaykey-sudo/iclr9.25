"""Build grouped cross-fitted reference targets in an allocated job."""
from _environment import local_runtime

local_runtime()

from comor_v2.oof_probe import main

if __name__ == "__main__":
    main()
