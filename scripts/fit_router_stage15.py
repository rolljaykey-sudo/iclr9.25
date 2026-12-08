"""Fit the paired Stage 1.5 utility routers and evaluate locked interventions."""
from _stage15_environment import local_runtime15

local_runtime15()
from comor_v2.stage15_router import main


if __name__ == "__main__":
    main()
