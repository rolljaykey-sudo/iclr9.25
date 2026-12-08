"""Build or merge fold-isolated 7B teacher endpoint predictions."""
from _stage15_environment import local_runtime15

local_runtime15()

from comor_v2.stage15_teacher import main

if __name__ == "__main__":
    main()
