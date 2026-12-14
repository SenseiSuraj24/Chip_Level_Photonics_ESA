"""Reproduce the numbers and figures of the paper.

    python3 main.py                  # all stages, in order (about 20 minutes)
    python3 main.py figures          # one or more stages; earlier results must already exist
"""
import sys
import time

import analysis
import design
import figures
import verification

STAGES = {"design": design.run, "analysis": analysis.run, "verification": verification.run, "figures": figures.run}


def main(names):
    unknown = [n for n in names if n not in STAGES]
    if unknown:
        sys.exit("unknown stage(s): %s; choose from %s" % (", ".join(unknown), ", ".join(STAGES)))
    for name in names or list(STAGES):
        start = time.time()
        print("===== %s =====" % name, flush=True)
        STAGES[name]()
        print("----- %s done in %.0f s -----" % (name, time.time() - start), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
