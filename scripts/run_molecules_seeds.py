"""Seeded ADAPT-type runs for the close competitors on LiH at 3.0 A (paper, Sec. IV G): ADAPT-VQE and
TETRIS-ADAPT-VQE with the UCCSD pool, four extra seeds each (BFGS starting points perturbed by 1e-12).

    python scripts/run_molecules_seeds.py      # appends to results/molecules.json
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
import run_molecules as RMol
from multiprocessing import Pool

if __name__ == "__main__":
    specs = []
    for s in (1, 2, 3, 4):
        j = {"jitter": RMol.JIT, "seed": s}
        specs += [("main", "lih_3.0", "adapt", dict({"pool": "uccsd", "max_ops": 40}, **j)),
                  ("strong", "lih_3.0", "adapt", dict({"pool": "uccsd", "batch": "tetris"}, **j))]
    res = json.load(open(RMol.OUT))
    done = {(d["src"], d["system"], d["kind"], json.dumps(d["params"], sort_keys=True)) for d in res}
    specs = [s for s in specs if (s[0], s[1], s[2], json.dumps(s[3], sort_keys=True)) not in done]
    with Pool(2) as p:
        for d in p.imap_unordered(RMol.task, specs, chunksize=1):
            res = json.load(open(RMol.OUT)); res.append(d); json.dump(res, open(RMol.OUT, "w"))
            print(f"  {d['system']} {d['kind']} {d['params']}: done ({d['wall']:.0f}s)", flush=True)
