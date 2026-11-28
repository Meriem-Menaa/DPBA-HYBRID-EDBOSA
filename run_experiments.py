"""Batch runner for the experiments of the paper.

Example (one family, 10 seeds, the six algorithms of the paper):
    python run_experiments.py --instances or_pas_dept2_short00 or_pas_dept2_short01 --seeds 1-10

Quick check of the whole chain (tiny budget, ~1-2 min):
    python run_experiments.py --instances or_pas_dept2_short00 --seeds 1 --smoke

Results are appended to a CSV (one row per instance / algorithm / seed); an interrupted run
can be restarted with the same command: finished runs are skipped.
"""
import argparse, os, sys, time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["PAS_GENDER_PROP"] = "1"

import warnings
warnings.filterwarnings("ignore")
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pas_engine as E

ALGO_NAMES = ["DBO", "EDBO", "SA only", "EDBO-SA", "EDBO-SA+I(0.25)", "EDBO-SA+I(1)"]


def make_algos(P):
    return {
        "DBO":             dict(P, use_edbo=True,  cx_on=False, use_sa=False),
        "EDBO":            dict(P, use_edbo=True,  cx_on=True,  use_sa=False),
        "SA only":         dict(P, use_edbo=False, cx_on=False, use_sa=True),
        "EDBO-SA":         dict(P, use_edbo=True,  cx_on=True,  use_sa=True),
        "EDBO-SA+I(0.25)": dict(P, use_edbo=True,  cx_on=True,  use_sa=True, gamma=0.25),
        "EDBO-SA+I(1)":    dict(P, use_edbo=True,  cx_on=True,  use_sa=True, gamma=1.0),
    }


def parse_seeds(s):
    if "-" in s and "," not in s:
        a, b = s.split("-"); return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def find_instance(name, instance_dir):
    if os.path.isfile(name): return os.path.abspath(name)
    fn = name if name.endswith(".xml") else name + ".xml"
    for root, _d, files in os.walk(instance_dir):
        if fn in files: return os.path.abspath(os.path.join(root, fn))
    sys.exit(f"{fn} not found under '{instance_dir}'. Download the benchmark from http://bitbucket.org/satt/or-pas")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", nargs="+", required=True, help="instance names (e.g. or_pas_dept2_short00) or paths to .xml files")
    ap.add_argument("--instance-dir", default="instances", help="folder searched for the .xml files (default: instances)")
    ap.add_argument("--algos", nargs="+", default=ALGO_NAMES, choices=ALGO_NAMES)
    ap.add_argument("--seeds", default="1-10", help="e.g. 1-10 or 1,2,5 (default: 1-10, as in the paper)")
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--sol-dir", default=None, help="if given, the realised plans are exported as XML in this folder")
    ap.add_argument("--smoke", action="store_true", help="tiny budget, only to check that everything runs")
    ap.add_argument("--quiet", action="store_true", help="do not print every daily solve")
    a = ap.parse_args()

    P = dict(E.P_ARTICLE)
    if a.smoke: P.update(N=12, T_max=4, sa_max_iters=20000, per_temp=200)
    ALGOS = make_algos(P)
    seeds = parse_seeds(a.seeds)

    done = set()
    rows = []
    if os.path.exists(a.out):
        old = pd.read_csv(a.out); rows = old.to_dict("records")
        done = set(zip(old.instance, old.algo, old.seed))

    warmed = False
    for name in a.instances:
        path = find_instance(name, a.instance_dir)
        inst = E.get_instance(path)
        if not warmed:
            t = time.time(); E.warmup(inst); warmed = True
            print(f"numba warm-up: {time.time() - t:.1f} s (not counted in any CPU time)")
        for algo in a.algos:
            for seed in seeds:
                if (inst.name, algo, seed) in done: continue
                print("=" * 100); print(f"{algo} | {inst.name} | seed {seed}")
                row, _L, _plan, _xml = E.run_one(inst, algo, ALGOS[algo], seed, sol_dir=a.sol_dir, verbose=not a.quiet)
                rows.append(row); pd.DataFrame(rows).to_csv(a.out, index=False)
                print(f"--> cost = {row['cost']:,.0f} | violations = {row['violations']} | CPU = {row['cpu_s']:.1f} s")
    print(f"done -> {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
