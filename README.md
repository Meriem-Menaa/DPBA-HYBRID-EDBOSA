# EDBO-SA for the DPBAOR

Code of the paper

> M. Menaa, T. Tlili, D. Alshoaibi, **"Advances in healthcare optimization models and resolution of the dynamic patient bed assignment with operating room constraints"**.

It solves the *Dynamic Patient Bed Assignment problem with Operating Room constraints* (DPBAOR) on the benchmark of
[Ceschia & Schaerf (2014)](https://doi.org/10.1007/s10951-014-0407-8) by **daily re-optimization**, with an Enhanced Dung Beetle Optimizer
(EDBO: standard DBO + horizontal and vertical crossovers) hybridized with Simulated Annealing (SA), a warm start, an admission gate with rollback,
and an idle-resource anticipation term.

## Repository content

| File | Purpose |
| --- | --- |
| `pas_engine.py` | The engine: instance parser, random-key encoding, scoring heuristic, repair, DBO / EDBO, SA (numba kernels), warm start, admission gate + rollback, anticipation, Python port of the validator cost. |
| `run_experiments.py` | Command-line runner: any instances × algorithms × seeds, results in a CSV (resumable). |
| `short_fam_1_one_instance_article.ipynb` | Notebook: **one instance, one run** of the six algorithms, comparison with the literature, plots, Excel export, optional check with the original C++ validator. |
| `short_fam_1_single_cell.py` | The same code as a single script without comments (the version meant for the article). |
| `instances/` | Put the benchmark `.xml` files here (see `instances/README.md`). |
| `requirements.txt`, `LICENSE`, `.gitignore` | Environment, license, ignored files. |

## Installation

Python 3.11 was used for the paper (3.10+ should work).

```bash
git clone https://github.com/Meriem-Menaa/EDBO-SA-for-PBAOR.git
cd EDBO-SA-for-PBAOR
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download the instances from <http://bitbucket.org/satt/or-pas> and copy the `.xml` files into `instances/`.

The first run compiles the numba kernels (about 1 minute); they are cached on disk afterwards.
Without numba the code falls back to pure Python, which is **very** slow.

## Quick start

**Notebook (one instance, one seed).** Open `short_fam_1_one_instance_article.ipynb` and run all cells.
Default: `or_pas_dept2_short00`, seed 1, the six algorithms (about 6–8 min on a laptop).
Set `SMOKE_TEST = True` in the first code cell to check the chain in 1–2 minutes with a tiny budget.

**Command line.**

```bash
# check that everything works (tiny budget)
python run_experiments.py --instances or_pas_dept2_short00 --seeds 1 --smoke

# one full instance, article budget, 10 seeds, the six algorithms
python run_experiments.py --instances or_pas_dept2_short00 --seeds 1-10 --out short1_00.csv

# a subset of algorithms, plans exported as XML (for the C++ validator)
python run_experiments.py --instances or_pas_dept2_short00 --algos "EDBO-SA" "EDBO-SA+I(1)" --seeds 1-3 --sol-dir solutions
```

Options: `--instances`, `--instance-dir`, `--algos`, `--seeds` (`1-10` or `1,2,5`), `--out`, `--sol-dir`, `--smoke`, `--quiet`.
An interrupted run is resumed by launching the same command again.

## Algorithms compared

All six share the same encoding, repair, warm start, admission gate, dynamic loop and seeds.

| Name | Beetle phase | Crossovers | SA | Anticipation γ |
| --- | :-: | :-: | :-: | :-: |
| `DBO` | yes | no | no | 0 |
| `EDBO` | yes | yes | no | 0 |
| `SA only` | no (scoring heuristic) | no | yes | 0 |
| `EDBO-SA` | yes | yes | yes | 0 |
| `EDBO-SA+I(0.25)` | yes | yes | yes | 0.25 |
| `EDBO-SA+I(1)` | yes | yes | yes | 1 |

## Parameters (as in the paper)

- **DBO / EDBO:** N = 60, roles 12/12/14/22, T_max = 100, k = b = 0.2, S = 0.1, λ = 0.1, dance probability 0.1; crossovers p_h = p_v = 0.8 with unconditional replacement of the first parent.
- **SA:** moves CR / SR / ShA / SwA = 0.49 / 0.35 / 0.01 / 0.15, T_min = 1.5, 2000 moves per temperature, M = 2·10⁶ moves per daily solve, α = (T_min/T₀)^(N/M); T₀ = 155 on day 0 and 25 afterwards (warm start).
- **Warm start:** 50 % of the population built around yesterday's plan (pending patients keep their (room, day) with probability 0.8).
- **Safeguards:** admission gate (θ₀ = 1, θ ≤ 8), re-solve with violation penalties ×20, rollback of 8 + (rollbacks already made) days, at most 8 rollbacks.
- **Search-only penalties:** 1000 per excess bed-day, 20 per excess OR minute (never part of the reported cost).

All values are in `P_ARTICLE` at the top of `pas_engine.py`.

## Reproducing the paper

Protocol: 6 families × 5 instances, 10 seeds (1–10), 6 algorithms. The cost of a run is the cost of the realised plan, recomputed with a Python port of the
validator of Ceschia & Schaerf; CPU time is the `process_time` of the whole dynamic run (numba compilation and validation excluded).

```bash
for f in dept2_short dept4_short dept6_short dept2_long dept4_long dept6_long; do
  python run_experiments.py --instances or_pas_${f}00 or_pas_${f}01 or_pas_${f}02 or_pas_${f}03 or_pas_${f}04 \
         --seeds 1-10 --out results_${f}.csv --quiet &
done
wait
```

This is roughly **90 CPU-hours** in total (about 6 400 s per (instance, seed) summed over the six families, ×50); the families can be run in parallel as above.
Run times depend on the machine (paper: Intel Core i5-11300H, 16 GB RAM, Windows 11).

### Main results (mean final cost over the 10 runs of each of the 5 instances; feasible runs only)

| Method | Short1 | Short2 | Short3 | Long1 | Long2 | Long3† |
| --- | --: | --: | --: | --: | --: | --: |
| SA of Ceschia & Schaerf | 55 121 | 108 644 | 164 641 | 127 817 | 215 120 | 377 925 |
| Best known (Zhu et al., MIP) | 52 748 | 103 075 | 155 280 | 114 669 | 186 539 | 331 349 |
| DBO | 71 700 | 134 950 | 209 045 | 160 681 | 268 126 | 454 641 |
| EDBO | 64 749 | 128 258 | 199 581 | 149 497 | 253 096 | 443 623 |
| SA only | 57 290 | 110 819 | 167 421 | 131 624 | 202 527 | 338 287 |
| EDBO-SA | 57 474 | 110 546 | 167 357 | 132 094 | 202 823 | 340 085 |
| EDBO-SA+I(0.25) | 56 371 | 109 486 | 166 790 | 126 978 | 197 474 | 332 825 |
| EDBO-SA+I(1) | 55 964 | 108 252 | 166 638 | 124 907 | 194 407 | 331 501 |

† Long3: mean over instances 02, 03, 04 only (no feasible run of the SA-based methods on Long3 00 and 01). See the paper for feasibility counts, statistical tests and the full discussion.

## Implementation notes

- **Same-gender (D room) cost.** The paper uses the reading *50 × min(#M, #F) per room-day*; the original C++ validator charges 50 once per room-day with both genders.
  The code reports both: `cost` (paper reading, `PAS_GENDER_PROP=1`, the default) and `cost_valsrc` (validator-source reading).
- **DBO search areas.** The code follows the *original* DBO: `Ub* = min(X*(1+R), Ub)` and `Ubb = min(Xb(1+R), Ub)`.
  (Table 3 of the paper prints `(1−R)` for these two bounds, which is a typo.)
- **Optional C++ validator check** (last notebook section): needs `g++`, `pkg-config`, `libxml++-2.6` and `or_pas_validator_noschema.cc` from the benchmark repository; skipped silently otherwise.
- Results are reproducible for a given seed on a given machine and numba version; small differences across platforms are possible.

## Citation

```bibtex
@unpublished{menaa_edbosa_dpbaor,
  author = {Menaa, Mariem and Tlili, Takwa and Alshoaibi, Deema},
  title  = {Advances in healthcare optimization models and resolution of the dynamic patient bed assignment with operating room constraints},
  note   = {Manuscript},
  year   = {2026}
}
```

Please also cite the benchmark: S. Ceschia and A. Schaerf, *Dynamic patient admission scheduling with operating room constraints, flexible horizons, and patient delays*, Journal of Scheduling 19(4), 377–389 (2014).

## License

MIT, see `LICENSE`. The benchmark instances and validator belong to their authors and are not included.

## Contact

Mariem Menaa, LARODEC, ISG Tunis — menaameriem7@gmail.com
