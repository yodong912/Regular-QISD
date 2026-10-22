# Regular quantum-ISD

## Installation

The dependency versions are provided in `requirements.txt`. Python 3.10 is recommended for this environment.

From this directory:

```bash
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

## Files

```text
reproduce.py              
requirements.txt          
src/
  __init__.py             
  models.py               complexity formulas and admissible weight intervals
  optimize.py             optimization at each code rate
  peaks.py                maximum-exponent search over code rates
  rounding.py             rounding experiments
  es24_integer.py         classical regular-ISD formulas for integer coordinate counts
  plots.py                figure and CSV table generation
  verify.py               numerical checks and result comparison
inputs/
  rounding_start.json     initial points for rounding optimization
data/
  worst_case.json         paper's results at 99 code rates
  maxima.json             paper's maximum-exponent results
  rounding.json           paper's four rounding experiments
outputs/
  figures/                
  tables/                 
  results/                
```

## Reproduce

 `reproduce.py` calls the modules in `src/`.

Check the saved results in `data/` and regenerate the figure and both CSV tables:

```bash
python reproduce.py --from-saved
```

This calls `verify.py`, followed by `plots.py`.

Repeat the optimization, compare with the saved paper results, and generate the figure and tables:

```bash
python reproduce.py --full --workers 8
```

This calls `optimize.py`, `peaks.py`, `rounding.py`, `verify.py`, and `plots.py`. `--workers 8` uses eight parallel processes.

## Scripts

| Script | What it does |
| --- | --- |
| `models.py` | Computes time and space exponents for given rates, weights, and algorithm parameters. Defines the admissible weight intervals. |
| `optimize.py` | At each of 99 code rates, minimizes the time exponent over the algorithm parameters, then maximizes the resulting exponent over the relative weight. Saves `worst_case.json`. |
| `peaks.py` | Uses the rate-grid results to refine each algorithm's maximum over the code rate. Saves `maxima.json`. |
| `rounding.py` | At the paper's four parameter points, sets `b=ceil(1/omega)` and reoptimizes, then imposes integer coordinate counts and reoptimizes again. Uses `inputs/rounding_start.json` and saves `rounding.json`. |
| `es24_integer.py` | ES24 formulas for the Regular-BJMM rounding experiments. |
| `verify.py` | Recomputes exponents from stored parameters, checks the Regular-BJMM exponent formulas against ES24 and verifies the formula for choosing the quantum-walk subset size. Saves `verification.json`; full runs also compare time exponents with `data/` and save `comparison.json`. |
| `plots.py` | Reads the numerical results and generates the PDF/PNG comparison figure. |
