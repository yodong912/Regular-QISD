"""Refine each algorithm's maximum over the code rate after its weight search."""
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.optimize import minimize_scalar
from .optimize import worst_weight
from .models import ALGORITHMS

def refine(args):
    (algorithm, rows) = args
    t = time.monotonic()
    cache = {}
    ordered = sorted(rows, key=lambda z: z['kappa'])
    idx = max(range(len(ordered)), key=lambda i: ordered[i]['algorithms'][algorithm]['time'])
    lo = ordered[max(0, idx - 2)]['kappa']
    hi = ordered[min(len(ordered) - 1, idx + 2)]['kappa']

    def evaluate(k):
        key = round(float(k), 13)
        if key not in cache:
            cache[key] = worst_weight(float(k), algorithm, grid=61, restarts=5)
        return cache[key]['time']
    minimize_scalar(lambda k: -evaluate(k), bounds=(lo, hi), method='bounded',
        options={'xatol': 2e-07, 'maxiter': 24})
    candidates = [(float(ordered[idx]['kappa']), ordered[idx]['algorithms'][algorithm])] + list(cache.items())
    (k, p) = max(candidates, key=lambda z: z[1]['time'])
    samples = [dict(kappa=x, omega=z['omega'], time=z['time'], memory=z['memory'])
               for (x, z) in sorted(cache.items())]
    return (algorithm, dict(kappa=k, **p, rate_bracket=[lo, hi], rate_evaluations=samples,
                            seconds=time.monotonic() - t))

def run(data_dir, workers=4):
    data = json.loads((data_dir / 'worst_case.json').read_text())
    if len(data['rows']) != len(data['rates']):
        raise ValueError('Complete the rate grid before refining its maxima.')
    out = {}
    with ProcessPoolExecutor(max_workers=min(workers, 4), mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(refine, (A, data['rows'])) for A in ALGORITHMS]):
            (A, p) = future.result()
            out[A] = p
            (data_dir / 'maxima.json').write_text(json.dumps({A: out[A] for A in ALGORITHMS if A in out}, indent=2) + '\n')
            print(A, {k: p[k] for k in ['kappa', 'omega', 'time', 'memory', 'seconds']}, flush=True)
