import json
import math
import multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from .models import ALGORITHMS, entropy, integer_prange, prange, density
from .optimize import optimize_internal, solve
from . import es24_integer as rep
ROOT = Path(__file__).resolve().parents[1]

def qinteger(k, b, v, z):
    (theta, active, t0, t1, z0, z1) = map(float, z[:6])
    a = rho = gamma = 0.0
    for (mu, width, t, zz) in zip([active * (1 - theta) / b, active * theta / b],
        [v, v + 1], [t0, t1], [z0, z1]):
        if mu == 0:
            continue
        xi = (1 - t) * zz
        x = t / 2 + xi
        lv = math.log2(width)
        p = width / b
        a += mu * (entropy(x) + x * lv) / 2
        rho += mu * (t + (1 - t) * entropy(zz) + xi * lv)
        gamma += mu * (-entropy(t) - t * math.log2(p) - (1 - t) * math.log2(1 - p))
    ell = (active * (v + theta) + 1) / b - k
    u = max(0.0, min(0.8 * a, ell / 2))
    return dict(time=gamma / 2 + max(u, 2 * a - 1.5 * u) + max(0.0, u - rho) / 2,
        memory=u, leaf=a, representations=rho, outer=gamma, ell=ell, v=v, x=list(map(float, z[:6])))

def integer_optimize(k, b, A, restarts=16):
    isq = A == 'QBJMM'
    best = dict(time=integer_prange(k, b, isq), memory=0.0, fallback=True)
    if A in ['Perm', 'QPrange']:
        return dict(time=integer_prange(k, b, A == 'QPrange'), memory=0.0)
    seed = json.loads((ROOT / 'inputs/rounding_start.json').read_text())
    avg = b * k - 1
    rng = np.random.default_rng(181026 + round(k * 10000000.0) + b)
    for v in range(max(1, math.floor(avg)), b - 1):
        bounds = [(0.0, 1.0), (max(0.0, avg / (v + 1)), 1.0)] + [(0.0, 1.0)] * (4 if isq else 7)

        def ev(z):
            return qinteger(k, b, v, z) if isq else rep.evaluate(k, b, v, z)

        def cons(z):
            d = ev(z)
            return [d['ell']] if isq else [d['ell'] - d['rx'], d['rx'] - d['ry']] + [z[8] - x for x in d['levels']]
        starts = []
        for theta in [max(0.0, avg - v), 0.5, 1.0]:
            for active in [0.9, 1.0]:
                base = [theta, active, 0.04, 0.13, 0.002, 0.008]
                starts.append(base if isq else base + [0.001, 0.002, 0.2])
        for _ in range(restarts):
            base = [rng.random(), rng.uniform(max(bounds[1][0], 0.7), 1.0), *rng.uniform(0.01, 0.3, 2),
                *rng.uniform(1e-05, 0.05, 2)]
            starts.append(base if isq else base + [*rng.uniform(1e-05, 0.008, 2), 0.2])
        source = seed['quantum' if isq else 'classical']
        if v == source['v']:
            starts.append(source['x'])
        for start in starts:
            start = np.clip(start, [x[0] for x in bounds], [x[1] for x in bounds])

            def obj(z):
                d = ev(z)
                return d['time'] if isq else d['gamma'] + z[8]
            result = solve(obj, start, bounds, constraints=[{'type': 'ineq', 'fun': cons}],
                maxiter=650)
            if result is None:
                continue
            (point, diagnostics) = result
            d = ev(point)
            if d['time'] < best['time']:
                best = d | diagnostics
    return best

def compute(args):
    (A, p) = args
    k = p['kappa']
    w = p['omega']
    b = math.ceil(1 / w - 1e-10)
    if density(1 / b) > 1 - k + 1e-10:
        raise ValueError('The rounded block size violates the uniqueness constraint.')
    approx = dict(time=prange(k, 1 / b, A == 'QPrange'), memory=0.0) if A in ['Perm',
        'QPrange'] else optimize_internal(k, 1 / b, A, restarts=24)
    rounded = integer_optimize(k, b, A)
    return dict(algorithm=A, case='maximum', kappa=k, omega=w, b=b, rounded_omega=1 / b,
        original_time=p['time'], continuous_at_rounded_weight=approx, rounded=rounded,
        total_change_percent=100 * (rounded['time'] / p['time'] - 1),
        weight_change=approx['time'] - p['time'], width_change=rounded['time'] - approx['time'])

def run(data_dir, workers=4, operating_points_dir=None):
    # Reproduce the paper experiment at its published operating points.
    # A flat continuous optimum can shift slightly under a fresh numerical search.
    points_dir = operating_points_dir if operating_points_dir is not None else data_dir
    peaks = json.loads((points_dir / 'maxima.json').read_text())
    tasks = [(A, peaks[A]) for A in ALGORITHMS]
    rows = []
    with ProcessPoolExecutor(max_workers=min(workers, 4), mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(compute, t) for t in tasks]):
            z = future.result()
            rows.append(z)
            rows.sort(key=lambda r: ALGORITHMS.index(r['algorithm']))
            result = dict(
                method='ceil block size; reoptimize adjacent integer selections and number of selected blocks',
                rows=rows)
            (data_dir / 'rounding.json').write_text(json.dumps(result, indent=2) + '\n')
            print(z['algorithm'], z['case'], z['kappa'], z['rounded']['time'], z['total_change_percent'],
                flush=True)
