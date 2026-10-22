"""Minimize internal parameters, then maximize over weight at each code rate."""
import json
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from .models import ALGORITHMS, weight_intervals, prange, quantum, classical

def solve(objective, start, bounds, constraints=(), maxiter=450):

    def slack(result):
        if not np.all(np.isfinite(result.x)):
            return -np.inf
        values = [min(x - lo, hi - x) for (x, (lo, hi)) in zip(result.x, bounds)]
        for constraint in constraints:
            values.extend(np.atleast_1d(constraint['fun'](result.x)))
        if not np.all(np.isfinite(values)):
            return -np.inf
        return float(min(values))
    attempts = []
    for attempt in range(2):
        result = minimize(objective, start, method='SLSQP', bounds=bounds, constraints=constraints,
            options={'ftol': 2e-13, 'maxiter': maxiter * (attempt + 1)})
        margin = slack(result)
        value = float(objective(result.x)) if np.isfinite(margin) else np.inf
        attempts.append((result, margin, value))
        if result.success:
            break
        if not np.all(np.isfinite(result.x)):
            break
        start = np.clip(result.x, *np.asarray(bounds).T)
    # Recompute constraints independently of the convergence flag.
    feasible = [item for item in attempts if item[1] >= -1e-09 and np.isfinite(item[2])]
    if not feasible:
        return None
    best_value = min((item[2] for item in feasible))
    (result, margin, _) = min((item for item in feasible if item[2] <= best_value + 1e-12),
        key=lambda item: (not item[0].success, item[2]))
    return result.x, dict(
        success=bool(result.success), status=int(result.status),
        message=str(result.message), iterations=int(result.nit),
        min_constraint=margin, attempts=len(attempts))

def optimize_internal(kappa, omega, algorithm, restarts=3, warm=()):
    isq = algorithm == 'QBJMM'
    fallback = prange(kappa, omega, isq)
    best = dict(time=fallback, memory=0.0, fallback='QPrange' if isq else 'Perm')
    if fallback < 1e-14:
        return best
    rng = np.random.default_rng(182026 + round(kappa * 10000000.0) + round(omega * 100000000.0))
    f = quantum if isq else classical
    starts = [list(x[:4 if isq else 5]) for x in warm]
    starts += [[0.005, 0.01, 0.001, 1.0], [0.06, 0.06, 0.005, 1.0], [0.2, 0.18, 0.02, 1.0],
        [0.01, 0.05, 0.003, 0.7]] if isq else [[0.005, 0.01, 0.001, 0.0001, 1.0], [0.06, 0.07, 0.008, 0.001, 1.0],
        [0.2, 0.18, 0.025, 0.004, 1.0], [0.01, 0.05, 0.003, 0.001, 0.7]]
    for _ in range(restarts):
        p = [rng.uniform(0.002, 0.25), rng.uniform(0.003, 0.2), rng.uniform(1e-05, 0.035)]
        if not isq:
            p.append(rng.uniform(1e-05, 0.01))
        p.append(rng.uniform(0.6, 1.0))
        starts.append(p)
    if isq:
        for x in starts:
            result = solve(lambda z: f(kappa, omega, z)['time'], x, [(0.0, 1.0)] * 4, maxiter=350)
            if result is None:
                continue
            (point, diagnostics) = result
            d = f(kappa, omega, point)
            if d['time'] < best['time']:
                best = d | diagnostics
    else:

        def cons(z):
            d = f(kappa, omega, z)
            return np.array([d['ell'] - d['rx'], d['rx'] - d['ry']] + [z[5] - a for a in d['levels']])
        for x in starts:
            x = x[:5] + [max(f(kappa, omega, x)['levels']) + 0.01]
            result = solve(lambda z: f(kappa, omega, z)['outer'] + z[5], x, [(0.0, 1.0)] * 6,
                constraints=[{'type': 'ineq', 'fun': cons}])
            if result is None:
                continue
            (point, diagnostics) = result
            d = f(kappa, omega, point)
            if d['time'] < best['time']:
                best = d | diagnostics
    return best

def prange_worst(kappa, quantum=False):
    candidates = []
    for (lo, hi) in weight_intervals(kappa):
        opt = minimize_scalar(lambda w: -prange(kappa, w, quantum), bounds=(lo, hi),
            method='bounded', options={'xatol': 1e-13})
        for w in [lo, hi, float(opt.x)]:
            candidates.append(dict(omega=w, time=prange(kappa, w, quantum), memory=0.0))
    return max(candidates, key=lambda z: z['time'])

def worst_weight(kappa, algorithm, grid=41, restarts=3, refine=True):
    if algorithm in ['Perm', 'QPrange']:
        best = prange_worst(kappa, algorithm == 'QPrange')
        return best | dict(evaluations=[], intervals=weight_intervals(kappa))
    isq = algorithm == 'QBJMM'
    cache = {}
    calls = 0

    def evaluate(w, strong=False):
        nonlocal calls
        w = float(w)
        key = round(w, 14)
        if key in cache and (not strong):
            return cache[key]
        nearby = sorted(cache.values(), key=lambda d: abs(d['omega'] - w))[:2]
        warm = [d['x'] for d in nearby if 'x' in d]
        old = cache.get(key)
        point = optimize_internal(kappa, w, algorithm, 14 if strong else restarts, warm)
        calls += 1
        if old and old['time'] < point['time']:
            point = {k: v for (k, v) in old.items() if k != 'omega'}
        cache[key] = point | dict(omega=w)
        return cache[key]
    weights = []
    for (lo, hi) in weight_intervals(kappa):
        weights.extend(np.linspace(lo, hi, grid).tolist())
        if lo <= kappa / 2 <= hi:
            weights.append(kappa / 2)
    weights.append(prange_worst(kappa, isq)['omega'])
    weights = sorted(set((round(w, 14) for w in weights if w > 1e-13 and w < kappa)))

    for outer in range(2):
        for w in sorted(weights, key=lambda w: prange(kappa, w, isq), reverse=True):
            current = max((p['time'] for p in cache.values()), default=0.0)
            if prange(kappa, w, isq) < current - 1e-10:
                continue
            evaluate(w)
        if refine:
            points = sorted(cache.values(), key=lambda z: z['omega'])
            brackets = []
            for (idx, p) in enumerate(points):
                left = points[idx - 1]['time'] if idx else -1
                right = points[idx + 1]['time'] if idx + 1 < len(points) else -1
                if p['time'] >= left and p['time'] >= right:
                    for (lo, hi) in weight_intervals(kappa):
                        if lo - 1e-14 <= p['omega'] <= hi + 1e-14:
                            l = max(lo, points[idx - 1]['omega'] if idx else lo)
                            h = min(hi, points[idx + 1]['omega'] if idx + 1 < len(points) else hi)
                            if h - l > 1e-10:
                                brackets.append((l, h))
            for (lo, hi) in brackets:
                minimize_scalar(lambda w: -evaluate(w)['time'], bounds=(max(lo, 1e-12), hi),
                    method='bounded', options={'xatol': 2e-07, 'maxiter': 28})
        for p in sorted(cache.values(), key=lambda z: z['time'], reverse=True)[:3]:
            evaluate(p['omega'], strong=True)
    best = max(cache.values(), key=lambda z: z['time'])
    return best | dict(intervals=weight_intervals(kappa), inner_calls=calls,
                       evaluations=sorted(cache.values(), key=lambda z: z['omega']))

def one_rate(args):
    (kappa, grid, restarts) = args
    t = time.monotonic()
    return dict(kappa=kappa, algorithms={A: worst_weight(kappa, A, grid, restarts) for A in ALGORITHMS},
        seconds=time.monotonic() - t)

def run(path, workers=8, resume=False):
    """Compute the paper's 99-rate grid, saving after every complete rate."""
    rates = [i / 100 for i in range(1, 100)]
    path.parent.mkdir(parents=True, exist_ok=True)
    (grid, restarts) = (41, 3)
    previous = json.loads(path.read_text()) if resume and path.exists() else None
    if previous is not None:
        if (previous['rates'] != rates or previous['grid'] != grid
                or previous['random_restarts'] != restarts
                or previous.get('implementation') != 'reviewer-package-v1'):
            raise ValueError('Resume data do not match the current optimization settings.')
    rows = previous['rows'] if previous else []

    def save():
        result = dict(
            domain='0<omega<min(kappa,1/2); -omega log2(omega)<=1-kappa',
            method='separate max over weight after min over internal parameters',
            grid=grid, implementation='reviewer-package-v1', random_restarts=restarts,
            peak_restarts=14, rates=rates, rows=sorted(rows, key=lambda z: z['kappa']))
        path.write_text(json.dumps(result, indent=2) + '\n')
    tasks = [(r, grid, restarts) for r in rates if not any((z['kappa'] == r for z in rows))]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(one_rate, t) for t in tasks]):
            row = future.result()
            rows.append(row)
            save()
            print(round(row['kappa'], 6), {A: round(row['algorithms'][A]['time'], 9) for A in ALGORITHMS},
                round(row['seconds'], 1), flush=True)
    save()
