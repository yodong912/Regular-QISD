"""Check saved feasible points and compare independent expressions of the bounds."""

import json
import math

import numpy as np
from scipy.optimize import linprog

from .models import ALGORITHMS, classical, density, integer_prange, prange, quantum
from .rounding import qinteger
from . import es24_integer


def require(condition, message):
    if not condition:
        raise ValueError(message)


def es24_reference(kappa, omega, profile):
    """ES24 Sections 4.3/4.6: list sizes, merge costs and permutation probability.

    Algebraic transcription of the accompanying notebook, commit
    afe1e408f8a46aebc15293462480f478ff969923; not its optimizer.
    Use normalized ES24 variables N, p, d1, d2 and ell.
    """
    def h(value):
        return 0. if value <= 0 or value >= 1 else (
            -value*math.log2(value)-(1-value)*math.log2(1-value))

    def binomial(length, weight):
        return length*h(weight/length) if length > 0 else 0.

    nblocks = profile['nu']
    tau, zeta, chi = profile['x'][1:4]
    p = nblocks*tau
    d1 = nblocks*(1-tau)*zeta
    p1 = p/2+d1
    d2 = (nblocks-p1)*chi
    p2 = p1/2+d2
    ell = profile['ell']
    width = (kappa-omega+ell)/nblocks
    logr = math.log2(width)
    r1 = binomial(p, p/2)+binomial(nblocks-p, d1)+d1*logr
    r2 = binomial(p1, p1/2)+binomial(nblocks-p1, d2)+d2*logr
    l1 = binomial(nblocks, p1)+p1*logr-r1
    l2 = binomial(nblocks, p2)+p2*logr-r2
    l3 = binomial(nblocks/2, p2/2)+p2/2*logr
    merges = [max(2*l1-(ell-r1), l1), max(2*l2-(r1-r2), l2), max(2*l3-r2, l3)]
    log_probability = (binomial(nblocks, p)+p*math.log2(omega*width)
                       +(nblocks-p)*math.log2(1-omega*width))
    return max(merges)-log_probability, max(l1, l2, l3)


def lp_error(a, rho, ell):
    # Variables u,t,h: minimize t+h/2 subject to t>=u, t>=2a-3u/2,
    # h>=u-rho, h>=0 and 0<=u<=min(a,ell/2).
    result = linprog([0., 1., .5],
                     A_ub=[[1, -1, 0], [-1.5, -1, 0], [1, 0, -1]],
                     b_ub=[0, -2*a, rho],
                     bounds=[(0, max(0., min(a, ell/2))), (0, None), (0, None)],
                     method='highs', options={'dual_feasibility_tolerance': 1e-10,
                                               'primal_feasibility_tolerance': 1e-10})
    require(result.success, 'Quantum subset-size LP failed.')
    u = max(0., min(.8*a, ell/2))
    return abs(result.fun-(max(u, 2*a-1.5*u)+max(0., u-rho)/2))


def run(data_dir, report_path, operating_points_dir=None):
    data = json.loads((data_dir/'worst_case.json').read_text())
    peaks = json.loads((data_dir/'maxima.json').read_text())
    rounded = json.loads((data_dir/'rounding.json').read_text())
    rounding_peaks = (json.loads((operating_points_dir/'maxima.json').read_text())
                      if operating_points_dir is not None else peaks)
    rates = [row['kappa'] for row in data['rows']]
    require(rates == data['rates'] == [i/100 for i in range(1, 100)], 'Expected 99 complete code rates.')
    require(set(peaks) == set(ALGORITHMS), 'Missing algorithm in maxima.')
    errors, lp_errors, slacks, nonconverged = [], [], [], []
    count = 0

    def check(k, w, algorithm, point, label, lp=False):
        nonlocal count
        count += 1
        require(0 < w < k < 1 and w <= .5+1e-12, f'{label}: invalid rate/weight.')
        require(density(w) <= 1-k+1e-10, f'{label}: uniqueness constraint violated.')
        require(np.isfinite(point['time']) and np.isfinite(point['memory']), f'{label}: nonfinite bound.')
        require(point['memory'] >= -1e-10, f'{label}: negative space exponent.')
        isq = algorithm in ['QPrange', 'QBJMM']
        bound = prange(k, w, isq)
        require(point['time'] <= bound+1e-10, f'{label}: exceeds Prange fallback.')
        if algorithm in ['Perm', 'QPrange'] or 'fallback' in point:
            require(abs(point['time']-bound) < 1e-10 and abs(point['memory']) < 1e-10,
                    f'{label}: invalid Prange value.')
            return
        x = np.asarray(point['x'])
        require(len(x) == (4 if isq else 5), f'{label}: invalid parameter dimension.')
        require(np.all(np.isfinite(x)) and np.min(x) >= -1e-9 and np.max(x) <= 1+1e-9,
                f'{label}: parameter bounds violated.')
        d = (quantum if isq else classical)(k, w, x)
        require(0 < d['nu'] <= w+1e-10 and 1-1e-9 <= d['width'] <= 1/w-1+1e-9,
                f'{label}: invalid coordinate selections.')
        require(d['ell'] >= -1e-10 and abs(d['nu']*d['width']-(k-w+d['ell'])) < 1e-10,
                f'{label}: invalid elimination dimension.')
        require(max(abs(d[key]-point[key]) for key in ['time', 'memory']) < 1e-10,
                f'{label}: stored bounds disagree with parameters.')
        if point.get('success') is False:
            nonconverged.append(label)
        if isq:
            if lp:
                lp_errors.append(lp_error(d['leaf'], d['representations'], d['ell']))
        else:
            slack = min(d['ell']-d['rx'], d['rx']-d['ry'])
            slacks.append(slack)
            require(slack >= -1e-9, f'{label}: representation constraints violated.')
            ref_time, ref_space = es24_reference(k, w, d)
            errors.append(max(abs(ref_time-d['time']), abs(ref_space-d['memory'])))

    for row in data['rows']:
        k = row['kappa']
        require(set(row['algorithms']) == set(ALGORITHMS), f'{k}: missing algorithm.')
        require(abs(row['algorithms']['Perm']['time']/2-row['algorithms']['QPrange']['time']) < 1e-13,
                f'{k}: QPrange exponent must halve the Prange exponent.')
        for algorithm, point in row['algorithms'].items():
            check(k, point['omega'], algorithm, point, f'grid/{k}/{algorithm}', lp=True)
            for index, value in enumerate(point['evaluations']):
                check(k, value['omega'], algorithm, value, f'grid/{k}/{algorithm}/weight/{index}')
            if point['evaluations']:
                require(abs(point['time']-max(p['time'] for p in point['evaluations'])) < 1e-13,
                        f'{k}/{algorithm}: not the recorded weight maximum.')
    for algorithm, point in peaks.items():
        check(point['kappa'], point['omega'], algorithm, point, f'maximum/{algorithm}', lp=True)
        for index, value in enumerate(point['evaluations']):
            check(point['kappa'], value['omega'], algorithm, value, f'maximum/{algorithm}/weight/{index}')
        require(point['time'] >= max(row['algorithms'][algorithm]['time'] for row in data['rows'])-1e-10,
                f'{algorithm}: refined maximum is below the rate grid.')
        require(all(p['time'] <= point['time']+1e-10 for p in point['rate_evaluations']),
                f'{algorithm}: refined maximum is below its rate evaluations.')
    require(len(rounded['rows']) == 4 and {r['algorithm'] for r in rounded['rows']} == set(ALGORITHMS),
            'Expected four paper rounding rows.')
    for row in rounded['rows']:
        k, b, algorithm = row['kappa'], row['b'], row['algorithm']
        peak, point = rounding_peaks[algorithm], row['rounded']
        require(row['case'] == 'maximum' and abs(k-peak['kappa']) < 1e-13
                and abs(row['omega']-peak['omega']) < 1e-13
                and abs(row['original_time']-peak['time']) < 1e-12, 'Rounding operating point mismatch.')
        require(b == math.ceil(1/row['omega']-1e-10) and density(1/b) <= 1-k+1e-10
                and abs(row['rounded_omega']-1/b) < 1e-13, 'Invalid rounded block size.')
        check(k, 1/b, algorithm, row['continuous_at_rounded_weight'], f'rounding/{algorithm}/continuous', lp=True)
        if 'x' in point:
            x, v = np.asarray(point['x']), point['v']
            require(1 <= v <= b-2 and len(x) == (6 if algorithm == 'QBJMM' else 9)
                    and np.all(np.isfinite(x)) and min(x) >= -1e-9 and max(x) <= 1+1e-9,
                    f'{algorithm}: invalid integer-profile parameters.')
            value = qinteger(k, b, v, x) if algorithm == 'QBJMM' else es24_integer.evaluate(k, b, v, x)
            slack = value['ell'] if algorithm == 'QBJMM' else min(
                value['ell']-value['rx'], value['rx']-value['ry'], *[x[8]-level for level in value['levels']])
            require(slack >= -1e-9, f'{algorithm}: invalid integer-profile constraints.')
            require(max(abs(value[key]-point[key]) for key in ['time', 'memory']) < 1e-10,
                    f'{algorithm}: invalid integer bound.')
            if point.get('success') is False:
                nonconverged.append(f'rounding/{algorithm}/integer')
        else:
            require(abs(point['time']-integer_prange(k, b, algorithm in ['QPrange', 'QBJMM'])) < 1e-10
                    and point['memory'] == 0, f'{algorithm}: invalid integer Prange bound.')
        require(abs(row['weight_change']+row['width_change']-(point['time']-row['original_time'])) < 1e-12,
                'Rounding changes do not sum correctly.')
        require(abs(row['total_change_percent']-100*(point['time']/row['original_time']-1)) < 1e-9,
                'Rounding percentage mismatch.')

    rng = np.random.default_rng(182026)
    lp_errors.extend(lp_error(a, rho, ell) for a, rho, ell in rng.uniform(0, .5, (128, 3)))
    require(max(errors, default=0) < 1e-9, 'ES24 formula comparison failed.')
    require(max(lp_errors) < 1e-8, 'Quantum subset-size optimization comparison failed.')
    report = dict(passed=True, rates=len(rates), profiles_checked=count,
                  max_ES24_formula_error=max(errors, default=0),
                  quantum_subset_LP_points=len(lp_errors), max_subset_LP_error=max(lp_errors),
                  minimum_classical_slack=min(slacks, default=0), rounding_points=4,
                  feasible_profiles_without_optimizer_convergence=nonconverged,
                  global_optimum_certified=False)
    report_path.write_text(json.dumps(report, indent=2)+'\n')
    return report


def compare(reference_dir, computed_dir, report_path):
    """Compare recomputed time exponents; report flat-minimum space/rate shifts."""
    details = []
    grid_errors, maximum_errors, rounding_errors = [], [], []
    ref = {name: json.loads((reference_dir/(name+'.json')).read_text())
           for name in ['worst_case', 'maxima', 'rounding']}
    new = {name: json.loads((computed_dir/(name+'.json')).read_text()) for name in ref}
    for old, fresh in zip(ref['worst_case']['rows'], new['worst_case']['rows']):
        require(old['kappa'] == fresh['kappa'], 'Rate grids differ.')
        for a in ALGORITHMS:
            grid_errors.append(abs(old['algorithms'][a]['time']-fresh['algorithms'][a]['time']))
    for a in ALGORITHMS:
        old, fresh = ref['maxima'][a], new['maxima'][a]
        maximum_errors.append(abs(old['time']-fresh['time']))
        details.append(dict(algorithm=a, **{key+'_difference': fresh[key]-old[key]
                                           for key in ['time', 'memory', 'kappa', 'omega']}))
        old = next(r for r in ref['rounding']['rows'] if r['algorithm'] == a)
        fresh = next(r for r in new['rounding']['rows'] if r['algorithm'] == a)
        rounding_errors.extend(abs(old[key]['time']-fresh[key]['time'])
                               for key in ['continuous_at_rounded_weight', 'rounded'])
    checks = dict(
        rate_grid=dict(max_time_difference=max(grid_errors), tolerance=1e-6),
        maxima=dict(max_time_difference=max(maximum_errors), tolerance=2e-7),
        rounding_at_paper_points=dict(max_time_difference=max(rounding_errors), tolerance=2e-7))
    report = dict(passed=all(d['max_time_difference'] <= d['tolerance'] for d in checks.values()),
                  time_comparisons=checks, maxima_differences=details)
    report_path.write_text(json.dumps(report, indent=2)+'\n')
    require(report['passed'], 'Recomputed time exponents exceed the comparison tolerances; see comparison.json.')
    return report
