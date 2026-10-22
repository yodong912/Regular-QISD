#!/usr/bin/env python3

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--from-saved', action='store_true', help='verify paper data and regenerate figures/tables')
    mode.add_argument('--full', action='store_true', help='repeat optimization, verify, render and compare to paper data')
    parser.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1), help='parallel processes (default: up to 8)')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs', help='output directory (default: package/outputs)')
    parser.add_argument('--resume', action='store_true', help='resume complete rates in --full output/results')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.resume and not args.full:
        parser.error('--resume requires --full')
    output = args.output.resolve()
    # The paper snapshot and source/input directories are never computation targets.
    if output == ROOT or any(output.is_relative_to(ROOT/name) for name in ['data', 'src', 'inputs']):
        parser.error('--output must not overwrite the package sources or paper data')
    output.mkdir(parents=True, exist_ok=True)
    reports = output/'results'
    reports.mkdir(exist_ok=True)
    for variable in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        os.environ[variable] = '1'
    started = time.monotonic()

    # A temporary font cache keeps the deliverable free of machine-specific files.
    with tempfile.TemporaryDirectory(prefix='regular-qisd-mpl-') as cache:
        os.environ['MPLCONFIGDIR'] = cache
        import numpy
        import scipy
        import matplotlib
        from src import optimize, peaks, rounding, plots, verify

        data_dir = ROOT/'data'
        if args.full:
            data_dir = reports
            print('1/5 Optimize the 99 code rates.', flush=True)
            optimize.run(data_dir/'worst_case.json', args.workers, args.resume)
            print('2/5 Refine each algorithm maximum.', flush=True)
            peaks.run(data_dir, args.workers)
            print('3/5 Recompute the four rounding experiments.', flush=True)
            rounding.run(data_dir, args.workers, operating_points_dir=ROOT/'data')
        print('Verify formulas, feasibility, and subset-size optimization.', flush=True)
        verified = verify.run(data_dir, reports/'verification.json', operating_points_dir=ROOT/'data')
        comparison = None
        if args.full:
            comparison = verify.compare(ROOT/'data', data_dir, reports/'comparison.json')
        print('Generate the comparison figure and both tables.', flush=True)
        plots.run(data_dir, output)
        inputs = list(sorted(data_dir.glob('*.json')))
        inputs = [p for p in inputs if p.name in ['worst_case.json', 'maxima.json', 'rounding.json']]
        manifest = dict(
            mode='full' if args.full else 'from-saved',
            environment=dict(python=platform.python_version(), numpy=numpy.__version__,
                             scipy=scipy.__version__, matplotlib=matplotlib.__version__,
                             platform=platform.system()),
            workers=args.workers, blas_threads=1, resumed=bool(args.resume),
            seconds=time.monotonic()-started,
            data_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
            paper_data_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted((ROOT/'data').glob('*.json'))},
            source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in [ROOT/'reproduce.py', *sorted((ROOT/'src').glob('*.py')),
                                     ROOT/'inputs/rounding_start.json']},
            verification_passed=verified['passed'], comparison=comparison,
            global_optimum_certified=False)
        (reports/'run.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(f'Completed in {time.monotonic()-started:.1f} s. Outputs: {output}', flush=True)


if __name__ == '__main__':
    main()
