"""Model-agnostic discovery, chronological selection, checkpoints and test evaluation."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
from typing import Any

sys.dont_write_bytecode = True
import joblib
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from threadpoolctl import threadpool_limits
from source.models import discover_models
from source.models.base import ForecastModel
from source.features import input_schema, design, spatial_histories
from source.forecasting import score_forecast

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def discover_configs(seed=SEED, scopes=('east', 'five'), *, include_profiles=False):
    configs = {}
    for name, cls in discover_models().items():
        for variant, recipe in cls.variants().items():
            common = {
                'algorithm': name,
                'budgets': list(recipe['budgets']),
                'training_cap': recipe['training_cap'],
                'model_parameters': dict(recipe['parameters']),
                'seed': seed,
            }
            if 'input_profile' in recipe:
                if include_profiles:
                    configs[f'{name}_{variant}'] = {
                        **common,
                        'input_profile': recipe['input_profile'],
                        'expanded_training': recipe.get('expanded_training', True),
                        'shuffle': recipe.get('shuffle', True),
                    }
                continue
            for scope in scopes:
                key = f'{name}_{scope}_{variant}'
                configs[key] = {
                    **common,
                    'budgets': list(common['budgets']),
                    'model_parameters': dict(common['model_parameters']),
                    'scope': scope,
                    'complexity': variant,
                    'input_schema': input_schema(scope),
                    'target_mode': 'six_absolute_levels',
                    'forecast_strategy': 'direct',
                }
    return configs


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.pending')
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def new_model(config, threads):
    cls = discover_models()[config['algorithm']]
    return cls(seed=config['seed'], threads=threads, **config['model_parameters'])


def forecast(model, x, budget=None):
    predicted = np.asarray(model.predict(x, budget=budget))
    if predicted.ndim != 2 or len(predicted) != len(x) or not np.isfinite(predicted).all():
        raise ValueError('Expected a finite (samples, horizons) prediction matrix')
    return predicted


def source_identity(config):
    cls = discover_models()[config['algorithm']]
    paths = [Path(inspect.getfile(cls)), *[ROOT / name for name in
        ('source/models/base.py', 'source/features.py', 'source/forecasting.py',
         'source/data.py', 'source/east_weather_data.py')]]
    return {p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.name:
            hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def fingerprint(config, hashes, selected_budget):
    value = {'config': config, 'source_sha256': hashes, 'selected_budget': selected_budget,
             'implementation': source_identity(config)}
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def freeze_run(args, configs, hashes):
    manifest = {'schema_version': 3, 'configs': configs, 'source_sha256': hashes,
                'implementation': {name: source_identity(c) for name, c in configs.items()},
                'folds': args.folds, 'checkpoint_every': args.checkpoint_every, 'threads': args.threads}
    path = args.output_dir / 'run_manifest.json'
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError('Run inputs, discovered candidates, code or settings changed; use a new output directory')
    else:
        save_json(path, manifest)


def _verify_saved_predictions(path, expected_mse, score, label, *, part=None):
    if not path.is_file():
        raise FileNotFoundError(f'Missing {label} predictions: {path}')
    with np.load(path) as saved:
        if part is not None:
            for key, expected in (
                ('origins', part.origins),
                ('actual', part.target),
                ('current', part.history[:, -1, 0]),
            ):
                if not np.array_equal(saved[key], expected):
                    raise ValueError(f'{label} saved {key} do not match the current dataset')
        metrics = score(saved['actual'], saved['predicted'], saved['current'])
    if not np.isclose(metrics['mse'], expected_mse, rtol=1e-12, atol=1e-12):
        raise ValueError(f'{label} report does not match saved predictions')


def read_validation_report(path, name, config, hashes, score=score_forecast, *, part=None):
    report = json.loads(path.read_text())
    if (report['name'] != name or report['config'] != config
            or report['source_sha256'] != hashes or report.get('test_used') is not False):
        raise ValueError('Validation reports do not match the frozen candidate set or inputs')
    budget = report['selected_budget']
    if report['fingerprint'] != fingerprint(config, hashes, budget):
        raise ValueError('Validation implementation fingerprint changed')
    _verify_saved_predictions(
        path.parent / 'validation_predictions.npz', report['validation']['mse'], score, f'validation ({name})',
        part=part,
    )
    if not (path.parent / 'checkpoints' / f'checkpoint_{budget:03d}.joblib').is_file():
        raise FileNotFoundError(f'Missing validation checkpoint for {name}')
    return report


def lock_if_complete(root, configs=None, *, expected_hashes=None):
    configs = discover_configs() if configs is None else configs
    files = [root / name / 'validation_report.json' for name in configs]
    if not files or not all(p.exists() for p in files):
        return False
    hashes = expected_hashes
    if hashes is None:
        hashes = json.loads(files[0].read_text())['source_sha256']
    reports = [read_validation_report(path, name, config, hashes)
               for (name, config), path in zip(configs.items(), files)]
    ranking = sorted(reports, key=lambda r: (r['validation']['mse'], r['name']))
    cv = sorted(reports, key=lambda r: (r['cv_mean_mse'], r['name']))
    save_json(root / 'locked_selection.json', {'schema_version': 3,
        'candidates': {r['name']: {k: r[k] for k in ('config', 'selected_budget', 'fingerprint')} for r in reports},
        'source_sha256': hashes, 'selected_by_validation': ranking[0]['name'],
        'selected_by_cv': cv[0]['name'],
        'validation_ranking': [{'name': r['name'], 'mse': r['validation']['mse']} for r in ranking],
        'selection_note': 'All discovered candidates finish validation before test. Test cannot change selection.'})
    return True


def save_predictions(path, part, x, predicted):
    if predicted.shape != part.target.shape:
        raise ValueError('Forecast horizon count differs from target horizon count')
    np.savez_compressed(path, origins=part.origins, target_times=part.target_times,
        actual=part.target, predicted=predicted, current=part.history[:, -1, 0],
        input_history=part.history, features=x)


def validation_stage(args, parts, spatial, input_audit, config, hashes, score=score_forecast, configs=None):
    folder = args.output_dir / args.config
    if (folder / 'validation_report.json').exists() or (args.output_dir / 'locked_selection.json').exists():
        raise FileExistsError('Completed or locked validation cannot be overwritten')
    train, valid = parts['train'], parts['validation']
    if not len(train.target) or not len(valid.target):
        raise ValueError('Training and validation windows must be nonempty')
    x, xv = design(train, config, spatial['train']), design(valid, config, spatial['validation'])
    seed = config['seed']
    budgets, folds = config['budgets'], []
    for index, (_, held) in enumerate(TimeSeriesSplit(n_splits=args.folds).split(train.origins), 1):
        cutoff = train.origins[held[0]]
        fit = np.flatnonzero(train.target_times[:, -1] < cutoff)
        if not len(fit) or np.intersect1d(fit, held).size:
            raise ValueError('Training labels must strictly precede held-out origins')
        order = np.random.default_rng(seed).permutation(fit)
        model = new_model(config, args.threads)
        model.fit(x[order], train.target[order], config['training_cap'])
        scores = []
        for budget in budgets:
            metrics = score(train.target[held], forecast(model, x[held], budget), train.history[held, -1, 0])
            scores.append({'budget': budget, 'score': metrics})
            print(f"{args.config} CV {index}/{args.folds} budget={budget} MSE={metrics['mse']:.6f}", flush=True)
        folds.append({'fold': index, 'train_windows': len(order), 'validation_windows': len(held),
            'training_last_label': str(train.target_times[fit[-1], -1]),
            'validation_first_origin': str(cutoff), 'labels_strictly_precede_origin': True,
            'budget_scores': scores, 'model_budget_at_training_cap': model.model_budget()})
        save_json(folder / 'cv_progress.json', folds)
    summaries = [{'budget': budget, 'fold_mse': [next(s['score']['mse'] for s in f['budget_scores']
                  if s['budget'] == budget) for f in folds]} for budget in budgets]
    for row in summaries:
        row['mean_mse'] = float(np.mean(row['fold_mse']))
    chosen = min(summaries, key=lambda r: (r['mean_mse'], r['budget']))
    selected = chosen['budget']
    save_json(folder / 'cv.json', {'folds': folds, 'summaries': summaries, 'selected_budget': selected})
    model = new_model(config, args.threads)
    capacity = model.training_capacity(selected, config['training_cap'])
    order = np.random.default_rng(seed).permutation(len(x))
    model.fit(x[order], train.target[order], capacity)
    checkpoints = sorted(set(range(args.checkpoint_every, selected + 1, args.checkpoint_every)) | {selected})
    history = []
    snapshot: ForecastModel | None = None
    ts: dict[str, Any] | None = None
    vs: dict[str, Any] | None = None
    pv: np.ndarray | None = None
    for budget in checkpoints:
        snapshot = model.snapshot(budget)
        pt, pv = forecast(snapshot, x), forecast(snapshot, xv)
        ts, vs = score(train.target, pt, train.history[:, -1, 0]), score(valid.target, pv, valid.history[:, -1, 0])
        history.append({'round': budget, 'train_mse': ts['mse'], 'validation_mse': vs['mse']})
        path = folder / 'checkpoints' / f'checkpoint_{budget:03d}.joblib'
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({'model': snapshot, 'config': config, 'budget': budget, 'selected_budget': selected,
            'source_sha256': hashes, 'fingerprint': fingerprint(config, hashes, selected)}, path)
        restored = joblib.load(path)
        np.testing.assert_allclose(forecast(restored['model'], xv[:8]), pv[:8], rtol=1e-11, atol=1e-11)
        save_json(folder / 'history.json', history)
    if snapshot is None or ts is None or vs is None or pv is None:
        raise RuntimeError('No final checkpoint was produced')
    save_predictions(folder / 'validation_predictions.npz', valid, xv, pv)
    save_json(folder / 'validation_report.json', {'name': args.config, 'config': config,
        'fingerprint': fingerprint(config, hashes, selected), 'source_sha256': hashes,
        'selected_budget': selected, 'training_cap': capacity, 'cv_mean_mse': chosen['mean_mse'],
        'train': ts, 'validation': vs, 'history': history, 'model_budget': snapshot.model_budget(),
        'input_audit': input_audit, 'training_windows': len(x), 'validation_windows': len(xv),
        'input_columns': x.shape[1], 'test_used': False})
    lock_if_complete(args.output_dir, configs, expected_hashes=hashes)


def test_stage(args, parts, spatial, config, hashes, score=score_forecast, configs=None, *, resume=False):
    configs = discover_configs() if configs is None else configs
    lock = json.loads((args.output_dir / 'locked_selection.json').read_text())
    if set(lock['candidates']) != set(configs) or lock['source_sha256'] != hashes:
        raise ValueError('All frozen candidates must complete validation before test')
    expected = lock['candidates'][args.config]
    selected = expected['selected_budget']
    if expected['config'] != config or expected['fingerprint'] != fingerprint(config, hashes, selected):
        raise ValueError('Locked model recipe or implementation changed')
    folder = args.output_dir / args.config
    report_path = folder / 'test_report.json'
    if report_path.exists():
        if not resume:
            raise FileExistsError('Test already evaluated; use saved predictions for analysis')
        report = json.loads(report_path.read_text())
        if (report['name'] != args.config or report['config'] != config
                or report['selected_budget'] != selected or report['fingerprint'] != expected['fingerprint']
                or report['selected_by_validation'] != lock['selected_by_validation']
                or report['selection_frozen_before_test'] is not True):
            raise ValueError(f'Test report does not match the frozen run: {args.config}')
        _verify_saved_predictions(
            folder / 'test_predictions.npz', report['test']['mse'], score, f'test ({args.config})',
            part=parts['test'],
        )
        print(f'{args.config} TEST already complete', flush=True)
        return
    payload = joblib.load(folder / 'checkpoints' / f'checkpoint_{selected:03d}.joblib')
    if payload['budget'] != selected or any(payload[k] != expected[k] for k in ('config', 'selected_budget', 'fingerprint')) or payload['source_sha256'] != hashes:
        raise ValueError('Checkpoint differs from the locked model')
    part = parts['test']
    x = design(part, config, spatial['test'])
    predicted = forecast(payload['model'], x)
    save_predictions(folder / 'test_predictions.npz', part, x, predicted)
    metrics = score(part.target, predicted, part.history[:, -1, 0])
    save_json(report_path, {'name': args.config, 'config': config, 'test': metrics,
        'selected_budget': selected, 'test_windows': len(x), 'fingerprint': expected['fingerprint'],
        'selected_by_validation': lock['selected_by_validation'], 'selection_frozen_before_test': True})
    print(f"{args.config} TEST MSE={metrics['mse']:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, default=ROOT)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'tmp/_project/latest-model-runs')
    parser.add_argument('--models', nargs='+', help='Discovered model names; default: all')
    parser.add_argument('--scopes', nargs='+', choices=('east', 'five'), default=['east', 'five'])
    parser.add_argument('--config', help='Run one candidate in a validation/test stage')
    parser.add_argument('--stage', choices=('all', 'validation', 'test', 'report'), default='all')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--list-models', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--checkpoint-every', type=int, default=10)
    parser.add_argument('--sample-count', type=int, default=10)
    args = parser.parse_args()
    if min(args.threads, args.checkpoint_every, args.sample_count) < 1 or args.folds < 2:
        parser.error('threads, checkpoint interval and samples must be positive; folds must be >= 2')
    if args.stage == 'report':
        from source.reporting import generate_report
        generate_report(args.output_dir.resolve(), args.sample_count)
        return
    models = discover_models()
    if args.models and set(args.models) - set(models):
        parser.error(f'Unknown models: {set(args.models) - set(models)}')
    configs = {k: c for k, c in discover_configs(args.seed, tuple(dict.fromkeys(args.scopes))).items()
               if not args.models or c['algorithm'] in args.models}
    legacy_models = {c['algorithm'] for c in configs.values()}
    if args.models:
        profile_models = set(args.models) - legacy_models
        if profile_models:
            names = ', '.join(sorted(profile_models))
            parser.error(f'Use the training notebook for models with input profiles: {names}')
    if args.config and args.config not in configs:
        parser.error(f'Unknown candidate: {args.config}')
    if args.config and args.stage == 'all':
        parser.error('--config is for individual validation/test stages; use --models for a complete run')
    if args.list_models or args.dry_run:
        print(json.dumps({
            'models': {
                name: f'{cls.__module__}.{cls.__name__}'
                for name, cls in models.items() if name in legacy_models
            },
            'candidates': configs,
            'stages': ['validation_all', 'lock', 'test_all', 'export_and_plot'],
        }, indent=2))
        return
    from source.east_weather_data import load_windows
    args.project_dir, args.output_dir = args.project_dir.resolve(), args.output_dir.resolve()
    data = args.project_dir / 'tmp/_project/prepared-data/weather_2024'
    required = [data / f'{split}{suffix}' for split in ('train', 'validation', 'test')
                for suffix in ('.pkl', '_windows_24h.npz')]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in required}
    parts = load_windows(data, 6)
    spatial, audit = spatial_histories(data, parts)
    if args.check:
        shapes = {name: {split: list(design(p, c, spatial[split]).shape) for split, p in parts.items()}
                  for name, c in configs.items()}
        for c in configs.values():
            if getattr(new_model(c, args.threads), 'budget', 0):
                raise ValueError('Constructors must not fit models')
        save_json(args.output_dir / 'structure_checks.json', {'status': 'passed', 'fit_called': False,
            'design_shapes': shapes, 'source_sha256': hashes, 'input_audit': audit})
        print('Discovered model interfaces and input designs passed; no models fitted.')
        return
    freeze_run(args, configs, hashes)
    lock = args.output_dir / 'locked_selection.json'
    recovered = not lock.exists() and lock_if_complete(args.output_dir, configs, expected_hashes=hashes)
    if recovered:
        print('Recovered the validation lock from completed reports.', flush=True)
    requested = args.config
    with threadpool_limits(limits=args.threads):
        if args.stage in ('all', 'validation'):
            if recovered:
                if requested:
                    print(f'{requested} VALIDATION already complete', flush=True)
            else:
                for name, c in configs.items():
                    if requested and name != requested:
                        continue
                    report_path = args.output_dir / name / 'validation_report.json'
                    if not requested and report_path.is_file():
                        read_validation_report(report_path, name, c, hashes, part=parts['validation'])
                        print(f'{name} VALIDATION already complete', flush=True)
                        continue
                    args.config = name
                    validation_stage(args, parts, spatial, audit, c, hashes, configs=configs)
                args.config = requested
        if args.stage in ('all', 'test'):
            for name, c in configs.items():
                if requested and name != requested:
                    continue
                args.config = name
                test_stage(args, parts, spatial, c, hashes, configs=configs, resume=requested is None)
            args.config = requested
    if args.stage == 'all':
        from source.reporting import generate_report
        generate_report(args.output_dir, args.sample_count)


if __name__ == '__main__':
    main()
