"""Our macro-F1 must equal the latest official scorer (commit 0e69238) on the Swedish dev set."""
import importlib.util, random, sys
from pathlib import Path
import pytest
from semeval_task3.data import load_dataset
from semeval_task3.evaluation import macro_score

ROOT = Path(__file__).resolve().parents[1]
LATEST = ROOT/'work/official-scorer-latest'


@pytest.fixture(scope='module')
def official_latest():
    path = LATEST/'evaluation.py'
    if not path.exists():
        pytest.skip('latest official scorer not downloaded')
    sys.path.insert(0, str(LATEST))
    saved = sys.modules.pop('evaluation_utils', None)
    try:
        spec = importlib.util.spec_from_file_location('official_latest', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(LATEST))
        sys.modules.pop('evaluation_utils', None)
        if saved is not None:
            sys.modules['evaluation_utils'] = saved
    return module


@pytest.fixture(scope='module')
def gold():
    return load_dataset(ROOT/'work/data/dev', with_gold=True).require_gold()


@pytest.mark.parametrize('kind', ['all_yes', 'all_no', 'perfect', 'inverted', 'random_1', 'random_2', 'random_3'])
def test_macro_f1_matches_latest_official_scorer(official_latest, gold, kind):
    keys = sorted(gold)
    if kind == 'all_yes':
        pred = {k: 1 for k in keys}
    elif kind == 'all_no':
        pred = {k: 0 for k in keys}
    elif kind == 'perfect':
        pred = dict(gold)
    elif kind == 'inverted':
        pred = {k: 1 - gold[k] for k in keys}
    else:
        rng = random.Random(int(kind[-1]))
        pred = {k: rng.randint(0, 1) for k in keys}
    official = official_latest.compute_f1_score({f'{k[1]};{k[2]}': int(v) for k, v in gold.items()},
                                                {f'{k[1]};{k[2]}': int(pred[k]) for k in keys}, 'test')
    assert abs(macro_score(gold, pred)['average'] - official) < 1e-12
