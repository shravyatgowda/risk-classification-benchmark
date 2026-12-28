import numpy as np

from risk.data import load, make_preprocessor, split, xy
from risk.models import TorchMLP, make_rf


def test_split_is_stratified_and_disjoint():
    df = load()
    tr, va, te = split(df)
    assert len(tr) + len(va) + len(te) == len(df)
    assert abs(tr["default"].mean() - te["default"].mean()) < 0.01
    assert not set(tr.index) & set(te.index)


def test_models_learn_something():
    df = load().sample(6000, random_state=0)
    tr, va, te = split(df)
    prep = make_preprocessor(tr).fit(xy(tr)[0])
    X, y = prep.transform(xy(tr)[0]), xy(tr)[1]
    for m in (make_rf(), TorchMLP(epochs=5)):
        m.fit(X, y)
        p = m.predict_proba(prep.transform(xy(te)[0]))[:, 1]
        assert p.shape[0] == len(te) and 0 <= p.min() and p.max() <= 1
        assert np.corrcoef(p, xy(te)[1])[0, 1] > 0.05
