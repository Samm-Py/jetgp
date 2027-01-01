"""GP.save, GP.load and pickle: the same model to the last digit, nothing lost on the way, and a clear word about files that are something else. Needs the
compiled part (python -m jetgp.core.build); skipped without it."""
import json
import multiprocessing
import pickle
import threading
from copy import copy, deepcopy

import numpy as np
import pytest

pytest.importorskip("jetgp.core._core", reason="jetgp.core is not built: python -m jetgp.core.build", exc_type=ImportError)
from jetgp.core import GP, Data, gradient, hessian  # noqa: E402
from jetgp.core import gp as module  # noqa: E402

rng = np.random.default_rng(1)
X, NEW, Z = rng.random((14, 2)), 1.5 * rng.random((5, 2)), rng.random((60, 2))


def f(X):
    return np.sin(3 * X[:, 0]) * np.exp(X[:, 1])


def G(X):
    return np.column_stack([3 * np.cos(3 * X[:, 0]) * np.exp(X[:, 1]), f(X)])


def H(X):
    return np.stack([np.column_stack([-9 * f(X), G(X)[:, 0]]), np.column_stack([G(X)[:, 0], f(X)])], axis=1)


def exact():
    return [Data(f(X), noise=0), *gradient(G(X), noise=0)]


V = G(X) / np.linalg.norm(G(X), axis=1, keepdims=True)
NOISY, GAPS = f(X) + 0.05 * rng.normal(size=14), np.where(rng.random((14, 2)) < 0.3, np.nan, G(X))
MODELS = {"gradients, exact": lambda: GP(X, exact()).fit(), "Hessians": lambda: GP(X, [*exact(), *hessian(H(X))]).fit(),
          "Matern, isotropic": lambda: GP(X, exact(), kernel="Matern", smoothness=2, isotropic=True).fit(),
          "a direction per point": lambda: GP(X, [Data(f(X)), Data(np.sum(G(X) * V, axis=1), along=[V])]).fit(),
          "gaps": lambda: GP(X, [Data(f(X)), *gradient(GAPS)]).fit(), "fitted noise": lambda: GP(X, [Data(NOISY)]).fit(), "known noise": lambda: GP(X, [Data(NOISY, noise=0.05)]).fit(),
          "added a higher order": lambda: GP(X, exact()).fit().add(NEW, [Data(f(NEW), noise=0), *hessian(H(NEW), noise=0)]),
          "added, not trained again": lambda: GP(X, exact()).fit().add(NEW, [Data(f(NEW), noise=0)]), "not trained": lambda: GP(X, exact())}


def same(a, b):
    """Whether two models are the same: what they print, predict, and make of more data and of more training."""
    assert repr(a) == repr(b) and a._exact is b._exact
    if a._settings is None:
        a, b = a.fit(), b.fit()
    p, q = (m.predict(Z, along=[[1.0, 2.0]], variance=True) for m in (a, b))
    assert np.array_equal(p.mean, q.mean) and np.array_equal(p.variance, q.variance) and np.array_equal(a.predict(Z).mean, b.predict(Z).mean)
    a, b = (m.add(NEW + 2, [Data(f(NEW + 2), noise=0)]) for m in (a, b))
    assert np.array_equal(a.predict(Z).mean, b.predict(Z).mean)
    assert np.array_equal(a.fit(n_restart_optimizer=2).hyperparameters, b.fit(n_restart_optimizer=2).hyperparameters)


@pytest.mark.parametrize("name", MODELS)
def test_the_same_model_comes_back(name, tmp_path):
    model = MODELS[name]()
    model.save(tmp_path / "model.npz")
    assert [path.name for path in tmp_path.iterdir()] == ["model.npz"]
    same(model, GP.load(str(tmp_path / "model.npz")))
    same(model, pickle.loads(pickle.dumps(model)))
    same(model, deepcopy(model))


def test_what_hangs_on_a_model_goes_with_a_pickle():
    class Named(GP):
        def __init__(self, name):
            super().__init__(X, exact())
            self.name = name
    model = deepcopy(Named("wing").fit())
    assert type(model) is Named and model.name == "wing" and model.predict(Z).mean.shape == (60,)


def test_a_copy_still_shares_the_data():
    model = MODELS["fitted noise"]()
    assert copy(model)._settings is model._settings and copy(model)._X is model._X


def test_a_file_that_is_something_else(tmp_path):
    path = tmp_path / "model"
    MODELS["fitted noise"]().save(path)
    whole = path.read_bytes()
    np.save(tmp_path / "array.npy", X), np.savez(tmp_path / "arrays.npz", X=X), (tmp_path / "text").write_text("a GP"), (tmp_path / "empty").touch()
    (tmp_path / "cut").write_bytes(whole[:len(whole) // 2]), (tmp_path / "pickled").write_bytes(pickle.dumps(MODELS["not trained"]()))
    for name in ("array.npy", "arrays.npz", "text", "empty", "cut", "pickled"):
        with pytest.raises(ValueError, match=f"{name} is not a model that GP.save wrote, or it is damaged"):
            GP.load(tmp_path / name)
    with pytest.raises(FileNotFoundError):
        GP.load(tmp_path / "nothing")
    with np.load(path) as file:
        state = dict(file)
    state["about"] = json.dumps({**json.loads(str(state["about"])), "format": module.FILE_FORMAT + 1})
    np.savez(tmp_path / "newer.npz", **state)
    with pytest.raises(ValueError, match="written by a newer JetGP"):
        GP.load(tmp_path / "newer.npz")


def test_a_damaged_file(tmp_path):
    """One byte changed, anywhere: the same model (the byte says nothing), or a ValueError."""
    path, damaged, model = tmp_path / "model.npz", tmp_path / "damaged.npz", MODELS["fitted noise"]()
    model.save(path)
    whole, refused = path.read_bytes(), 0
    for place in np.random.default_rng(2).choice(len(whole), 400, replace=False):
        damaged.write_bytes(whole[:place] + bytes([whole[place] ^ 0xFF]) + whole[place + 1:])
        try:
            assert np.array_equal(GP.load(damaged).hyperparameters, model.hyperparameters)
        except ValueError as error:
            assert "is not a model that GP.save wrote, or it is damaged" in str(error)
            refused += 1
    assert refused > 200
    with np.load(path) as file:
        state = dict(file)
    for name, value in (("y_spread", 0.0), ("x_spread", -state["x_spread"]), ("x_mean", np.full(2, np.nan)), ("hyperparameters", np.zeros(2)), ("about", "1"), ("y0", np.zeros(3))):
        np.savez(damaged, **{**state, name: value})
        with pytest.raises(ValueError, match="or it is damaged"):
            GP.load(damaged)
    np.savez_compressed(damaged, **state)                               # a small file must not unfold into one that fills the memory
    with pytest.raises(ValueError, match="or it is damaged"):
        GP.load(damaged)


def test_where_a_model_can_be_saved(tmp_path):
    model, link = MODELS["fitted noise"](), tmp_path / "link"
    model.save(tmp_path / "model.npz")
    (tmp_path / "model.npz").chmod(0o600)
    link.symlink_to(tmp_path / "model.npz")
    MODELS["known noise"]().save(link)
    assert link.is_symlink() and "known noise" in repr(GP.load(tmp_path / "model.npz")) and (tmp_path / "model.npz").stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileNotFoundError, match="there is no folder .*nowhere"):
        model.save(tmp_path / "nowhere" / "model.npz")
    with pytest.raises(IsADirectoryError):
        model.save(tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["link", "model.npz"]


def test_many_save_under_one_name(tmp_path):
    path, models, failed = tmp_path / "model.npz", [MODELS["fitted noise"](), MODELS["known noise"]()], []
    models[0].save(path)

    def work(k):
        try:
            for _ in range(60):
                models[k % 2].save(path) if k < 4 else GP.load(path)
        except Exception as error:
            failed.append(error)
    threads = [threading.Thread(target=work, args=(k,)) for k in range(6)]
    [thread.start() for thread in threads], [thread.join() for thread in threads]
    assert not failed and [path.name for path in tmp_path.iterdir()] == ["model.npz"]


def test_saving_that_fails_keeps_the_old_file(tmp_path, monkeypatch):
    path, model = tmp_path / "model.npz", MODELS["fitted noise"]()
    model.save(path)

    def full_disk(file, **arrays):
        file.write(b"half a mod")
        raise OSError("No space left on device")
    monkeypatch.setattr(np, "savez", full_disk)
    with pytest.raises(OSError, match="No space"):
        MODELS["known noise"]().save(path)
    monkeypatch.undo()
    assert [path.name for path in tmp_path.iterdir()] == ["model.npz"]
    same(model, GP.load(path))


def predicted(model):
    return model.predict(Z).mean


def test_a_model_goes_to_another_process():
    model = MODELS["gradients, exact"]()
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        assert np.array_equal(pool.apply(predicted, (model,)), predicted(model))
