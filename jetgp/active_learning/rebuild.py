"""
Rebuilding a model with new observations at their values (``Posterior.add``).

The rebuilt model holds the old data plus the new observations and keeps the old model's
normalization (``normalization=old.normalization``): with ``normalize=True`` a model scales its
inputs and outputs by statistics of its training data, and the hyperparameters live in those
units. Keeping them makes the rebuilt model, with the same hyperparameters, the same GP as
before, for every kernel and including the noise: its covariances equal ``condition``'s.
(Recomputing the statistics and converting the hyperparameters cannot keep the noise: a
derivative's noise in original units follows the inputs' spread, and with second-order data the
shift reached 8.5% in the covariances; design record, 2026-12-08.)
"""
import numpy as np

import jetgp.utils as utils
from jetgp.active_learning.observations import alpha_from_spec, spec_from_alpha

_SAME_POINT = 1e-12          # relative to each input's range


def add_to_model(model, params, degp_model, obs, values):
    """
    The rebuilt model and its hyperparameters (unchanged: the units are kept).

    Parameters
    ----------
    model : DEGP or SDEGP (``submodel_type='degp'``)
        The model to rebuild.
    params : ndarray
        Its log10 hyperparameters.
    degp_model : DEGP
        The DEGP that holds its data and predicts for it: ``model`` itself, or SDEGP's full
        prediction model.
    obs : Observations
    values : ndarray of shape (len(obs),)

    Returns
    -------
    new_model, new_params
    """
    from jetgp.full_degp.degp import degp
    from jetgp.sdegp.sdegp import sdegp

    data = _combined_degp_data(degp_model, obs, values)
    if isinstance(model, sdegp):
        new = sdegp(data["X"], data["y"], data["n_order"], model.m, normalize=model.normalize,
                    sigma_data=data["sigma"], kernel=model.kernel, kernel_type=model.kernel_type,
                    smoothness_parameter=model.smoothness_parameter, partition=model.partition,
                    partition_seed=model.partition_seed, der_indices=data["der_indices"],
                    derivative_locations=data["locations"], submodel_type="degp",
                    partition_scaling=model.partition_scaling,
                    normalization=model.normalization)
    else:
        new = degp(data["X"], data["y"], data["n_order"], degp_model.n_bases,
                   data["der_indices"], derivative_locations=data["locations"],
                   normalize=degp_model.normalize, sigma_data=data["sigma"],
                   kernel=degp_model.kernel, kernel_type=degp_model.kernel_type,
                   smoothness_parameter=getattr(degp_model.kernel_factory, 'alpha', None),
                   normalization=degp_model.normalization)
    return new, np.array(params, dtype=float)


def _entries(obs, values):
    """Each observation as (row, point, alpha, value, known noise std or 0) of one partial."""
    out = []
    for r, functional in enumerate(obs.functionals):
        terms = {a: c for a, c in functional.items() if c != 0}
        if len(terms) != 1:
            raise ValueError(
                f"observation {r} ({obs.labels[r]}) combines {len(terms)} partial derivatives; "
                "a DEGP holds single partial derivatives (directional derivatives only along a "
                "coordinate axis). Use a GDDEGP for derivatives along other directions.")
        (alpha, c), = terms.items()
        noise = obs.noise[r]
        std = 0.0 if np.isnan(noise) else float(np.sqrt(noise)) / abs(c)
        out.append((r, obs.points[r], tuple(int(a) for a in alpha), values[r] / c, std))
    return out


def _combined_degp_data(m, obs, values):
    """DEGP constructor data for m's training data plus the new observations."""
    X = np.asarray(m.x_train_input, dtype=float)
    n, d = X.shape
    y = m.y_train_input
    f_vals = list(np.ravel(y[0]).astype(float))
    specs = utils.flatten_der_indices(m.der_indices) if m.der_indices else []
    locs = m.derivative_locations if specs else []
    known = m.sigma_data_input
    sizes = [n] + [len(l) for l in locs]
    sig = np.zeros(sum(sizes)) if known is None else np.asarray(known, dtype=float)
    offsets = np.cumsum([0] + sizes)
    f_sig = list(sig[:n])
    # per derivative: {point index: (value, std)}, in the model's order
    derivs = {}
    for k, spec in enumerate(specs):
        alpha = alpha_from_spec(spec, d)
        vals = np.ravel(y[k + 1]).astype(float)
        derivs[alpha] = {int(i): (vals[j], sig[offsets[k + 1] + j]) for j, i in enumerate(locs[k])}

    scale = np.ptp(np.vstack([X, obs.points]), axis=0)
    scale[scale == 0] = 1.0
    points = [x for x in X]

    def index_of(x):
        for i, p in enumerate(points):
            if np.all(np.abs(p - x) <= _SAME_POINT * scale):
                return i
        points.append(np.array(x, dtype=float))
        return len(points) - 1

    new_values, new_alphas = {}, []
    for r, x, alpha, value, std in _entries(obs, values):
        i = index_of(x)
        if sum(alpha) == 0:
            if i < n or i in new_values:
                raise ValueError(f"observation {r} ({obs.labels[r]}): the value at {x} is "
                                 "already in the data (replicates are not supported)")
            new_values[i] = (value, std)
            continue
        if alpha not in derivs:
            derivs[alpha] = {}
            new_alphas.append(alpha)
        if i in derivs[alpha]:
            raise ValueError(f"observation {r} ({obs.labels[r]}) at {x} is already in the data "
                             "(replicates are not supported)")
        derivs[alpha][i] = (value, std)
    missing = [i for i in range(n, len(points)) if i not in new_values]
    if missing:
        raise ValueError(f"a DEGP needs the function value at every training point: add "
                         f"Observations.value at {points[missing[0]]} too")
    for i in range(n, len(points)):
        f_vals.append(new_values[i][0])
        f_sig.append(new_values[i][1])

    alphas = [alpha_from_spec(s, d) for s in specs] + new_alphas
    n_order = max([m.n_order] + [sum(a) for a in alphas])
    groups = [[a for a in alphas if sum(a) == k] for k in range(1, n_order + 1)]
    der_indices, locations, y_new, sig_new = [], [], [np.array(f_vals)[:, None]], [f_sig]
    for group in groups:
        der_indices.append([spec_from_alpha(a) for a in group])
        for a in group:
            pts = sorted(derivs[a])
            locations.append(pts)
            y_new.append(np.array([derivs[a][i][0] for i in pts])[:, None])
            sig_new.append([derivs[a][i][1] for i in pts])
    sigma = np.concatenate([np.asarray(s, dtype=float) for s in sig_new])
    if known is None and not np.any(sigma > 0):
        sigma = None
    return {"X": np.vstack(points), "y": y_new, "n_order": n_order,
            "der_indices": der_indices if alphas else [], "locations": locations,
            "sigma": sigma}
