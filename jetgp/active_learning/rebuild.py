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


# ---------------------------------------------------------------------------- GDDEGP
_PARALLEL = 1e-9             # |1 - |cos|| below which two directions are the same line


def add_to_gddegp(model, params, gddegp_model, obs, values):
    """
    GDDEGP (or SDEGP ``'gddegp'``) rebuilt with the new observations; hyperparameters unchanged
    (the units are kept). ``gddegp_model`` holds the data: ``model`` itself, or SDEGP's full
    prediction model.

    Storage (design record, 2026-12-08): a point's k-th direction takes the first ray type not
    placed at that point (a new type when all are taken). A direction parallel to a ray at that
    point joins its type (v = c r: the value is divided by c^a). Higher-order and mixed terms go
    along the types holding their directions at that point.
    """
    from jetgp.full_gddegp.gddegp import gddegp
    from jetgp.sdegp.sdegp import sdegp

    data = _combined_gddegp_data(gddegp_model, obs, values)
    if isinstance(model, sdegp):
        new = sdegp(data["X"], data["y"], data["n_order"], model.m, normalize=model.normalize,
                    sigma_data=data["sigma"], kernel=model.kernel, kernel_type=model.kernel_type,
                    smoothness_parameter=model.smoothness_parameter, partition=model.partition,
                    partition_seed=model.partition_seed, der_indices=data["der_indices"],
                    derivative_locations=data["locations"], submodel_type="gddegp",
                    rays_list=data["rays"], partition_scaling=model.partition_scaling,
                    normalization=model.normalization)
    else:
        n_bases = max(gddegp_model.n_bases, 2 * len(data["rays"] or []))   # 2 per ray type
        new = gddegp(data["X"], data["y"], data["n_order"], data["rays"], data["der_indices"],
                     derivative_locations=data["locations"], n_bases=n_bases,
                     normalize=gddegp_model.normalize, sigma_data=data["sigma"],
                     kernel=gddegp_model.kernel, kernel_type=gddegp_model.kernel_type,
                     smoothness_parameter=getattr(gddegp_model.kernel_factory, 'alpha', None),
                     normalization=gddegp_model.normalization)
    return new, np.array(params, dtype=float)


def _factors_of(obs, r):
    """The directions of observation r: its factors, or for raw coefficients a value or a
    first-order derivative (whose coefficients are its direction)."""
    if obs.factors[r] is not None:
        return obs.factors[r], 1.0
    terms = {a: c for a, c in obs.functionals[r].items() if c != 0}
    orders = {sum(a) for a in terms}
    if orders == {0}:
        (c,) = terms.values()
        return (), c
    if orders == {1}:
        d = obs.d
        v = np.zeros(d)
        for a, c in terms.items():
            v[a.index(1)] = c
        return ((v, 1),), 1.0
    raise ValueError(
        f"observation {r} ({obs.labels[r]}) has no recorded directions: a GDDEGP stores "
        "derivatives by direction. Build it with Observations.directional or Observations.jet "
        "(values and first-order derivatives from coefficients alone also work).")


def _combined_gddegp_data(m, obs, values):
    """GDDEGP constructor data for m's training data plus the new observations."""
    X = np.asarray(m.x_train_input, dtype=float)
    n, d = X.shape
    y = m.y_train_input
    specs = utils.flatten_der_indices(m.der_indices) if m.der_indices else []
    locs = [list(map(int, l)) for l in m.derivative_locations] if specs else []
    rays_in = m.rays_list_input or []
    n_types = len(rays_in)
    for t in range(1, n_types + 1):
        if t > len(specs) or [list(p) for p in specs[t - 1]] != [[t, 1]]:
            raise NotImplementedError(
                "add expects a GDDEGP whose first derivative entries are the first-order "
                "derivatives along each ray type ([[1, 1]], [[2, 1]], ... in der_indices), "
                "which place the rays")
    sizes = [n] + [len(l) for l in locs]
    known = m.sigma_data_input
    sig = np.zeros(sum(sizes)) if known is None else np.asarray(known, dtype=float)
    offsets = np.cumsum([0] + sizes)

    f_vals = list(np.ravel(y[0]).astype(float))
    f_sig = list(sig[:n])
    rays = [dict() for _ in range(n_types)]           # per type: {point: ray (d,)}
    for t in range(n_types):
        for j, i in enumerate(locs[t]):
            rays[t][i] = np.asarray(rays_in[t], dtype=float)[:, j].copy()
    entries = {}                                      # canonical spec -> {point: (value, std)}
    for k, spec in enumerate(specs):
        key = tuple(sorted((int(t), int(a)) for t, a in spec))
        vals = np.ravel(y[k + 1]).astype(float)
        entries[key] = {i: (vals[j], sig[offsets[k + 1] + j]) for j, i in enumerate(locs[k])}

    scale = np.ptp(np.vstack([X, obs.points]), axis=0)
    scale[scale == 0] = 1.0
    points = [x for x in X]

    def index_of(x):
        for i, p in enumerate(points):
            if np.all(np.abs(p - x) <= _SAME_POINT * scale):
                return i
        points.append(np.array(x, dtype=float))
        return len(points) - 1

    def type_along(i, v):
        """(type, c) of the ray parallel to v at point i (v = c * ray), or None."""
        nv = np.linalg.norm(v)
        for t, placed in enumerate(rays):
            r = placed.get(i)
            if r is None:
                continue
            dot = float(v @ r)
            if abs(1 - abs(dot) / (nv * np.linalg.norm(r))) <= _PARALLEL:
                return t + 1, dot / float(r @ r)
        return None

    rows = []
    for r in range(len(obs)):
        factors, c0 = _factors_of(obs, r)
        for v, _ in factors:
            if not np.any(v):
                raise ValueError(f"observation {r} ({obs.labels[r]}) has a zero direction")
        noise = obs.noise[r]
        std = 0.0 if np.isnan(noise) else float(np.sqrt(noise))
        rows.append((r, index_of(obs.points[r]), factors, values[r] / c0, std / abs(c0)))

    new_values = {}
    # first-order derivatives place their rays first (a jet lists them first anyway)
    rows.sort(key=lambda row: 0 if len(row[2]) == 1 and row[2][0][1] == 1 else 1)
    for r, i, factors, value, std in rows:
        if not factors:
            if i < n or i in new_values:
                raise ValueError(f"observation {r} ({obs.labels[r]}): the value at "
                                 f"{points[i]} is already in the data (replicates are not "
                                 "supported)")
            new_values[i] = (value, std)
            continue
        key, scale_c = [], 1.0
        for v, a in factors:
            found = type_along(i, v)
            if found is None:
                if not (len(factors) == 1 and a == 1):
                    raise ValueError(
                        f"observation {r} ({obs.labels[r]}) at {points[i]} is along a direction "
                        "with no first-order derivative at that point: GDDEGP places a ray "
                        "where its first-order derivative is observed. Add D_v f there too "
                        "(Observations.jet includes it).")
                t = next((t for t, placed in enumerate(rays) if i not in placed), None)
                if t is None:
                    rays.append({})
                    t = len(rays) - 1
                rays[t][i] = np.array(v, dtype=float)
                found = (t + 1, 1.0)
            t, c = found
            key.append((t, int(a)))
            scale_c *= c ** a
        key = tuple(sorted(key))
        slot = entries.setdefault(key, {})
        if i in slot:
            raise ValueError(f"observation {r} ({obs.labels[r]}) at {points[i]} is already in "
                             "the data (replicates are not supported)")
        slot[i] = (value / scale_c, std / abs(scale_c))
    missing = [i for i in range(n, len(points)) if i not in new_values]
    if missing:
        raise ValueError(f"a GDDEGP needs the function value at every training point: add "
                         f"Observations.value at {points[missing[0]]} too")
    for i in range(n, len(points)):
        f_vals.append(new_values[i][0])
        f_sig.append(new_values[i][1])

    T = len(rays)
    first = [((t, 1),) for t in range(1, T + 1)]
    others = sorted((k for k in entries if k not in first),
                    key=lambda k: (sum(a for _, a in k), k))
    keys = first + others
    n_order = max([m.n_order] + [sum(a for _, a in k) for k in keys])
    der_indices = [[[list(p) for p in k] for k in keys if sum(a for _, a in k) == o]
                   for o in range(1, n_order + 1)]
    locations, y_new, sig_new = [], [np.array(f_vals)[:, None]], [f_sig]
    for k in keys:
        pts = sorted(entries[k])
        locations.append(pts)
        y_new.append(np.array([entries[k][i][0] for i in pts])[:, None])
        sig_new.append([entries[k][i][1] for i in pts])
    rays_out = [np.column_stack([rays[t][i] for i in locations[t]]) for t in range(T)]
    sigma = np.concatenate([np.asarray(s, dtype=float) for s in sig_new])
    if known is None and not np.any(sigma > 0):
        sigma = None
    return {"X": np.vstack(points), "y": y_new, "n_order": n_order,
            "der_indices": der_indices if keys else [], "locations": locations,
            "rays": rays_out if T else None, "sigma": sigma}
