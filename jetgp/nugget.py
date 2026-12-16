"""
Relative nugget: K + EPS * diag(K).

Every row of the kernel matrix gets a nugget of EPS times its own prior variance, added before
the noise. With D = diag(K), Cholesky then sees D^-1/2 K D^-1/2 = H + EPS I, whose condition
number is at most 1 + n / EPS for n rows, whatever the hyperparameters and whatever the mix of
value and derivative rows. The noise hyperparameter is fitted as before; the nugget is what
keeps K factorizable when training drives the noise to its lower bound.

EPS = 0 switches the nugget off and leaves every model as it was without it. With the nugget,
training values are reproduced to about its noise standard deviation, sqrt(EPS) sigma_f in the
data's units, not exactly. Applied by: DEGP, DDEGP and GDDEGP
(likelihood, gradient, prediction), SDEGP (every submodel's K in training; it predicts
through a full DEGP, DDEGP or GDDEGP), WDEGP (every submodel's K in training and prediction,
and the K of its interpolation weights) and the active-learning rules for new observations.

Models read EPS when they build K, so set it before training: factors cached at the old value
(a model's after training, a Posterior's) are not rebuilt.
"""

EPS = 1e-12


def add(K):
    """Add EPS * diag(K) to K's diagonal in place (call on the kernel part, before the noise)."""
    if EPS:
        K.flat[::K.shape[0] + 1] *= 1.0 + EPS
    return K


def weight_gradient(W):
    """
    The gradient's weight matrix for K + EPS * diag(K), in place.

    d(K + EPS diag K) = dK + EPS diag(dK), so tr(W (dK + EPS diag dK)) = tr(W~ dK) with
    W~ = W + EPS diag(W): the existing contractions with dK need only W~.
    """
    if EPS:
        W.flat[::W.shape[0] + 1] *= 1.0 + EPS
    return W
