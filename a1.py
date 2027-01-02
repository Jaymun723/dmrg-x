import numpy as np
from scipy.optimize import curve_fit


def fit_a1_bootstrap(
    S_samples: dict[int, np.ndarray],
    W_grid: np.ndarray,
    n_boot: int = 400,
    seed: int = 0,
):
    """
    Fit S_{L/2}(L, W) = a1(W) * L + b1(W) at each W using bootstrap resampling
    over disorder realizations.

    Parameters
    ----------
    S_samples : dict[int, np.ndarray]
        Maps system size L -> array of shape (n_disorder, n_W) containing
        mid-spectrum half-chain entanglement entropy per disorder realization.
    W_grid : np.ndarray
        Array of disorder strengths of shape (n_W,).

    Notes
    -----
    NaN entries in ``S_samples`` are ignored when resampling. If fewer than
    two system sizes have valid (non-NaN) samples at a given ``W``, the
    returned estimates for that ``W`` are ``np.nan``.
    """
    rng = np.random.default_rng(seed)
    Ls = np.array(sorted(S_samples.keys()), dtype=float)
    n_W = len(W_grid)

    a1_mean = np.empty(n_W)
    a1_err = np.empty(n_W)
    b1_mean = np.empty(n_W)

    linear = lambda L, a, b: a * L + b

    for j in range(n_W):
        valid_Ls = []
        valid_samples = []
        for L in Ls:
            vals = S_samples[int(L)][:, j]
            vals = vals[~np.isnan(vals)]
            if len(vals) > 0:
                valid_Ls.append(L)
                valid_samples.append(vals)

        if len(valid_Ls) < 2:
            a1_mean[j] = np.nan
            a1_err[j] = np.nan
            b1_mean[j] = np.nan
            continue

        valid_Ls = np.array(valid_Ls, dtype=float)

        # Resample disorder realizations independently per L (or use a shared index
        # if all L share the exact same disorder ensemble).
        boot_a = np.empty(n_boot)
        boot_b = np.empty(n_boot)

        for k in range(n_boot):
            S_boot = np.array(
                [
                    np.mean(vals[rng.integers(0, len(vals), size=len(vals))])
                    for vals in valid_samples
                ]
            )
            a_fit, b_fit = curve_fit(linear, valid_Ls, S_boot)[0]
            boot_a[k] = a_fit
            boot_b[k] = b_fit

        a1_mean[j] = np.mean(boot_a)
        a1_err[j] = np.std(boot_a, ddof=1)
        b1_mean[j] = np.mean(boot_b)

    return a1_mean, a1_err, b1_mean
