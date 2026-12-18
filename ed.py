import numpy as np
import warnings

_SPIN_OPS = {
    "x": 0.5 * np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "y": 0.5 * np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128),
    "z": 0.5 * np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}


def build_heisenberg_obc(
    L: int,
    J: float,
    W: float | None = None,
    seed: int | None = None,
    h: np.ndarray | None = None, #random excitation field
    squared: np.bool | None = None,
):
    if W is not None and h is not None:
        warnings.warn("h and W are both defined, ignoring W")
    if h is None:
        if W is None:
            raise ValueError("both h and W are None")
        rng = np.random.default_rng(seed)
        h = rng.uniform(-W, W, size=L)
    elif len(h.shape) != 1 or h.shape[0] != L:
        raise ValueError("h shape should be (L,)")

    id2 = np.eye(2, dtype=np.complex128)

    def site_op(op, site):
        res = np.array([[1.0 + 0j]], dtype=np.complex128)
        for k in range(L):
            res = np.kron(res, op if k == site else id2)
        return res

    Sx = [site_op(_SPIN_OPS["x"], i) for i in range(L)]
    Sy = [site_op(_SPIN_OPS["y"], i) for i in range(L)]
    Sz = [site_op(_SPIN_OPS["z"], i) for i in range(L)]

    dim = 2**L
    H = np.zeros((dim, dim), dtype=np.complex128)

    for i in range(L - 1):
        H += J * (Sx[i] @ Sx[i + 1] + Sy[i] @ Sy[i + 1] + Sz[i] @ Sz[i + 1])

    for i in range(L):
        H += h[i] * Sz[i]

    if squared:  # we return H**2 and not H
        H_ = H @ H
    else:
        H_ = H

    return H_, h


def expect_spin_sites(psi: np.ndarray, axis: str = "z") -> np.ndarray:
    axis = axis.lower()
    if axis not in _SPIN_OPS:
        raise ValueError("axis must be 'x', 'y', or 'z'.")

    L = int(np.log2(psi.size))
    if 2**L != psi.size:
        raise ValueError("State vector length must be a power of 2.")

    op = _SPIN_OPS[axis]
    psi_tensor = psi.reshape((2,) * L)
    norm = np.vdot(psi, psi).real

    vals = np.empty(L, dtype=np.float64)
    for i in range(L):
        # Bring site i to axis 0 and flatten remaining sites -> shape (2, 2^(L-1))
        psi_i = np.moveaxis(psi_tensor, i, 0).reshape(2, -1)
        # Apply 2x2 operator to site i and compute <psi | S_i^alpha | psi>
        vals[i] = np.vdot(psi_i, op @ psi_i).real / norm

    return vals
