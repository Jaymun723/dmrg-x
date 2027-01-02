import numpy as np
import warnings
from itertools import combinations

_SPIN_OPS = {
    "x": 0.5 * np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "y": 0.5 * np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128),
    "z": 0.5 * np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}


def spin_sector_basis(L: int, sz_tot: float) -> np.ndarray:
    """Return full-basis indices with the requested total spin projection."""
    if L < 1:
        raise ValueError("L must be positive")
    if not np.isfinite(sz_tot):
        raise ValueError(f"sz_tot={sz_tot} is not a valid sector for L={L}")

    n_down = L / 2 - sz_tot
    rounded_n_down = round(n_down)
    if (
        not np.isclose(n_down, rounded_n_down, rtol=0, atol=1e-12)
        or not 0 <= rounded_n_down <= L
    ):
        raise ValueError(f"sz_tot={sz_tot} is not a valid sector for L={L}")

    basis = (
        sum(1 << (L - 1 - site) for site in down_sites)
        for down_sites in combinations(range(L), rounded_n_down)
    )
    return np.array(sorted(basis), dtype=np.intp)


def build_heisenberg_obc(
    L: int,
    J: float,
    W: float | None = None,
    seed: int | None = None,
    h: np.ndarray | None = None,  # random excitation field
    squared: np.bool | None = None,
    sz_tot: float | None = None,
):
    """Build the open-boundary Heisenberg Hamiltonian.

    If ``sz_tot`` is set, return only that total-spin-projection sector. The
    sector basis is ordered by full-Hilbert-space index; use
    :func:`spin_sector_basis` to map sector eigenvectors back to the full basis.
    """
    if W is not None and h is not None:
        warnings.warn("h and W are both defined, ignoring W")
    if h is None:
        if W is None:
            raise ValueError("both h and W are None")
        rng = np.random.default_rng(seed)
        h = rng.uniform(-W, W, size=L)
    elif len(h.shape) != 1 or h.shape[0] != L:
        raise ValueError("h shape should be (L,)")

    if sz_tot is None:
        id2 = np.eye(2, dtype=np.complex128)

        def site_op(op, site):
            res = np.array([[1.0 + 0j]], dtype=np.complex128)
            for k in range(L):
                res = np.kron(res, op if k == site else id2)
            return res

        Sx = [site_op(_SPIN_OPS["x"], i) for i in range(L)]
        Sy = [site_op(_SPIN_OPS["y"], i) for i in range(L)]
        Sz = [site_op(_SPIN_OPS["z"], i) for i in range(L)]

        H = np.zeros((2**L, 2**L), dtype=np.complex128)
        for i in range(L - 1):
            H += J * (Sx[i] @ Sx[i + 1] + Sy[i] @ Sy[i + 1] + Sz[i] @ Sz[i + 1])

        for i in range(L):
            H += h[i] * Sz[i]
    else:
        basis = spin_sector_basis(L, sz_tot)
        basis_indices = {int(state): i for i, state in enumerate(basis)}
        site_bits = [1 << (L - 1 - i) for i in range(L)]
        H = np.zeros((len(basis), len(basis)), dtype=np.complex128)

        for row, state in enumerate(basis):
            spins = np.array([0.5 if not state & bit else -0.5 for bit in site_bits])
            H[row, row] = np.dot(h, spins) + J * np.dot(spins[:-1], spins[1:])

            for i in range(L - 1):
                if bool(state & site_bits[i]) != bool(state & site_bits[i + 1]):
                    flipped_state = int(state ^ site_bits[i] ^ site_bits[i + 1])
                    H[row, basis_indices[flipped_state]] += 0.5 * J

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


def half_chain_entropy_full_basis(state: np.ndarray, L: int) -> float:
    """Von Neumann half-chain entanglement entropy (natural log) for a full 2^L vector."""
    psi = np.asarray(state, dtype=complex).reshape(2 ** (L // 2), 2 ** (L - L // 2))
    s = np.linalg.svd(psi, compute_uv=False)
    s = s[s > 0]
    p = s**2
    p = p / np.sum(p)
    return float(-np.sum(p * np.log(p)))


def half_chain_entropy_sector_state(
    state: np.ndarray, basis: np.ndarray, L: int
) -> float:
    """Compute half-chain entropy after expanding a sector state to the full basis."""
    full_state = np.zeros(2**L, dtype=complex)
    full_state[basis] = state
    return half_chain_entropy_full_basis(full_state, L)
