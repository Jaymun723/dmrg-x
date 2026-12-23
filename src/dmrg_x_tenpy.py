"""DMRG-X for random-field spin-1/2 Heisenberg chains, using TenPy."""

from __future__ import annotations

from itertools import combinations
from typing import Sequence

import numpy as np
from tenpy.algorithms.dmrg import TwoSiteDMRGEngine
from tenpy.linalg import np_conserved as npc
from tenpy.models.spins import SpinChain
from tenpy.networks.mps import MPS


def heisenberg_chain(
    L: int,
    J: float = 1.0,
    h: Sequence[float] | None = None,
    *,
    W: float | None = None,
    seed: int | None = None,
) -> SpinChain:
    """Create an open spin-1/2 Heisenberg chain conserving total ``S^z``.

    The Hamiltonian is ``J sum_i S_i . S_(i+1) + sum_i h[i] S_i^z``.
    Provide either site fields ``h`` or a disorder width ``W``; omitted fields
    default to zero.
    """
    if L < 1:
        raise ValueError("L must be positive")
    if h is not None and W is not None:
        raise ValueError("provide either h or W, not both")
    if W is not None and (not np.isfinite(W) or W < 0):
        raise ValueError("W must be finite and non-negative")
    if h is None:
        fields = (
            np.zeros(L, dtype=float)
            if W is None
            else np.random.default_rng(seed).uniform(-W, W, size=L)
        )
    else:
        fields = np.asarray(h, dtype=float)
    if fields.shape != (L,):
        raise ValueError(f"h must have shape ({L},)")
    if not np.all(np.isfinite(fields)):
        raise ValueError("h must contain only finite values")
    if not np.isfinite(J):
        raise ValueError("J must be finite")

    return SpinChain(
        {
            "L": L,
            "bc_MPS": "finite",
            "Jx": J,
            "Jy": J,
            "Jz": J,
            "hz": -fields,
            "conserve": "Sz",
        }
    )


def product_mps(model: SpinChain, spins: Sequence[str]) -> MPS:
    """Build a product MPS from ``'up'``/``'down'`` labels."""
    if len(spins) != model.lat.N_sites:
        raise ValueError(f"expected {model.lat.N_sites} spins")
    if any(spin not in ("up", "down") for spin in spins):
        raise ValueError("spin labels must be 'up' or 'down'")
    return MPS.from_product_state(
        model.lat.mps_sites(), list(spins), bc="finite", unit_cell_width=1
    )


def field_product_mps(
    model: SpinChain,
    h: Sequence[float],
    *,
    target: str = "high",
    sz_tot: float = 0.0,
) -> MPS:
    """Build a field-aligned product state within a fixed total-``S^z`` sector."""
    fields = np.asarray(h, dtype=float)
    L = model.lat.N_sites
    if fields.shape != (L,):
        raise ValueError(f"h must have shape ({L},)")
    if not np.all(np.isfinite(fields)):
        raise ValueError("h must contain only finite values")
    if target not in ("low", "high"):
        raise ValueError("target must be 'low' or 'high'")
    if not np.isfinite(sz_tot):
        raise ValueError(f"sz_tot={sz_tot} is not a valid sector for L={L}")
    n_up_float = L / 2 + sz_tot
    n_up = round(n_up_float)
    if not np.isclose(n_up_float, n_up) or not 0 <= n_up <= L:
        raise ValueError(f"sz_tot={sz_tot} is not a valid sector for L={L}")

    order = np.argsort(fields, kind="stable")
    if target == "high":
        order = order[::-1]
    up_sites = set(order[:n_up])
    spins = ["up" if i in up_sites else "down" for i in range(L)]
    return product_mps(model, spins)


def sector_product_states(model: SpinChain, sz_tot: float = 0.0) -> list[MPS]:
    """Return every computational-basis product state in a total-``S^z`` sector."""
    L = model.lat.N_sites
    if not np.isfinite(sz_tot):
        raise ValueError(f"sz_tot={sz_tot} is not a valid sector for L={L}")
    n_up_float = L / 2 + sz_tot
    n_up = round(n_up_float)
    if not np.isclose(n_up_float, n_up) or not 0 <= n_up <= L:
        raise ValueError(f"sz_tot={sz_tot} is not a valid sector for L={L}")

    states = []
    for up_sites in combinations(range(L), n_up):
        up_sites = set(up_sites)
        spins = ["up" if i in up_sites else "down" for i in range(L)]
        states.append(product_mps(model, spins))
    return states


class DMRGXEngine(TwoSiteDMRGEngine):
    """TenPy two-site DMRG with overlap-based local eigenstate selection."""

    def diag(self, theta_guess):
        """Choose the local effective-Hamiltonian eigenstate with largest overlap."""
        acts_on = self.eff_H.acts_on
        guess = theta_guess.combine_legs(acts_on, qconj=+1)
        full_h = self.eff_H.to_matrix()
        charge_index = guess.legs[0].get_qindex_of_charges(guess.qtotal)
        block_index = np.array([charge_index, charge_index], dtype=np.intp)
        h_block = full_h.get_block(block_index)
        guess_block = guess.get_block(np.array([charge_index], dtype=np.intp))
        if h_block is None or guess_block is None:
            raise RuntimeError("the local Hamiltonian has no block for the MPS charge sector")

        energies, vectors = np.linalg.eigh(h_block)
        selected = int(np.argmax(np.abs(guess_block.conj() @ vectors)))
        theta = guess.zeros_like()
        theta.get_block(np.array([charge_index], dtype=np.intp), insert=True)[:] = vectors[
            :, selected
        ]
        theta = theta.split_legs([0]).iset_leg_labels(acts_on)
        overlap_change = 1.0 - abs(
            npc.inner(theta_guess, theta, "labels", do_conj=True)
        )
        return energies[selected], theta, -1, overlap_change


def run_dmrg_x(
    psi: MPS,
    model: SpinChain,
    *,
    chi_max: int = 100,
    svd_min: float = 1e-12,
    max_sweeps: int = 100,
    tol: float = 1e-10,
    combine: bool = True,
) -> tuple[float, MPS, DMRGXEngine]:
    """Optimize ``psi`` in place and return ``(energy, psi, engine)``."""
    if chi_max < 1 or max_sweeps < 1:
        raise ValueError("chi_max and max_sweeps must be positive")
    if not np.isfinite(svd_min) or not np.isfinite(tol) or svd_min < 0 or tol <= 0:
        raise ValueError("svd_min must be non-negative and tol must be positive")
    options = {
        "combine": combine,
        "max_E_err": tol,
        "max_sweeps": max_sweeps,
        "min_sweeps": 1,
        "mixer": False,
        "trunc_params": {"chi_max": chi_max, "svd_min": svd_min},
    }
    engine = DMRGXEngine(psi, model, options)
    engine.run()
    energy = model.H_MPO.expectation_value(psi)
    return float(np.real_if_close(energy)), psi, engine


def dmrg_x_spectrum(
    model: SpinChain,
    sz_tot: float = 0.0,
    *,
    chi_max: int = 100,
    svd_min: float = 1e-12,
    max_sweeps: int = 100,
    tol: float = 1e-10,
) -> np.ndarray:
    """Run DMRG-X from every product state in a sector and sort the energies."""
    energies = []
    for psi in sector_product_states(model, sz_tot):
        energy, _, _ = run_dmrg_x(
            psi,
            model,
            chi_max=chi_max,
            svd_min=svd_min,
            max_sweeps=max_sweeps,
            tol=tol,
        )
        energies.append(energy)
    return np.sort(np.asarray(energies))
