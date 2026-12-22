import numpy as np

from init_state import init_all_states
from mps import RandomFieldHeisenbergChain
from simple_dmrg import SimpleHeff2, split_truncate_theta


class SimpleDMRGXEngine:
    """DMRG algorithm, implemented as class holding the necessary data.

    DMRG sweeps left-right-left through the system, moving the orthogonality center along.
    Here, we still just save right-canonical `B` tensors in `psi`, which requires taking inverses
    of the Schmidt values - this is bad practice, but it keeps two things simpler:
    - We don't need book keeping in the MPS class to keep track of the canonical form, and all the
    MPS methods (expectation values etc) can just *assume* that the MPS is in right-canonical form.
    - The generalization to the infinite case is straight forward.
    Note, however, that we only use the A and B tensors directly from the SVD (without taking
    inverses) to update the environments. The effective Hamiltonian does thus not suffer
    from taking the inverses of Schmidt values.
    The DMRGX code want to reach all the eigenvectors and keep the one with the best overlap with the trial state

    Parameters
    ----------
    psi, model, chi_max, eps:
        See attributes

    Attributes
    ----------
    psi : SimpleMPS
        The current ground-state (approximation). -> From Neel_init but by taking accoount of the random array h
    model :
        The model of which the groundstate is to be calculated. Needs to have an `H_mpo`.
    chi_max, eps:
        Truncation parameters, see :func:`a_mps.split_truncate_theta`.
    LPs, RPs : list of np.Array[ndim=3]
        Left and right parts ("environments") of the effective Hamiltonian.
        ``LPs[i]`` is the contraction of all parts left of site `i` in the network ``<psi|H|psi>``,
        and similar ``RPs[i]`` for all parts right of site `i`.
        Each ``LPs[i]`` has legs ``vL wL* vL*``, ``RPs[i]`` has legs ``vR* wR* vR``
    """

    def __init__(self, psi, model, chi_max, eps):
        assert psi.L == model.L and psi.bc == model.bc  # ensure compatibility
        self.H_mpo = model.H_mpo
        self.psi = psi
        self.LPs = [None] * psi.L
        self.RPs = [None] * psi.L
        self.chi_max = chi_max
        self.eps = eps
        # initialize left and right environment
        D = self.H_mpo[0].shape[0]
        chi = psi.Bs[0].shape[0]
        LP = np.zeros([chi, D, chi], dtype=float)  # vL wL* vL*
        RP = np.zeros([chi, D, chi], dtype=float)  # vR* wR* vR
        LP[:, 0, :] = np.eye(chi)
        RP[:, D - 1, :] = np.eye(chi)
        self.LPs[0] = LP
        self.RPs[-1] = RP
        # initialize necessary RPs
        for i in range(psi.L - 1, 1, -1):
            self.update_RP(i, psi.Bs[i])

        self.discarded_weights = []

    def sweep(self):
        # sweep from left to right
        for i in range(self.psi.nbonds - 1):
            self.update_bond(i)
        # sweep from right to left
        for i in range(self.psi.nbonds - 1, 0, -1):
            E0 = self.update_bond(i)
        return E0

    def run(
        self, max_sweeps: int = 100, tol: float = 1e-12, return_history: bool = False
    ):
        energies = [self.sweep()]
        for i in range(max_sweeps):
            energies.append(self.sweep())
            if np.abs(energies[-1] - energies[-2]) < tol:
                break
        if return_history:
            return energies
        return energies[-1]

    def update_bond(self, i):
        j = (i + 1) % self.psi.L
        # get effective Hamiltonian
        Heff = SimpleHeff2(self.LPs[i], self.RPs[j], self.H_mpo[i], self.H_mpo[j])
        # Diagonalize Heff, find ground state `theta`
        theta_guess = self.psi.get_theta2(i)
        E0, theta = self.diag(Heff, theta_guess)
        # split and truncate
        Ai, Sj, Bj, discarded_weight = split_truncate_theta(
            theta, self.chi_max, self.eps, return_discarded_weight=True
        )
        self.discarded_weights.append(discarded_weight)
        # put back into MPS
        Gi = np.tensordot(
            np.diag(self.psi.Ss[i] ** (-1)), Ai, axes=(1, 0)
        )  # vL [vL*], [vL] i vC
        self.psi.Bs[i] = np.tensordot(
            Gi, np.diag(Sj), axes=(2, 0)
        )  # vL i [vC], [vC*] vC
        self.psi.Ss[j] = Sj  # vC
        self.psi.Bs[j] = Bj  # vC j vR
        self.update_LP(i, Ai)
        self.update_RP(j, Bj)
        return E0

    def diag(self, Heff, guess):
        """Diagonalize the effective hamiltonian with an initial guess."""
        guess = np.reshape(guess, [Heff.shape[1]])
        E, V = np.linalg.eigh(Heff @ np.eye(Heff.shape[1]))
        overlap = np.abs(
            np.conj(guess) @ V
        )  # we select the eigenstate with the best overlap
        k_star = np.argmax(overlap)
        return E[k_star], np.reshape(V[:, k_star], Heff.theta_shape)

    def update_RP(self, i, B):
        """Calculate RP environment right of site `i-1`.

        Uses RP right of `i` and the given, right-canonical `B` on site `i`."""
        j = (i - 1) % self.psi.L
        RP = self.RPs[i]  # vR* wR* vR
        # B has legs     vL i vR
        Bc = B.conj()  # vL* i* vR*
        W = self.H_mpo[i]  # wL wR i i*
        RP = np.tensordot(B, RP, axes=(2, 0))  # vL i [vR], [vR*] wR* vR
        RP = np.tensordot(
            RP, W, axes=([1, 2], [3, 1])
        )  # vL [i] [wR*] vR, wL [wR] i [i*]
        RP = np.tensordot(
            RP, Bc, axes=([1, 3], [2, 1])
        )  # vL [vR] wL [i], vL* [i*] [vR*]
        self.RPs[j] = RP  # vL wL vL* (== vR* wR* vR on site i-1)

    def update_LP(self, i, A):
        """Calculate LP environment left of site `i+1`.

        Uses the LP left of site `i` and the given, left-canonical `A` on site `i`."""
        j = (i + 1) % self.psi.L
        LP = self.LPs[i]  # vL wL vL*
        # A has legs    vL i vR
        Ac = A.conj()  # vL* i* vR*
        W = self.H_mpo[i]  # wL wR i i*
        LP = np.tensordot(LP, A, axes=(2, 0))  # vL wL* [vL*], [vL] i vR
        LP = np.tensordot(
            W, LP, axes=([0, 3], [1, 2])
        )  # [wL] wR i [i*], vL [wL*] [i] vR
        LP = np.tensordot(
            Ac, LP, axes=([0, 1], [2, 1])
        )  # [vL*] [i*] vR*, wR [i] [vL] vR
        self.LPs[j] = LP  # vR* wR vR (== vL wL* vL* on site i+1)


def dmrg_x_full_diag(
    model: RandomFieldHeisenbergChain,
    chi_max: int = 100,
    eps: float = 1e-12,
    tol: float = 1e-12,
    max_sweeps: int = 100,
):
    """Give all the energies from DMRG-X method in a list E"""

    states = init_all_states(model.L)
    E = np.zeros(len(states))

    for i, psi in enumerate(states):
        engine = SimpleDMRGXEngine(psi, model, chi_max=chi_max, eps=eps)

        E[i] = engine.run(max_sweeps=max_sweeps, tol=tol)

    return np.sort(E)
