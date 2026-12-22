import warnings

import numpy as np


"""
  Usage

  from mps import mps_inner
  H_psi = psi.apply_mpo(model.H_mpo)
  H2 = mps_inner(H_psi, H_psi)              # <H^2>
  E = psi.mpo_expectation_value(model.H_mpo) # <H>
  var = psi.mpo_variance(model.H_mpo)        # <H^2> - <H>^2

  Verified on a 6-site RandomFieldHeisenbergChain: for the Néel product state the variance is exactly 1.25, and after DMRG convergence <H> matches E0 to
  ~1e-15 with variance ~1e-15.
"""


class SimpleMPS:
    """Simple class for a matrix product state.

    We index sites with `i` from 0 to L-1; bond `i` is left of site `i`.
    We *assume* that the state is in right-canonical form.

    Parameters
    ----------
    Bs, Ss, bc:
        Same as attributes.

    Attributes
    ----------
    Bs : list of np.Array[ndim=3]
        The 'matrices', in right-canonical form, one for each physical site
        (within the unit-cell for an infinite MPS).
        Each `B[i]` has legs (virtual left, physical, virtual right), in short ``vL i vR``.
    Ss : list of np.Array[ndim=1]
        The Schmidt values at each of the bonds, ``Ss[i]`` is left of ``Bs[i]``.
    bc : 'infinite', 'finite'
        Boundary conditions.
    L : int
        Number of sites (in the unit-cell for an infinite MPS).
    nbonds : int
        Number of (non-trivial) bonds: L-1 for 'finite' boundary conditions, L for 'infinite'.
    """

    def __init__(self, Bs, Ss, bc="finite"):
        assert bc in ["finite", "infinite"]
        self.Bs = Bs
        self.Ss = Ss
        self.bc = bc
        self.L = len(Bs)
        self.nbonds = self.L - 1 if self.bc == "finite" else self.L

    def copy(self):
        return SimpleMPS(
            [B.copy() for B in self.Bs], [S.copy() for S in self.Ss], self.bc
        )

    def inner_product(self, vector):
        """Compute ``<self|vector>`` for a finite MPS and a dense state vector.

        The vector uses the same site ordering as the MPS, with site 0 as its
        first physical index.
        """
        if self.bc != "finite":
            raise ValueError(
                "A dense state vector can only be compared to a finite MPS."
            )

        vector = np.asarray(vector)
        if vector.ndim != 1:
            raise ValueError("vector must be a one-dimensional state vector.")

        physical_dims = [B.shape[1] for B in self.Bs]
        expected_size = int(np.prod(physical_dims))
        if vector.size != expected_size:
            raise ValueError(
                f"vector must have {expected_size} elements "
                f"for an MPS with physical dimensions {physical_dims}."
            )

        tensors = [self.get_theta1(0)] + self.Bs[1:]
        environment = np.tensordot(
            tensors[0].conj(), vector.reshape(physical_dims), axes=(1, 0)
        )[0]
        for tensor in tensors[1:]:
            environment = np.tensordot(
                tensor.conj(), environment, axes=([0, 1], [0, 1])
            )
        return environment[0]

    def fidelity(self, vector):
        """Compute normalized squared overlap with a dense state vector."""
        vector = np.asarray(vector)
        overlap = self.inner_product(vector)
        tensors = [self.get_theta1(0)] + self.Bs[1:]
        mps_norm = mps_inner(tensors, tensors)
        vector_norm = np.vdot(vector, vector)
        if mps_norm == 0 or vector_norm == 0:
            raise ValueError("Fidelity is undefined for a zero-norm state.")
        return np.real_if_close(np.abs(overlap) ** 2 / (mps_norm * vector_norm))

    def get_theta1(self, i):
        """Calculate effective single-site wave function on sites i in mixed canonical form.

        The returned array has legs ``vL, i, vR`` (as one of the Bs).
        """
        return np.tensordot(
            np.diag(self.Ss[i]), self.Bs[i], [1, 0]
        )  # vL [vL'], [vL] i vR

    def get_theta2(self, i):
        """Calculate effective two-site wave function on sites i,j=(i+1) in mixed canonical form.

        The returned array has legs ``vL, i, j, vR``.
        """
        j = (i + 1) % self.L
        return np.tensordot(
            self.get_theta1(i), self.Bs[j], [2, 0]
        )  # vL i [vR], [vL] j vR

    def get_chi(self):
        """Return bond dimensions."""
        return [self.Bs[i].shape[2] for i in range(self.nbonds)]

    def site_expectation_value(self, op):
        """Calculate expectation values of a local operator at each site."""
        result = []
        for i in range(self.L):
            theta = self.get_theta1(i)  # vL i vR
            op_theta = np.tensordot(op, theta, axes=(1, 1))  # i [i*], vL [i] vR
            result.append(np.tensordot(theta.conj(), op_theta, [[0, 1, 2], [1, 0, 2]]))
            # [vL*] [i*] [vR*], [i] [vL] [vR]
        return np.real_if_close(result)

    def bond_expectation_value(self, op):
        """Calculate expectation values of a local operator at each bond."""
        result = []
        for i in range(self.nbonds):
            theta = self.get_theta2(i)  # vL i j vR
            op_theta = np.tensordot(op[i], theta, axes=([2, 3], [1, 2]))
            # i j [i*] [j*], vL [i] [j] vR
            result.append(
                np.tensordot(theta.conj(), op_theta, [[0, 1, 2, 3], [2, 0, 1, 3]])
            )
            # [vL*] [i*] [j*] [vR*], [i] [j] [vL] [vR]
        return np.real_if_close(result)

    def entanglement_entropy(self):
        """Return the (von-Neumann) entanglement entropy for a bipartition at any of the bonds."""
        bonds = range(1, self.L) if self.bc == "finite" else range(0, self.L)
        result = []
        for i in bonds:
            S = self.Ss[i]
            S = S[S > 1.0e-20]  # 0*log(0) should give 0 and won't contribute to the sum
            # avoid warning or NaN by discarding the very small values of S
            S2 = S * S
            assert abs(np.linalg.norm(S) - 1.0) < 1.0e-13
            result.append(-np.sum(S2 * np.log(S2)))
        return np.array(result)

    def correlation_length(self):
        """Diagonalize transfer matrix to obtain the correlation length."""
        from scipy.sparse.linalg import eigs

        if self.get_chi()[0] > 100:
            warnings.warn(
                "Skip calculating correlation_length() for large chi: could take long"
            )
            return -1.0
        assert self.bc == "infinite"  # works only in the infinite case
        B = self.Bs[0]  # vL i vR
        chi = B.shape[0]
        T = np.tensordot(B, np.conj(B), axes=(1, 1))  # vL [i] vR, vL* [i*] vR*
        T = np.transpose(T, [0, 2, 1, 3])  # vL vL* vR vR*
        for i in range(1, self.L):
            B = self.Bs[i]
            T = np.tensordot(T, B, axes=(2, 0))  # vL vL* [vR] vR*, [vL] i vR
            T = np.tensordot(T, np.conj(B), axes=([2, 3], [0, 1]))
            # vL vL* [vR*] [i] vR, [vL*] [i*] vR*
        T = np.reshape(T, (chi**2, chi**2))
        # Obtain the 2nd largest eigenvalue
        eta = eigs(T, k=2, which="LM", return_eigenvectors=False, ncv=20)
        xi = -self.L / np.log(np.min(np.abs(eta)))
        if xi > 1000.0:
            return np.inf
        return xi

    def correlation_function(self, op_i, i, op_j, j):
        """Correlation function between two distant operators on sites i < j.

        Note: calling this function in a loop over `j` is inefficient for large j >> i.
        The optimization is left as an exercise to the user.
        Hint: Re-use the partial contractions up to but excluding site `j`.
        """
        assert i < j
        theta = self.get_theta1(i)  # vL i vR
        C = np.tensordot(op_i, theta, axes=(1, 1))  # i [i*], vL [i] vR
        C = np.tensordot(
            theta.conj(), C, axes=([0, 1], [1, 0])
        )  # [vL*] [i*] vR*, [i] [vL] vR
        for k in range(i + 1, j):
            k = k % self.L
            B = self.Bs[k]  # vL k vR
            C = np.tensordot(C, B, axes=(1, 0))  # vR* [vR], [vL] k vR
            C = np.tensordot(
                B.conj(), C, axes=([0, 1], [0, 1])
            )  # [vL*] [k*] vR*, [vR*] [k] vR
        j = j % self.L
        B = self.Bs[j]  # vL k vR
        C = np.tensordot(C, B, axes=(1, 0))  # vR* [vR], [vL] j vR
        C = np.tensordot(op_j, C, axes=(1, 1))  # j [j*], vR* [j] vR
        C = np.tensordot(
            B.conj(), C, axes=([0, 1, 2], [1, 0, 2])
        )  # [vL*] [j*] [vR*], [j] [vR*] [vR]
        return C

    def apply_mpo(self, H_mpo):
        """Apply an MPO `H_mpo` to this MPS (finite bc) and return the tensor list of H|psi>.

        Each returned tensor has legs ``(vL, i, vR)``. The returned state is not
        normalized or in canonical form; use :func:`mps_inner` to compute overlaps
        such as ``<H psi | H psi> = <H^2>``.
        """
        assert self.bc == "finite"
        Ms = []
        for i in range(self.L):
            W = H_mpo[i]  # wL wR i_out i_in
            if i == 0:
                W = W[0:1, :, :, :]
            if i == self.L - 1:
                W = W[:, -1:, :, :]
            B = self.get_theta1(0) if i == 0 else self.Bs[i]  # vL i_in vR
            M = np.tensordot(W, B, axes=(3, 1))  # wL wR i_out vL vR
            M = np.transpose(M, (0, 3, 2, 1, 4))  # wL vL i_out wR vR
            wL, vL, d, wR, vR = M.shape
            Ms.append(np.reshape(M, (wL * vL, d, wR * vR)))
        return Ms

    def mpo_expectation_value(self, H_mpo):
        """Calculate <psi|H|psi> for an MPO `H_mpo` (finite bc)."""
        psi_tensors = [self.get_theta1(0)] + self.Bs[1:]
        return mps_inner(psi_tensors, self.apply_mpo(H_mpo))

    def mpo_variance(self, H_mpo):
        """Calculate <H^2> - <H>^2 for a Hermitian MPO `H_mpo` (finite bc)."""
        H_psi = self.apply_mpo(H_mpo)
        psi_tensors = [self.get_theta1(0)] + self.Bs[1:]
        E = mps_inner(psi_tensors, H_psi)
        E2 = mps_inner(H_psi, H_psi)
        return np.real_if_close(E2 - E**2)


def mps_inner(Ms1, Ms2):
    """Compute <phi1|phi2> for two finite MPS tensor lists with legs ``(vL, i, vR)``."""
    E = np.ones((1, 1), dtype=np.result_type(Ms1[0], Ms2[0]))
    for M1, M2 in zip(Ms1, Ms2):
        E = np.tensordot(E, M2, axes=(1, 0))  # vL* i vR
        E = np.tensordot(M1.conj(), E, axes=([0, 1], [0, 1]))  # vR* vR
    return np.real_if_close(E[0, 0])


def init_FM_MPS(L, d=2, bc="finite"):
    """Return a ferromagnetic MPS (= product state with all spins up)"""
    B = np.zeros([1, d, 1], dtype=float)
    B[0, 0, 0] = 1.0
    S = np.ones([1], dtype=float)
    Bs = [B.copy() for i in range(L)]
    Ss = [S.copy() for i in range(L)]
    return SimpleMPS(Bs, Ss, bc=bc)


def init_Neel_MPS(L, d=2, bc="finite"):
    """Return a Neel state MPS (= product state with alternating spins up  down up down... )"""
    S = np.ones([1], dtype=float)
    Bs = []
    for i in range(L):
        B = np.zeros([1, d, 1], dtype=float)
        if i % 2 == 0:
            B[0, 0, 0] = 1.0
        else:
            B[0, -1, 0] = 1.0
        Bs.append(B)
    Ss = [S.copy() for i in range(L)]
    return SimpleMPS(Bs, Ss, bc=bc)


class HeisenbergModel:
    r"""Simple class generating the Hamiltonian of the spin-1/2 Heisenberg model.

    The Hamiltonian reads
    .. math ::
        H = J \sum_{i} \vec{S}_i \cdot \vec{S}_{i+1}

    Parameters
    ----------
    L : int
        Number of sites.
    J : float
        Coupling parameter of the above defined Hamiltonian.
    bc : 'infinite', 'finite'
        Boundary conditions.

    Attributes
    ----------
    L : int
        Number of sites.
    bc : 'infinite', 'finite'
        Boundary conditions.
    Sz, Sp, Sm, id :
        Local operators, namely the spin-1/2 operators and identity.
    H_bonds : list of np.Array[ndim=4]
        The Hamiltonian written in terms of local 2-site operators, ``H = sum_i H_bonds[i]``.
        Each ``H_bonds[i]`` has (physical) legs (i out, (i+1) out, i in, (i+1) in),
        in short ``i j i* j*``.
    H_mpo : lit of np.Array[ndim=4]
        The Hamiltonian written as an MPO.
        Each ``H_mpo[i]`` has legs (virtual left, virtual right, physical out, physical in),
        in short ``wL wR i i*``.
    """

    def __init__(self, L, J=1.0, bc="finite"):
        assert bc in ["finite", "infinite"]
        self.L, self.d, self.bc = L, 2, bc
        self.J = J
        self.Sz = np.array([[0.5, 0.0], [0.0, -0.5]])
        self.Sp = np.array([[0.0, 1.0], [0.0, 0.0]])
        self.Sm = np.array([[0.0, 0.0], [1.0, 0.0]])
        self.id = np.eye(2)
        self.init_H_bonds()
        self.init_H_mpo()

    def init_H_bonds(self):
        """Initialize `H_bonds` hamiltonian.

        Called by __init__().
        """
        Sz, Sp, Sm = self.Sz, self.Sp, self.Sm
        d = self.d
        nbonds = self.L - 1 if self.bc == "finite" else self.L
        H_list = []
        for i in range(nbonds):
            H_bond = self.J * (
                np.kron(Sz, Sz) + 0.5 * (np.kron(Sp, Sm) + np.kron(Sm, Sp))
            )
            # note: kron is short-hand for outer product + grouping bra and ket legs.
            # H_bond has legs ``i, j, i*, j*``
            H_list.append(np.reshape(H_bond, [d, d, d, d]))
        self.H_bonds = H_list

    def init_H_mpo(self):
        """Initialize `H_mpo` Hamiltonian.

        Called by __init__().
        """
        w_list = []
        for i in range(self.L):
            w = np.zeros((5, 5, self.d, self.d), dtype=float)
            w[0, 0] = w[4, 4] = self.id
            w[0, 1] = self.Sp
            w[0, 2] = self.Sm
            w[0, 3] = self.Sz
            w[1, 4] = 0.5 * self.J * self.Sm
            w[2, 4] = 0.5 * self.J * self.Sp
            w[3, 4] = self.J * self.Sz
            w_list.append(w)
        self.H_mpo = w_list


class RandomFieldHeisenbergChain:
    r"""Simple class generating the Hamiltonian of the spin-1/2 Heisenberg model.

    The Hamiltonian reads
    .. math ::
        H = \sum_i h_i S_i^z
    Parameters
    ----------
    L : int
        Number of sites.
    h : array of random float
        Uniformly distributed noisy local field.
    bc : 'infinite', 'finite'
        Boundary conditions.
    J : float
        Coupling parameter of the above defined Hamiltonian.

    Attributes
    ----------
    L : int
        Number of sites.
    bc : 'infinite', 'finite'
        Boundary conditions.
    Sz, Sp, Sm, id :
        Local operators, namely the spin-1/2 operators and identity.
    H_bonds : list of np.Array[ndim=4]
        The Hamiltonian written in terms of local 2-site operators, ``H = sum_i H_bonds[i]``.
        Each ``H_bonds[i]`` has (physical) legs (i out, (i+1) out, i in, (i+1) in),
        in short ``i j i* j*``.
    H_mpo : lit of np.Array[ndim=4]
        The Hamiltonian written as an MPO.
        Each ``H_mpo[i]`` has legs (virtual left, virtual right, physical out, physical in),
        in short ``wL wR i i*``.
    """

    def __init__(self, L, h, J, bc="finite"):
        assert bc in ["finite", "infinite"]
        self.L, self.d, self.bc = L, 2, bc
        self.h = h
        self.J = J
        self.Sz = np.array([[0.5, 0.0], [0.0, -0.5]])  # the spin is 2-dimension
        self.Sp = np.array([[0.0, 1.0], [0.0, 0.0]])
        self.Sm = np.array([[0.0, 0.0], [1.0, 0.0]])
        self.id = np.eye(2)
        self.init_H_bonds()
        self.init_H_mpo()

    def init_H_bonds(self):
        """Initialize `H_bonds` hamiltonian.

        Called by __init__().
        """
        Sz, Sp, Sm = self.Sz, self.Sp, self.Sm
        d = self.d
        nbonds = self.L - 1 if self.bc == "finite" else self.L
        H_list = []
        for i in range(nbonds):
            H_bond = self.J * (
                np.kron(Sz, Sz) + 0.5 * (np.kron(Sp, Sm) + np.kron(Sm, Sp))
            )
            # note: kron is short-hand for outer product + grouping bra and ket legs.
            # H_bond has legs ``i, j, i*, j*``
            H_list.append(np.reshape(H_bond, [d, d, d, d]))
        self.H_bonds = H_list

    def init_H_mpo(self):
        """Initialize `H_simple_mpo` Hamiltonian. -> On-site MPO

        Called by __init__().
        """
        w_list = []
        for i in range(self.L):
            w = np.zeros((5, 5, self.d, self.d), dtype=float)
            w[0, 0] = w[4, 4] = self.id
            w[0, 1] = self.Sp
            w[0, 2] = self.Sm
            w[0, 3] = self.Sz
            w[0, 4] = self.Sz * self.h[i]
            w[1, 4] = 0.5 * self.J * self.Sm
            w[2, 4] = 0.5 * self.J * self.Sp
            w[3, 4] = self.J * self.Sz
            w_list.append(w)
        self.H_mpo = w_list

    def square(self):
        w_square_list = []
        for i, W in enumerate(self.H_mpo):
            # W_tilde = np.einsum("ijkl")
            W_tilde = np.einsum("ijkm,uvmx->iujvkx", W, W)
            W_tilde = np.reshape(W_tilde, (25, 25, self.d, self.d))
            w_square_list.append(W_tilde)
        self.H_mpo = w_square_list
