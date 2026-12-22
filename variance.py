
from mps import RandomFieldHeisenbergChain, init_Neel_MPS, init_FM_MPS
from simple_dmrg import SimpleDMRGEngine
from dmrg_x import SimpleDMRGXEngine
import numpy as np
from ed import build_heisenberg_obc

import numpy as np
import tenpy.linalg.np_conserved as npc
from tenpy.networks.site import Site
from tenpy.networks.mps import MPS
from tenpy.networks.mpo import MPO

def compute_variance(model):
    dtype = model.psi[0].dtype
    psi_tp = MPS.from_Bflat(model.sites, model.psi, bc='finite', dtype=dtype)

    # Ensure |psi> is normalized so the variance formula holds without extra norm factors
    psi_tp.canonical_form()

    apply_opts = {
        'compression_method': 'SVD',
        'trunc_params': {'chi_max': 100, 'svd_min': 1e-12},
    }

    # Apply H to |psi> -> |H_psi> = H |psi>
    H_psi = psi_tp.copy()
    model.H_mpo_tp.apply(H_psi, apply_opts)

    # <psi | H | psi> and <psi | H^\dagger H | psi> = <H_psi | H_psi>
    exp_H = psi_tp.overlap(H_psi)
    exp_HdagH = H_psi.overlap(H_psi)

    variance = np.real(exp_HdagH - np.abs(exp_H) ** 2)
    return variance
