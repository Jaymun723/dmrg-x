import numpy as np

from mps import SimpleMPS


def init_Neel_MPS_Hsimple(L:int, h: np.ndarray, d=2, bc='finite'):
    """Return a Neel state MPS (= product state with alternating spins up  down up down... )"""
    S = np.ones([1], dtype=float)
    Bs = []
    for i in range(L):
        B = np.zeros([1, d, 1], dtype=float)
        if h[i] >= 0 :
            B[0, 0, 0] = 1.
        else:
            B[0, -1, 0] = 1.
        Bs.append(B)
    Ss = [S.copy() for i in range(L)]
    return SimpleMPS(Bs, Ss, bc=bc)