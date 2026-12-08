import itertools

import numpy as np

from mps import SimpleMPS


# Simple state giving the highest NRJ state of H_simple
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


# Give all the possible states :
def init_all_states(L:int, d=2, bc='finite'):

    states = []
    for numbers in itertools.product([0, 1], repeat=L):

        S = np.ones([1], dtype=float)
        Bs = []
        for i in numbers:
            B = np.zeros([1, d, 1], dtype=float)
            if i == 0 :
                B[0, 0, 0] = 1.
            else:
                B[0, -1, 0] = 1.
            Bs.append(B)
        Ss = [S.copy() for i in range(L)]
        state = SimpleMPS(Bs, Ss, bc=bc)
        states.append(state)
    return states
