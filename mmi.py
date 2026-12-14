"""MMI couplers: scalar eigenmode-expansion (EME) model and the integrated Grover coins (paper Secs. 3 and 4).

The EME model uses finite-difference Helmholtz modes of a wide box (no paraxial approximation);
the launch plane is the MMI edge and facet reflections are neglected.
"""
from functools import lru_cache

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize

from gmi import coin_fidelity, load_json

# ---------- design parameters (Table I) ----------
NC = 1.444                                   # cladding index
LAM0 = 1.55                                  # design wavelength, um
W_FOLD, L_FOLD, WACC_FOLD = 14.0, 238.0, 2.5  # folded 4x4 coin, um
W_PAIR, L_PAIR, WACC_PAIR = 7.0, 125.0, 2.0   # two-2x2 coin, um
RM = 0.995                                   # mirror amplitude per reflection

# phases arg(U)/pi of the paraxial 4x4 MMI of length 3 L_pi/4 (Eq. 13)
MMI_PHASE = np.array([[0, -3/4, 1/4, 0], [-3/4, 0, 0, 1/4], [1/4, 0, 0, -3/4], [0, 1/4, -3/4, 0]])


def ideal_mmi():
    return 0.5 * np.exp(1j * np.pi * MMI_PHASE)


def core_index(lam):
    """Slab effective index; group index about 1.9 at 1.55 um."""
    return 1.80 - 0.0645 * (lam - LAM0)


class MMI:
    """N x N multimode interference coupler; U(L) gives the access-port transfer matrix (Eq. 17)."""

    def __init__(self, lam=LAM0, W=W_FOLD, w_acc=2.0, pitch=None, half=60.0, dx=0.05, N=4, Wnom=None):
        self.lam = lam
        k0 = 2 * np.pi / lam
        NR = core_index(lam)
        x = np.arange(-half, half + dx / 2, dx)
        self.x, self.dx = x, dx
        n = np.where(np.abs(x) < W / 2, NR, NC)
        diag = -2 / dx ** 2 + k0 ** 2 * n ** 2
        off = np.ones(len(x) - 1) / dx ** 2
        lam_e, V = eigh_tridiagonal(-diag, -off)          # eigenvalues of -H
        ev = -lam_e
        keep = ev > 0                                     # propagating modes: beta^2 > 0
        self.beta = np.sqrt(ev[keep])
        self.phi = V[:, keep] / np.sqrt(dx)

        Wnom = Wnom if Wnom is not None else W
        pitch = pitch if pitch is not None else (Wnom + 0.5) / N   # access pitch fixed by the layout
        centres = (np.arange(N) - (N - 1) / 2) * pitch
        access = []
        for xj in centres:
            na = np.where(np.abs(x - xj) < w_acc / 2, NR, NC)
            d = -2 / dx ** 2 + k0 ** 2 * na ** 2
            _, v = eigh_tridiagonal(-d, -off, select="i", select_range=(0, 0))
            mode = v[:, 0]
            access.append(mode / np.sqrt(np.sum(mode ** 2) * dx))
        self.c = (np.array(access) @ self.phi) * dx       # overlaps <a_j|phi_m>, N x M

    def U(self, L):
        """Transfer matrices for one length or an array of lengths, shape (nL, N, N)."""
        L = np.atleast_1d(L)
        ph = np.exp(1j * np.outer(L, self.beta - self.beta[0]))
        return np.einsum("jm,lm,im->lji", self.c, ph, self.c)


def insertion_loss_db(U):
    """Single-pass excess loss of an MMI transfer matrix, averaged over inputs."""
    return -10 * np.log10(np.sum(np.abs(U) ** 2, axis=0).mean())


@lru_cache(maxsize=None)
def nominal_U4():
    return MMI(w_acc=WACC_FOLD).U(L_FOLD)[0]


@lru_cache(maxsize=None)
def nominal_U2():
    return MMI(W=W_PAIR, w_acc=WACC_PAIR, N=2, Wnom=W_PAIR).U(L_PAIR)[0]


# ---------- integrated coins ----------
def folded_coin(U, mirror_phases):
    """Folded layout: forward pass, mirror bank, return pass through the same 4x4 MMI (Sec. 3.3)."""
    return U.T @ np.diag(RM * np.exp(1j * np.asarray(mirror_phases))) @ U


def pair_coin(U, m1, m2, theta):
    """Two 2x2 MMIs U with loop mirrors m1, m2 and a bridge of phase theta."""
    S = np.zeros((8, 8), complex)
    S[np.ix_([0, 1], [4, 5])] = U
    S[np.ix_([4, 5], [0, 1])] = U.T
    S[np.ix_([6, 7], [2, 3])] = U
    S[np.ix_([2, 3], [6, 7])] = U.T
    See, Sei = S[:4, :4], S[:4, 4:]
    Sie, Sii = S[4:, :4], S[4:, 4:]
    Gm = np.zeros((4, 4), complex)
    Gm[0, 0] = m1
    Gm[3, 3] = m2
    Gm[1, 2] = np.exp(1j * theta)
    Gm[2, 1] = np.exp(1j * theta)
    return See + Sei @ Gm @ np.linalg.inv(np.eye(4) - Sii @ Gm) @ Sie


def build_fold(mirror_phases):
    return folded_coin(nominal_U4(), mirror_phases)


def build_pair(p):
    """Two-MMI coin from (mirror phase 1, mirror phase 2, bridge phase)."""
    return pair_coin(nominal_U2(), RM * np.exp(1j * p[0]), RM * np.exp(1j * p[1]), p[2])


def compensate(S, q):
    """Apply external port phases: Q S Q."""
    Q = np.diag(np.exp(1j * np.asarray(q)))
    return Q @ S @ Q


def best_port_phases(S, target, rng, restarts=6):
    """Fidelity maximised over the four external port phases: (F_c, phases)."""
    best = (0, None)
    for _ in range(restarts):
        r = minimize(lambda q: -coin_fidelity(compensate(S, q), target), rng.uniform(0, 2 * np.pi, 4), method="BFGS")
        if -r.fun > best[0]:
            best = (-r.fun, r.x)
    return best


def optimise_coin(builder, n_params, target, rng, restarts=25):
    """Optimise a coin's internal phases for fidelity: (F_c, parameters)."""
    best = (0, None)
    for _ in range(restarts):
        r = minimize(lambda p: -best_port_phases(builder(p), target, rng, 2)[0], rng.uniform(0, 2 * np.pi, n_params),
                     method="Nelder-Mead", options={"maxiter": 400})
        if -r.fun > best[0]:
            best = (-r.fun, r.x)
    return best


def folded_design_coin(lam=LAM0, W=W_FOLD, dL=0.0, U=None):
    """Phase-compensated folded coin with the nominal phases frozen (needs the design stage results)."""
    mt = load_json("matrices.json")
    if U is None:
        U = MMI(lam=lam, W=W, w_acc=WACC_FOLD, Wnom=W_FOLD).U(L_FOLD + dL)[0]
    Q = np.diag(np.exp(1j * np.array(mt["Q"])))
    return Q @ folded_coin(U, np.array(mt["fold_b"])) @ Q
