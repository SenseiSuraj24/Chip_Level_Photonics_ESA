"""Grover-Michelson interferometer: scattering model, Fisher information and arm-phase optimisation (paper Sec. 2).

Ports {1,2} of a 4x4 coin S are external; ports {3,4} end in mirrors M = -rho diag(e^{i phi1}, e^{i phi2}).
This module also holds the shared constants and the JSON helpers used by every stage.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

EPS = 1e-3      # detector floor (Eq. 9)
RHO = 0.99      # round-trip field amplitude of an arm
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "pub"


def save_json(name, data):
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / name, "w") as f:
        json.dump(data, f, indent=1)


def load_json(name):
    with open(RESULTS / name) as f:
        return json.load(f)


def grover(theta=0.0):
    """Grover coin G(theta) with bridge phase theta on the two cross blocks."""
    e = np.exp(1j * theta)
    return 0.5 * np.array([[-1, 1, e, e], [1, -1, e, e], [e, e, -1, 1], [e, e, 1, -1]])


# ---------- scattering and sensing ----------
def s_eff(S, p1, p2, rho=RHO):
    """First column of S_eff (Eq. 1): output amplitudes (r, t) for light entering port 1."""
    A = S[:2, :2]
    B = S[:2, 2:]
    C = S[2:, :2]
    D = S[2:, 2:]
    M = -rho * np.diag([np.exp(1j * p1), np.exp(1j * p2)])
    return (A + B @ M @ np.linalg.inv(np.eye(2) - D @ M) @ C)[:, 0]


def power_and_slope(S, p1, p2, rho=RHO, h=1e-6):
    """Port powers P_j and dP_j/dphi1 (central difference)."""
    a = s_eff(S, p1, p2, rho)
    d = (s_eff(S, p1 + h, p2, rho) - s_eff(S, p1 - h, p2, rho)) / (2 * h)
    return np.abs(a) ** 2, 2 * np.real(np.conj(a) * d)


def fisher_safe(S, p1, p2, rho=RHO, eps=EPS):
    """Regularised Fisher information F_safe (Eq. 9) and total detected power."""
    P, dP = power_and_slope(S, p1, p2, rho)
    return float(np.sum(dP ** 2 / (P + eps))), float(P.sum())


def best_arm(S, rho=RHO, eps=EPS, n=96, ncand=8):
    """Maximise F_safe over the full (phi1, phi2) torus.

    An n x n grid locates the cavity poles (small |det(I - S22 M)|); Nelder-Mead is started
    around the ncand best separated poles. Returns (F_safe, [phi1, phi2]).
    This is the largest value found by a numerical search, not a proven global maximum.
    """
    D = S[2:, 2:]
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    X, Y = np.meshgrid(x, x, indexing="ij")
    m1 = -rho * np.exp(1j * X)
    m2 = -rho * np.exp(1j * Y)
    det = np.abs(1 - D[0, 0] * m1 - D[1, 1] * m2 + (D[0, 0] * D[1, 1] - D[0, 1] * D[1, 0]) * m1 * m2)
    offsets = [(0, 0), (.05, 0), (-.05, 0), (0, .05), (0, -.05), (.1, .1), (-.1, -.1), (.02, -.02)]
    best, seen = (0.0, None), []
    for k in np.argsort(det, axis=None):
        i, j = np.unravel_index(k, det.shape)
        p = (x[i], x[j])
        if any(abs(np.angle(np.exp(1j * (p[0] - q[0])))) < 0.15
               and abs(np.angle(np.exp(1j * (p[1] - q[1])))) < 0.15 for q in seen):
            continue
        seen.append(p)
        if len(seen) > ncand:
            break
        for off in offsets:
            r = minimize(lambda z: -fisher_safe(S, z[0], z[1], rho, eps)[0], [p[0] + off[0], p[1] + off[1]],
                         method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 600})
            if -r.fun > best[0]:
                best = (-r.fun, r.x)
    return best


# ---------- coin figures of merit (Eq. 18) ----------
def coin_fidelity(S, target):
    """Loss-independent normalised fidelity F_c of coin S against a unitary target."""
    return float(abs(np.trace(target.conj().T @ S)) ** 2 / 16 / (np.trace(S.conj().T @ S).real / 4))


def coin_loss_db(S):
    """Complete coin loss L_c in dB."""
    return float(-10 * np.log10(np.trace(S.conj().T @ S).real / 4))


# ---------- closed forms of the ideal lossless GMI ----------
def r_eff(phi2):
    """Effective Gires-Tournois reflectivity (Eq. 3)."""
    return 1 / np.sqrt(5 - 4 * np.cos(phi2))


def fisher_extremes(phi2):
    """F_max and the period average <F> (Eqs. 5 and 7)."""
    r = r_eff(phi2)
    return ((1 + r) / (1 - r)) ** 2, 1 + 1 / (2 * (1 - np.cos(phi2)))


# ---------- reference interferometer (Sec. 5.6) ----------
def michelson_gt_best(a, eps=EPS):
    """Michelson with a lossy Gires-Tournois etalon in one arm: (best F_safe, r1, detected power)."""
    best = (0,)
    x = np.linspace(-0.6, 0.6, 1201)
    for r1 in np.linspace(0.5, 0.999, 100):
        g = (-r1 + a * np.exp(1j * x)) / (1 - r1 * a * np.exp(1j * x))
        for psi in np.linspace(0, 2 * np.pi, 121):
            ref = np.exp(1j * psi)
            R = np.abs((g + ref) / 2) ** 2
            T = np.abs((g - ref) / 2) ** 2
            F = np.gradient(R, x) ** 2 / (R + eps) + np.gradient(T, x) ** 2 / (T + eps)
            i = np.argmax(F)
            if F[i] > best[0]:
                best = (F[i], r1, R[i] + T[i])
    return best
