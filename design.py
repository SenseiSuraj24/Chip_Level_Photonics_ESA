"""Coin design stage: obstruction proof check, MMI design studies, physical coins (paper Secs. 3, 5.2-5.5)."""
import numpy as np
from scipy.optimize import minimize

from gmi import best_arm, coin_fidelity, coin_loss_db, fisher_safe, grover, save_json
from mmi import (MMI, L_FOLD, L_PAIR, W_FOLD, W_PAIR, WACC_FOLD, WACC_PAIR,
                 best_port_phases, build_fold, build_pair, compensate, ideal_mmi, insertion_loss_db,
                 nominal_U4, optimise_coin, pair_coin)

G0 = grover(0.0)
TOL_WAVELENGTHS = [1.48, 1.50, 1.52, 1.55, 1.58, 1.60, 1.62]
TOL_WIDTHS = [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3]
TOL_LENGTHS = [-10, -5, -2, 0, 2, 5, 10]


# ---------- Propositions 4 and 5 ----------
def cross_ratios(M):
    out = set()
    for i in range(4):
        for k in range(4):
            for j in range(4):
                for l in range(4):
                    if i != k and j != l:
                        c = M[i, j] * M[k, l] / (M[i, l] * M[k, j])
                        out.add((round(c.real, 6) + 0.0, round(c.imag, 6) + 0.0))
    return sorted(out)


def obstruction_check():
    U = ideal_mmi()
    print("cross-ratios G  :", cross_ratios(G0))
    print("cross-ratios MMI:", cross_ratios(U))
    rng = np.random.default_rng(0)
    best = 0
    for _ in range(400):
        r = minimize(lambda p: -coin_fidelity(np.diag(np.exp(1j * p[:4])) @ U @ np.diag(np.exp(1j * p[4:])), G0),
                     rng.uniform(0, 2 * np.pi, 8), method="BFGS")
        best = max(best, -r.fun)
    print("best single-pass F_c (400 restarts): %.6f  cos^2(pi/8)=%.6f" % (best, np.cos(np.pi / 8) ** 2))
    R = np.diag([-1, 1, 1, 1])
    D = np.diag([1, np.exp(1j * 5 * np.pi / 4), np.exp(1j * np.pi / 4), 1])
    S = D @ U.T @ R @ U @ D
    print("folded: max|S-(-iG)|=%.2e  F_c=%.6f" % (np.abs(S + 1j * G0).max(), coin_fidelity(S, G0)))
    save_json("obstruction_check.json", dict(best_single_pass=best, fold_err=float(np.abs(S + 1j * G0).max())))


# ---------- folded 4x4 design study: access width, length, tolerances ----------
def _fold_8phase(U, p):
    P = np.diag(np.exp(1j * p[:4]))
    R = np.diag(np.exp(1j * p[4:]))
    return P @ U.T @ R @ U @ P


def _best_fold(U, rng, restarts=15, x0=None):
    best = (0, None)
    starts = [rng.uniform(0, 2 * np.pi, 8) for _ in range(restarts)] + ([x0] if x0 is not None else [])
    for s in starts:
        r = minimize(lambda p: -coin_fidelity(_fold_8phase(U, p), G0), s, method="BFGS")
        if -r.fun > best[0]:
            best = (-r.fun, r.x)
    return best


def folded_mmi_study():
    rng = np.random.default_rng(11)
    out = {}
    print("access-width scan (W=14 um, lambda=1.55 um)")
    for w_acc in [1.5, 2.0, 2.5, 3.0]:
        Ls = np.arange(225, 252, 0.5)
        U = MMI(w_acc=w_acc).U(Ls)
        scores = [(_best_fold(U[k], rng, 4)[0], k) for k in range(len(Ls))]
        _, k = max(scores)
        F, p = _best_fold(U[k], rng, 25)
        L, EL, P = Ls[k], insertion_loss_db(U[k]), np.abs(U[k]) ** 2
        print("w_acc=%.1f: L=%.1f um folded fidelity %.5f  single-pass EL %.3f dB  power %.3f..%.3f"
              % (w_acc, L, F, EL, P.min(), P.max()), flush=True)
        out[f"w{w_acc}"] = dict(L=float(L), F=float(F), EL=float(EL))
        if w_acc == WACC_FOLD:
            L0, F0, p0 = L, F, p
    if L0 != L_FOLD:
        print("WARNING: optimised length %.1f differs from L_FOLD=%.1f" % (L0, L_FOLD))

    def evaluate(lam=1.55, W=W_FOLD, dL=0.0):
        U = MMI(lam=lam, W=W, w_acc=WACC_FOLD, Wnom=W_FOLD).U(L0 + dL)[0]
        frozen = coin_fidelity(_fold_8phase(U, p0), G0)
        retuned = _best_fold(U, rng, 6, p0)[0]
        return frozen, retuned, insertion_loss_db(U)

    print("tolerances at w_acc=%.1f, L=%.1f (F_c frozen / retuned)" % (WACC_FOLD, L0))
    out["tol"] = _tolerance_table(evaluate, W_FOLD)
    out["design4x4"] = dict(w_acc=WACC_FOLD, L=float(L0), F=float(F0), p=[float(v) for v in p0])
    save_json("mmi4_results.json", out)


def _tolerance_table(evaluate, W0):
    sweeps = [("lam", TOL_WAVELENGTHS, lambda v: evaluate(lam=v)),
              ("dW", TOL_WIDTHS, lambda v: evaluate(W=W0 + v)),
              ("dL", TOL_LENGTHS, lambda v: evaluate(dL=v))]
    tol = {}
    for name, values, fn in sweeps:
        for v in values:
            r = fn(v)
            tol[f"{name}{v:g}"] = r
            print(" %s %g: frozen %.4f retuned %.4f EL %.2f dB" % (name, v, *r), flush=True)
    return tol


# ---------- two-2x2 design study ----------
def _pair_fidelity(U, x, target, rng, restarts=3):
    """Fidelity of the two-MMI coin, maximised over external port phases."""
    S = pair_coin(U, np.exp(1j * x[0]), np.exp(1j * x[1]), x[2])
    return max(-minimize(lambda q: -coin_fidelity(compensate(S, q), target), rng.uniform(0, 2 * np.pi, 4),
                         method="BFGS").fun for _ in range(restarts))


def _opt_pair(U, target, rng, starts):
    best = (0, None)
    for x0 in starts:
        r = minimize(lambda x: -_pair_fidelity(U, x, target, rng), x0, method="Nelder-Mead",
                     options={"xatol": 1e-5, "fatol": 1e-9, "maxiter": 500})
        if -r.fun > best[0]:
            best = (-r.fun, r.x)
    return best


def pair_mmi_study():
    rng = np.random.default_rng(21)
    target = grover(np.pi / 4)

    def coupler(lam=1.55, W=W_PAIR):
        return MMI(lam=lam, W=W, w_acc=WACC_PAIR, N=2, Wnom=W_PAIR)

    Ls = np.arange(100, 175, 1.0)
    U = coupler().U(Ls)
    P = np.abs(U) ** 2       # pick L by power uniformity (2x2: |U|^2 -> 0.5)
    unif = np.abs(P - 0.5 * P.sum(axis=(1, 2), keepdims=True) / 2).max(axis=(1, 2)) / P.sum(axis=(1, 2)) * 2
    cap = P.sum(axis=1).mean(axis=1)
    idx = [k for k in range(2, len(Ls) - 2) if unif[k] == unif[k-2:k+3].min() and unif[k] < 0.1]
    print("2x2 uniform lengths:", [(float(Ls[k]), round(float(unif[k]), 3), round(float(-10 * np.log10(cap[k])), 3))
                                   for k in idx])
    best = None
    for k in idx:
        f, x = _opt_pair(U[k], target, rng, [rng.uniform(0, 2 * np.pi, 3) for _ in range(6)])
        print(" L=%.0f coin fidelity to G(pi/4): %.5f" % (Ls[k], f), flush=True)
        if best is None or f > best[0]:
            best = (f, x, Ls[k])
    f0, x0, L0 = best
    print("design L=%.0f um fidelity %.5f" % (L0, f0))
    if L0 != L_PAIR:
        print("WARNING: optimised length %.1f differs from L_PAIR=%.1f" % (L0, L_PAIR))

    def evaluate(lam=1.55, W=W_PAIR, dL=0):
        Uk = coupler(lam, W).U(L0 + dL)[0]
        frozen = _pair_fidelity(Uk, x0, target, rng)
        retuned = _opt_pair(Uk, target, rng, [x0, x0 + 0.2, x0 - 0.2])[0]
        return frozen, retuned, insertion_loss_db(Uk)

    tol = _tolerance_table(evaluate, W_PAIR)
    save_json("pair_results.json", dict(L=float(L0), F=float(f0), x=[float(v) for v in x0], tol=tol))


# ---------- physical coins: matrices and sensing (Table II) ----------
def physical_coins():
    rng = np.random.default_rng(3)       # one stream: folded coin first, then the pair coin
    res = {"ideal_G0": best_arm(grover(0.0))[0], "ideal_Gp4": best_arm(grover(np.pi / 4))[0]}
    print("ideal lossless coin: G(0) %.1f   G(pi/4) %.1f" % (res["ideal_G0"], res["ideal_Gp4"]), flush=True)

    cases = [("folded 4x4 -> G(0)", build_fold, 4, grover(0.0), "fold"),
             ("2x2 pair -> G(pi/4)", build_pair, 3, grover(np.pi / 4), "pair")]
    for label, builder, n_params, target, key in cases:
        _, params = optimise_coin(builder, n_params, target, rng)
        S = builder(params)
        Fc_Q, Q = best_port_phases(S, target, rng, 10)
        SQ = compensate(S, Q)
        F_raw, x_raw = best_arm(S)
        F_Q, _ = best_arm(SQ)
        Pdet = fisher_safe(S, *x_raw)[1]
        res[key] = dict(Fc_raw=coin_fidelity(S, target), Fc_Q=Fc_Q, loss=coin_loss_db(S),
                        F_raw=F_raw, F_Q=F_Q, Pdet=Pdet)
        print("%-22s Fc(raw)=%.4f Fc(afterQ)=%.4f loss %.2f dB | Fsafe(S)=%.1f Fsafe(QSQ)=%.1f Pdet=%.3f"
              % (label, res[key]["Fc_raw"], Fc_Q, res[key]["loss"], F_raw, F_Q, Pdet), flush=True)
        if key == "fold":
            _export_matrices(S, SQ, params, Q, Fc_Q)
    save_json("metrology_v2.json", res)


def _export_matrices(S, SQ, fold_b, Q, Fc_Q):
    U = nominal_U4()
    R = SQ / (-1j)
    Sid = ideal_mmi().T @ np.diag([-1, 1, 1, 1]) @ ideal_mmi()
    D = np.diag([1, np.exp(1j * 5 * np.pi / 4), np.exp(1j * np.pi / 4), 1])
    print("ideal fold - (-iG) max abs: %.2e" % np.abs(D @ Sid @ D - (-1j) * G0).max())
    save_json("matrices.json", dict(
        U_abs=np.abs(U).tolist(), U_phase_pi=((np.angle(U) - np.angle(U[0, 0])) / np.pi).tolist(),
        SQ_over_mi_real=R.real.tolist(), SQ_over_mi_imag=R.imag.tolist(),
        Fc_raw=coin_fidelity(S, G0), Fc_Q=Fc_Q, fold_b=list(map(float, fold_b)), Q=list(map(float, Q))))


# ---------- bridge-phase re-optimisation of the two-MMI coin (Fig. 6b) ----------
def bridge_phase_reoptimisation():
    out = {}
    for th in [0.0, 0.2, 0.4, np.pi / 8, 0.6, np.pi / 4]:
        rng = np.random.default_rng(3)
        target = grover(th)
        _, params = optimise_coin(build_pair, 3, target, rng, restarts=8)
        S = build_pair(params)
        Fc, _ = best_port_phases(S, target, rng, 6)
        out[f"{th:.3f}"] = dict(Fc=Fc, loss_dB=coin_loss_db(S), Fsafe=best_arm(S)[0])
        print(f"{th:.3f}", out[f"{th:.3f}"], flush=True)
        save_json("theta_reopt.json", out)


def run():
    obstruction_check()
    folded_mmi_study()
    pair_mmi_study()
    physical_coins()
    bridge_phase_reoptimisation()


if __name__ == "__main__":
    run()
