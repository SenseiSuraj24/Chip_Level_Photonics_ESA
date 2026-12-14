"""Numerical checks and tolerance sweeps, followed by a comparison with the values quoted in the paper.

Needs the results of the design and analysis stages.
"""
import numpy as np
from scipy.optimize import brentq

from gmi import (best_arm, coin_fidelity, coin_loss_db, fisher_extremes, fisher_safe, grover, load_json,
                 michelson_gt_best, r_eff, save_json, RESULTS)
from mmi import (L_FOLD, MMI, WACC_FOLD, best_port_phases, compensate, folded_coin, folded_design_coin,
                 nominal_U2, nominal_U4)

G0 = grover(0.0)


def convergence_and_identities():
    """Grid/box convergence, passivity and reciprocity, and the corollary Eq. (11)."""
    out = {}
    ref = MMI(w_acc=WACC_FOLD, dx=0.025, half=80.0)
    Uref = ref.U(L_FOLD)[0]
    out["modes_ref"] = int(len(ref.beta))
    rows = []
    for dx, half in [(0.1, 60), (0.05, 60), (0.025, 60), (0.05, 40), (0.05, 80), (0.025, 80)]:
        mm = MMI(w_acc=WACC_FOLD, dx=dx, half=half)
        U = mm.U(L_FOLD)[0]
        S = folded_design_coin(U=U)
        rows.append(dict(dx=dx, half=half, modes=int(len(mm.beta)), Fc=coin_fidelity(S, G0), loss=coin_loss_db(S),
                         dU=float(np.abs(U - Uref).max())))
        print(rows[-1], flush=True)
    out["convergence"] = rows
    for key, M in [("fold", folded_design_coin(U=nominal_U4())), ("U4", nominal_U4()), ("U2", nominal_U2())]:
        ev = np.linalg.eigvalsh(M.conj().T @ M)
        out[key] = dict(max_sv2=float(ev.max()), min_sv2=float(ev.min()), recip=float(np.abs(M - M.T).max()))
        print(key, out[key])
    rng = np.random.default_rng(5)
    err = 0
    for _ in range(300):
        A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        A = np.linalg.qr(A)[0]
        a, rho, eps = rng.uniform(.5, 1), rng.uniform(.9, .999), 10 ** rng.uniform(-4, -2)
        p1, p2 = rng.uniform(0, 2 * np.pi, 2)
        lhs = fisher_safe(a * A, p1, p2, rho, eps)[0]
        rhs = a ** 2 * fisher_safe(A, p1, p2, a * rho, eps / a ** 2)[0]
        err = max(err, abs(lhs - rhs) / abs(lhs))
    out["corollary_max_rel_err"] = float(err)
    print("Eq. (11) max relative error %.2e" % err)
    save_json("checks_basic.json", out)


def detector_floor():
    """Sensitivity of the bridge-phase gain, folded-coin retention and L50 to eps."""
    out = {}
    S = folded_design_coin(U=nominal_U4())
    for eps in [1e-2, 1e-3, 1e-4]:
        g0 = best_arm(grover(0.0), eps=eps)[0]
        g4 = best_arm(grover(np.pi / 4), eps=eps)[0]
        f = best_arm(S, eps=eps)[0]
        L50 = brentq(lambda L: best_arm(10 ** (-L / 20) * grover(0.0), eps=eps)[0] / g0 - 0.5,
                     0.005, 0.3, xtol=2e-4)
        out["%g" % eps] = dict(G0=g0, Gp4=g4, gain=g4 / g0, fold=f, fold_retained=f / g0, L50=L50)
        print(eps, out["%g" % eps], flush=True)
    save_json("checks_eps.json", out)


def _coin_record(S, ideal):
    F = best_arm(S)[0]
    return dict(Fc=coin_fidelity(S, G0), loss=coin_loss_db(S), F=F, ret=F / ideal)


def tolerance():
    """Loss-aware tolerance of the folded coin (Fig. 5d-f)."""
    ideal = load_json("metrology_v2.json")["ideal_G0"]
    sweeps = [("lam", [1.48, 1.5, 1.52, 1.55, 1.58, 1.6, 1.62], lambda v: folded_design_coin(lam=v)),
              ("dW", [-.3, -.2, -.1, 0, .1, .2, .3], lambda v: folded_design_coin(W=14 + v)),
              ("dL", [-10, -5, -2, 0, 2, 5, 10], lambda v: folded_design_coin(dL=v))]
    out = {}
    for name, values, fn in sweeps:
        for v in values:
            key = "%s%g" % (name, v)
            out[key] = _coin_record(fn(v), ideal)
            print(key, out[key], flush=True)
    save_json("checks_tol_loss.json", out)


def bandwidth():
    """Finer wavelength sweep for the half-information bandwidth."""
    ideal = load_json("metrology_v2.json")["ideal_G0"]
    out = {}
    for lam in [1.52, 1.53, 1.54, 1.545, 1.55, 1.555, 1.56, 1.565, 1.57, 1.58, 1.59, 1.60]:
        out["%.3f" % lam] = _coin_record(folded_design_coin(lam=lam), ideal)
        print(lam, out["%.3f" % lam], flush=True)
    save_json("checks_bw_fine.json", out)


def half_information_edges():
    """Solve for the wavelengths where retained information is half its nominal value.

    The sweep above is nonuniform (5 nm steps near 1.55 um, 10 nm further out), so interpolating it
    only estimates the edges; here F_safe is evaluated at each trial wavelength.
    """
    ideal = load_json("metrology_v2.json")["ideal_G0"]

    def retained(lam):
        return best_arm(folded_design_coin(lam=lam))[0] / ideal

    half = retained(1.55) / 2
    lo, hi = (brentq(lambda lam: retained(lam) - half, a, b, xtol=1e-5) for a, b in [(1.53, 1.55), (1.56, 1.58)])
    save_json("half_information_window.json", dict(lower_um=lo, upper_um=hi, width_nm=1000 * (hi - lo)))
    print("half-information window %.4f-%.4f um" % (lo, hi), flush=True)


def phase_setting_comparison():
    """EME folded coin with the three nominal phases only, against the fully optimised coin."""
    ideal = load_json("metrology_v2.json")["ideal_G0"]
    U = nominal_U4()
    nominal_mirrors = folded_coin(U, [np.pi, 0, 0, 0])
    S3 = compensate(nominal_mirrors, [0, 5 * np.pi / 4, np.pi / 4, 0])
    _, q = best_port_phases(nominal_mirrors, G0, np.random.default_rng(0), 20)
    out = {}
    for key, S in [("three_nominal_phases", S3), ("nominal_mirrors_optimised_ports", compensate(nominal_mirrors, q)),
                   ("optimised_mirrors_and_ports", folded_design_coin(U=U))]:
        out[key] = _coin_record(S, ideal)
        print(key, out[key], flush=True)
    save_json("phase_settings.json", out)


# ---------- comparison with the paper ----------
def _half_information_window(bw):
    """Wavelengths (um) where the retained information crosses half of its nominal value."""
    lam = np.array([float(k) for k in bw])
    ret = np.array([bw[k]["ret"] for k in bw])
    above = np.where(ret >= bw["1.550"]["ret"] / 2)[0]
    lo, hi = above[0], above[-1]
    half = bw["1.550"]["ret"] / 2
    left = np.interp(half, ret[[lo - 1, lo]], lam[[lo - 1, lo]])
    right = np.interp(half, ret[[hi + 1, hi]], lam[[hi + 1, hi]])
    return left, right


def paper_comparison():
    """Print computed values next to the numbers printed in the paper."""
    met, t3 = load_json("metrology_v2.json"), load_json("table_III.json")
    ob, ce = load_json("obstruction_check.json"), load_json("coin_loss_equivalence.json")
    basic, floor = load_json("checks_basic.json"), load_json("checks_eps.json")
    tol, bw = load_json("checks_tol_loss.json"), load_json("checks_bw_fine.json")
    theta = load_json("theta_reopt.json")
    edges, phases = load_json("half_information_window.json"), load_json("phase_settings.json")
    ideal = met["ideal_G0"]
    fold, pair = met["fold"], met["pair"]
    uniform = load_json("breakeven.json")["uniform_folded_0.32dB"]["G0"]
    Fmax, Fmean = fisher_extremes(0.3)
    left, right = _half_information_window(bw)
    peak = max(bw, key=lambda k: bw[k]["ret"])
    powers = np.abs(nominal_U4()[:, 0]) ** 2
    conv = basic["convergence"]
    gains = [v["gain"] for v in floor.values()] + [v["bridge_gain"] for v in t3.values()]

    rows = [
        ("Sec 5.1  r_eff at phi2=0.3", "0.921", "%.3f" % r_eff(0.3)),
        ("Sec 5.1  F_max, <F>", "592.9, 12.2", "%.1f, %.1f" % (Fmax, Fmean)),
        ("Sec 3.2  best single-pass F_c", "0.853553", "%.6f" % ob["best_single_pass"]),
        ("Prop 3   identity error", "3e-16", "%.0e" % ce["identity_err"]),
        ("Sec 4.3  Eq.(11) error", "3e-8", "%.0e" % basic["corollary_max_rel_err"]),
        ("Sec 4.3  F_c over grids", "0.99953-0.99962",
         "%.5f-%.5f" % (min(c["Fc"] for c in conv), max(c["Fc"] for c in conv))),
        ("Sec 4.3  loss over grids (dB)", "0.32-0.35",
         "%.2f-%.2f" % (min(c["loss"] for c in conv), max(c["loss"] for c in conv))),
        ("Sec 5.2  spot powers", ".237 .248 .236 .249", " ".join(("%.3f" % p)[1:] for p in powers)),
        ("Tab II   ideal G(0), G(pi/4)", "671.6, 1208.2", "%.1f, %.1f" % (ideal, met["ideal_Gp4"])),
        ("Tab II   folded F_c, L_c, F, ret", "0.9996 0.32 51.7 7.7%",
         "%.4f %.2f %.1f %.1f%%" % (fold["Fc_Q"], fold["loss"], fold["F_Q"], 100 * fold["F_Q"] / ideal)),
        ("Tab II   pair F_c, L_c, F, ret", "0.9998 0.39 36.7 3.0%",
         "%.4f %.2f %.1f %.1f%%" % (pair["Fc_Q"], pair["loss"], pair["F_Q"], 100 * pair["F_Q"] / met["ideal_Gp4"])),
        ("Tab II   uniform aG F, ret", "44.6 6.6%", "%.1f %.1f%%" % (uniform, 100 * uniform / ideal)),
    ]
    for rho, printed in [("0.98", "0.085 0.49 0.011 0.074"), ("0.99", "0.041 0.47 0.005 0.036"),
                         ("0.995", "0.020 0.46 0.003 0.018")]:
        v = t3[rho]
        rows.append(("Tab III  rho=%s L50 ratio L90 Eq12" % rho, printed,
                     "%.3f %.2f %.3f %.3f" % (v["L50"], v["ratio"], v["L90"], v["eq12"])))
    rows += [
        ("Sec 5.3  F_c at 1.58 um, ret", "0.998 22%",
         "%.3f %.0f%% of nominal" % (tol["lam1.58"]["Fc"], 100 * tol["lam1.58"]["ret"] / tol["lam1.55"]["ret"])),
        ("Sec 5.3  loss at 1.58 um (dB)", "0.88", "%.2f" % tol["lam1.58"]["loss"]),
        ("Sec 5.3  ret at dW=-/+100 nm", "47%, 16%",
         "%.1f%%, %.1f%% of ideal -> %.0f%%, %.0f%% of nominal" % (
             100 * tol["dW-0.1"]["ret"], 100 * tol["dW0.1"]["ret"],
             100 * tol["dW-0.1"]["ret"] / tol["dW0"]["ret"], 100 * tol["dW0.1"]["ret"] / tol["dW0"]["ret"])),
        ("Sec 5.3  ret at dL=+5 um", "18%", "%.0f%% of nominal" % (100 * tol["dL5"]["ret"] / tol["dL0"]["ret"])),
        ("Sec 5.3  peak retained, at um", "10.7% 1.555", "%.1f%% %s" % (100 * bw[peak]["ret"], peak)),
        ("Sec 5.3  window, interpolated", "1.542-1.572", "%.3f-%.3f" % (left, right)),
        ("Sec 5.3  window, solved directly", "1.542-1.572", "%.4f-%.4f" % (edges["lower_um"], edges["upper_um"])),
        ("Sec 4.2  F_c, three nominal phases", "(not stated)", "%.4f, ret %.2f%%" % (
            phases["three_nominal_phases"]["Fc"], 100 * phases["three_nominal_phases"]["ret"])),
        ("Sec 5.4  folded ret, eps 1e-2..1e-4", "7.66-7.70%",
         "%.2f-%.2f%%" % (100 * min(v["fold_retained"] for v in floor.values()),
                          100 * max(v["fold_retained"] for v in floor.values()))),
        ("Sec 5.4  L50 over eps (dB)", "0.041", " ".join("%.4f" % v["L50"] for v in floor.values())),
        ("Sec 5.5  bridge-phase gain range", "1.67-2.11", "%.2f-%.2f" % (min(gains), max(gains))),
        ("Sec 5.5  pair coin F at 0, pi/4", "36.5, 36.7 (see note)",
         "%.1f, %.1f" % (theta["0.000"]["Fsafe"], theta["0.785"]["Fsafe"])),
        ("Sec 5.6  Michelson + GT F_safe", "4869", "%.0f" % michelson_gt_best(0.99)[0]),
    ]
    lines = ["%-40s %-24s %s" % ("quantity", "paper", "computed")]
    lines += ["%-40s %-24s %s" % row for row in rows]
    text = "\n".join(lines)
    print(text)
    (RESULTS / "paper_comparison.txt").write_text(text + "\n")


def run():
    convergence_and_identities()
    detector_floor()
    tolerance()
    bandwidth()
    half_information_edges()
    phase_setting_comparison()
    paper_comparison()


if __name__ == "__main__":
    run()
