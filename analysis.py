"""Loss analysis: uniform-loss control, bridge-phase break-even and coin-loss budget (paper Secs. 5.4-5.5)."""
import numpy as np
from scipy.optimize import brentq

from gmi import RHO, best_arm, grover, s_eff, save_json

ARM_AMPLITUDES = [0.98, 0.99, 0.995]


def uniform_loss_F(L_dB, theta=0.0, rho=RHO):
    """Best F_safe of the uniformly attenuated coin a*G(theta), a = 10^(-L/20)."""
    return best_arm(10 ** (-L_dB / 20) * grover(theta), rho=rho)[0]


def break_even():
    """Uniform coin loss at which theta = pi/4 stops beating theta = 0."""
    out = {}
    for name, L in [("folded_0.32dB", 0.32), ("pair_0.39dB", 0.39)]:
        out["uniform_" + name] = {"G0": uniform_loss_F(L), "Gpi4": uniform_loss_F(L, np.pi / 4)}
    out["sweep"] = {str(L): {"F0": uniform_loss_F(L), "Fpi4": uniform_loss_F(L, np.pi / 4)}
                    for L in [0.0, 0.1, 0.2, 0.3, 0.385, 0.5, 0.8]}
    Lstar = brentq(lambda L: uniform_loss_F(L, np.pi / 4) - uniform_loss_F(L), 0.05, 1.5, xtol=1e-5)
    out["break_even_dB"] = Lstar
    out["theta_scan_at_Lstar"] = {f"{t:.3f}": uniform_loss_F(Lstar, t) for t in np.linspace(0, np.pi / 2, 9)}
    save_json("breakeven.json", out)
    print("break-even coin loss %.4f dB" % Lstar)


def retained_vs_loss():
    """Check Proposition 3 and tabulate retained information against uniform coin loss (Fig. 6a)."""
    G = grover(0.0)
    rng = np.random.default_rng(1)
    err = 0
    for _ in range(200):
        p1, p2 = rng.uniform(0, 2 * np.pi, 2)
        rho, a = rng.uniform(.9, 1), rng.uniform(.8, 1)
        err = max(err, np.abs(s_eff(a * G, p1, p2, rho) - a * s_eff(G, p1, p2, a * rho)).max())
    print("Proposition 3 identity, max abs error: %.2e" % err, flush=True)
    out = {"identity_err": float(err), "retained": {}}
    losses = [0.0, 0.02, 0.05, 0.1, 0.2, 0.32, 0.5, 1.0]
    for rho in ARM_AMPLITUDES:
        F = [uniform_loss_F(L, rho=rho) for L in losses]
        out["retained"][str(rho)] = {"L": losses, "F": F, "retained": [f / F[0] for f in F]}
        print(rho, [round(float(f / F[0]), 3) for f in F], flush=True)
    save_json("coin_loss_equivalence.json", out)


def loss_budget_table():
    """Table III: coin loss keeping 50 % / 90 % of the ideal F_safe, and the estimate of Eq. (12)."""
    out = {}
    print("  rho  arm(dB)  L50(dB)  L50/arm  L90(dB)  Eq.12(dB)")
    for rho in ARM_AMPLITUDES:
        ideal = uniform_loss_F(0.0, rho=rho)
        L50, L90 = (brentq(lambda L: uniform_loss_F(L, rho=rho) / ideal - eta, 1e-4, 0.3, xtol=1e-5)
                    for eta in (0.5, 0.9))
        arm = -20 * np.log10(rho)
        eq12 = -20 * np.log10((1 - (1 - rho) / np.sqrt(0.5)) / rho)
        gain = uniform_loss_F(0.0, np.pi / 4, rho) / ideal
        out[str(rho)] = dict(arm_dB=arm, L50=L50, L90=L90, ratio=L50 / arm, eq12=eq12, bridge_gain=gain)
        print("%5.3f  %.3f    %.3f    %.2f     %.3f    %.3f" % (rho, arm, L50, L50 / arm, L90, eq12), flush=True)
    save_json("table_III.json", out)


def run():
    break_even()
    retained_vs_loss()
    loss_budget_table()


if __name__ == "__main__":
    run()
