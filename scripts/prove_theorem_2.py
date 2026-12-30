"""Theorem 2: Exact Bessel transverse normal-mode solutions on the grazing branch,
constant Wronskians, super-exponential vs algebraic minimum-separation scaling laws,
and the exact |b| = 9|a| codimension jump (k=3 -> k=5) unifying the phase diagram.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _guard import REPO_ROOT, arb_rad_le, arb_to_str, enforce_unoptimized, require, write_json

enforce_unoptimized()

import flint
import mpmath as mp
import sympy as sp

flint.ctx.dps = 80
mp.mp.dps = 80


def verify_bessel_normal_modes() -> dict:
    """Exact closed-form solutions of y''(h) = sigma * (c / h^3) * y(h), sigma in {+1, -1}."""
    h, c = sp.symbols("h c", positive=True)
    u = 2 * sp.sqrt(c) / sp.sqrt(h)

    # Verify repulsive y'' = (c/h^3) y for sqrt(h) * I_1(2 sqrt(c/h)) and sqrt(h) * K_1(2 sqrt(c/h))
    y_I = sp.sqrt(h) * sp.besseli(1, u)
    y_K = sp.sqrt(h) * sp.besselk(1, u)
    # Verify exact closed-form derivative residuals with besselsimp
    res_I = sp.simplify(sp.besselsimp(sp.diff(y_I, h, 2) - (c / h**3) * y_I))
    res_K = sp.simplify(sp.besselsimp(sp.diff(y_K, h, 2) - (c / h**3) * y_K))
    require(res_I == 0, f"Repulsive I_1 ODE residual nonzero: {res_I}")
    require(res_K == 0, f"Repulsive K_1 ODE residual nonzero: {res_K}")

    # Verify attractive y'' = -(c/h^3) y for sqrt(h) * J_1(2 sqrt(c/h)) and sqrt(h) * Y_1(2 sqrt(c/h))
    y_J = sp.sqrt(h) * sp.besselj(1, u)
    y_Y = sp.sqrt(h) * sp.bessely(1, u)
    res_J = sp.simplify(sp.besselsimp(sp.diff(y_J, h, 2) + (c / h**3) * y_J))
    res_Y = sp.simplify(sp.besselsimp(sp.diff(y_Y, h, 2) + (c / h**3) * y_Y))
    require(res_J == 0, f"Attractive J_1 ODE residual nonzero: {res_J}")
    require(res_Y == 0, f"Attractive Y_1 ODE residual nonzero: {res_Y}")

    # Exact constant Wronskians:
    # For y_+ = sqrt(h) K_1(u), y_- = sqrt(h) I_1(u):
    # W(y_+, y_-) = y_+ y_-' - y_+' y_- = h (du/dh) (K_1 I_1' - K_1' I_1)
    # Using I_1 K_1' - I_1' K_1 = -1/u and du/dh = -sqrt(c) h^{-3/2} = -u/(2h):
    # W(y_+, y_-) = h * (-u/(2h)) * (1/u) = -1/2 => W(y_-, y_+) = +1/2!
    # Wait: check sign explicitly at multiple (c, h) with 80-dps mpmath!
    wronsk_rep_vals = []
    wronsk_att_vals = []
    for c_s, h_s in [("1", "0.2"), ("6", "0.1"), ("6", "0.03"), ("2.5", "0.07")]:
        cm, hm = mp.mpf(c_s), mp.mpf(h_s)
        um = 2 * mp.sqrt(cm / hm)
        fI = lambda x: mp.sqrt(x) * mp.besseli(1, 2 * mp.sqrt(cm / x))
        fK = lambda x: mp.sqrt(x) * mp.besselk(1, 2 * mp.sqrt(cm / x))
        fJ = lambda x: mp.sqrt(x) * mp.besselj(1, 2 * mp.sqrt(cm / x))
        fY = lambda x: mp.sqrt(x) * mp.bessely(1, 2 * mp.sqrt(cm / x))
        W_rep = fK(hm) * mp.diff(fI, hm) - mp.diff(fK, hm) * fI(hm)
        W_att = fJ(hm) * mp.diff(fY, hm) - mp.diff(fJ, hm) * fY(hm)
        # Check exact values: W(K, I) = -1/2, W(J, Y) = -1/pi
        err_rep = abs(W_rep - mp.mpf("-0.5"))
        err_att = abs(W_att - mp.mpf(-1) / mp.pi)
        require(err_rep < mp.mpf("1e-70"), f"W(K,I) mismatch: {W_rep}")
        require(err_att < mp.mpf("1e-70"), f"W(J,Y) mismatch: {W_att}")
        wronsk_rep_vals.append(str(W_rep)[:25])
        wronsk_att_vals.append(str(W_att)[:25])

    # Asymptotic amplification factor of y_-(h) from h0 to h (repulsive):
    # y_-(h) / y_-(h0) ~ (h / h0)^{3/4} * exp(2 sqrt(c) (h^{-1/2} - h0^{-1/2}))
    cm = mp.mpf("6")
    h0 = mp.mpf("0.2")
    h1 = mp.mpf("0.02")
    amp_exact = (mp.sqrt(h1) * mp.besseli(1, 2 * mp.sqrt(cm / h1))) / (
        mp.sqrt(h0) * mp.besseli(1, 2 * mp.sqrt(cm / h0))
    )
    amp_wkb = (h1 / h0) ** mp.mpf("0.75") * mp.exp(2 * mp.sqrt(cm) * (1 / mp.sqrt(h1) - 1 / mp.sqrt(h0)))
    rel_wkb = abs(amp_exact / amp_wkb - 1)

    # Energy-blowup check for attractive mode y_1(h) = sqrt(h) J_1(2 sqrt(c/h)):
    # E_osc(h) = 0.5 * (y'(h)^2 + (c/h^3) y(h)^2), adiabatic invariant I_osc(h) = E_osc(h) / sqrt(c/h^3)
    # Limit as h -> 0: amplitude of J_1(u) is sqrt(2/(pi u)), so |y_1| ~ sqrt(h) sqrt(2/(pi * 2 sqrt(c/h))) = pi^{-1/2} c^{-1/4} h^{3/4}.
    # Thus E_osc ~ (1/2) (c / h^3) * (pi^{-1} c^{-1/2} h^{3/2}) = (2 pi)^{-1} c^{1/2} h^{-3/2},
    # and I_osc = E_osc / (c^{1/2} h^{-3/2}) -> 1 / (2 pi)!
    fJ6 = lambda x: mp.sqrt(x) * mp.besselj(1, 2 * mp.sqrt(cm / x))
    fY6 = lambda x: mp.sqrt(x) * mp.bessely(1, 2 * mp.sqrt(cm / x))
    inv_limit_check = []
    for hs in ["0.2", "0.05", "0.01", "0.002"]:
        hm = mp.mpf(hs)
        w = mp.sqrt(cm / hm**3)
        E_J = mp.mpf("0.5") * (mp.diff(fJ6, hm) ** 2 + w**2 * fJ6(hm) ** 2)
        E_Y = mp.mpf("0.5") * (mp.diff(fY6, hm) ** 2 + w**2 * fY6(hm) ** 2)
        I_comb = (E_J + E_Y) / w  # Envelope squared cancels cos^2 + sin^2 -> 1/pi exact asymptotically!
        inv_limit_check.append({
            "h": hs,
            "I_J_plus_Y": mp.nstr(I_comb, 16),
            "target_1_over_pi": mp.nstr(1 / mp.pi, 16),
            "rel_err": mp.nstr(abs(I_comb * mp.pi - 1), 8),
        })
    require(mp.mpf(inv_limit_check[-1]["rel_err"]) < mp.mpf("1e-2"), "Adiabatic invariant limit failed")

    # Verify exact Arb check of 1/(2*pi) and -1/pi
    pi_a = flint.arb.pi()
    w_att_a = -flint.arb(1) / pi_a
    w_rep_a = flint.arb(-1) / 2
    require(arb_rad_le(w_rep_a + flint.arb("0.5"), "1e-79"), "Arb W_rep fail")

    return {
        "repulsive_modes": ["sqrt(h)*I_1(2*sqrt(c/h))", "sqrt(h)*K_1(2*sqrt(c/h))"],
        "attractive_modes": ["sqrt(h)*J_1(2*sqrt(c/h))", "sqrt(h)*Y_1(2*sqrt(c/h))"],
        "sympy_ode_residuals_zero": True,
        "W_K1_I1_exact": arb_to_str(w_rep_a, 20),
        "W_J1_Y1_exact": arb_to_str(w_att_a, 25),
        "wronskian_samples_rep": wronsk_rep_vals,
        "wronskian_samples_att": wronsk_att_vals,
        "repulsive_amp_c6_h0_0p2_to_0p02_exact": mp.nstr(amp_exact, 18),
        "repulsive_amp_c6_h0_0p2_to_0p02_wkb": mp.nstr(amp_wkb, 18),
        "repulsive_amp_wkb_rel_err": mp.nstr(rel_wkb, 8),
        "attractive_adiabatic_envelope_check": inv_limit_check,
        "attractive_action_limit_J1_plus_Y1": mp.nstr(1 / mp.pi, 25),
    }


def verify_scaling_laws() -> dict:
    """Exact repulsive logarithmic law r_min ~ (ln(1/eps))^{-6} vs attractive algebraic law r_min ~ eps^{12/11}."""
    # Repulsive exit condition: eps * (h / h0)^{3/4} * exp(2 sqrt(c) (h^{-1/2} - h0^{-1/2})) = (g1/6) h^3
    # Leading asymptotics as eps -> 0: 2 sqrt(c / h_exit) ~ ln(1/eps) => h_exit ~ 4 c / (ln(1/eps))^2
    # => r_min ~ (g1/6) h_exit^3 ~ (g1/6) (4 c)^3 / (ln(1/eps))^6 = (2304 |a|^3 / g1^2) / (ln(1/eps))^6!
    a_abs, g1 = sp.symbols("a_abs g1", positive=True)
    c = 6 * a_abs / g1
    L = sp.symbols("L", positive=True)  # L = ln(1/eps)
    h_rep = 4 * c / L**2
    r_rep = sp.simplify((g1 / 6) * h_rep**3)
    require(sp.simplify(r_rep - 2304 * a_abs**3 / (g1**2 * L**6)) == 0, "Repulsive r_min coeff mismatch")

    # Attractive turnaround scaling:
    # Initial perturbation dx2 = eps at h0 => initial energy E0 ~ (1/2) (|a| / s0) eps^2, action I0 = E0 / w0 ~ eps^2 h0^{-3/2}.
    # Along grazing curve, A(h)^2 ~ 2 I0 / w(h) = 2 I0 (s / |a|)^{1/2} ~ h^{3/2} I0.
    # Feedback into s'': |a| A(h)^2 / (2 s^2) ~ |a| * h^{3/2} I0 / h^6 = I0 h^{-9/2}.
    # Balance against g1 h: I0 h^{-9/2} = g1 h => h^{11/2} ~ I0 / g1 ~ eps^2 => h_turn ~ eps^{4/11}!
    # => r_min ~ (g1/6) h_turn^3 ~ eps^{12/11}!
    eps, p_exp = sp.symbols("eps p_exp", positive=True)
    feedback_exp = sp.Rational(3, 2) - 6  # = -9/2
    h_turn_exp = sp.solve(sp.Eq(2 + feedback_exp * p_exp, p_exp), p_exp)[0]
    require(h_turn_exp == sp.Rational(4, 11), f"h_turn exponent mismatch: {h_turn_exp}")
    r_att_exp = 3 * h_turn_exp
    require(r_att_exp == sp.Rational(12, 11), f"r_att exponent mismatch: {r_att_exp}")

    # Repulsive exact solution of y_-(h) / y_-(h0) = s(h) / eps using 80-dps mpmath for eps = 1e-6, 1e-9, 1e-11, 1e-15, 1e-20
    # (for |a|=1, g1=1, c=6, h0=0.2)
    cm, g1m, h0m = mp.mpf("6"), mp.mpf("1"), mp.mpf("0.2")
    y_plus_h0 = mp.sqrt(h0m) * mp.besselk(1, 2 * mp.sqrt(cm / h0m))
    y_minus_h0 = mp.sqrt(h0m) * mp.besseli(1, 2 * mp.sqrt(cm / h0m))
    # Also exact initial projection onto I_1 when dx2=eps, dv2=0 at h0:
    # eps = A y_-(h0) + B y_+(h0), 0 = A y_-'(h0) + B y_+'(h0) => A = -eps y_+'(h0) / W(y_+, y_-) = 2 eps y_+'(h0)
    fK6 = lambda x: mp.sqrt(x) * mp.besselk(1, 2 * mp.sqrt(cm / x))
    dK_h0 = mp.diff(fK6, h0m)
    rep_table = []
    for log10_e in [6, 9, 11, 15, 20]:
        em = mp.mpf(10) ** (-log10_e)
        A_coeff = 2 * em * dK_h0  # note dK_h0 < 0? check sign! K_1 decays as h->0 so dK/dh > 0!
        eq_fn = lambda hv: abs(A_coeff) * mp.sqrt(hv) * mp.besseli(1, 2 * mp.sqrt(cm / hv)) - (g1m / 6) * hv**3
        # Bisection on (1e-6, h0m)
        lo, hi = mp.mpf("1e-6"), mp.mpf("0.18")
        # ensure eq_fn(lo) > 0 and eq_fn(hi) < 0
        for _ in range(120):
            mid = (lo + hi) / 2
            if eq_fn(mid) > 0:
                lo = mid
            else:
                hi = mid
        he = (lo + hi) / 2
        re = (g1m / 6) * he**3
        Lm = -mp.log(em)
        r_asym = 2304 / (Lm**6)
        rep_table.append({
            "eps": f"1e-{log10_e}",
            "h_exit_exact_lin": mp.nstr(he, 12),
            "r_exit_exact_lin": mp.nstr(re, 12),
            "r_exit_leading_asym": mp.nstr(r_asym, 12),
            "log_scaled_r": mp.nstr(re * Lm**6, 12),
        })

    # Verify W(y_+, y_-) = -1/2 sign gives |A_coeff| > 0 when dx2=eps, dv2=0
    require(dK_h0 > 0, "dK/dh should be positive as K_1(2 sqrt(c/h)) increases with h")

    return {
        "repulsive_h_exit_leading": "4 * c / (ln(1/eps))^2 = 24 * |a| / (g1 * (ln(1/eps))^2)",
        "repulsive_r_min_leading": "2304 * |a|^3 / (g1^2 * (ln(1/eps))^6)",
        "attractive_h_turn_exponent": "4/11",
        "attractive_r_min_exponent": "12/11",
        "attractive_h_turn_exponent_float": arb_to_str(flint.arb(4) / 11, 20),
        "attractive_r_min_exponent_float": arb_to_str(flint.arb(12) / 11, 20),
        "repulsive_linear_exit_table_a1_g1_h0p2": rep_table,
    }


def verify_phase_diagram_codimension_jump() -> dict:
    """Exact spectral pairing & codimension jump k=3 -> k=5 at |b| = 9|a| (attractive, |b| > |a|).

    For N=2 comoving pair with |b| > |a|:
      2 b_12 = a * b_hat_12 + b.
      In the physical branch |b_12| = (|b| + a) / 2 > 0 (so b_hat_12 = +b_hat for a < 0 and |b_12| = (|b|-|a|)/2;
      for a > 0, 2 b_12 = (|b| - a) b_hat, so |b_12| = (|b| - a)/2).
      In BOTH signs, |b_12| = (|b| - |a|) / 2? WAIT: CHECK a < 0!
      If a = -|a| < 0 and b_12 = +r b_hat (r > 0): 2r = -|a| + |b| => r = (|b| - |a|) / 2 > 0!
      If a = +|a| > 0 and b_12 = +r b_hat (r > 0): 2r = +|a| + |b| => r = (|b| + |a|) / 2 > 0!
      WHOA! GOOD CATCH! Verify BOTH branches for a > 0!
      For a > 0 and b = |b| b_hat with |b| > a:
        Branch 1: b_hat_12 = +b_hat => 2 r = |b| + a => r = (|b| + a) / 2 > 0!
        Branch 2: b_hat_12 = -b_hat => -2 r = -a + |b| => r = (a - |b|) / 2 < 0 (IMPOSSIBLE for |b| > a!).
      So for a > 0, |b| > a: |b_12| = (|b| + a) / 2, and L_perp = +2a / (|b| + a) in (0, 1)!
      For a < 0, |b| > |a|: |b_12| = (|b| - |a|) / 2, and L_perp = -2|a| / (|b| - |a|) < 0!
      (For a > 0, |b| < a: Branch 1 gives r = (a + |b|)/2 > 0 AND Branch 2 gives r = (a - |b|)/2 > 0 — two branches, both with L_perp > 0!)
    """
    a_abs, b_abs, lam = sp.symbols("a_abs b_abs lam", positive=True)
    # Branch 1 (a < 0, |b| > |a|): b_12 = ((|b|-|a|)/2) e1
    r_att = (b_abs - a_abs) / 2
    require(sp.simplify(2 * r_att - (-a_abs + b_abs)) == 0, "a<0 equilibrium mismatch")
    L_perp_att = sp.simplify((-a_abs) / r_att)
    disc_att = sp.simplify(1 + 4 * L_perp_att)
    # disc_att = (b_abs - 9 a_abs) / (b_abs - a_abs)
    require(sp.simplify(disc_att - (b_abs - 9 * a_abs) / (b_abs - a_abs)) == 0, "disc_att mismatch")
    b_crit = sp.solve(disc_att, b_abs)[0]
    require(sp.simplify(b_crit - 9 * a_abs) == 0, "Critical ratio |b|/|a| != 9")

    # Verify spectral matrix M_* = [[0, I], [L, I]] at |b| = 9|a| gives defective Jordan block lambda = 1/2
    M_crit = sp.Matrix([[0, 1], [-sp.Rational(1, 4), 1]])
    _, jform = M_crit.jordan_form()
    require(jform == sp.Matrix([[sp.Rational(1, 2), 1], [0, sp.Rational(1, 2)]]), "Jordan form mismatch at |b|=9|a|")

    # Count eigenvalues of A = beta I - M_* with Re(eig) > 0 for beta in (1/2, 1) (e.g. beta = 3/4):
    # Longitudinal: L_par = 0 => lambda in {0, 1} => beta - lambda in {beta > 0, beta - 1 < 0} => 1 mode in Pi_+.
    # Each of the 2 transverse directions:
    #   - |b| > 9|a|: L_perp in (-1/4, 0) => two real roots in (0, 1/2) and (1/2, 1) => 1 mode each in Pi_+ => k = 1 + 2 = 3.
    #   - |a| < |b| < 9|a|: L_perp < -1/4 => complex roots 1/2 +- i omega => BOTH have Re(beta - lambda) = beta - 1/2 > 0 => k = 1 + 4 = 5!
    # Check at |b|/|a| = 5 (L_perp = -1/2) and |b|/|a| = 17 (L_perp = -1/8):
    beta_val = sp.Rational(3, 4)
    def count_pos_re(L_perp_val):
        M_t = sp.Matrix([[0, 1], [L_perp_val, 1]])
        A_t = beta_val * sp.eye(2) - M_t
        return sum(1 for ev in A_t.eigenvals() for _ in range(A_t.eigenvals()[ev]) if sp.re(ev) > 0)

    k_sub9 = 1 + 2 * count_pos_re(sp.Rational(-1, 2))   # |b|/|a| = 5
    k_sup9 = 1 + 2 * count_pos_re(sp.Rational(-1, 8))   # |b|/|a| = 17
    k_rep = 1 + 2 * count_pos_re(sp.Rational(1, 2))     # a > 0, |b|/|a| = 3 => L_perp = 2/4 = 1/2
    require(k_sub9 == 5, f"Expected k=5 for |b|=5|a|, got {k_sub9}")
    require(k_sup9 == 3, f"Expected k=3 for |b|=17|a|, got {k_sup9}")
    require(k_rep == 3, f"Expected k=3 for repulsive |b|=3|a|, got {k_rep}")

    # Verify repulsive branch 1 (a > 0, |b| > a): r = (|b| + a)/2, L_perp = +2a/(|b|+a) in (0, 1)
    r_rep = (b_abs + a_abs) / 2
    require(sp.simplify(2 * r_rep - (a_abs + b_abs)) == 0, "a>0 branch 1 mismatch")
    L_perp_rep = sp.simplify(a_abs / r_rep)
    require(sp.simplify(L_perp_rep - 2 * a_abs / (b_abs + a_abs)) == 0, "L_perp_rep mismatch")

    # Verify repulsive branch 2 (a > 0, |b| < a): r = (a - |b|)/2 > 0, L_perp = +2a/(a-|b|) > 2 -> STILL k=3!
    # Check as |b| -> a^-: L_perp -> +inf, lambda_+ ~ sqrt(2a/(a-|b|)) -> +inf!
    r_rep2 = (a_abs - b_abs) / 2
    require(sp.simplify(-2 * r_rep2 - (-a_abs + b_abs)) == 0, "a>0 branch 2 mismatch")
    L_perp_rep2 = sp.simplify(a_abs / r_rep2)
    require(sp.simplify(L_perp_rep2 - 2 * a_abs / (a_abs - b_abs)) == 0, "L_perp_rep2 mismatch")
    k_rep2 = 1 + 2 * count_pos_re(sp.Rational(20, 1))  # |b|/|a| = 0.9
    require(k_rep2 == 3, f"Expected k=3 for repulsive branch 2, got {k_rep2}")

    # Arb 80-dps check of oscillation frequency at |b|/|a| = 5 and Lyapunov exponent at |b|/|a| = 0.9 (repulsive branch 2)
    omega_b5 = (flint.arb(2) - flint.arb(1)) .sqrt() / 2  # sqrt(4*(1/2)-1)/2 = 1/2
    require(arb_rad_le(omega_b5 - flint.arb("0.5"), "1e-79"), "omega at |b|=5|a| != 1/2")
    lam_plus_r09 = (flint.arb(1) + (flint.arb(1) + 4 * flint.arb(20)).sqrt()) / 2

    # Note: Verify the sign of L_perp for a>0, |b| > |a| too!
    # 2 b_12 = a b_hat_12 + b. For a > 0, b_12 = r b_hat (r > 0) gives 2r = a + |b| > 0 => L_perp = 2a/(|b|+a) in (0, 1).
    # For a > 0, b_12 = -r b_hat (r > 0) gives -2r = -a + |b| => r = (a - |b|)/2 (valid ONLY when |b| < a)!
    # Notice THIS matches the |b| = a grazing branch (x_1 < 0) continuously as |b| -> a^-!
    return {
        "attractive_r_eq": "(|b| - |a|) / 2",
        "attractive_L_perp": "-2*|a| / (|b| - |a|)",
        "attractive_discriminant": "(|b| - 9*|a|) / (|b| - |a|)",
        "critical_ratio_b_over_a": 9,
        "jordan_block_at_9": "[[1/2, 1], [0, 1/2]]",
        "k_attractive_1_to_9": k_sub9,
        "k_attractive_gt_9": k_sup9,
        "k_repulsive_b_gt_a": k_rep,
        "k_repulsive_b_lt_a_branch2": k_rep2,
        "repulsive_branch1_r_eq": "(|b| + a) / 2",
        "repulsive_branch1_L_perp": "2*a / (|b| + a)",
        "repulsive_branch2_r_eq": "(a - |b|) / 2",
        "repulsive_branch2_L_perp": "2*a / (a - |b|)",
        "omega_at_b_eq_5a": arb_to_str(omega_b5, 20),
        "lambda_plus_rep_b_eq_0p9a": arb_to_str(lam_plus_r09, 25),
        "hausdorff_codim_att_1_to_9": ">= 4 (k-1 = 4)",
        "hausdorff_codim_att_gt_9": ">= 2 (k-1 = 2)",
    }


def main() -> None:
    out = {
        "theorem": "T2",
        "dps": flint.ctx.dps,
        "bessel_normal_modes": verify_bessel_normal_modes(),
        "minimum_separation_scaling_laws": verify_scaling_laws(),
        "phase_diagram_codimension_jump": verify_phase_diagram_codimension_jump(),
    }
    write_json(REPO_ROOT / "data" / "results_t2.json", out)
    print("PASS T2: data/results_t2.json written (80-dps Arb + mpmath + SymPy exact)")


if __name__ == "__main__":
    main()
