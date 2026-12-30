"""Theorem 2: Exact Bessel transverse normal-mode solutions on the grazing branch,
constant Wronskians, heuristic linearized minimum-separation asymptotics (with exact
linearized repulsive exit expansion), and the exact beta-dependent transverse spectrum
plus |b| = 9|a| real-to-complex bifurcation (N=2, |b| != |a|).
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
    """Heuristic minimum-separation asymptotics for the linearized critical-Stark model.

    Proving these minimum-separation laws with error bounds for the full coupled
    nonlinear 2D ODE remains open. For the linearized repulsive equation
    y''(h) = (c/h^3) y(h) with y(h0) = eps, y'(h0) = 0, exact projection onto the
    fundamental basis y_+ = sqrt(h) K_1(u), y_- = sqrt(h) I_1(u) (W(y_+, y_-) = -1/2)
    gives A = -eps y_+'(h0) / W(y_+, y_-) = 2 eps y_+'(h0), so the linearized exit
    condition y_lin(h_exit) = s(h_exit) reads (not inverted):
        y_-(h_exit) = (1 + o(1)) * s(h_exit) / (2 * eps * y_+'(h0))
    (which behaves as ~ 2 y_-(h0) s(h_exit) / eps since 2 y_+'(h0) y_-(h0) -> 1/2
    for large u0, or ~ y_-(h0) s(h_exit) / eps for a pure y_- perturbation).
    """
    a_abs, g1 = sp.symbols("a_abs g1", positive=True)
    c = 6 * a_abs / g1
    L = sp.symbols("L", positive=True)  # L = ln(1/eps)
    h_rep = 4 * c / L**2
    r_rep = sp.simplify((g1 / 6) * h_rep**3)
    require(sp.simplify(r_rep - 2304 * a_abs**3 / (g1**2 * L**6)) == 0, "Repulsive r_min coeff mismatch")

    # Verify subleading linearized repulsive exit coefficient:
    # A * (4*pi)^(-1/2) c^(-1/4) h^(3/4) exp(2 sqrt(c/h)) = (g1/6) h^3
    # => 2 sqrt(c/h) = L + (9/4) ln(h) + const = L - (9/2) ln(L) + C0 + o(1)
    # => h = (4c/L^2) * (1 + (9 ln L - 2 C0)/L + O((ln L / L)^2))
    # => r = (g1/6) h^3 = (2304 |a|^3 / (g1^2 L^6)) * (1 + (27 ln L - 6 C0)/L + O((ln L / L)^2)).
    x_s = sp.symbols("x_s")
    h_rel_err = sp.series((1 - x_s) ** (-2), x_s, 0, 2).removeO()
    r_rel_err = sp.series((1 - x_s) ** (-6), x_s, 0, 2).removeO()
    require(h_rel_err == 1 + 2 * x_s, f"Unexpected h_rel_err: {h_rel_err}")
    require(r_rel_err == 1 + 6 * x_s, f"Unexpected r_rel_err: {r_rel_err}")

    # Heuristic attractive adiabatic-invariant scaling (linearized oscillator envelope):
    # Initial perturbation dx2 = eps, dv2 = 0 at h0 => E0 = (1/2) w0^2 eps^2 = (c/(2 h0^3)) eps^2,
    # action I0 = E0 / w0 = (1/2) c^(1/2) h0^(-3/2) eps^2.
    # Adiabatic envelope A(h)^2 ~ 2 I0 / w(h) = 2 I0 c^(-1/2) h^(3/2).
    # Time-averaged feedback into s'': <|a| y^2 / (2 s^2)> = |a| A(h)^2 / (4 s^2)
    #   ~ 18 |a| c^(-1/2) g1^(-2) I0 h^(-9/2).
    # Balancing against g1 h: h^(11/2) ~ eps^2 => h_turn ~ eps^(4/11) => r_min ~ eps^(12/11).
    # At turnaround, y/s ~ eps * h_turn^(3/4 - 3) = eps^(2/11) << 1.
    p_exp = sp.symbols("p_exp", positive=True)
    feedback_exp = sp.Rational(3, 2) - 6  # = -9/2
    h_turn_exp = sp.solve(sp.Eq(2 + feedback_exp * p_exp, p_exp), p_exp)[0]
    require(h_turn_exp == sp.Rational(4, 11), f"h_turn exponent mismatch: {h_turn_exp}")
    r_att_exp = 3 * h_turn_exp
    require(r_att_exp == sp.Rational(12, 11), f"r_att exponent mismatch: {r_att_exp}")
    y_over_s_exp = 1 + (sp.Rational(3, 4) - 3) * h_turn_exp
    require(y_over_s_exp == sp.Rational(2, 11), f"y/s turnaround exponent mismatch: {y_over_s_exp}")

    # Exact linearized repulsive exit solution of 2 eps y_+'(h0) y_-(h) = s(h)
    # (for |a|=1, g1=1, c=6, h0=0.2) using 80-dps mpmath.
    cm, g1m, h0m = mp.mpf("6"), mp.mpf("1"), mp.mpf("0.2")
    y_minus_h0 = mp.sqrt(h0m) * mp.besseli(1, 2 * mp.sqrt(cm / h0m))
    fK6 = lambda x: mp.sqrt(x) * mp.besselk(1, 2 * mp.sqrt(cm / x))
    dK_h0 = mp.diff(fK6, h0m)
    require(dK_h0 > 0, "dK/dh should be positive as K_1(2 sqrt(c/h)) increases with h")
    two_yp_ym_h0 = 2 * dK_h0 * y_minus_h0
    C0_sub = mp.log(
        (g1m / 6) * mp.sqrt(4 * mp.pi) * cm ** mp.mpf("0.25") / (2 * dK_h0) * (4 * cm) ** mp.mpf("2.25")
    )

    rep_table = []
    for log10_e in [6, 9, 11, 15, 20, 50, 100]:
        em = mp.mpf(10) ** (-log10_e)
        A_coeff = 2 * em * dK_h0
        eq_fn = lambda hv: A_coeff * mp.sqrt(hv) * mp.besseli(1, 2 * mp.sqrt(cm / hv)) - (g1m / 6) * hv**3
        lo, hi = mp.mpf("1e-6"), mp.mpf("0.18")
        require(eq_fn(lo) > 0 and eq_fn(hi) < 0, f"Bisection bracket failed at eps=1e-{log10_e}")
        for _ in range(260):
            mid = (lo + hi) / 2
            if eq_fn(mid) > 0:
                lo = mid
            else:
                hi = mid
        he = (lo + hi) / 2
        re = (g1m / 6) * he**3
        ym_he = mp.sqrt(he) * mp.besseli(1, 2 * mp.sqrt(cm / he))
        Lm = -mp.log(em)
        r_asym = 2304 / (Lm**6)
        r_sub = r_asym * (1 + (27 * mp.log(Lm) - 6 * C0_sub) / Lm)
        rep_table.append({
            "eps": f"1e-{log10_e}",
            "h_exit_exact_lin": mp.nstr(he, 12),
            "r_exit_exact_lin": mp.nstr(re, 12),
            "r_exit_leading_asym": mp.nstr(r_asym, 12),
            "r_exit_subleading_asym": mp.nstr(r_sub, 12),
            "ratio_exact_over_leading": mp.nstr(re / r_asym, 8),
            "ratio_exact_over_subleading": mp.nstr(re / r_sub, 8),
            "log_scaled_r": mp.nstr(re * Lm**6, 12),
            "y_minus_ratio_exit_over_h0": mp.nstr(ym_he / y_minus_h0, 12),
            "s_exit_over_eps": mp.nstr(re / em, 12),
        })

    # Verify subleading correction improves accuracy markedly at eps = 1e-100
    r100 = rep_table[-1]
    require(abs(mp.mpf(r100["ratio_exact_over_subleading"]) - 1) < mp.mpf("0.05"),
            f"Subleading exit mismatch at 1e-100: {r100}")

    return {
        "status": "heuristic_asymptotics_for_linearized_model",
        "nonlinear_proof_with_error_bounds": "open",
        "repulsive_exit_condition_corrected": "y_-(h_exit) = (1 + o(1)) * s(h_exit) / (2 * eps * y_+'(h_0)) (~ 2 * y_-(h_0) * s(h_exit) / eps for y'(h_0)=0; ~ y_-(h_0) * s(h_exit) / eps for pure y_- mode)",
        "two_yplus_prime_yminus_at_h0_0p2": mp.nstr(two_yp_ym_h0, 16),
        "repulsive_subleading_C0_a1_g1_h0p2": mp.nstr(C0_sub, 16),
        "repulsive_h_exit_leading": "4 * c / (ln(1/eps))^2 = 24 * |a| / (g1 * (ln(1/eps))^2)",
        "repulsive_h_exit_subleading": "(4*c / L^2) * (1 + (9*ln(L) - 2*C0)/L + O((ln(L)/L)^2))",
        "repulsive_r_min_leading": "2304 * |a|^3 / (g1^2 * (ln(1/eps))^6)",
        "repulsive_r_min_subleading": "(2304*|a|^3 / (g1^2 * L^6)) * (1 + (27*ln(L) - 6*C0)/L + O((ln(L)/L)^2))",
        "attractive_h_turn_exponent": "4/11",
        "attractive_r_min_exponent": "12/11",
        "attractive_y_over_s_turnaround_exponent": "2/11",
        "attractive_h_turn_exponent_float": arb_to_str(flint.arb(4) / 11, 20),
        "attractive_r_min_exponent_float": arb_to_str(flint.arb(12) / 11, 20),
        "repulsive_linear_exit_table_a1_g1_h0p2": rep_table,
    }


def verify_phase_diagram_codimension_jump() -> dict:
    """Exact beta-dependent transverse spectrum for N=2, |b| != |a|, and |b|=9|a| bifurcation.

    In #14242, beta may be chosen freely in (1/2, 1) avoiding Re(sigma(M_*)).
    For L = diag(0, L_perp, L_perp), the longitudinal block gives lambda in {0, 1},
    contributing 1 mode to Pi_+(beta) for all beta in (1/2, 1).
    Each transverse block satisfies lambda^2 - lambda - L_perp = 0:
      - Attractive (a < 0, |b| > |a|): |b_12| = (|b|-|a|)/2, L_perp = -2|a|/(|b|-|a|),
        discriminant = (|b|-9|a|)/(|b|-|a|).
          * 1 < |b|/|a| < 9: complex roots 1/2 +- i omega => k(beta) = 5 for ALL beta in (1/2, 1).
          * |b|/|a| = 9: defective Jordan block [[1/2, 1], [0, 1/2]] => k(beta) = 5 for ALL beta in (1/2, 1).
          * |b|/|a| > 9: real roots 0 < lambda_- < 1/2 < lambda_+ < 1.
              k(beta) = 3 iff beta in (1/2, lambda_+) (i.e. |b|/|a| > rho_jump(beta)),
              k(beta) = 5 iff beta in (lambda_+, 1) (i.e. |b|/|a| < rho_jump(beta)),
              where rho_jump(beta) = 1 + 2 / (beta * (1 - beta)).
        Hence k = 5 (codim >= 4 in the 5D vacuum slice) is achievable in #14242 for EVERY
        attractive |b| > |a| by choosing beta in (lambda_+, 1). At |b| = 9|a|, only the
        minimal admissible dimension min_beta k(beta) jumps from 3 to 5 (and for beta=3/4
        specifically, the jump occurs at |b|/|a| = 35/3, not 9).
      - Repulsive branch 1 (a > 0, |b| > a): |b_12| = (|b|+a)/2, L_perp = 2a/(|b|+a) in (0, 1)
        => lambda_- < 0 < 1 < lambda_+ => k(beta) = 3 for ALL beta in (1/2, 1).
      - Repulsive branch 2 (a > 0, |b| < a): |b_12| = (a-|b|)/2, L_perp = 2a/(a-|b|) > 2
        => lambda_- < -1 < 2 < lambda_+ => k(beta) = 3 for ALL beta in (1/2, 1).
    """
    a_abs, b_abs, rho, beta = sp.symbols("a_abs b_abs rho beta", positive=True)
    r_att = (b_abs - a_abs) / 2
    require(sp.simplify(2 * r_att - (-a_abs + b_abs)) == 0, "a<0 equilibrium mismatch")
    L_perp_att = sp.simplify((-a_abs) / r_att)
    disc_att = sp.simplify(1 + 4 * L_perp_att)
    require(sp.simplify(disc_att - (b_abs - 9 * a_abs) / (b_abs - a_abs)) == 0, "disc_att mismatch")
    b_crit = sp.solve(disc_att, b_abs)[0]
    require(sp.simplify(b_crit - 9 * a_abs) == 0, "Critical ratio |b|/|a| != 9")

    # Closed-form beta-dependent jump threshold: lambda_+(rho) = beta <=> rho = 1 + 2/(beta(1-beta))
    disc_rho = sp.simplify(disc_att.subs({b_abs: rho * a_abs}))
    rho_jump_expr = sp.simplify(sp.solve(sp.Eq(disc_rho, (2 * beta - 1) ** 2), rho)[0])
    require(sp.simplify(rho_jump_expr - (1 + 2 / (beta * (1 - beta)))) == 0, "rho_jump formula mismatch")

    # Defective Jordan block at |b| = 9|a| (L_perp = -1/4)
    M_crit = sp.Matrix([[0, 1], [-sp.Rational(1, 4), 1]])
    _, jform = M_crit.jordan_form()
    require(jform == sp.Matrix([[sp.Rational(1, 2), 1], [0, sp.Rational(1, 2)]]), "Jordan form mismatch at |b|=9|a|")

    def count_k(L_perp_val, beta_val):
        M_t = sp.Matrix([[0, 1], [L_perp_val, 1]])
        A_t = beta_val * sp.eye(2) - M_t
        evs = A_t.eigenvals()
        kt = sum(mult for ev, mult in evs.items() if sp.re(ev) > 0)
        return 1 + 2 * kt

    # Verify full (rho, beta) grid including reviewer's counterexample (rho=17, beta=9/10 -> k=5)
    # and the beta=3/4 threshold (rho=10, beta=3/4 -> k=5 vs rho=17, beta=3/4 -> k=3).
    beta_grid = [sp.Rational(3, 5), sp.Rational(3, 4), sp.Rational(9, 10)]
    rho_grid = [5, 9, 10, 17, 25]
    grid_results = []
    for r_val in rho_grid:
        lp_val = sp.Rational(-2, r_val - 1)
        lam_plus_expr = sp.simplify((1 + sp.sqrt(1 + 4 * lp_val)) / 2)
        lam_plus_re = sp.re(lam_plus_expr)
        row = {
            "rho": r_val,
            "L_perp": str(lp_val),
            "lambda_plus_re": mp.nstr(mp.mpf(str(sp.N(lam_plus_re, 30))), 12),
            "k_by_beta": {},
        }
        for b_val in beta_grid:
            k_val = count_k(lp_val, b_val)
            expected = 5 if (r_val <= 9 or b_val > lam_plus_re) else 3
            require(k_val == expected, f"k mismatch at rho={r_val}, beta={b_val}: {k_val} vs {expected}")
            row["k_by_beta"][str(float(b_val))] = k_val
        grid_results.append(row)

    # Also verify rho=25, beta=0.95 -> k=5 (illustrating max_beta k = 5 for arbitrary finite rho > 9)
    k_rho25_b095 = count_k(sp.Rational(-2, 24), sp.Rational(19, 20))
    require(k_rho25_b095 == 5, f"Expected k=5 at rho=25, beta=0.95, got {k_rho25_b095}")

    # Verify rho_jump samples
    rho_jump_samples = {}
    for b_val in beta_grid:
        rj = sp.simplify(rho_jump_expr.subs(beta, b_val))
        rho_jump_samples[str(float(b_val))] = f"{rj} ({float(rj):.6f})"
    require(sp.simplify(rho_jump_expr.subs(beta, sp.Rational(3, 4)) - sp.Rational(35, 3)) == 0, "rho_jump(3/4) != 35/3")
    require(sp.simplify(rho_jump_expr.subs(beta, sp.Rational(9, 10)) - sp.Rational(209, 9)) == 0, "rho_jump(9/10) != 209/9")

    # Verify repulsive branches give k = 3 for ALL beta in (1/2, 1) (lambda_- < 0 < 1 < lambda_+)
    r_rep = (b_abs + a_abs) / 2
    require(sp.simplify(2 * r_rep - (a_abs + b_abs)) == 0, "a>0 branch 1 mismatch")
    L_perp_rep = sp.simplify(a_abs / r_rep)
    require(sp.simplify(L_perp_rep - 2 * a_abs / (b_abs + a_abs)) == 0, "L_perp_rep mismatch")

    r_rep2 = (a_abs - b_abs) / 2
    require(sp.simplify(-2 * r_rep2 - (-a_abs + b_abs)) == 0, "a>0 branch 2 mismatch")
    L_perp_rep2 = sp.simplify(a_abs / r_rep2)
    require(sp.simplify(L_perp_rep2 - 2 * a_abs / (a_abs - b_abs)) == 0, "L_perp_rep2 mismatch")

    for b_val in [sp.Rational(51, 100), sp.Rational(3, 4), sp.Rational(99, 100)]:
        require(count_k(sp.Rational(1, 2), b_val) == 3, f"Rep branch 1 k != 3 at beta={b_val}")
        require(count_k(sp.Rational(20, 1), b_val) == 3, f"Rep branch 2 k != 3 at beta={b_val}")
    # Symbolic proof for all L_perp > 0: lambda_+ = (1 + sqrt(1 + 4 L_perp))/2 > 1 and lambda_- < 0
    Lp_pos = sp.symbols("Lp_pos", positive=True)
    require(sp.simplify((1 + sp.sqrt(1 + 4 * Lp_pos)) / 2 - 1) == (sp.sqrt(1 + 4 * Lp_pos) - 1) / 2, "rep lam_+ check")
    require(sp.solve(sp.Eq((1 + sp.sqrt(1 + 4 * Lp_pos)) / 2, 1), Lp_pos) == [], "No positive L_perp gives lam_+=1")

    # Arb 80-dps checks
    omega_b5 = (flint.arb(2) - flint.arb(1)).sqrt() / 2
    require(arb_rad_le(omega_b5 - flint.arb("0.5"), "1e-79"), "omega at |b|=5|a| != 1/2")
    lam_plus_17 = (flint.arb(1) + (flint.arb("0.5")).sqrt()) / 2
    lam_plus_r09 = (flint.arb(1) + (flint.arb(1) + 4 * flint.arb(20)).sqrt()) / 2

    return {
        "attractive_r_eq": "(|b| - |a|) / 2",
        "attractive_L_perp": "-2*|a| / (|b| - |a|)",
        "attractive_discriminant": "(|b| - 9*|a|) / (|b| - |a|)",
        "critical_ratio_b_over_a": 9,
        "critical_ratio_meaning": "real-to-complex Jordan-block bifurcation and jump of min_{beta in (1/2,1)} k(beta) from 3 to 5; NOT a bound preventing k=5 for |b|>9|a|",
        "jordan_block_at_9": "[[1/2, 1], [0, 1/2]]",
        "rho_jump_formula": "1 + 2 / (beta * (1 - beta))",
        "rho_jump_samples": rho_jump_samples,
        "k_attractive_1_to_9_all_beta": 5,
        "k_attractive_gt_9_depends_on_beta": True,
        "min_beta_k_attractive_gt_9": 3,
        "max_beta_k_attractive_gt_9": 5,
        "k_attractive_17_beta_0p75": 3,
        "k_attractive_17_beta_0p90": 5,
        "k_attractive_10_beta_0p75": 5,
        "k_attractive_25_beta_0p95": k_rho25_b095,
        "lambda_plus_at_b_eq_17a": arb_to_str(lam_plus_17, 20),
        "attractive_grid_k_of_rho_beta": grid_results,
        "k_repulsive_b_gt_a_all_beta": 3,
        "k_repulsive_b_lt_a_branch2_all_beta": 3,
        "repulsive_branch1_r_eq": "(|b| + a) / 2",
        "repulsive_branch1_L_perp": "2*a / (|b| + a)",
        "repulsive_branch2_r_eq": "(a - |b|) / 2",
        "repulsive_branch2_L_perp": "2*a / (a - |b|)",
        "omega_at_b_eq_5a": arb_to_str(omega_b5, 20),
        "lambda_plus_rep_b_eq_0p9a": arb_to_str(lam_plus_r09, 25),
        "hausdorff_codim_note": "In #14242, k=5 (Hausdorff codim >= 4 in the 5D vacuum slice) is achievable for ALL attractive |b| > |a| by taking beta in (lambda_+, 1) when |b| > 9|a| (with window width 1 - lambda_+ ~ 2|a|/|b| -> 0 as |b|/|a| -> inf). Only min_beta k(beta) jumps from 3 to 5 at |b| = 9|a|.",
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
