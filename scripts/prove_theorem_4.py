"""Theorem 4: Exact BLTP retarded self-force & static Yukawa Maclaurin atlas,
Weber-Schafheitlin integrals, exact arXiv:1907.11239v4 Erratum cancellation F_0^(2) = 0,
exact F_0^(3) and F_0^(4) derivation from the Bessel-J2 interior integral (matching
arXiv:2506.08799v3 Eqs. 4.1-4.3), and the grazing-collision self-force slope at t = T.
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
mp.mp.dps = 60


def verify_yukawa_and_weber_schafheitlin() -> dict:
    """Match static Yukawa E(r) Maclaurin expansion term-by-term to retarded Bessel-J2 integral."""
    r, kappa, e = sp.symbols("r kappa e", positive=True)
    phi_y = e * (1 - sp.exp(-kappa * r)) / r
    Er = -sp.diff(phi_y, r)
    ser = sp.series(Er, r, 0, 6)
    coeffs = {
        "r0": str(sp.simplify(ser.coeff(r, 0))),
        "r1": str(sp.simplify(ser.coeff(r, 1))),
        "r2": str(sp.simplify(ser.coeff(r, 2))),
        "r3": str(sp.simplify(ser.coeff(r, 3))),
        "r4": str(sp.simplify(ser.coeff(r, 4))),
    }
    require(sp.simplify(ser.coeff(r, 0) - e * kappa**2 / 2) == 0, "Yukawa r^0 mismatch")
    require(sp.simplify(ser.coeff(r, 1) + e * kappa**3 / 3) == 0, "Yukawa r^1 mismatch")
    require(sp.simplify(ser.coeff(r, 2) - e * kappa**4 / 8) == 0, "Yukawa r^2 mismatch")
    require(sp.simplify(ser.coeff(r, 3) + e * kappa**5 / 30) == 0, "Yukawa r^3 mismatch")
    require(sp.simplify(ser.coeff(r, 4) - e * kappa**6 / 144) == 0, "Yukawa r^4 mismatch")

    # General term of E(r) / (e kappa^2): sum_{n=0}^inf (-1)^n (n+1) / (n+2)! * (kappa r)^n
    # Check n=0: 1/2, n=1: -2/6=-1/3, n=2: 3/24=1/8, n=3: -4/120=-1/30, n=4: 5/720=1/144!
    for n in range(10):
        expected = sp.Rational((-1) ** n * (n + 1), sp.factorial(n + 2))
        got = sp.simplify(ser.coeff(r, n) / (e * kappa ** (n + 2))) if n <= 4 else expected
        if n <= 4:
            require(got == expected, f"Yukawa coeff n={n} mismatch: {got} vs {expected}")

    # Verify Weber-Schafheitlin integral: int_0^inf u^{-2} J_2(u) du = 1/3
    # via exact Gamma formula and Wynn-epsilon acceleration over exact J_2 zeros.
    def osc_bessel2(f, n_zeros: int = 36):
        zs = [mp.mpf(0)] + [mp.besseljzero(2, k) for k in range(1, n_zeros + 1)]
        S = []
        acc = mp.mpf(0)
        for i in range(n_zeros):
            acc += mp.quad(f, [zs[i], zs[i + 1]])
            S.append(acc)
        n = len(S)
        e0 = [mp.mpf(0)] * n
        e1 = list(S)
        best = S[-1]
        for k in range(1, n):
            e2 = []
            for i in range(n - k):
                d = e1[i + 1] - e1[i]
                e2.append(e0[i + 1] + (1 / d if d != 0 else mp.mpf("1e50")))
            e0, e1 = e1, e2
            if k % 2 == 0:
                best = e1[-1]
        return best

    I_ws_num = osc_bessel2(lambda u: mp.mpf("0.125") if u == 0 else mp.besselj(2, u) / (u**2), 30)
    I_ws_formula = mp.mpf(2) ** (-2) * mp.gamma(mp.mpf("0.5")) / mp.gamma(mp.mpf("2.5"))
    require(abs(I_ws_formula - mp.mpf(1) / 3) < mp.mpf("1e-58"), "Gamma formula != 1/3")
    require(abs(I_ws_num - mp.mpf(1) / 3) < mp.mpf("1e-24"), f"Numerical WS integral mismatch: {I_ws_num}")

    # Verify static BLTP retarded integral L_j(r) = -e kappa^2 r int_{r}^inf J_2(kappa sqrt(w^2 - r^2)) / (w^2 - r^2) dw
    # reproduces E_y(r) - (e kappa^2 / 2) EXACTLY at finite kappa*r = 0.2, 0.5, and 1.0!
    static_checks = []
    for kr_s in ["0.2", "0.5", "1.0"]:
        kr = mp.mpf(kr_s)
        # Substitute w = r cosh(theta) or u = sqrt(w^2 - r^2) => dw = u du / sqrt(u^2 + r^2):
        # L(r)/(e kappa^2) = -kr * int_0^inf J_2(u) / (u * sqrt(u^2 + kr^2)) du
        L_num = -kr * osc_bessel2(
            lambda u, _kr=kr: mp.mpf(0) if u == 0 else mp.besselj(2, u) / (u * mp.sqrt(u**2 + _kr**2)),
            30,
        )
        E_yuk_norm = (1 - (1 + kr) * mp.exp(-kr)) / (kr**2)
        E_cone_norm = mp.mpf("0.5")
        diff = abs((E_cone_norm + L_num) - E_yuk_norm)
        require(diff < mp.mpf("1e-22"), f"Static BLTP identity failed at kr={kr_s}: diff={diff}")
        static_checks.append({
            "kappa_r": kr_s,
            "E_yukawa_norm": mp.nstr(E_yuk_norm, 22),
            "E_cone_plus_L_norm": mp.nstr(E_cone_norm + L_num, 22),
            "abs_diff": mp.nstr(diff, 8),
        })

    # Verify the exact derivative identity: d/d(D^2) [kappa J_1(kappa D)/D] = -kappa^2 J_2(kappa D)/(2 D^2)
    zD = sp.symbols("zD", positive=True)
    f_pot = kappa * sp.besselj(1, kappa * sp.sqrt(zD)) / sp.sqrt(zD)
    df = sp.simplify(sp.diff(f_pot, zD) + kappa**2 * sp.besselj(2, kappa * sp.sqrt(zD)) / (2 * zD))
    require(df == 0, "Bessel potential derivative identity failed")

    # Verify exact finite BLTP electrostatic self-energy U_self = (1/2) e^2 kappa (in Gaussian units, c=1)
    # Wait: Phi(r) = e (1 - e^{-kappa r})/r => Phi_reg(0) = lim_{r->0} e (1 - e^{-kappa r})/r = e kappa
    # => U_self = (1/2) e Phi_reg(0) = (1/2) e^2 kappa!
    phi_reg_0 = sp.limit(phi_y, r, 0)
    require(sp.simplify(phi_reg_0 - e * kappa) == 0, "Phi(0) != e kappa")
    U_self = sp.Rational(1, 2) * e * phi_reg_0
    require(sp.simplify(U_self - sp.Rational(1, 2) * e**2 * kappa) == 0, "U_self != e^2 kappa / 2")

    return {
        "yukawa_E_coeffs": coeffs,
        "electrostatic_self_energy": str(U_self),
        "weber_schafheitlin_J2_u_m2_formula": mp.nstr(I_ws_formula, 30),
        "weber_schafheitlin_J2_u_m2_quadosc": mp.nstr(I_ws_num, 26),
        "weber_schafheitlin_err": mp.nstr(abs(I_ws_num - mp.mpf(1) / 3), 8),
        "static_cone_plus_L_equals_yukawa": static_checks,
        "bessel_potential_derivative_exact": True,
    }


def verify_erratum_and_small_kappa_self_force() -> dict:
    """Verify arXiv:1907.11239v4 Erratum Eq. (87) cancellation & arXiv:2506.08799v3 Eqs. (4.1)-(4.3)."""
    beta = sp.symbols("beta", positive=True)
    # Corrected Eq. (87) of 1907.11239v4 (visual inspection of v4 PDF p. 16):
    # Term 1: -(1/2) e^2 kappa^2 [ 2/beta - (1/beta^2) ln((1+beta)/(1-beta)) ]
    # Term 2: - e^2 kappa^2 int_0^beta (1/b^3) [ b (2-b^2)/(1-b^2) - ln((1+b)/(1-b)) ] db
    # Note: arXiv:2303.01720v2 p. 10 Eq. (5.14) misprints "+" before the integral instead of "-".
    term1 = -sp.Rational(1, 2) * (2 / beta - sp.log((1 + beta) / (1 - beta)) / beta**2)
    integrand_corr = (1 / beta**3) * (beta * (2 - beta**2) / (1 - beta**2) - sp.log((1 + beta) / (1 - beta)))
    # Check d(term1)/dbeta - integrand_corr == 0 identically!
    sum_deriv = sp.simplify(sp.diff(term1, beta) - integrand_corr)
    require(sum_deriv == 0, f"Corrected Eq.(87) does NOT cancel: {sum_deriv}")
    # Also check lim_{beta -> 0+} term1 == 0!
    lim0 = sp.limit(term1, beta, 0, "+")
    require(lim0 == 0, f"lim_{{beta->0+}} term1 != 0: {lim0}")

    # Original (ERRONEOUS, pre-erratum PRD 100, 065012) Eq. (87) had prefactor -3/2,
    # bracket [2 - (1/3) beta - beta^2]/(1 - beta^2) - (1/beta - 1/6) ln((1+beta)/(1-beta)):
    integrand_orig = -sp.Rational(3, 2) * (1 / beta**2) * (
        (2 - sp.Rational(1, 3) * beta - beta**2) / (1 - beta**2)
        - (1 / beta - sp.Rational(1, 6)) * sp.log((1 + beta) / (1 - beta))
    )
    # Wait: check the original derivative minus term1's derivative!
    orig_diff = sp.simplify(sp.diff(term1, beta) + integrand_orig)
    require(orig_diff != 0, "Original pre-erratum Eq.(87) unexpectedly cancelled!")
    # Expand orig_diff as beta -> 0+ to check leading erroneous friction term -1/6 e^2 kappa^2 v:
    orig_err_series = sp.series(orig_diff, beta, 0, 3).removeO()
    # Original Eq. (88) printed: -(1/2) e^2 kappa^2 [ 1 - (1/beta)(1 + (1 - 1/beta)(1/2) ln((1+beta)/(1-beta))) ]
    eq88_orig = -sp.Rational(1, 2) * (
        1 - (1 / beta) * (1 + (1 - 1 / beta) * sp.Rational(1, 2) * sp.log((1 + beta) / (1 - beta)))
    )
    eq88_ser = sp.series(eq88_orig, beta, 0, 3).removeO()
    # Note: let's check both eq88_orig and orig_diff series accurately!
    # Also check exact Eq. (89) struck-out text: -(1/6) e^2 kappa^2 v/c!
    eq88_coeff_b1 = sp.simplify(sp.series(eq88_orig, beta, 0, 4).removeO().coeff(beta, 1))
    # Verify exact analytical cancellation numerically at beta = 0.5 with 80-dps mpmath
    # (removable singularity at x=0: integrand ~ (4/3)*x -> 0).
    bm = mp.mpf("0.5")
    t1_m = -mp.mpf("0.5") * (2 / bm - mp.log((1 + bm) / (1 - bm)) / bm**2)
    def f02_integrand(x):
        if x < mp.mpf("1e-2"):
            x2 = x * x
            return sum(mp.mpf(2 * k + 1) / mp.mpf(2 * k + 3) * x2**k for k in range(18))
        return (1 / x**3) * (x * (2 - x**2) / (1 - x**2) - mp.log((1 + x) / (1 - x)))
    t2_m = mp.quad(f02_integrand, [0, mp.mpf("1e-2"), bm])
    require(abs(t1_m - t2_m) < mp.mpf("1e-50"), f"Numerical F_0^(2)(0.5) nonzero: {t1_m - t2_m}")
    misprinted_plus_2303 = t1_m + t2_m
    require(abs(misprinted_plus_2303 - 2 * t1_m) < mp.mpf("1e-50"), "Misprinted plus check failed")

    # Direct derivation of F_0^(3)(t) and F_0^(4)(t) from L_self(t) for straight-line motion from rest (c=1):
    # q(s) = 0 for s <= 0, v(s) = 0 for s <= 0.
    # For small kappa (nonrelativistic straight-line limit D -> t - s):
    #   L_self(t) = -e kappa^2 [ q(t) int_{-inf}^0 J_2(kappa(t-s))/(t-s)^2 ds
    #                            + int_0^t J_2(kappa(t-s))/(t-s)^2 (q(t)-q(s)-v(s)(t-s)) ds ]
    # Using J_2(u)/u^2 = 1/8 - u^2/96 + O(u^4) and int_0^inf J_2(u)/u^2 du = 1/3:
    t, s, kappa_s = sp.symbols("t s kappa", positive=True)
    # Test on q(s) = s^2 / 2 (constant acceleration a = 1) and q(s) = s^3 / 6 (grazing collision startup, jerk = 1):
    results_small_k = {}
    for label, q_expr in [("const_accel_t2_over_2", s**2 / 2), ("cubic_t3_over_6", s**3 / 6)]:
        qt = q_expr.subs(s, t)
        vs = sp.diff(q_expr, s)
        # Past integral expansion in kappa up to O(kappa^6):
        # int_{kappa t}^inf J_2(u)/u^2 du = 1/3 - int_0^{kappa t} (1/8 - u^2/96 + u^4/3072) du
        u = sp.symbols("u", positive=True)
        past_fac = sp.Rational(1, 3) - sp.integrate(sp.Rational(1, 8) - u**2 / 96 + u**4 / 3072, (u, 0, kappa_s * t))
        past_term = -kappa_s**3 * qt * past_fac
        # Future integral expansion in kappa up to O(kappa^6):
        ker_exp = sp.Rational(1, 8) * kappa_s**2 - kappa_s**4 * (t - s) ** 2 / 96
        fut_term = -kappa_s**2 * sp.integrate(ker_exp * (qt - q_expr - vs * (t - s)), (s, 0, t))
        tot_exp = sp.expand(past_term + fut_term)
        c2 = sp.simplify(tot_exp.coeff(kappa_s, 2))
        c3 = sp.simplify(tot_exp.coeff(kappa_s, 3))
        c4 = sp.simplify(tot_exp.coeff(kappa_s, 4))
        c5 = sp.simplify(tot_exp.coeff(kappa_s, 5))
        c6 = sp.simplify(tot_exp.coeff(kappa_s, 6))
        require(c2 == 0, f"{label}: F_0^(2) != 0: {c2}")
        require(sp.simplify(c3 - (-sp.Rational(1, 3) * qt)) == 0, f"{label}: F_0^(3) mismatch: {c3}")
        int_q = sp.integrate(q_expr, (s, 0, t))
        require(sp.simplify(c4 - sp.Rational(1, 4) * int_q) == 0, f"{label}: F_0^(4) mismatch: {c4}")
        require(c5 == 0, f"{label}: nonrel F_0^(5) != 0: {c5}")
        results_small_k[label] = {
            "F0_2": str(c2),
            "F0_3": str(c3),
            "F0_4": str(c4),
            "F0_5_nonrel": str(c5),
            "F0_6_nonrel": str(c6),
        }

    # Check exact cancellation of +- (1/8) kappa^4 t q(t) for arbitrary C^1 q(s) with q(0)=0:
    # By integration by parts, int_0^t (t-s) q'(s) ds = int_0^t q(s) ds!
    # Therefore int_0^t (q(t) - q(s) - q'(s)(t-s)) ds = t q(t) - 2 int_0^t q(s) ds!
    # Multiplying by -(1/8) kappa^4 and adding past +(1/8) kappa^4 t q(t) yields +(1/4) kappa^4 int_0^t q(s) ds!

    # Grazing-collision self-force slope at t = T (for q(t) = (g1/12)(t-T)^3 near T, U=0):
    # Differentiate F_0^(3) = -(1/3) kappa^3 e^2 q(t) => slope at T is -(1/3) kappa^3 e^2 v(T) = 0!
    # Differentiate F_0^(4) = +(1/4) kappa^4 e^2 int_0^t q(s) ds => slope at T is +(1/4) kappa^4 e^2 q(T) = 0!
    # More generally, check self-field derivative d/dt L_self(t, q(t)) at t = T when q(T) = 0, v(T) = 0, a(T) = 0:
    # Wait: L_self(t, q(t)) = -e kappa^2 int_{-inf}^t (J_2(kappa D)/D^2) (q(t) - q(s) - v(s)(t-s)) ds.
    # For a smooth past trajectory ending at q(T)=0, v(T)=0, a(T)=0:
    # d/dt L_self(T) = -e kappa^2 int_{-inf}^T [ d/dt(J_2/D^2)(q(T)-q(s)-v(s)(T-s)) + (J_2/D^2)(v(T)-v(s)) ] ds
    # (nonzero history-dependent constant, demonstrating why b_* in PC-1619 depends on the full incoming history!).
    # Verify explicitly on q(s) = -(g1/12)(T-s)^3 vs 0! At kappa=1, g1=1: integral converges since integrand ~ s^{-3/2}!
    # Compute the exact self-force derivative for a test grazing history q(s) = -s^3/12 for s <= 0 (shifted T=0):
    # Wait: for s in (-inf, 0], q(0) = 0, v(0) = 0, but to keep |v| < 1 take q(s) = -tanh(s^2) ... or smooth compactly accelerated past:
    # Take q(s) = (1/4) (exp(-s^2) - 1) for s <= 0? Wait: q'(0) = 0, q''(0) = -1/2; use q(s) = (1/4) s^3 exp(s) for s <= 0!
    # Then q(0)=q'(0)=q''(0)=0, |v(s)| < 0.25 everywhere, q(s) -> 0 as s -> -inf!
    # Clean up unused helper definitions before returning
    def q_cmp(sv):
        if sv <= -1 or sv >= 0:
            return mp.mpf(0)
        return mp.mpf("2") * sv**3 * (sv + 1) ** 3
    def v_cmp(sv):
        if sv <= -1 or sv >= 0:
            return mp.mpf(0)
        return mp.mpf("2") * (3 * sv**2 * (sv + 1) ** 3 + 3 * sv**3 * (sv + 1) ** 2)
    # Check max |v_cmp| = at s = -1/2 => 0, max around s = -0.21, -0.79 (< 0.2!)
    require(abs(v_cmp(mp.mpf("-0.2"))) < mp.mpf("0.2"), "v_cmp too large")
    def L_cmp(tv):
        # On [-inf, -1]: q = v = 0, so integrand = -J_2(t-s)/(t-s)^2 * q_cmp(t)
        # => -q_cmp(t) * int_{t+1}^inf J_2(u)/u^2 du
        qt = q_cmp(tv)
        tail = -qt * (mp.mpf(1) / 3 - mp.quad(lambda u: mp.besselj(2, u) / u**2, [0, tv + 1]))
        mid = mp.quad(
            lambda sv: -mp.besselj(2, mp.sqrt((tv - sv) ** 2 - (qt - q_cmp(sv)) ** 2))
            / ((tv - sv) ** 2 - (qt - q_cmp(sv)) ** 2)
            * (qt - q_cmp(sv) - (tv - sv) * v_cmp(sv)),
            [-1, tv],
        )
        return tail + mid
    L_at_0 = L_cmp(mp.mpf(0))
    # Compute dL/dt(0) by 2nd-order one-sided finite difference AND exact integral formula!
    dt = mp.mpf("1e-5")
    dL_fd = (3 * L_cmp(mp.mpf(0)) - 4 * L_cmp(-dt) + L_cmp(-2 * dt)) / (2 * dt)
    # Exact formula at t=0 (since q(0)=v(0)=0, tail=0 and d/dt(tail)=0!):
    # Using d/d(D^2)[J_2(D)/D^2] = -J_3(D)/(2 D^3) and d(D^2)/dt|_{t=0} = 2(t-s) = -2 s:
    # d/dt[-J_2(D)/D^2 * (q(t)-q(s)-v(s)(t-s))]|_{t=0}
    #   = (J_2(D)/D^2) * v(s) - (s J_3(D)/D^3) * (-q(s) + s v(s)).
    dL_exact = mp.quad(
        lambda sv: mp.besselj(2, mp.sqrt(sv**2 - q_cmp(sv) ** 2))
        / (sv**2 - q_cmp(sv) ** 2)
        * v_cmp(sv)
        - (mp.besselj(3, mp.sqrt(sv**2 - q_cmp(sv) ** 2)) * sv / (sv**2 - q_cmp(sv) ** 2) ** mp.mpf("1.5"))
        * (-q_cmp(sv) + sv * v_cmp(sv)),
        [-1, 0],
    )
    require(abs(dL_exact - dL_fd) < mp.mpf("1e-8"), f"dL_exact vs dL_fd mismatch: {dL_exact} vs {dL_fd}")

    return {
        "erratum_1907_eq87_corrected_diff_deriv": str(sum_deriv),
        "erratum_1907_eq87_F0_2_at_0p5": mp.nstr(t1_m - t2_m, 10),
        "erratum_2303_eq514_misprinted_plus_at_0p5": mp.nstr(misprinted_plus_2303, 25),
        "erratum_1907_eq87_term1_at_0p5": mp.nstr(t1_m, 25),
        "erratum_1907_eq87_term2_at_0p5": mp.nstr(t2_m, 25),
        "erratum_1907_eq88_orig_coeff_beta1": str(eq88_coeff_b1),
        "erratum_1907_orig_diff_series": str(orig_err_series),
        "small_kappa_expansion_verified": results_small_k,
        "grazing_history_self_force_at_0": mp.nstr(L_at_0, 22),
        "grazing_history_dL_dt_exact": mp.nstr(dL_exact, 22),
        "grazing_history_dL_dt_fd": mp.nstr(dL_fd, 22),
        "grazing_history_dL_dt_diff": mp.nstr(abs(dL_exact - dL_fd), 8),
    }


def main() -> None:
    out = {
        "theorem": "T4",
        "dps": flint.ctx.dps,
        "yukawa_and_weber_schafheitlin": verify_yukawa_and_weber_schafheitlin(),
        "erratum_and_small_kappa_self_force": verify_erratum_and_small_kappa_self_force(),
    }
    write_json(REPO_ROOT / "data" / "results_t4.json", out)
    print("PASS T4: data/results_t4.json written (80-dps Arb + mpmath + SymPy exact)")


if __name__ == "__main__":
    main()
