"""Theorem 1: N=2 |a|=|b| critical-balance structure, 1D threshold,
sign obstruction (g_1 < 0), and exact O(h^3..h^6) grazing normal form.

Every identity is verified symbolically with SymPy and numerically with
80-dps python-flint Arb ball arithmetic (no float tolerances for identities).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _guard import REPO_ROOT, arb_rad_le, arb_to_str, enforce_unoptimized, require, write_json

enforce_unoptimized()

import flint
import sympy as sp

flint.ctx.dps = 80


def verify_1d_symmetric_reduction() -> dict:
    """Exact 1D symmetric opposite-charge BLTP threshold E_crit = kappa^2 e / 2."""
    kappa, e, m, z, Ez = sp.symbols("kappa e m z E_z", positive=True)
    # In Gaussian units, c = 1, K = kappa^2 / 2.
    # Particle 1: q1 = +z, e1 = +e, m1 = m. Particle 2: q2 = -z, e2 = -e, m2 = m.
    # Cone field of particle 2 at particle 1 (n = +1, v = 0 at U = 0):
    K = kappa**2 / 2
    E_cone_2_at_1 = K * (-e)  # -kappa^2 e / 2 (attractive, along -x)
    # Total acceleration of particle 1: z'' = (e/m) * (E_cone_2_at_1 + E_z)
    acc_1 = sp.simplify((e / m) * (E_cone_2_at_1 + Ez))
    # Relative coordinate x = q1 - q2 = 2z; x'' = 2 z'' = a + b with a = -kappa^2 e^2 / m, b = 2 e E_z / m
    a_sym = -kappa**2 * e**2 / m
    b_sym = 2 * e * Ez / m
    require(sp.simplify(2 * acc_1 - (a_sym + b_sym)) == 0, "1D symmetric balance mismatch")
    E_crit = sp.solve(a_sym + b_sym, Ez)[0]
    require(sp.simplify(E_crit - kappa**2 * e / 2) == 0, "E_crit != kappa^2 e / 2")

    # Verify E_crit is independent of bare mass m
    require(sp.diff(E_crit, m) == 0, "E_crit depends on m")

    # Verify static Yukawa potential field limit matches E_cone_2_at_1
    r = sp.symbols("r", positive=True)
    phi_y = (-e) * (1 - sp.exp(-kappa * r)) / r
    Er_y = -sp.diff(phi_y, r)
    Er_series = sp.series(Er_y, r, 0, 5).removeO()
    require(sp.simplify(Er_series.subs(r, 0) - E_cone_2_at_1) == 0, "Yukawa r->0 mismatch")

    # Check 1D grazing expansion: x(T-h) = (g1/6) h^3 => z(T-h) = (g1/12) h^3
    h, g1 = sp.symbols("h g1", positive=True)
    g2, g3 = sp.symbols("g2 g3", real=True)
    # phi(h) = g1 h + g2 h^2 + g3 h^3; d^2/dh^2 x = phi(h), x(0)=x'(0)=x''(0)=0
    x_1d = g1 * h**3 / 6 + g2 * h**4 / 12 + g3 * h**5 / 20
    require(sp.simplify(sp.diff(x_1d, h, 2) - (g1 * h + g2 * h**2 + g3 * h**3)) == 0, "1D grazing ODE fail")
    require(x_1d.subs(h, 0) == 0 and sp.diff(x_1d, h).subs(h, 0) == 0 and sp.diff(x_1d, h, 2).subs(h, 0) == 0,
            "1D grazing terminal conditions fail")

    # Perturbed 1D grazing trajectory under constant shift eps added at t0 = T - H (tau = H - h):
    # x_eps(h) = (g1/6) h^3 + (eps/2) (H - h)^2.
    # For eps = -delta < 0 (slightly more attractive), compute hit time h_hit and impact velocity.
    H, delta = sp.symbols("H delta", positive=True)
    # Leading balance (g1/6) h^3 = (delta/2) H^2 => h_hit ~ (3 delta H^2 / g1)^(1/3)
    h_lead = (3 * delta * H**2 / g1) ** sp.Rational(1, 3)
    lead_res = sp.simplify(g1 * h_lead**3 / 6 - delta * H**2 / 2)
    require(lead_res == 0, "1D attractive-shift hit scaling mismatch")
    # For eps > 0 (slightly more repulsive), compute turnaround minimum of (g1/6) h^3 + (eps/2)(H - h)^2
    eps = sp.symbols("eps", positive=True)
    x_rep = g1 * h**3 / 6 + eps * (H - h) ** 2 / 2
    # Strictly positive for all h >= 0 because both terms are nonnegative and cannot vanish simultaneously.
    require(x_rep.subs(h, 0) == eps * H**2 / 2, "x_rep(0) mismatch")
    require(x_rep.subs(h, H) == g1 * H**3 / 6, "x_rep(H) mismatch")

    # 1D critical bounce-then-hit for constant shift eps > 0 extended past T (t = T + s, s > 0):
    # x_eps(T+s) = -(g1/6) s^3 + (eps/2)(H + s)^2. Hit when (g1/6) s^3 ~ (eps/2) H^2 => s_hit ~ (3 eps H^2 / g1)^(1/3)
    s = sp.symbols("s", positive=True)
    s_lead = (3 * eps * H**2 / g1) ** sp.Rational(1, 3)
    require(sp.simplify(-g1 * s_lead**3 / 6 + eps * H**2 / 2) == 0, "1D bounce-hit scaling mismatch")
    # Velocity at s_hit (leading): dx/ds = -(g1/2) s^2 = -(g1/2)(3 eps H^2 / g1)^(2/3) < 0 (distinct velocity!)
    v_hit_lead = sp.simplify(-g1 * s_lead**2 / 2)
    v_hit_expected = -sp.Rational(1, 2) * g1**sp.Rational(1, 3) * (3 * eps * H**2) ** sp.Rational(2, 3)
    require(sp.powsimp(v_hit_lead - v_hit_expected, force=True) == 0, "1D bounce-hit velocity mismatch")

    # Arb 80-dps verification at benchmark (kappa=1, e=1, m=1, g1=1, H=1, eps=1e-6)
    ka = flint.arb("1")
    ea = flint.arb("1")
    ecrit_a = ka**2 * ea / 2
    require(arb_rad_le(ecrit_a - flint.arb("0.5"), "1e-79"), "Arb E_crit check failed")
    g1a, Ha, epsa = flint.arb("1"), flint.arb("1"), flint.arb("1e-6")
    # Exact positive root of -(1/6) s^3 + (1e-6/2)(1+s)^2 = 0 via Newton in Arb
    s_exact = (flint.arb("3") * epsa * Ha**2 / g1a) ** (flint.arb(1) / 3)
    for _ in range(15):
        fval = -g1a * s_exact**3 / 6 + epsa * (Ha + s_exact) ** 2 / 2
        fp = -g1a * s_exact**2 / 2 + epsa * (Ha + s_exact)
        s_exact = s_exact - fval / fp
    res_s = -g1a * s_exact**3 / 6 + epsa * (Ha + s_exact) ** 2 / 2
    require(arb_rad_le(res_s, "1e-75"), "Arb bounce-hit root residual too large")
    v_exact = -g1a * s_exact**2 / 2 + epsa * (Ha + s_exact)
    s_lead_a = (flint.arb("3") * epsa * Ha**2 / g1a) ** (flint.arb(1) / 3)
    v_lead_a = -g1a * s_lead_a**2 / 2
    ratio_s = s_exact / s_lead_a
    ratio_v = v_exact / v_lead_a

    # Also check exact zero-external-field head-on 1D collision time (constant -|a|):
    # x0 = 2 z0, x'' = -kappa^2 e^2 / m => T_0 = sqrt(2 x0 m / (kappa^2 e^2)), v_imp = -sqrt(2 x0 kappa^2 e^2 / m)
    x0 = sp.symbols("x0", positive=True)
    T0 = sp.sqrt(2 * x0 / (-a_sym))
    v_imp = -sp.sqrt(2 * x0 * (-a_sym))
    require(sp.simplify(x0 - (-a_sym) * T0**2 / 2) == 0, "Zero-field T0 identity fail")
    require(sp.simplify(v_imp - a_sym * T0) == 0, "Zero-field v_imp identity fail")

    return {
        "E_crit_formula": "kappa^2 * e / 2",
        "E_crit_mass_independent": True,
        "a_1d_symmetric": "-kappa^2 * e^2 / m",
        "b_1d_symmetric": "2 * e * E_z / m",
        "grazing_x_leading": "g1 * h^3 / 6",
        "grazing_z_leading": "g1 * h^3 / 12",
        "zero_field_T0_formula": "sqrt(2 * x0 * m) / (kappa * e)",
        "zero_field_v_imp_formula": "-kappa * e * sqrt(2 * x0 / m)",
        "bounce_hit_benchmark_params": {"g1": "1", "H": "1", "eps": "1e-6"},
        "bounce_hit_s_exact": arb_to_str(s_exact, 25),
        "bounce_hit_s_leading": arb_to_str(s_lead_a, 25),
        "bounce_hit_s_ratio": arb_to_str(ratio_s, 18),
        "bounce_hit_v_exact": arb_to_str(v_exact, 25),
        "bounce_hit_v_leading": arb_to_str(v_lead_a, 25),
        "bounce_hit_v_ratio": arb_to_str(ratio_v, 18),
        "bounce_hit_residual_le": "1e-75",
    }


def verify_sign_obstruction_identities() -> dict:
    """Verify exact identities powering the g_1 < 0 sign obstruction (both sigma_a = +1 and -1)."""
    # Attractive (sigma_a = -1): V(x) = |a|(|x| - x1) - phi(T-t) x1, with phi(h) = -|g1| h (g1 < 0).
    # Exact energy E(t) = (1/2)|v|^2 + |a|(|x| - x1) + |g1|(T-t) x1.
    # For x'' = -|a| x/|x| + (|a| - |g1|(T-t)) e1:
    # dE/dt = v . (-|a| x/|x| + (|a| - |g1|(T-t)) e1) + |a| (x.v/|x| - v1) - |g1| x1 + |g1|(T-t) v1
    #       = -|g1| x1.
    x1, x2, x3, v1, v2, v3, a_abs, g1_abs, h = sp.symbols(
        "x1 x2 x3 v1 v2 v3 a_abs g1_abs h", real=True
    )
    a_abs_p = sp.symbols("a_abs", positive=True)
    g1_abs_p = sp.symbols("g1_abs", positive=True)
    r = sp.sqrt(x1**2 + x2**2 + x3**2)
    # Time derivative along ODE (dh/dt = -1)
    ax1 = -a_abs_p * x1 / r + a_abs_p - g1_abs_p * h
    ax2 = -a_abs_p * x2 / r
    ax3 = -a_abs_p * x3 / r
    E_att = sp.Rational(1, 2) * (v1**2 + v2**2 + v3**2) + a_abs_p * (r - x1) + g1_abs_p * h * x1
    dE_dt = (
        v1 * ax1 + v2 * ax2 + v3 * ax3
        + a_abs_p * ((x1 * v1 + x2 * v2 + x3 * v3) / r - v1)
        + g1_abs_p * (-1) * x1 + g1_abs_p * h * v1
    )
    require(sp.simplify(dE_dt - (-g1_abs_p * x1)) == 0, "Attractive energy identity failed")

    # Running-maximum integral identity for any power-law test x1(T-r) = r^p (p > 0):
    # h * x1(T-h) - int_0^h x1(T-r) dr = (p / (p + 1)) h^(p+1) > 0.
    p = sp.symbols("p", positive=True)
    hp, r_int = sp.symbols("hp r_int", positive=True)
    gap = sp.simplify(hp * hp**p - sp.integrate(r_int**p, (r_int, 0, hp)))
    require(sp.simplify(gap - (p / (p + 1)) * hp ** (p + 1)) == 0, "Running-max power identity failed")

    # Verify r - x1 = (x2^2 + x3^2) / (r + x1) >= 0 identically
    rho2 = x2**2 + x3**2
    diff_pot = sp.simplify((r - x1) * (r + x1) - rho2)
    require(diff_pot == 0, "r - x1 algebraic identity failed")

    # Repulsive (sigma_a = +1): phi(h) = +|g1| h > 0 (since g1 = -phi1 < 0).
    # d^2 x1 / dt^2 = |a| (1 + x1/r) + |g1| h >= |g1| h.
    # Verify 1 + x1/r = (x2^2 + x3^2) / (r * (r - x1)) >= 0
    sum_pot = sp.simplify((r + x1) * (r - x1) - rho2)
    require(sum_pot == 0, "1 + x1/r algebraic identity failed")

    # Full-BLTP lower bound integration check for repulsive sigma_a = +1:
    # If x1'' >= (phi1/2) h on [T-H, T), with x1(T) = x1'(T) = 0:
    # x1'(T-h) <= -(phi1/4) h^2, x1(T-h) >= +(phi1/12) h^3 > 0!
    phi1 = sp.symbols("phi1", positive=True)
    tau = sp.symbols("tau", positive=True)
    v_bnd = -sp.integrate(phi1 * tau / 2, (tau, 0, hp))
    x_bnd = -sp.integrate(v_bnd.subs(hp, tau), (tau, 0, hp))
    require(sp.simplify(v_bnd + phi1 * hp**2 / 4) == 0, "Repulsive v bound fail")
    require(sp.simplify(x_bnd - phi1 * hp**3 / 12) == 0, "Repulsive x bound fail")

    # Verify 3D attractive energy residual identity for g1 > 0 grazing branch:
    # E_att(T-h) = (1/2) v1^2 - g1 h x1 + E_perp, where E_perp = (1/2) |v_perp|^2 + |a|(r - x1)
    # On leading solution x1 = g1 h^3 / 6, v1 = -g1 h^2 / 2, E_tot = -int_0^h g1 x1(r) dr = -g1^2 h^4 / 24:
    # E_perp = -g1^2 h^4 / 24 + g1 h (g1 h^3 / 6) - (1/2)(g1 h^2 / 2)^2 = 0 EXACTLY!
    g1p = sp.symbols("g1p", positive=True)
    x1_l = g1p * hp**3 / 6
    v1_l = -g1p * hp**2 / 2
    E_tot_l = -sp.integrate(g1p * (g1p * tau**3 / 6), (tau, 0, hp))
    E_perp_l = sp.simplify(E_tot_l + g1p * hp * x1_l - sp.Rational(1, 2) * v1_l**2)
    require(E_perp_l == 0, "Leading E_perp cancellation failed")

    # Check Arb 80-dps numerical value of exact cancellation coefficient
    c_cancel = flint.arb(-1) / 24 + flint.arb(1) / 6 - flint.arb(1) / 8
    require(arb_rad_le(c_cancel, "1e-79"), "Arb E_perp cancellation nonzero")

    return {
        "attractive_dE_dt": "-|g1| * x1",
        "running_max_gap_power_law": "(p / (p + 1)) * h^(p+1)",
        "repulsive_v_lower_bound": "-(phi1 / 4) * h^2",
        "repulsive_x_lower_bound": "(phi1 / 12) * h^3",
        "grazing_E_tot_leading": "-g1^2 * h^4 / 24",
        "grazing_E_perp_leading_coeff": arb_to_str(c_cancel, 20),
        "grazing_E_perp_order": "O(h^5)",
        "grazing_x_perp_energy_bound": "O(h^4)",
    }


def verify_grazing_normal_form() -> dict:
    """Exact asymptotic series for 3D critical-Stark BLTP ODE up to O(h^8) (x_par) and O(h^7) (x_perp).

    ODE in remaining time h = T - t (d^2/dt^2 = d^2/dh^2):
      x'' = sigma_a * |a| * x / |x| + (|a| + phi(h)) e1 + b_perp(h)
    with phi(h) = -sigma_a * (g1 h + g2 h^2 + g3 h^3), b_perp(h) = beta1 h + beta2 h^2.
    For attractive (sigma_a = -1): x_par = s_par > 0, x_perp = s_perp.
    For repulsive (sigma_a = +1): x_par = -s_par < 0, x_perp = s_perp.
    Verify exact coefficients including the nonlinear beta1^2 / |a| feedback into x_par!
    """
    h, g1, g2, g3, a_abs, beta1, beta2 = sp.symbols(
        "h g1 g2 g3 a_abs beta1 beta2", positive=True
    )

    def ser_mul(A: dict, B: dict, max_deg: int) -> dict:
        out: dict[int, sp.Expr] = {}
        for i, a in A.items():
            if i > max_deg or a == 0:
                continue
            for j, b in B.items():
                if i + j > max_deg or b == 0:
                    continue
                k = i + j
                out[k] = out.get(k, sp.Integer(0)) + a * b
        return {k: sp.cancel(v) for k, v in out.items() if v != 0}

    def ser_add(A: dict, B: dict, sign: int = 1) -> dict:
        keys = set(A) | set(B)
        out = {}
        for k in keys:
            v = sp.cancel(A.get(k, sp.Integer(0)) + sign * B.get(k, sp.Integer(0)))
            if v != 0:
                out[k] = v
        return out

    def ser_scale(A: dict, c) -> dict:
        return {k: sp.cancel(c * v) for k, v in A.items() if v != 0}

    def ser_inv(A: dict, max_deg: int) -> dict:
        # Invert A(h) = a0 + sum_{k>=1} a_k h^k mod h^(max_deg+1) via exact recurrence.
        a0 = A[0]
        inv = {0: sp.cancel(1 / a0)}
        for k in range(1, max_deg + 1):
            s = sum(A.get(j, sp.Integer(0)) * inv[k - j] for j in range(1, k + 1) if (k - j) in inv)
            v = sp.cancel(-s / a0)
            if v != 0:
                inv[k] = v
        return inv

    def solve_normal_form(sigma_a: int):
        # For attractive (sigma_a = -1): s'' = |a|*(1 - inv_sqrt) + g(h), y'' = -|a|*u*inv_sqrt + beta(h)
        # For repulsive  (sigma_a = +1): s'' = -|a|*(1 - inv_sqrt) + g(h), y'' = +|a|*u*inv_sqrt + beta(h)
        # Store S_norm(h) = S(h)/h^3 = sum_{m=0}^4 s_{m+3} h^m, Y_norm(h) = Y(h)/h^3 = sum_{m=1}^4 y_{m+3} h^m.
        s_sym = {k: sp.Symbol(f"s{k}") for k in range(3, 8)}
        y_sym = {k: sp.Symbol(f"y{k}") for k in range(4, 8)}
        sol = {}
        S_n: dict[int, sp.Expr] = {}
        Y_n: dict[int, sp.Expr] = {}
        g_map = {1: g1, 2: g2, 3: g3}
        b_map = {1: beta1, 2: beta2}
        for deg in range(1, 6):
            if deg == 1:
                val_s = sp.cancel(g1 / 6)
                sol[s_sym[3]] = val_s
                S_n[0] = val_s
                val_y = sp.cancel(-sigma_a * val_s * beta1 / a_abs)
                sol[y_sym[4]] = val_y
                Y_n[1] = val_y
                continue
            inv_S = ser_inv(S_n, deg)
            u = ser_mul(Y_n, inv_S, deg)
            u2 = ser_mul(u, u, deg)
            u4 = ser_mul(u2, u2, deg)
            isq = ser_add(
                ser_add({0: sp.Integer(1)}, ser_scale(u2, -sp.Rational(1, 2))),
                ser_scale(u4, sp.Rational(3, 8)),
            )
            one_minus_isq = ser_add({0: sp.Integer(1)}, isq, sign=-1)
            rhs_s = ser_scale(one_minus_isq, -sigma_a * a_abs)
            cs_rhs = rhs_s.get(deg, sp.Integer(0)) + g_map.get(deg, sp.Integer(0))
            k_s = deg + 2
            val_s = sp.cancel(cs_rhs / (k_s * (k_s - 1)))
            sol[s_sym[k_s]] = val_s
            S_n[k_s - 3] = val_s
            if deg <= 4:
                inv_Sf = ser_inv(S_n, deg)
                u_f = ser_mul(Y_n, inv_Sf, deg)
                rhs_y = ser_scale(ser_mul(u_f, isq, deg), sigma_a * a_abs)
                k_y = deg + 3
                y_in_rhs = rhs_y.get(deg, sp.Integer(0)) + b_map.get(deg, sp.Integer(0))
                y_dd_coeff = sol.get(y_sym.get(deg + 2), sp.Integer(0)) * (deg + 2) * (deg + 1)
                val_y = sp.cancel((y_dd_coeff - y_in_rhs) * sol[s_sym[3]] / (sigma_a * a_abs))
                sol[y_sym[k_y]] = val_y
                Y_n[k_y - 3] = val_y
        # Independent exact residual check!
        inv_Sa = ser_inv(S_n, 5)
        u_a = ser_mul(Y_n, inv_Sa, 5)
        u2_a = ser_mul(u_a, u_a, 5)
        u4_a = ser_mul(u2_a, u2_a, 5)
        isq_a = ser_add(
            ser_add({0: sp.Integer(1)}, ser_scale(u2_a, -sp.Rational(1, 2))),
            ser_scale(u4_a, sp.Rational(3, 8)),
        )
        S_dd = {k - 2: sp.cancel(k * (k - 1) * sol[s_sym[k]]) for k in range(3, 8)}
        Y_dd = {k - 2: sp.cancel(k * (k - 1) * sol[y_sym[k]]) for k in range(4, 8)}
        rhs_s_chk = ser_add(ser_scale(ser_add({0: sp.Integer(1)}, isq_a, -1), -sigma_a * a_abs), g_map)
        rhs_y_chk = ser_add(ser_scale(ser_mul(u_a, isq_a, 4), sigma_a * a_abs), b_map)
        for d in range(1, 6):
            require(sp.cancel(S_dd.get(d, 0) - rhs_s_chk.get(d, 0)) == 0, f"sigma_a={sigma_a} Rs deg {d} nonzero")
        for d in range(1, 5):
            require(sp.cancel(Y_dd.get(d, 0) - rhs_y_chk.get(d, 0)) == 0, f"sigma_a={sigma_a} Ry deg {d} nonzero")
        return s_sym, y_sym, sol

    s_sym, y_sym, sol_map = solve_normal_form(-1)
    s_coeffs = {f"s{k}": str(sol_map[s_sym[k]]) for k in range(3, 8)}
    y_coeffs = {f"y{k}": str(sol_map[y_sym[k]]) for k in range(4, 8)}

    # Verify exact key closed forms (attractive, sigma_a = -1)
    require(sp.cancel(sol_map[s_sym[3]] - g1 / 6) == 0, "s3 mismatch")
    require(sp.cancel(sol_map[s_sym[4]] - (g2 / 12 + beta1**2 / (24 * a_abs))) == 0, "s4 mismatch")
    require(
        sp.cancel(sol_map[s_sym[5]] - (g3 / 20 + beta1 * beta2 / (20 * a_abs) - beta1**2 * g1 / (10 * a_abs**2))) == 0,
        "s5 mismatch",
    )
    require(sp.cancel(sol_map[y_sym[4]] - g1 * beta1 / (6 * a_abs)) == 0, "y4 mismatch")
    y5_pure = sp.cancel(sol_map[y_sym[5]].subs({g2: 0, g3: 0, beta2: 0}))
    require(sp.cancel(y5_pure - (beta1**3 - 8 * beta1 * g1**2) / (24 * a_abs**2)) == 0, f"y5_pure mismatch: {y5_pure}")
    y6_pure = sp.cancel(sol_map[y_sym[6]].subs({g2: 0, g3: 0, beta2: 0}))
    require(sp.cancel(y6_pure - (-43 * beta1**3 * g1 + 200 * beta1 * g1**3) / (180 * a_abs**3)) == 0, f"y6_pure mismatch: {y6_pure}")

    # Repulsive sigma_a = +1
    s_sym_r, y_sym_r, sol_rep = solve_normal_form(+1)
    require(sp.cancel(sol_rep[s_sym_r[4]] - (g2 / 12 - beta1**2 / (24 * a_abs))) == 0, "Repulsive s4 mismatch")
    require(
        sp.cancel(sol_rep[s_sym_r[5]] - (g3 / 20 - beta1 * beta2 / (20 * a_abs) - beta1**2 * g1 / (10 * a_abs**2))) == 0,
        "Repulsive s5 mismatch",
    )
    require(sp.cancel(sol_rep[y_sym_r[4]] - (-g1 * beta1 / (6 * a_abs))) == 0, "Repulsive y4 mismatch")
    y5_rep_pure = sp.cancel(sol_rep[y_sym_r[5]].subs({g2: 0, g3: 0, beta2: 0}))
    require(sp.cancel(y5_rep_pure - (beta1**3 - 8 * beta1 * g1**2) / (24 * a_abs**2)) == 0, f"Repulsive y5_pure mismatch: {y5_rep_pure}")
    y6_rep_pure = sp.cancel(sol_rep[y_sym_r[6]].subs({g2: 0, g3: 0, beta2: 0}))
    require(sp.cancel(y6_rep_pure - (43 * beta1**3 * g1 - 200 * beta1 * g1**3) / (180 * a_abs**3)) == 0, f"Repulsive y6_pure mismatch: {y6_rep_pure}")

    # Numerical 80-dps Arb evaluation at benchmark (|a|=1, g1=1, g2=0, g3=0, beta1=1/2, beta2=0)
    subs_bench = {a_abs: sp.Integer(1), g1: sp.Integer(1), g2: sp.Integer(0), g3: sp.Integer(0),
                  beta1: sp.Rational(1, 2), beta2: sp.Integer(0)}
    h_test = flint.arb("0.05")
    def eval_series_arb(sol_d, syms, ks):
        tot = flint.arb(0)
        for k in ks:
            rat = sp.Rational(sol_d[syms[k]].subs(subs_bench))
            tot += (flint.arb(int(rat.p)) / flint.arb(int(rat.q))) * (h_test**k)
        return tot
    s_att_val = eval_series_arb(sol_map, s_sym, range(3, 8))
    y_att_val = eval_series_arb(sol_map, y_sym, range(4, 8))
    s_rep_val = eval_series_arb(sol_rep, s_sym_r, range(3, 8))
    y_rep_val = eval_series_arb(sol_rep, y_sym_r, range(4, 8))

    # Check exact ODE residual of truncated series at h = 0.05 (should be O(h^5) ~ 3e-7 for s'' and O(h^4) ~ 6e-6 for y'')
    def deriv2_arb(sol_d, syms, ks):
        tot = flint.arb(0)
        for k in ks:
            rat = sp.Rational(sol_d[syms[k]].subs(subs_bench))
            tot += flint.arb(k * (k - 1)) * (flint.arb(int(rat.p)) / flint.arb(int(rat.q))) * (h_test ** (k - 2))
        return tot

    r_att = (s_att_val**2 + y_att_val**2).sqrt()
    res_s_att = deriv2_arb(sol_map, s_sym, range(3, 8)) - (1 - s_att_val / r_att) - h_test
    res_y_att = deriv2_arb(sol_map, y_sym, range(4, 8)) + y_att_val / r_att - flint.arb("0.5") * h_test
    require(arb_rad_le(res_s_att, "1e-5"), f"res_s_att large: {res_s_att}")
    require(arb_rad_le(res_y_att, "1e-4"), f"res_y_att large: {res_y_att}")

    return {
        "attractive_s_coeffs": s_coeffs,
        "attractive_y_coeffs": y_coeffs,
        "repulsive_s4": str(sol_rep[s_sym_r[4]]),
        "repulsive_s5": str(sol_rep[s_sym_r[5]]),
        "repulsive_y4": str(sol_rep[y_sym_r[4]]),
        "attractive_y5_pure": str(y5_pure),
        "repulsive_y5_pure": str(y5_rep_pure),
        "repulsive_y6_pure": str(y6_rep_pure),
        "attractive_y6_pure": str(y6_pure),
        "benchmark_params": {"a_abs": "1", "g1": "1", "beta1": "1/2", "h": "0.05"},
        "benchmark_s_att": arb_to_str(s_att_val, 25),
        "benchmark_y_att": arb_to_str(y_att_val, 25),
        "benchmark_s_rep": arb_to_str(s_rep_val, 25),
        "benchmark_y_rep": arb_to_str(y_rep_val, 25),
        "benchmark_res_s_att": arb_to_str(res_s_att, 12),
        "benchmark_res_y_att": arb_to_str(res_y_att, 12),
        "symbolic_residuals_zero": True,
    }


def main() -> None:
    out = {
        "theorem": "T1",
        "dps": flint.ctx.dps,
        "symmetric_1d_reduction": verify_1d_symmetric_reduction(),
        "sign_obstruction_identities": verify_sign_obstruction_identities(),
        "grazing_normal_form": verify_grazing_normal_form(),
    }
    write_json(REPO_ROOT / "data" / "results_t1.json", out)
    print("PASS T1: data/results_t1.json written (80-dps Arb + SymPy exact)")


if __name__ == "__main__":
    main()
