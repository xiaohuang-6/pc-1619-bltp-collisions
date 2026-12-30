// Independent zero-dependency ISO C++17 cross-check for PC-1619:
// Bopp-Lande-Thomas-Podolsky (BLTP) binary collisions, critical-Stark
// normal forms, Bessel transverse modes, and full coupled 2-body
// retarded-tail dynamics (symmetric 1D head-on setup).
//
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic -o cpp/bltp_check cpp/bltp_check.cpp -lm

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

// Standard 32-point Gauss-Legendre nodes/weights on [-1, 1] computed via Newton on P_32.
struct GLRule {
    std::vector<double> x;
    std::vector<double> w;
};

GLRule make_gl_rule(int n) {
    GLRule rule;
    rule.x.resize(n);
    rule.w.resize(n);
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(kPi * (static_cast<double>(i) + 0.75) / (static_cast<double>(n) + 0.5));
        double pp = 0.0;
        for (int iter = 0; iter < 50; ++iter) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / static_cast<double>(j);
            }
            pp = static_cast<double>(n) * (z * p1 - p2) / (z * z - 1.0);
            double dz = p1 / pp;
            z -= dz;
            if (std::abs(dz) < 1e-15) break;
        }
        rule.x[i] = -z;
        rule.x[n - 1 - i] = z;
        double w = 2.0 / ((1.0 - z * z) * pp * pp);
        rule.w[i] = w;
        rule.w[n - 1 - i] = w;
    }
    return rule;
}

template <typename F>
double gl_integrate(const GLRule& gl, double a, double b, int panels, F&& f) {
    if (b <= a) return 0.0;
    double h = (b - a) / static_cast<double>(panels);
    double sum = 0.0;
    for (int p = 0; p < panels; ++p) {
        double mid = a + (static_cast<double>(p) + 0.5) * h;
        double half = 0.5 * h;
        for (size_t k = 0; k < gl.x.size(); ++k) {
            sum += gl.w[k] * f(mid + half * gl.x[k]);
        }
        // multiply half after panel? Do cleanly:
    }
    return sum * 0.5 * h;
}

// Kernel f_J2(u) = J_2(u) / u^2 (entire even function, f(0) = 1/8).
double j2_over_u2(double u) {
    double au = std::abs(u);
    if (au < 0.8) {
        double u2 = au * au;
        double term = 0.125; // 1 / (2^2 * 0! * 2!)
        double sum = term;
        for (int k = 0; k < 25; ++k) {
            term *= -u2 / (4.0 * static_cast<double>(k + 1) * static_cast<double>(k + 3));
            sum += term;
            if (std::abs(term) < 1e-17 * std::abs(sum)) break;
        }
        return sum;
    }
    return std::cyl_bessel_j(2.0, au) / (au * au);
}

// Vec3 helpers
struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
};

double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double norm(const Vec3& a) { return std::sqrt(dot(a, a)); }
Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

// ---- T1: Bounce-hit root check ----
double solve_bounce_hit(double g1, double H, double eps) {
    double s = std::cbrt(3.0 * eps * H * H / g1);
    for (int i = 0; i < 40; ++i) {
        double f = -g1 * s * s * s / 6.0 + 0.5 * eps * (H + s) * (H + s);
        double fp = -0.5 * g1 * s * s + eps * (H + s);
        double ds = f / fp;
        s -= ds;
        if (std::abs(ds) < 1e-15 * std::max(1.0, std::abs(s))) break;
    }
    return s;
}

// ---- T2: Bessel Wronskians via ISO C++17 special functions ----
double central_deriv(double (*fn)(double, double), double c, double h) {
    double dh = h * 1e-5;
    return (-fn(c, h + 2 * dh) + 8 * fn(c, h + dh) - 8 * fn(c, h - dh) + fn(c, h - 2 * dh)) / (12 * dh);
}
double mode_I1(double c, double h) { return std::sqrt(h) * std::cyl_bessel_i(1.0, 2.0 * std::sqrt(c / h)); }
double mode_K1(double c, double h) { return std::sqrt(h) * std::cyl_bessel_k(1.0, 2.0 * std::sqrt(c / h)); }
double mode_J1(double c, double h) { return std::sqrt(h) * std::cyl_bessel_j(1.0, 2.0 * std::sqrt(c / h)); }
double mode_Y1(double c, double h) { return std::sqrt(h) * std::cyl_neumann(1.0, 2.0 * std::sqrt(c / h)); }

// ---- T3: 3D relativistic boost/cone & monotone operator identities ----
struct T3Check {
    double gm_err;
    double cone_err;
    double mono_err;
    double sgs_err;
    double ecrit_perp_ratio;
    double gamma_m3_0p6;
};

T3Check run_t3_check() {
    Vec3 u{0.4, -0.3, 0.25};
    double u2 = dot(u, u);
    double g2 = 1.0 - u2;
    double g3 = std::pow(g2, 1.5);
    double gs = std::sqrt(g2);
    double M[3][3], G[3][3];
    for (int i = 0; i < 3; ++i) {
        double ui = (i == 0 ? u.x : (i == 1 ? u.y : u.z));
        for (int j = 0; j < 3; ++j) {
            double uj = (j == 0 ? u.x : (j == 1 ? u.y : u.z));
            M[i][j] = (i == j ? g2 : 0.0) + ui * uj;
            G[i][j] = gs * ((i == j ? 1.0 : 0.0) - ui * uj);
        }
    }
    double gm_err = 0.0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) s += G[i][k] * M[k][j];
            gm_err = std::max(gm_err, std::abs(s - (i == j ? g3 : 0.0)));
        }
    }
    Vec3 x{0.7, -0.5, 0.3};
    Vec3 lhs = x + cross(u, cross(u, x));
    Vec3 mx{M[0][0]*x.x + M[0][1]*x.y + M[0][2]*x.z,
            M[1][0]*x.x + M[1][1]*x.y + M[1][2]*x.z,
            M[2][0]*x.x + M[2][1]*x.y + M[2][2]*x.z};
    double cone_err = norm(lhs - mx);

    Vec3 vx{-0.01, 0.002, -0.001};
    Vec3 vy{-0.013, -0.001, 0.0015};
    double nx = norm(vx), ny = norm(vy);
    double mlhs = dot(vx * (1.0 / nx) - vy * (1.0 / ny), vx - vy);
    double mrhs = (nx + ny) * (1.0 - dot(vx, vy) / (nx * ny));
    double mono_err = std::abs(mlhs - mrhs);

    double beta = 0.6;
    double gb = 1.0 - beta * beta;
    double sgb = std::sqrt(gb);
    double sgs_err = std::max({
        std::abs(1.0 * (sgb * gb) * 1.0 - std::pow(gb, 1.5)),
        std::abs(sgb * sgb * sgb - std::pow(gb, 1.5))
    });
    return {gm_err, cone_err, mono_err, sgs_err, sgb, std::pow(gb, 1.5)};
}

// ---- T4: Erratum 1907.11239v4 Eq. (87) & Static Yukawa cone+L check ----
struct T4Check {
    double f02_err_0p5;
    double yukawa_err_0p5;
    double yukawa_err_1p0;
    double ws_err;
};

double static_L_integrand(double kr, double u) {
    return -kr * std::cyl_bessel_j(2.0, u) / (u * std::sqrt(u * u + kr * kr));
}

// Integrate oscillatory J_2 tail with Euler/midpoint over zeros or high-order panels up to U_max + tail
double integrate_ws_osc(const GLRule& gl, double (*f)(double, double), double kr, int n_blocks) {
    // Use partial sums over periods of 2*pi starting at 0, then Wynn epsilon acceleration!
    std::vector<double> S;
    S.reserve(n_blocks);
    double acc = 0.0;
    double step = kPi;
    for (int k = 0; k < n_blocks; ++k) {
        double a = static_cast<double>(k) * step;
        double b = a + step;
        acc += gl_integrate(gl, a, b, 2, [f, kr](double u) {
            return u == 0.0 ? 0.0 : f(kr, u);
        });
        S.push_back(acc);
    }
    // Wynn epsilon algorithm
    int n = static_cast<int>(S.size());
    std::vector<double> e0(n, 0.0), e1 = S;
    double best = S.back();
    for (int k = 1; k < n; ++k) {
        std::vector<double> e2(n - k, 0.0);
        for (int i = 0; i < n - k; ++i) {
            double diff = e1[i + 1] - e1[i];
            if (std::abs(diff) < 1e-18) {
                e2[i] = 1e30;
            } else {
                e2[i] = e0[i + 1] + 1.0 / diff;
            }
        }
        e0.swap(e1);
        e1.swap(e2);
        if (k % 2 == 0 && std::abs(e1.back()) < 1e10) {
            best = e1.back();
        }
    }
    return best;
}

double ws_j2_u_m2(double /*unused*/, double u) {
    return j2_over_u2(u);
}

T4Check run_t4_check(const GLRule& gl) {
    double b = 0.5;
    double t1 = -0.5 * (2.0 / b - std::log((1.0 + b) / (1.0 - b)) / (b * b));
    double t2 = gl_integrate(gl, 0.0, b, 16, [](double x) {
        if (x < 0.08) {
            // Exact Taylor series of (x(2-x^2)/(1-x^2) - ln((1+x)/(1-x))) / x^3:
            //   sum_{k=0}^inf (2k+1)/(2k+3) * x^{2k}; at x=0.08, k=10 term < 1e-22.
            double x2 = x * x;
            double sum = 0.0, p = 1.0;
            for (int k = 0; k < 12; ++k) {
                sum += (static_cast<double>(2 * k + 1) / static_cast<double>(2 * k + 3)) * p;
                p *= x2;
            }
            return sum;
        }
        return (x * (2.0 - x * x) / (1.0 - x * x) - std::log((1.0 + x) / (1.0 - x))) / (x * x * x);
    });
    // Corrected 1907.11239v4 Eq. (87) has "-" between term1 and integral => t1 - t2 == 0!
    double f02_err = std::abs(t1 - t2);

    auto yuk_err = [&](double kr) {
        double L = integrate_ws_osc(gl, static_L_integrand, kr, 40);
        double Ey = (1.0 - (1.0 + kr) * std::exp(-kr)) / (kr * kr);
        return std::abs((0.5 + L) - Ey);
    };
    double ws = integrate_ws_osc(gl, ws_j2_u_m2, 0.0, 44);
    return {f02_err, yuk_err(0.5), yuk_err(1.0), std::abs(ws - 1.0 / 3.0)};
}

// ---- T5a: 2D critical-Stark RK4 scaling & sign-obstruction suite ----
struct StarkResult {
    bool hit;
    double rmin;
    double t_event;
    double v_event;
};

StarkResult run_stark_2d(double a, double g1, double beta_perp, double dx1, double dx2,
                         double dv1, double dv2, double h0, double dt, double t_end) {
    double T = 1.0;
    double s_sign = (a < 0.0) ? 1.0 : -1.0;
    double phi_sign = (a < 0.0) ? 1.0 : -1.0;
    double x2_eq = (a < 0.0) ? (g1 * beta_perp * std::pow(h0, 4) / (6.0 * std::abs(a))) : 0.0;
    double v2_eq = (a < 0.0) ? (-4.0 * g1 * beta_perp * std::pow(h0, 3) / (6.0 * std::abs(a))) : 0.0;

    std::array<double, 4> y = {
        s_sign * g1 * std::pow(h0, 3) / 6.0 + dx1,
        x2_eq + dx2,
        -s_sign * g1 * h0 * h0 / 2.0 + dv1,
        v2_eq + dv2
    };
    auto rhs = [a, g1, beta_perp, T, phi_sign](double t, const std::array<double, 4>& st) {
        double h = T - t;
        double r = std::hypot(st[0], st[1]);
        double acc_scale = (r > 1e-14) ? (a / r) : 0.0;
        return std::array<double, 4>{
            st[2],
            st[3],
            acc_scale * st[0] + (std::abs(a) + phi_sign * g1 * h),
            acc_scale * st[1] + beta_perp * h
        };
    };

    double t = T - h0;
    double rmin = std::hypot(y[0], y[1]);
    double t_ev = t;
    while (t < t_end) {
        double h = std::min(dt, t_end - t);
        auto k1 = rhs(t, y);
        std::array<double, 4> y2, y3, y4;
        for (int i = 0; i < 4; ++i) y2[i] = y[i] + 0.5 * h * k1[i];
        auto k2 = rhs(t + 0.5 * h, y2);
        for (int i = 0; i < 4; ++i) y3[i] = y[i] + 0.5 * h * k2[i];
        auto k3 = rhs(t + 0.5 * h, y3);
        for (int i = 0; i < 4; ++i) y4[i] = y[i] + h * k3[i];
        auto k4 = rhs(t + h, y4);
        for (int i = 0; i < 4; ++i) y[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        t += h;
        double r = std::hypot(y[0], y[1]);
        if (r < rmin) {
            rmin = r;
            t_ev = t;
        }
        if (r < 1e-11) {
            return {true, r, t, std::hypot(y[2], y[3])};
        }
    }
    return {false, rmin, t_ev, std::hypot(y[2], y[3])};
}

// ---- T5b: Full Coupled Relativistic 2-Body Symmetric 1D BLTP Retarded-Tail Solver ----
// Particle 1: q1 = +z(t), v1 = +v(t), e1 = +e, m1 = m.
// Particle 2: q2 = -z(t), v2 = -v(t), e2 = -e, m2 = m.
// Past extension (t <= 0): z(t) = z0 (initially at rest, v(t) = 0, boosted Yukawa initial fields).
// Units: c = 1, Gaussian (4*pi suppressed), K = kappa^2 / 2.
struct History1D {
    double dt = 0.0;
    double z0 = 0.0;
    std::vector<double> z;
    std::vector<double> v;

    std::pair<double, double> eval(double t) const {
        if (t <= 0.0) return {z0, 0.0};
        double idx = t / dt;
        size_t i = static_cast<size_t>(std::floor(idx));
        if (i + 1 >= z.size()) {
            return {z.back(), v.back()};
        }
        double f = idx - static_cast<double>(i);
        // Cubic Hermite interpolation using exact (z, v) at nodes!
        double z0i = z[i], z1i = z[i + 1];
        double m0 = v[i] * dt, m1 = v[i + 1] * dt;
        double f2 = f * f, f3 = f2 * f;
        double h00 = 2 * f3 - 3 * f2 + 1;
        double h10 = f3 - 2 * f2 + f;
        double h01 = -2 * f3 + 3 * f2;
        double h11 = f3 - f2;
        double zval = h00 * z0i + h10 * m0 + h01 * z1i + h11 * m1;
        double dh00 = 6 * f2 - 6 * f;
        double dh10 = 3 * f2 - 4 * f + 1;
        double dh01 = -6 * f2 + 6 * f;
        double dh11 = 3 * f2 - 2 * f;
        double vval = (dh00 * z0i + dh10 * m0 + dh01 * z1i + dh11 * m1) / dt;
        return {zval, vval};
    }
};

// Solve retarded delay l > 0 for field of particle 2 at particle 1: l = z1 - q2(t - l) = z1 + z(t - l).
double solve_ret_delay(const History1D& hist, double t, double z1) {
    // At l = 0: f(0) = -(z1 + z(t)) < 0; at l = 2*(z1 + hist.z0) + 1: f > 0.
    // Monotone since f'(l) = 1 + v(t-l) > 0 (|v| < 1).
    double lo = 0.0;
    double hi = std::max(1e-6, z1 + hist.z0);
    while (hi - (z1 + hist.eval(t - hi).first) < 0.0) {
        hi *= 2.0;
    }
    for (int iter = 0; iter < 60; ++iter) {
        double mid = 0.5 * (lo + hi);
        double f = mid - (z1 + hist.eval(t - mid).first);
        if (f > 0.0) hi = mid;
        else lo = mid;
        if (hi - lo < 1e-14 * std::max(1.0, mid)) break;
    }
    return 0.5 * (lo + hi);
}

struct BLTPRunResult {
    bool hit;
    double T_or_tend;
    double v_end;
    double z_min;
    double E_force_self_end;
    double E_force_mut_end;
    double E_force_cone_end;
};

// mode: 0 = full BLTP (cone + L_self + L_mut), 1 = static Yukawa (no retardation/radiation), 2 = cone only
BLTPRunResult run_bltp_1d_symmetric(const GLRule& gl, double kappa, double e, double m,
                                    double z0, double E0, double E1_slope, double T_ref_slope,
                                    double dt, double t_max, int mode) {
    History1D hist;
    hist.dt = dt;
    hist.z0 = z0;
    hist.z.push_back(z0);
    hist.v.push_back(0.0);

    auto compute_E_total = [&](double t, double z1,
                               double& E_cone_out, double& E_self_out, double& E_mut_out) -> double {
        double E_ext = E0 + E1_slope * (T_ref_slope - t);
        if (mode == 1) {
            double r = 2.0 * z1;
            double kr = kappa * r;
            double E_yuk = -e * (1.0 - (1.0 + kr) * std::exp(-kr)) / (r * r);
            E_cone_out = -0.5 * e * kappa * kappa;
            E_self_out = 0.0;
            E_mut_out = E_yuk - E_cone_out;
            return E_ext + E_yuk;
        }
        // Cone field of particle 2 (charge -e) at particle 1 (x = +z1), n = +1, v_2 = -v(t_ret):
        // Note: (n - v_2) / (1 - n*v_2) = (1 + v(t_ret)) / (1 + v(t_ret)) = +1 EXACTLY in 1D!
        double E_cone = -0.5 * e * kappa * kappa;
        E_cone_out = E_cone;
        if (mode == 2) {
            E_self_out = 0.0;
            E_mut_out = 0.0;
            return E_ext + E_cone;
        }
        // Self tail L_1(t, z1):
        // Past s in (-inf, 0]: q1(s)=z0, v1(s)=0, R = z1 - z0, w = t - s, D = t - s >= t (Wait: D^2 = (t-s)^2 - (z1-z0)^2!)
        double R_past_1 = z1 - z0;
        double E_self_past = 0.0;
        if (std::abs(R_past_1) > 1e-15) {
            // Substitute u = kappa * sqrt((t-s)^2 - R^2) => (t-s) = sqrt(R^2 + u^2/k^2), -ds = u du / (k^2 sqrt(R^2 + u^2/k^2))
            // L_self_past = -e * kappa^2 * R_past_1 * int_0^inf ... minus [0, t] part!
            // Actually s in (-inf, 0] gives t - s >= t, so D >= sqrt(t^2 - R_past_1^2).
            double Dmin = std::sqrt(std::max(0.0, t * t - R_past_1 * R_past_1));
            double u0 = kappa * Dmin;
            double kr = kappa * std::abs(R_past_1);
            // Total integral int_{u0}^inf J_2(u)/(u*sqrt(u^2+kr^2)) du = (1 - (1+kr)e^{-kr})/(kr^2) - 0.5 ... wait:
            // static_L(kr) = -kr * int_0^inf J_2(u)/(u*sqrt(u^2+kr^2)) du = E_yuk_norm(kr) - 0.5!
            // So int_{u0}^inf = int_0^inf - int_0^{u0} = (0.5 - E_yuk_norm(kr))/kr - int_0^{u0} !
            double e_yuk_n = (kr < 1e-4)
                ? (0.5 - kr / 3.0 + kr * kr / 8.0 - kr * kr * kr / 30.0)
                : ((1.0 - (1.0 + kr) * std::exp(-kr)) / (kr * kr));
            double full_int = (0.5 - e_yuk_n) / kr;
            int panels = std::max(4, static_cast<int>(std::ceil(u0 / 1.5)));
            double part_int = (u0 > 0.0) ? gl_integrate(gl, 0.0, u0, panels, [kr](double u) {
                return j2_over_u2(u) * (u / std::sqrt(u * u + kr * kr));
            }) : 0.0;
            E_self_past = -e * kappa * kappa * R_past_1 * (full_int - part_int);
            // Check sign at t=0, u0=0: full_int = (0.5 - E_yuk_norm)/kr, times (-e k^2 R):
            // Wait: if R > 0, E_yuk_norm < 0.5 => full_int > 0 => E_self_past < 0. Check static: R -> 0+: -e k^2 R * (1/3) = -e k^3 R / 3.
            // Wait: for E_self, R_past_1 = z1 - z0 < 0 (particle moves inward), so E_self_past > 0 (opposes inward motion)!
            // Check: E_self_past = -e * k^3 * R * (1/3) at small kr! Indeed (0.5 - (0.5 - kr/3))/kr = 1/3 => -e k^2 R * (1/3) * ... WAIT:
            // Factor of kappa! dw = u du / (k^2 sqrt(R^2+u^2/k^2)) = u du / (k sqrt(u^2+kr^2))!
            // With J_2(u)/(u^2/k^2) = k^2 J_2(u)/u^2:
            // -e k^2 R * int [k^2 J_2(u)/u^2] * [u du / (k sqrt(u^2+kr^2))] = -e k^3 R * int J_2(u)/(u*sqrt(u^2+kr^2)) du!
            // EXACT! Caught factor of kappa before running!
            E_self_past *= kappa;
        }
        // Future s in [0, t] for self tail:
        int pan_self = std::max(4, static_cast<int>(std::ceil(t / (8.0 * dt))));
        double E_self_fut = gl_integrate(gl, 0.0, t, pan_self, [&](double s) {
            auto [zs, vs] = hist.eval(s);
            double R = z1 - zs;
            double w = t - s;
            double D2 = w * w - R * R;
            double D = std::sqrt(std::max(0.0, D2));
            return -e * std::pow(kappa, 4) * j2_over_u2(kappa * D) * (R - w * vs);
        });
        double E_self = E_self_past + E_self_fut;

        // Mutual tail L_2(t, z1) from particle 2 (charge -e, q2=-z, v2=-v):
        double l_ret = solve_ret_delay(hist, t, z1);
        double t_ret = t - l_ret;
        double R_past_2 = z1 + z0; // > 0
        double E_mut_past = 0.0;
        {
            double kr2 = kappa * R_past_2;
            double e_yuk_n2 = (kr2 < 1e-4)
                ? (0.5 - kr2 / 3.0 + kr2 * kr2 / 8.0 - kr2 * kr2 * kr2 / 30.0)
                : ((1.0 - (1.0 + kr2) * std::exp(-kr2)) / (kr2 * kr2));
            double full_int2 = (0.5 - e_yuk_n2) / kr2;
            double s_hi = std::min(0.0, t_ret);
            double Dmin2 = std::sqrt(std::max(0.0, (t - s_hi) * (t - s_hi) - R_past_2 * R_past_2));
            double u0_2 = kappa * Dmin2;
            int panels2 = std::max(4, static_cast<int>(std::ceil(u0_2 / 1.5)));
            double part_int2 = (u0_2 > 0.0) ? gl_integrate(gl, 0.0, u0_2, panels2, [kr2](double u) {
                return j2_over_u2(u) * (u / std::sqrt(u * u + kr2 * kr2));
            }) : 0.0;
            // Charge is -e, so outer factor is +e * kappa^3 * R_past_2!
            // Check at t=0: s_hi = 0, t_ret = -R_past_2, u0_2 = 0, E_mut_past = +e k^3 R_past_2 * (0.5 - E_yuk_norm)/kr2 = +e k^2 (0.5 - E_yuk_norm)!
            // Adding E_cone = -0.5 e k^2 gives -e k^2 E_yuk_norm = -e (1-(1+kr)e^-kr)/r^2! EXACT MATCH!
            E_mut_past = +e * kappa * kappa * kappa * R_past_2 * (full_int2 - part_int2);
        }
        double E_mut_fut = 0.0;
        if (t_ret > 0.0) {
            int pan_mut = std::max(4, static_cast<int>(std::ceil(t_ret / (8.0 * dt))));
            E_mut_fut = gl_integrate(gl, 0.0, t_ret, pan_mut, [&](double s) {
                auto [zs, vs] = hist.eval(s);
                double R = z1 + zs;   // z1 - q2(s) = z1 + z(s)
                double w = t - s;
                double D2 = w * w - R * R;
                double D = std::sqrt(std::max(0.0, D2));
                // v2(s) = -vs, charge = -e => +e * kappa^4 * j2_over_u2(kD) * (R + w * vs)
                return +e * std::pow(kappa, 4) * j2_over_u2(kappa * D) * (R + w * vs);
            });
        }
        double E_mut = E_mut_past + E_mut_fut;
        E_self_out = E_self;
        E_mut_out = E_mut;
        return E_ext + E_cone + E_self + E_mut;
    };

    double z = z0, v = 0.0, t = 0.0;
    double z_min = z;
    double Ec = 0.0, Es = 0.0, Em = 0.0;
    int max_steps = static_cast<int>(std::ceil(t_max / dt));
    for (int step = 0; step < max_steps; ++step) {
        auto acc_fn = [&](double ts, double zs, double vs) {
            // Temporarily ensure hist covers up to ts smoothly (for RK4 mid-step using current endpoint)
            double c_tmp, s_tmp, m_tmp;
            double Et = compute_E_total(ts, zs, c_tmp, s_tmp, m_tmp);
            double g3 = std::pow(std::max(1e-12, 1.0 - vs * vs), 1.5);
            return (e / m) * g3 * Et;
        };
        // Predictor-corrector RK4 (push tentative end point for history interpolation on [t, t+dt])
        double k1z = v;
        double k1v = acc_fn(t, z, v);
        double z_mid1 = z + 0.5 * dt * k1z;
        double v_mid1 = std::clamp(v + 0.5 * dt * k1v, -0.9999, 0.9999);
        hist.z.push_back(z + dt * k1z);
        hist.v.push_back(std::clamp(v + dt * k1v, -0.9999, 0.9999));

        double k2z = v_mid1;
        double k2v = acc_fn(t + 0.5 * dt, z_mid1, v_mid1);
        double z_mid2 = z + 0.5 * dt * k2z;
        double v_mid2 = std::clamp(v + 0.5 * dt * k2v, -0.9999, 0.9999);

        hist.z.back() = z + dt * k2z;
        hist.v.back() = std::clamp(v + dt * k2v, -0.9999, 0.9999);
        double k3z = v_mid2;
        double k3v = acc_fn(t + 0.5 * dt, z_mid2, v_mid2);
        double z_end = z + dt * k3z;
        double v_end = std::clamp(v + dt * k3v, -0.9999, 0.9999);

        hist.z.back() = z_end;
        hist.v.back() = v_end;
        double k4z = v_end;
        double k4v = acc_fn(t + dt, z_end, v_end);

        double z_new = z + (dt / 6.0) * (k1z + 2.0 * k2z + 2.0 * k3z + k4z);
        double v_new = v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
        hist.z.back() = z_new;
        hist.v.back() = v_new;

        if (z_new <= 0.0) {
            // Linear/quadratic crossing interpolation
            double frac = z / (z - z_new);
            double t_hit = t + frac * dt;
            double v_hit = v + frac * (v_new - v);
            compute_E_total(t, z, Ec, Es, Em);
            return {true, t_hit, v_hit, 0.0, Es, Em, Ec};
        }
        z = z_new;
        v = v_new;
        t += dt;
        z_min = std::min(z_min, z);
    }
    compute_E_total(t, z, Ec, Es, Em);
    return {false, t, v, z_min, Es, Em, Ec};
}

} // namespace

int main() {
    GLRule gl = make_gl_rule(32);
    std::cout << std::setprecision(15);

    // T1: Bounce-hit root
    double s_bounce = solve_bounce_hit(1.0, 1.0, 1e-6);
    double v_bounce = -0.5 * s_bounce * s_bounce + 1e-6 * (1.0 + s_bounce);

    // T2: Bessel Wronskians & |b|=9|a| eigenvalues
    double w_rep_6_01 = mode_K1(6.0, 0.1) * central_deriv(mode_I1, 6.0, 0.1)
                      - central_deriv(mode_K1, 6.0, 0.1) * mode_I1(6.0, 0.1);
    double w_att_6_01 = mode_J1(6.0, 0.1) * central_deriv(mode_Y1, 6.0, 0.1)
                      - central_deriv(mode_J1, 6.0, 0.1) * mode_Y1(6.0, 0.1);

    // T3: 3D relativistic identities
    T3Check t3 = run_t3_check();

    // T4: Erratum Eq. (87) & Yukawa identity
    T4Check t4 = run_t4_check(gl);

    // T5a: 2D critical-Stark scaling sweeps
    std::vector<double> rep_eps = {1e-5, 1e-7, 1e-9, 1e-11};
    std::vector<StarkResult> rep_res;
    for (double ep : rep_eps) {
        rep_res.push_back(run_stark_2d(+1.0, 1.0, 0.0, 0.0, ep, 0.0, 0.0, 0.2, 2e-5, 1.05));
    }
    std::vector<double> att_eps = {1e-4, 1e-5, 1e-6, 1e-7};
    std::vector<StarkResult> att_res;
    for (double ep : att_eps) {
        // Track pre-T turnaround minimum (t <= 1.0) so we measure the first turnaround, not post-T re-entry.
        att_res.push_back(run_stark_2d(-1.0, 1.0, 0.0, 0.0, ep, 0.0, 0.0, 0.2, 5e-6, 0.999));
    }
    StarkResult att_bp = run_stark_2d(-1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.2, 2e-5, 1.05);
    StarkResult att_neg_g1 = run_stark_2d(-1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 5e-5, 1.05);
    StarkResult rep_neg_g1 = run_stark_2d(+1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 5e-5, 1.05);

    // T5b: Full coupled 2-body symmetric 1D BLTP retarded-tail runs (kappa=1, e=1, m=1, z0=0.5, E_crit=0.5)
    std::vector<double> dts = {0.02, 0.01, 0.005};
    std::vector<BLTPRunResult> conv_zero_field;
    for (double dt : dts) {
        conv_zero_field.push_back(run_bltp_1d_symmetric(gl, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, dt, 3.0, 0));
    }
    BLTPRunResult yuk_zero = run_bltp_1d_symmetric(gl, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.005, 3.0, 1);
    BLTPRunResult cone_zero = run_bltp_1d_symmetric(gl, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.005, 3.0, 2);

    std::vector<double> e_ratios = {0.0, 0.5, 0.9, 1.0, 1.05, 1.2};
    std::vector<BLTPRunResult> e_scan;
    for (double er : e_ratios) {
        double tmax_er = (er == 0.5) ? 8.0 : 4.0;
        e_scan.push_back(run_bltp_1d_symmetric(gl, 1.0, 1.0, 1.0, 0.5, 0.5 * er, 0.0, 0.0, 0.02, tmax_er, 0));
    }

    // Check t = 0 directly (initial step before moving): self-field vanishes identically and E_cone + E_mut == E_yukawa.
    BLTPRunResult t0_chk = run_bltp_1d_symmetric(gl, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 1e-9, 1e-9, 0);
    double r0 = 1.0;
    double e_yuk_0 = -(1.0 - (1.0 + r0) * std::exp(-r0)) / (r0 * r0);

    // Emit clean JSON
    std::cout << "{\n";
    std::cout << "  \"t1_bounce_hit\": {\"s\": " << s_bounce << ", \"v\": " << v_bounce << "},\n";
    std::cout << "  \"t2_wronskians\": {\"W_K1_I1\": " << w_rep_6_01 << ", \"W_J1_Y1\": " << w_att_6_01 << "},\n";
    std::cout << "  \"t3_identities\": {"
              << "\"gm_err\": " << t3.gm_err
              << ", \"cone_err\": " << t3.cone_err
              << ", \"mono_err\": " << t3.mono_err
              << ", \"sgs_err\": " << t3.sgs_err
              << ", \"ecrit_perp_ratio_0p6\": " << t3.ecrit_perp_ratio
              << ", \"gamma_m3_0p6\": " << t3.gamma_m3_0p6 << "},\n";
    std::cout << "  \"t4_checks\": {"
              << "\"f02_err_0p5\": " << t4.f02_err_0p5
              << ", \"yukawa_err_0p5\": " << t4.yukawa_err_0p5
              << ", \"yukawa_err_1p0\": " << t4.yukawa_err_1p0
              << ", \"ws_err\": " << t4.ws_err << "},\n";
    std::cout << "  \"stark_rep_scaling\": [\n";
    for (size_t i = 0; i < rep_eps.size(); ++i) {
        std::cout << "    {\"eps\": " << rep_eps[i]
                  << ", \"hit\": " << (rep_res[i].hit ? "true" : "false")
                  << ", \"rmin\": " << rep_res[i].rmin
                  << ", \"t_event\": " << rep_res[i].t_event
                  << ", \"v_event\": " << rep_res[i].v_event << "}"
                  << (i + 1 < rep_eps.size() ? "," : "") << "\n";
    }
    std::cout << "  ],\n";
    std::cout << "  \"stark_att_scaling\": [\n";
    for (size_t i = 0; i < att_eps.size(); ++i) {
        std::cout << "    {\"eps\": " << att_eps[i]
                  << ", \"hit\": " << (att_res[i].hit ? "true" : "false")
                  << ", \"rmin\": " << att_res[i].rmin
                  << ", \"t_event\": " << att_res[i].t_event
                  << ", \"v_event\": " << att_res[i].v_event << "}"
                  << (i + 1 < att_eps.size() ? "," : "") << "\n";
    }
    std::cout << "  ],\n";
    std::cout << "  \"stark_att_beta_perp_0p5\": {\"hit\": " << (att_bp.hit ? "true" : "false")
              << ", \"rmin\": " << att_bp.rmin << ", \"t_event\": " << att_bp.t_event << "},\n";
    std::cout << "  \"stark_sign_obstruction_neg_g1\": {"
              << "\"att_hit\": " << (att_neg_g1.hit ? "true" : "false")
              << ", \"att_rmin\": " << att_neg_g1.rmin
              << ", \"rep_hit\": " << (rep_neg_g1.hit ? "true" : "false")
              << ", \"rep_rmin\": " << rep_neg_g1.rmin << "},\n";
    std::cout << "  \"bltp_1d_convergence_zero_field\": [\n";
    for (size_t i = 0; i < dts.size(); ++i) {
        std::cout << "    {\"dt\": " << dts[i]
                  << ", \"hit\": " << (conv_zero_field[i].hit ? "true" : "false")
                  << ", \"T\": " << conv_zero_field[i].T_or_tend
                  << ", \"v_imp\": " << conv_zero_field[i].v_end
                  << ", \"E_self_end\": " << conv_zero_field[i].E_force_self_end
                  << ", \"E_mut_end\": " << conv_zero_field[i].E_force_mut_end << "}"
                  << (i + 1 < dts.size() ? "," : "") << "\n";
    }
    std::cout << "  ],\n";
    std::cout << "  \"bltp_1d_models_zero_field\": {"
              << "\"yukawa_T\": " << yuk_zero.T_or_tend
              << ", \"yukawa_v_imp\": " << yuk_zero.v_end
              << ", \"cone_T\": " << cone_zero.T_or_tend
              << ", \"cone_v_imp\": " << cone_zero.v_end
              << ", \"t0_check_E_total_minus_yuk\": "
              << std::abs((t0_chk.E_force_cone_end + t0_chk.E_force_mut_end) - e_yuk_0)
              << ", \"t0_check_E_self\": " << t0_chk.E_force_self_end << "},\n";
    std::cout << "  \"bltp_1d_E_scan\": [\n";
    for (size_t i = 0; i < e_ratios.size(); ++i) {
        std::cout << "    {\"E_over_Ecrit\": " << e_ratios[i]
                  << ", \"hit\": " << (e_scan[i].hit ? "true" : "false")
                  << ", \"T_or_tend\": " << e_scan[i].T_or_tend
                  << ", \"v_end\": " << e_scan[i].v_end
                  << ", \"z_min\": " << e_scan[i].z_min << "}"
                  << (i + 1 < e_ratios.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n";
    std::cout << "}\n";
    return 0;
}
