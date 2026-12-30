# Critical-Balance Structure, Grazing Normal Forms, Bessel Transverse Modes, and Erratum-Audited Retarded Dynamics in $N=2$ Relativistic BLTP Electrodynamics

**Physics Commons problem:** [PC-1619 (`PC-001619`)](https://openrsi.foundation/openrsi-physics/#commons/p/PC-1619) — *Robust finite-time binary collisions in $N$-body Bopp–Landé–Thomas–Podolsky electrodynamics*
**Status:** **Partial result.** Whether the set of initial data producing finite-time collisions has nonempty interior for arbitrary nonzero charges and bare masses remains **open** (specifically on the $N=2$ unequal-charge-to-mass-ratio critical locus $|a|=|b|$, $|q_1 - q_2| = o((T-t)^2)$, and for $N \ge 3$ mixed-sign comoving classes).

---

## 0. Prior Work and Explicit Attribution

This submission builds directly on the following prior works and explicitly distinguishes what is credited versus what is newly proved here:

- **Posing source:** M. K.-H. Kiessling, *The force on a point charge source of the classical electromagnetic field*, Phys. Rev. D **100**, 065012 (2019), `arXiv:1907.11239v4`; **Erratum:** Phys. Rev. D **101**, 109901(E) (2020) (incorporated in v4, 1 May 2020). Remark V.4 poses the $N$-body collision genericity question; §VI (Eqs. 70–84) defines the distributional momentum-balance force.
- **Retarded world-line force:** A. Baza, A. DeLeon, A. Harb, V. Hoang, and M. Radosz, *Radiation reaction in higher-order electrodynamics*, `arXiv:1902.06386v2` (5 Jan 2021), Prop. 4 (Eqs. 14–15) and Theorem 14 (Eqs. 21–23, 48).
- **Small-$\kappa$ radiation reaction & 2025–2026 updates:**
  - H. K. Carley and M. K.-H. Kiessling, `arXiv:2303.01720v2` (30 Mar 2023), showing $F_0^{(2)}(t) \equiv 0$ (Eqs. 5.14–5.15) and $F_0^{(3)}(t) = -\frac{1}{3}\kappa^3 e^2 q(t)$ (Eq. 5.16).
  - R. J. McGuigan and M. K.-H. Kiessling, `arXiv:2506.08799v3` (25 Feb 2026), computing $F_0^{(4)}(t) = +\frac{1}{4}\kappa^4 e^2 \int_0^t q(t')\,c\,dt'$ (Eq. 4.3) and noting that the full Kiessling–Tahvildar-Zadeh $N$-body IVP paper remains "to be submitted (2026)".
  - A. Shala and V. Perlick, *Waves in Bopp–Landé–Thomas–Podolsky generalized electrodynamics*, Ann. Phys. **484**, 170286 (2026), `arXiv:2505.05033v3` (wave dispersion, no collision analysis).
  - M. C. Bertin and R. Thibes, *Reduced-order Bopp–Podolsky model on the null-plane*, `arXiv:2501.00133` (null-plane constraints, no collision analysis).
- **Prior Physics Commons submission on PC-1619:** Huai-Ming Yu (`hmyuuu`), OpenRSI issue `#14242` (`OPEN`, `needs-info`, 29 Dec 2026, pinned commit `0ba66c53519b3f7ebe539a6dd53d4eb5a375266d`), *Thin sets of first collisions in relativistic BLTP electrodynamics*. We **credit** `#14242` Theorems 1–3 for: (i) continuation and uniform momentum/acceleration bounds; (ii) meagreness and Lipschitz codimension-$k \ge d$ thinness of all first collisions satisfying $\lim_{h\downarrow 0}(q_i - q_j)/h^2 = b_{ij} \ne 0$ (including all distinct-velocity contacts); (iii) settling the common charge-to-mass ratio regimes (all-$m$ same sign for any $N$, and $N=2$ arbitrary mass signs); (iv) reducing the remaining uncovered $N=2$ locus to unequal charge-to-mass ratios $\alpha_1 \ne \alpha_2$, $|q_1 - q_2| = o(h^2)$, and exact scalar balance $|a| = |b| > 0$; and (v) short-time realization via two transverse position coordinates. **We do not claim `#14242` Theorems 1–3 as new.**
- **Other BLTP Physics Commons submissions (distinct problems):** `#10707` (`PC-5596`, accepted) and `#10708` (`PC-4751`, accepted) treat single-particle longitudinal BLTP motion; `#11139` (`PC-8113`, accepted) and `#14204` (`PC-8111`, open) treat Vlasov–BLTP limits; `#7339` (`PC-8119`, accepted) treats Einstein–BLTP excision.

---

## 1. Setup and Notation

We use Gaussian units with $c = 1$ (suppressing $4\pi$ in the stress-momentum balance as in `#14242` §2), fixed Podolsky parameter $\kappa > 0$, $N = 2$ point charges with nonzero $e_1, e_2$ and bare rest masses $m_1, m_2$, charge-to-mass ratios $\alpha_i = e_i / m_i$, and $K = \kappa^2 / 2$. For a pair approaching a comoving collision at finite time $T$ with $Q_1 = Q_2 = Q$, $U_1 = U_2 = U$ ($|U| < 1$), write $h = T - t$, $x = q_1 - q_2$, $u = v_2(t)$,
$$
M(u) = (1 - |u|^2) I + u u^\top, \qquad G(u) = \sqrt{1 - |u|^2}\,(I - u u^\top), \qquad S(u) = M(u)^{1/2},
$$
$z = S(u) x$, $w = S(u)(v_1 - v_2)$, $c(u) = K(1 - |u|^2)^{3/2} > 0$, and
$$
a_t = c(u) e_1 e_2 \left(\frac{1}{m_1} + \frac{1}{m_2}\right), \qquad b_t = (\alpha_1 - \alpha_2) S(u) G(u) \mathcal{L}_u F_I(t, q_2(t)),
$$
with limiting values $a = a_T$ and $b = b_T$ (where $F_I = F^0 + L_1 + L_2$ for $N = 2$). By `#14242` Theorem 2, every uncovered $N=2$ first collision satisfies $\alpha_1 \ne \alpha_2$, $|x(T-h)| = o(h^2)$, $|v_1(T-h) - v_2(T-h)| = o(h)$, and $|a| = |b| > 0$. Let $\sigma_a = \mathrm{sgn}(a) \in \{-1, +1\}$ and align the unit vector $\hat e_1 = b / |b|$.

---

## 2. Theorem 1 — Critical-Balance Structure, Sign Obstruction, and Exact Grazing Normal Form (`scripts/prove_theorem_1.py`)

### Statement

Assume $N=2$, $Q_1=Q_2$, $U_1=U_2=U$, $\alpha_1 \ne \alpha_2$, $|x(T-h)| = o(h^2)$, $|w(T-h)| = o(h)$, and $|a| = |b| > 0$.

1. **(1D symmetric reduction and threshold.)** For two opposite charges $e_1 = -e_2 = e$, $m_1 = m_2 = m > 0$, $q_1 = -q_2 = (z, 0, 0)$ ($z > 0$), $U = 0$, and reflection-symmetric vacuum field $E_x^0(t,0)$, the contact critical electric field is
   $$
   E_{\mathrm{crit}} = \frac{\kappa^2 e}{2},
   $$
   independent of $m$. Under a constant acceleration balance $\ddot x = g_1 (T - t)$ ($g_1 > 0$) on $[T - H, T]$, $x(T-h) = \frac{1}{6} g_1 h^3$ ($z = \frac{1}{12} g_1 h^3$). Adding a constant shift $\epsilon$ at $t_0 = T - H$:
   - for $\epsilon < 0$ (more attractive), the pair collides before $T$ at $h_{\mathrm{hit}} \sim (3 |\epsilon| H^2 / g_1)^{1/3}$ with nonzero impact velocity $\dot x \sim -\frac{1}{2} g_1^{1/3} (3|\epsilon| H^2)^{2/3} < 0$;
   - for $\epsilon > 0$ (more repulsive), $x(t) > 0$ for all $t \le T$ ($x_{\min} > 0$), and when $\ddot x = g_1(T-t) + \epsilon$ continues past $T$, it bounces and hits $x = 0$ at $t = T + s_{\mathrm{hit}}$ with $s_{\mathrm{hit}} \sim (3 \epsilon H^2 / g_1)^{1/3}$ and nonzero impact velocity $\dot x \sim -\frac{1}{2} g_1^{1/3} (3\epsilon H^2)^{2/3} < 0$.
   In both cases, the collision moves into the distinct-velocity meagre set of `#14242` Theorem 1.

2. **(Full 3D repulsive sign obstruction.)** Suppose $\sigma_a = +1$ ($a > 0$). In the full coupled 3D $N=2$ BLTP system (with zero symmetry assumptions and arbitrary Lipschitz $b_t$), it is **impossible** to have
   $$
   \liminf_{h \downarrow 0} \frac{|b_{T-h}| - a_{T-h}}{h} > 0.
   $$

3. **(3D attractive sign obstruction for the BLTP–Stark model.)** Suppose $\sigma_a = -1$ ($a < 0$) in the frozen-direction 3D BLTP–Stark system
   $$
   \ddot x = -|a| \frac{x}{|x|} + \big(|a| + \phi(T-t)\big) \hat e_1, \qquad \phi(h) = \phi_1 h + O(h^2).
   $$
   Then $\phi_1 < 0$ is **impossible** for any $o(h^2)$ collision in $\mathbb{R}^3$.

4. **(Exact $O(h^3\text{–}h^7)$ grazing normal form and transverse energy bound.)** For the 3D BLTP–Stark system with $\phi(h) = -\sigma_a(g_1 h + g_2 h^2 + g_3 h^3)$ ($g_1 > 0$) and transverse field $b_\perp(h) = \beta_1 h + \beta_2 h^2$:
   - Writing $x_\parallel = -\sigma_a s(h)$ ($s > 0$) and $x_\perp = y(h)$, the unique formal grazing series satisfies
     $$
     s(h) = \frac{g_1}{6} h^3 + \left(\frac{g_2}{12} - \sigma_a \frac{\beta_1^2}{24 |a|}\right) h^4 + \left(\frac{g_3}{20} - \sigma_a \frac{\beta_1 \beta_2}{20 |a|} - \frac{\beta_1^2 g_1}{10 |a|^2}\right) h^5 + O(h^6),
     $$
     $$
     y(h) = -\sigma_a \frac{g_1 \beta_1}{6 |a|} h^4 + \left(-\sigma_a \frac{2|a|\beta_1 g_2 + 4|a|\beta_2 g_1}{24 |a|^2} + \frac{\beta_1^3 - 8\beta_1 g_1^2}{24 |a|^2}\right) h^5 + O(h^6),
     $$
     and when $g_2 = g_3 = \beta_2 = 0$, $y_6 = -\sigma_a \frac{-43\beta_1^3 g_1 + 200\beta_1 g_1^3}{180|a|^3}$ (all exact coefficients through $s_7, y_7$ verified identically to zero residual in `scripts/prove_theorem_1.py`).
   - For $\sigma_a = -1$, $g_1 > 0$, $\beta_1 = 0$, the total energy $E(t) = \frac{1}{2}|\dot x|^2 + |a|(|x| - x_1) - g_1(T-t) x_1$ satisfies $E(T-h) = -\frac{1}{24} g_1^2 h^4 + O(h^5)$, and the leading transverse energy cancels identically ($-\frac{1}{24} + \frac{1}{6} - \frac{1}{8} = 0$), forcing $E_\perp(T-h) = O(h^5)$ and $|x_\perp(T-h)| = O(h^4)$ along any branch with $s(h) = \frac{1}{6} g_1 h^3 + o(h^3)$.

### Proof

**(1)** At $U = 0$, $c(0) = \kappa^2/2$, $a = (\kappa^2/2)(-e^2)(2/m) = -\kappa^2 e^2/m$, and $b = (2e/m) E_x^0(T,0)$, so $a + b = 0 \iff E_x^0(T,0) = \kappa^2 e / 2$. For the perturbed 1D model $\ddot x = g_1(T-t) + \epsilon$ starting from $(x(t_0), \dot x(t_0)) = (\frac{1}{6} g_1 H^3, -\frac{1}{2} g_1 H^2)$ at $t_0 = T - H$, exact integration gives $x_\epsilon(t) = \frac{1}{6} g_1 (T-t)^3 + \frac{1}{2}\epsilon (t - t_0)^2$. For $\epsilon > 0$, both terms are nonnegative on $(-\infty, T]$ and vanish at distinct points, so $x_\epsilon(t) > 0$ for all $t \le T$. For $t = T + s$ ($s > 0$), $x_\epsilon = -\frac{1}{6} g_1 s^3 + \frac{1}{2}\epsilon (H + s)^2$ has a unique positive root $s_{\mathrm{hit}} \sim (3\epsilon H^2 / g_1)^{1/3}$ with velocity $-\frac{1}{2} g_1 s_{\mathrm{hit}}^2 + \epsilon(H + s_{\mathrm{hit}}) \sim -\frac{1}{2} g_1^{1/3}(3\epsilon H^2)^{2/3} < 0$. The $\epsilon < 0$ case is symmetric upon replacing $s$ by $h = T - t$ and $\epsilon$ by $|\epsilon|$.

**(2)** By Theorem 3(3) below, for $N=2$ the comoving system satisfies $\dot z = w + O(|z|)$ and $\dot w = a_t z/|z| + b_t + O(|w| + |z|)$ a.e. on $[T-H, T)$ (with no $O(|z|/h)$ term). Since $|b| = a > 0$ and $b_t$ is Lipschitz, $\hat b_t = b_t / |b_t|$ is Lipschitz on $[T-H, T]$ for small $H$. Put $z_\parallel = z \cdot \hat b_t$ and $w_\parallel = w \cdot \hat b_t$. Then a.e.,
$$
\dot z_\parallel = w_\parallel + O(|z|), \qquad \dot w_\parallel = a_t\left(1 + \frac{z_\parallel}{|z|}\right) + (|b_t| - a_t) + O(|w| + |z|).
$$
Suppose $\liminf_{h\downarrow 0} (|b_{T-h}| - a_{T-h})/h = \phi_1 > 0$. Since $|w| = o(h)$ and $|z| = o(h^2)$, shrinking $H$ gives $|b_{T-h}| - a_{T-h} \ge \frac{\phi_1}{2} h$ and $|O(|w| + |z|)| \le \frac{\phi_1}{4} h$ on $(0, H]$. Using $a_t > 0$ and $1 + z_\parallel/|z| \ge 0$, we get $\dot w_\parallel(T-h) \ge \frac{\phi_1}{4} h$ a.e. Since $w_\parallel(T) = 0$, integrating over $[T-h, T]$ yields $w_\parallel(T-h) \le -\frac{\phi_1}{8} h^2$. Shrinking $H$ again so $|O(|z|)| \le \frac{\phi_1}{16} h^2$ gives $\dot z_\parallel(T-h) \le -\frac{\phi_1}{16} h^2$, and integrating with $z_\parallel(T) = 0$ yields $z_\parallel(T-h) \ge \frac{\phi_1}{48} h^3 > 0$ for all $h \in (0, H]$. Substituting $z_\parallel > 0$ back yields $1 + z_\parallel/|z| > 1$, so $\dot w_\parallel(T-h) \ge a/2$ on $(0, H]$ (after shrinking $H$ so $|O(|w|+|z|)| \le a/4$), which integrates to $z_\parallel(T-h) \ge \frac{a}{4} h^2$, contradicting $|z| = o(h^2)$. $\square$

**(3)** For $\sigma_a = -1$ and $\phi(h) = -|g_1| h + O(h^2)$ with $|g_1| > 0$, define
$$
E(t) = \frac{1}{2}|\dot x|^2 + |a|(|x| - x_1) + |g_1|(T-t) x_1.
$$
Along $\ddot x = -|a| x/|x| + (|a| - |g_1|(T-t))\hat e_1$, direct differentiation gives $\dot E(t) = -|g_1| x_1(t)$ (verified symbolically in `scripts/prove_theorem_1.py`). Since $x(T) = \dot x(T) = 0$, we have $E(T) = 0$, hence for every $h \in (0, H]$,
$$
\frac{1}{2}|\dot x(T-h)|^2 + |a|\bigl(|x(T-h)| - x_1(T-h)\bigr) + |g_1|\left(h x_1(T-h) - \int_0^h x_1(T-r)\,dr\right) = 0.
$$
If $\sup_{r \in [0, H]} x_1(T-r) > 0$, pick $h_* \in (0, H]$ achieving this maximum on $[0, H]$; then $x_1(T-h_*) > 0 = x_1(T)$ and $x_1(T-r) \le x_1(T-h_*)$ on $[0, h_*]$, so $h_* x_1(T-h_*) - \int_0^{h_*} x_1(T-r)\,dr > 0$ strictly by continuity, contradicting nonnegativity of the other two terms. Otherwise $x_1(T-h) \le 0$ for all $h \in [0, H]$, giving $\ddot x_1 = -|a| x_1/|x| + |a| - |g_1| h \ge |a| - |g_1| h \ge |a|/2 > 0$ for small $H$, hence $x_1(T-h) \ge \frac{|a|}{4} h^2 > 0$, a contradiction. $\square$

**(4)** Substituting $u = y/s = O(h)$ into $(1 + u^2)^{-1/2} = 1 - \frac{1}{2} u^2 + \frac{3}{8} u^4 - \dots$ and solving order-by-order yields the stated coefficients (verified symbolically to residual identically `0` in `scripts/prove_theorem_1.py`). For the energy residual, $\dot E = -g_1 x_1$ gives $E(T-h) = -\frac{1}{24} g_1^2 h^4 + O(h^5)$, and subtracting $\frac{1}{2} \dot x_1^2 - g_1 h x_1 = (\frac{1}{8} - \frac{1}{6}) g_1^2 h^4 + O(h^5) = -\frac{1}{24} g_1^2 h^4 + O(h^5)$ leaves $E_\perp = \frac{1}{2}|\dot x_\perp|^2 + |a|(|x| - x_1) = O(h^5)$. Since $|x| - x_1 = |x_\perp|^2 / (|x| + x_1) \ge |x_\perp|^2 / (3 s)$ for small angles, $|x_\perp| = O(\sqrt{s E_\perp}) = O(h^4)$. $\square$

---

## 3. Theorem 2 — Exact Bessel Transverse Modes, Heuristic Scaling Asymptotics, and the $\beta$-Dependent Transverse Spectrum (`scripts/prove_theorem_2.py`)

### Statement

1. **(Exact normal modes and Wronskians.)** Linearizing the transverse equation $y''(h) = \sigma_a \frac{|a|}{|x_\parallel(h)|} y(h)$ along the leading grazing trajectory $|x_\parallel(h)| = \frac{g_1}{6} h^3$ ($g_1 > 0$) yields $y''(h) = \sigma_a \frac{c}{h^3} y(h)$ with $c = 6|a|/g_1 > 0$. Setting $u = 2\sqrt{c/h}$, its exact fundamental solutions are:
   - **Repulsive ($\sigma_a = +1$):** $y_+(h) = \sqrt{h}\,K_1(u)$ and $y_-(h) = \sqrt{h}\,I_1(u)$, with constant Wronskian $W(y_+, y_-) = -\frac{1}{2}$. As $h \downarrow 0$, $y_-(h) \sim (4\pi)^{-1/2} c^{-1/4} h^{3/4} e^{+2\sqrt{c/h}}$ amplifies super-exponentially.
   - **Attractive ($\sigma_a = -1$):** $y_1(h) = \sqrt{h}\,J_1(u)$ and $y_2(h) = \sqrt{h}\,Y_1(u)$, with constant Wronskian $W(y_1, y_2) = -\frac{1}{\pi}$. Every nonzero homogeneous solution has oscillator energy $E_{\mathrm{osc}}(h) = \frac{1}{2}((y')^2 + \frac{c}{h^3} y^2) \sim \frac{A^2 + B^2}{2\pi} c^{1/2} h^{-3/2} \to +\infty$ as $h \downarrow 0$. Hence any trajectory obeying Theorem 1(4)'s energy bound $E_\perp(h) = O(h^5)$ must have $A = B = 0$ (both transverse oscillation modes vanish).

2. **(Heuristic minimum-separation asymptotics for the linearized model; nonlinear proof open.)** Under a small transverse position perturbation $\delta x_\perp(h_0) = \epsilon > 0$, $\delta v_\perp(h_0) = 0$, the following scalings are **heuristic asymptotics derived from the linearized critical-Stark equation** (not proved with error bounds for the full coupled nonlinear 2D ODE, which remains open):
   - **Repulsive ($\sigma_a = +1$):** projecting onto the fundamental basis gives $y_{\mathrm{lin}}(h) = 2\epsilon y_+'(h_0) y_-(h) + B y_+(h)$. Small-angle exit $|y_{\mathrm{lin}}(h_{\mathrm{exit}})| = s(h_{\mathrm{exit}})$ reads (fixing the inverted fraction in an earlier draft)
     $$
     y_-(h_{\mathrm{exit}}) = \bigl(1 + o(1)\bigr)\frac{s(h_{\mathrm{exit}})}{2\epsilon\,y_+'(h_0)} \sim \frac{2\,y_-(h_0)\,s(h_{\mathrm{exit}})}{\epsilon}
     $$
     (since $2 y_+'(h_0) y_-(h_0) \to \frac{1}{2}$ for large $u_0 = 2\sqrt{c/h_0}$; for a pure $y_-$ perturbation $y_{\mathrm{lin}} = \epsilon y_-/y_-(h_0)$, the prefactor is $1$ rather than $2$). Writing $L = \ln(1/\epsilon)$, this yields the exact **linearized** exit expansion
     $$
     h_{\mathrm{exit}} = \frac{4c}{L^2}\!\left(1 + \frac{9\ln L - 2 C_0}{L} + O\!\left(\frac{(\ln L)^2}{L^2}\right)\right), \qquad r_{\mathrm{exit}}(\epsilon) = \frac{2304\,|a|^3}{g_1^2 L^6}\!\left(1 + \frac{27\ln L - 6 C_0}{L} + O\!\left(\frac{(\ln L)^2}{L^2}\right)\right),
     $$
     where $C_0 = \ln\!\bigl[\frac{g_1}{6}\sqrt{4\pi}\,c^{1/4}(4c)^{9/4}/(2 y_+'(h_0))\bigr]$. Using $r_{\mathrm{exit}}(\epsilon)$ as a heuristic proxy for the nonlinear minimum separation motivates the logarithmic law $r_{\min}(\epsilon) \sim 2304\,|a|^3 g_1^{-2} (\ln(1/\epsilon))^{-6}$ (with slow $O(\ln L/L)$ convergence).
   - **Attractive ($\sigma_a = -1$):** heuristic conservation of the linearized adiabatic invariant $I_0 = E_{\mathrm{osc}}(h_0)/\omega(h_0) = \frac{1}{2} c^{1/2} h_0^{-3/2} \epsilon^2$ gives envelope $A(h)^2 \approx 2 I_0/\omega(h) = 2 I_0 c^{-1/2} h^{3/2}$ and time-averaged feedback $\langle |a| y^2/(2s^2)\rangle \approx 18 |a| c^{-1/2} g_1^{-2} I_0 h^{-9/2}$. Balancing against $g_1 h$ motivates $h_{\mathrm{turn}} \propto \epsilon^{4/11}$ and the heuristic algebraic turnaround law $r_{\min}(\epsilon) \propto \epsilon^{12/11}$ (with $y/s \sim \epsilon^{2/11} \ll 1$ at turnaround).

3. **(Exact $\beta$-dependent transverse spectrum and the $|b| = 9|a|$ bifurcation for $N=2$, $|b| \ne |a|$.)** In the non-critical comoving regime of `#14242` §§4–6.3, $2 b_{12} = a \hat b_{12} + b$ gives the indicial matrix $M_* = \begin{pmatrix}0 & I \\ L & I\end{pmatrix}$ with $L = \mathrm{diag}(0, L_\perp, L_\perp)$. In `#14242`, $\beta$ may be chosen **freely** in $(1/2, 1)$ avoiding all real parts of $\sigma(M_*)$, yielding positive spectral dimension $k(\beta) = \dim \Pi_+(\beta)$ (where the longitudinal roots $\{0, 1\}$ always contribute $1$ mode):
   - **Attractive ($a < 0$, $|b| > |a|$):** $|b_{12}| = (|b| - |a|)/2$, $L_\perp = -2|a|/(|b| - |a|)$, discriminant $1 + 4L_\perp = (|b| - 9|a|)/(|b| - |a|)$.
     - For $1 < |b|/|a| < 9$: complex-conjugate roots $\frac{1}{2} \pm i\omega$ ($\omega = \frac{1}{2}\sqrt{\frac{8|a|}{|b|-|a|} - 1}$), so $k(\beta) = 5$ for **all** $\beta \in (1/2, 1)$.
     - At $|b|/|a| = 9$: defective Jordan block $\begin{pmatrix}1/2 & 1 \\ 0 & 1/2\end{pmatrix}$ (multiplicity $2$ per transverse direction), so $k(\beta) = 5$ for **all** $\beta \in (1/2, 1)$.
     - For $|b|/|a| > 9$: real distinct roots $0 < \lambda_- < \frac{1}{2} < \lambda_+ < 1$ with $\lambda_+ = \frac{1}{2} + \frac{1}{2}\sqrt{\frac{|b|-9|a|}{|b|-|a|}}$. For any $\beta \in (1/2, 1) \setminus \{\lambda_+\}$,
       $$
       k(\beta) = \begin{cases} 5 & \text{if } \beta \in (\lambda_+, 1)\;\Longleftrightarrow\; |b|/|a| < \rho_{\mathrm{jump}}(\beta), \\ 3 & \text{if } \beta \in (1/2, \lambda_+)\;\Longleftrightarrow\; |b|/|a| > \rho_{\mathrm{jump}}(\beta), \end{cases} \qquad \rho_{\mathrm{jump}}(\beta) = 1 + \frac{2}{\beta(1-\beta)}.
       $$
       For example, at $|b|/|a| = 17$, $\lambda_+ = \frac{1}{2} + \frac{\sqrt{2}}{4} \approx 0.85355339$, so $k(0.75) = 3$ whereas **$k(0.9) = 5$**; and at fixed $\beta = 3/4$, $\rho_{\mathrm{jump}}(3/4) = 35/3 \approx 11.6667$, so $|b|/|a| = 10$ already gives $k(0.75) = 5$. Consequently, in `#14242`'s construction, **$k = 5$ (codimension $\ge 4$ in the 5D vacuum slice) is achievable for every attractive $|b| > |a|$** by picking $\beta \in (\lambda_+, 1)$ (with gap $1 - \lambda_+ \sim 2|a|/|b| \to 0$ as $|b|/|a| \to \infty$). What changes at $|b| = 9|a|$ is strictly the real-to-complex Jordan-block bifurcation and the **minimal** admissible dimension $\min_{\beta \in (1/2, 1)\setminus \mathrm{Re}(\sigma)} k(\beta)$ (jumping from $3$ to $5$).
   - **Repulsive branch 1 ($a > 0$, $|b| > a$):** $|b_{12}| = (|b| + a)/2$, $L_\perp = 2a/(|b| + a) \in (0, 1)$, so $\lambda_- < 0 < 1 < \lambda_+$ and $k(\beta) = 3$ for **all** $\beta \in (1/2, 1)$.
   - **Repulsive branch 2 ($a > 0$, $|b| < a$):** $|b_{12}| = (a - |b|)/2$, $L_\perp = 2a/(a - |b|) > 2$, so $\lambda_- < -1 < 2 < \lambda_+$ and $k(\beta) = 3$ for **all** $\beta \in (1/2, 1)$ (connecting continuously to the $x_1 < 0$ grazing branch as $|b| \uparrow a$).

### Proof

**(1)** Differentiating $y(h) = \sqrt{h}\,Z_1(u)$ with $u = 2\sqrt{c/h}$ ($u' = -u/(2h)$) reduces $y'' - \sigma_a (c/h^3) y = 0$ directly to the Bessel/modified-Bessel equation of order $1$ (verified identically via SymPy `besselsimp` in `scripts/prove_theorem_2.py`). The Wronskians follow from $W(\sqrt{h}\,f(u), \sqrt{h}\,g(u)) = h u' (f g' - f' g) = -\frac{1}{2} u W_u(f, g)$ together with $W_u(K_1, I_1) = 1/u$ and $W_u(J_1, Y_1) = 2/(\pi u)$, giving $-1/2$ and $-1/\pi$ respectively. Hankel's large-$u$ asymptotics give $|J_1(u)|, |Y_1(u)| \sim \sqrt{2/(\pi u)} = \pi^{-1/2} c^{-1/4} h^{1/4}$, so $E_{\mathrm{osc}}(h) \sim \frac{A^2 + B^2}{2\pi} c^{1/2} h^{-3/2}$ and the combined envelope $(E_{J_1} + E_{Y_1})/\omega \to 1/\pi$.

**(2)** For the linearized repulsive problem with $y(h_0)=\epsilon, y'(h_0)=0$, solving $\epsilon = A y_-(h_0) + B y_+(h_0)$ and $0 = A y_-'(h_0) + B y_+'(h_0)$ with $W(y_+, y_-) = -1/2$ yields $A = 2\epsilon y_+'(h_0)$. Since $y_-(h)/y_+(h) \to \infty$ super-exponentially as $h \downarrow 0$, setting $y_{\mathrm{lin}}(h_{\mathrm{exit}}) = s(h_{\mathrm{exit}}) = \frac{g_1}{6} h_{\mathrm{exit}}^3$ gives $y_-(h_{\mathrm{exit}}) = (1 + o(1)) s(h_{\mathrm{exit}})/(2\epsilon y_+'(h_0))$. Substituting $y_-(h) = (4\pi)^{-1/2} c^{-1/4} h^{3/4} e^{2\sqrt{c/h}}(1 + O(h^{1/2}))$ and taking logarithms gives $2\sqrt{c/h_{\mathrm{exit}}} = L + \frac{9}{4}\ln h_{\mathrm{exit}} + \ln\bigl[\frac{g_1}{6}\sqrt{4\pi} c^{1/4}/(2 y_+'(h_0))\bigr] + O(h_{\mathrm{exit}}^{1/2})$; iterating $h_{\mathrm{exit}} = 4c/L^2 \cdot (1 + O(\ln L / L))$ yields the stated $h_{\mathrm{exit}}$ and $r_{\mathrm{exit}}$ expansions (verified in `data/results_t2.json`: ratio `1.0023` at $\epsilon = 10^{-20}$, `1.0332` at $\epsilon = 10^{-50}$, and `1.0231` at $\epsilon = 10^{-100}$, vs leading-only `1.2110`, `1.3412`, `1.2588`). Note that extending either this exit scaling or the attractive heuristic balance ($18|a|c^{-1/2}g_1^{-2} I_0 h^{-9/2} \sim g_1 h \implies h^{11/2} \propto \epsilon^2$, $r_{\min} \propto \epsilon^{12/11}$) to the full coupled nonlinear 2D ODE with rigorous error bounds is **not** proved here and remains open.

**(3)** For $L = \mathrm{diag}(0, L_\perp, L_\perp)$ on $W \cong \mathbb{R}^3$, the indicial equation is $\lambda^2 - \lambda - L = 0$. The longitudinal block gives $\lambda \in \{0, 1\}$, contributing one eigenvalue $\beta > 0$ to $A = \beta I - M_*$ for every $\beta \in (1/2, 1)$. Each transverse direction has discriminant $1 + 4L_\perp$ and roots $\lambda_\pm = (1 \pm \sqrt{1+4L_\perp})/2$. For $a < 0$, $L_\perp = -2|a|/(|b|-|a|)$ gives $1 + 4L_\perp = (|b|-9|a|)/(|b|-|a|)$, vanishing at $|b| = 9|a|$ ($L_\perp = -1/4$, defective Jordan block of eigenvalue $1/2$). When $1 < |b|/|a| \le 9$, both transverse roots satisfy $\mathrm{Re}(\lambda_\pm) = 1/2 < \beta$, giving $k(\beta) = 1 + 4 = 5$ for all $\beta \in (1/2, 1)$. When $|b|/|a| > 9$, $0 < \lambda_- < 1/2 < \lambda_+ < 1$, so $\beta - \lambda_+ > 0 \iff \beta > \lambda_+ \iff (2\beta-1)^2 > (|b|-9|a|)/(|b|-|a|) \iff |b|/|a| < 1 + 2/(\beta(1-\beta))$, yielding $k(\beta) = 5$ for $\beta \in (\lambda_+, 1)$ and $k(\beta) = 3$ for $\beta \in (1/2, \lambda_+)$. For $a > 0$, both branches satisfy $L_\perp > 0$, hence $\sqrt{1 + 4L_\perp} > 1$, so $\lambda_- < 0 < \beta < 1 < \lambda_+$ and $k(\beta) = 3$ for all $\beta \in (1/2, 1)$. $\square$

---

## 4. Theorem 3 — Relativistic Boost Scaling, Monotone Repulsive Identity, and $N=2$ Error Sharpening (`scripts/prove_theorem_3.py`)

1. **Exact cone/boost algebra:** $M(u) = M(u)^\top$, $M(u) u = u$, $\det M(u) = (1-|u|^2)^2$, $S(u)^2 = M(u)$, $\det S(u) = 1 - |u|^2$, $G(u) M(u) = (1 - |u|^2)^{3/2} I$, $S(u) G(u) S(u) = (1 - |u|^2)^{3/2} I$, $x + u \times (u \times x) = M(u) x$, $\rho_u(x) = \sqrt{x^\top M(u) x} = |S(u) x|$, and $S(u)(x/\rho_u(x)) = z/|z|$. The mutual cone force cancels identically in the center of bare mass ($m_1 A_{12}(x; U) + m_2 A_{21}(-x; U) = 0$).
2. **Lorentz transformation of $E_{\mathrm{crit}}$:** Under a boost $U = (\beta, 0, 0)$ with pure electric field: a parallel field obeys $S(U) G(U) \hat e_1 = (1-\beta^2)^{3/2} \hat e_1$, matching $c(U) = \frac{\kappa^2}{2}(1-\beta^2)^{3/2}$, so $E_{\mathrm{crit},\parallel} = \kappa^2 e/2$ is strictly Lorentz invariant; a transverse field obeys $S(U) G(U) \hat e_2 = (1-\beta^2)\hat e_2$, so $E_{\mathrm{crit},\perp}(\beta) = \frac{\kappa^2 e}{2}\sqrt{1 - \beta^2} = E_{\mathrm{crit}} / \gamma$.
3. **Exact monotone operator identity (repulsive $a > 0$):** For all $x, y \in \mathbb{R}^3 \setminus \{0\}$,
   $$
   \left(\frac{x}{|x|} - \frac{y}{|y|}\right) \cdot (x - y) = (|x| + |y|)\left(1 - \frac{x \cdot y}{|x|\,|y|}\right) \ge 0,
   $$
   and $D(x/|x|) = |x|^{-1}(I - \hat x \hat x^\top)$ is symmetric positive semidefinite with eigenvalues $\{0, |x|^{-1}, |x|^{-1}\}$.
4. **$N=2$ error bound sharpening:** In `#14242` §6.3 (line 315), the comoving acceleration error is bounded by $O(|w| + |z|/h)$ because for $N \ge 3$ an outside charge sharing the same limiting position $Q$ (with $U_j \ne U$) produces a cone field with spatial Lipschitz constant $O((|U_j - U| h)^{-1})$. For $N = 2$, the outside set is empty, so $F_I = F^0 + L_1 + L_2$. Because $D^2 \mapsto J_2(\kappa D)/D^2 = \frac{\kappa^2}{8} - \frac{\kappa^4}{96} D^2 + \frac{\kappa^6}{3072} D^4 - \dots$ is entire and the retarded delay satisfies $\partial_\ell(\ell - |x - q_j(t-\ell)|) \ge 1 - V > 0$, $F_I$ has spatial Lipschitz constant $O(1)$ uniformly up to $T$, sharpening the $N=2$ error to $O(|w| + |z|)$.

All identities are verified symbolically in SymPy and numerically to $< 10^{-77}$ in 80-dps `flint` Arb (and $< 10^{-15}$ in ISO C++17).

---

## 5. Theorem 4 — Retarded Self-Force, Erratum Audit, and Small-$\kappa$ Maclaurin Structure (`scripts/prove_theorem_4.py`)

1. **Static Yukawa–retarded matching:** The BLTP electrostatic potential $\Phi(r) = e(1 - e^{-\kappa r})/r$ has finite self-energy $U_{\mathrm{self}} = \frac{1}{2} e^2 \kappa$ and electric field
   $$
   E(r) = e \kappa^2 \sum_{n=0}^{\infty} \frac{(-1)^n (n+1)}{(n+2)!} (\kappa r)^n \hat r = \left(\frac{1}{2} e\kappa^2 - \frac{1}{3} e\kappa^3 r + \frac{1}{8} e\kappa^4 r^2 - \frac{1}{30} e\kappa^5 r^3 + \frac{1}{144} e\kappa^6 r^4 - \dots\right)\hat r.
   $$
   This matches the retarded decomposition $C_j + L_j$ term-by-term via the exact Weber–Schafheitlin integral $\int_0^\infty u^{-2} J_2(u)\,du = 2^{-2}\Gamma(1/2)/\Gamma(5/2) = 1/3$ and at finite $\kappa r \in \{0.2, 0.5, 1.0\}$ (80-dps `mpmath` Wynn-$\varepsilon$ acceleration over exact $J_2$ zeros, agreement $< 10^{-22}$).
2. **Exact `arXiv:1907.11239v4` Erratum cancellation and `arXiv:2303.01720v2` Eq. (5.14) sign typo:** For straight-line motion from rest, corrected Eq. (87) of `1907.11239v4` (p. 16, verified on zoomed PDF crop) is
   $$
   F_0^{(2)}(t) = -\frac{1}{2} e^2 \kappa^2 \left[\frac{2}{\beta} - \frac{1}{\beta^2}\ln\frac{1+\beta}{1-\beta}\right] - e^2 \kappa^2 \int_0^\beta \frac{1}{b^3}\left[b\frac{2-b^2}{1-b^2} - \ln\frac{1+b}{1-b}\right]\,db.
   $$
   Exact differentiation yields $\frac{d}{d\beta}\bigl[-\frac{1}{2}(2/\beta - \beta^{-2}\ln\frac{1+\beta}{1-\beta})\bigr] - \beta^{-3}\bigl[\beta\frac{2-\beta^2}{1-\beta^2} - \ln\frac{1+\beta}{1-\beta}\bigr] \equiv 0$, with $\lim_{\beta\downarrow 0}$ vanishing, so $F_0^{(2)}(t) \equiv 0$ identically (verified in SymPy, $< 10^{-55}$ in `mpmath`, and $< 10^{-14}$ in C++17). This directly contrasts with the struck-out pre-erratum Eq. (89) $-\frac{1}{6} e^2 \kappa^2 v/c$. Notably, visual inspection of `arXiv:2303.01720v2` p. 10, Eq. (5.14) catches a **printed sign typo** (`+` instead of `-` before the integral), which would yield $+0.394449\,e^2\kappa^2$ at $\beta = 0.5$ rather than Eq. (5.15)'s $0$ (`AUD-11`).
3. **Direct retarded-integral derivation of `arXiv:2506.08799v3` Eqs. (4.1)–(4.3):** For nonrelativistic straight-line motion from rest ($q(s) = v(s) = 0$ for $s \le 0$, $D \to t - s$), expanding the past integral $\int_{\kappa t}^\infty u^{-2} J_2(u)\,du = \frac{1}{3} - \frac{1}{8}\kappa t + \frac{1}{288}\kappa^3 t^3 - \dots$ and the future integral $-\kappa^2 \int_0^t (\frac{1}{8}\kappa^2 - \frac{1}{96}\kappa^4(t-s)^2)(q(t)-q(s)-v(s)(t-s))\,ds$ cancels the $\pm \frac{1}{8} e^2 \kappa^4 t q(t)$ terms identically via $\int_0^t (t-s) q'(s)\,ds = \int_0^t q(s)\,ds$, reproducing
   $$
   F_0^{(2)}(t) = 0, \qquad F_0^{(3)}(t) = -\frac{1}{3} \kappa^3 e^2 q(t), \qquad F_0^{(4)}(t) = +\frac{1}{4} \kappa^4 e^2 \int_0^t q(s)\,ds, \qquad F_0^{(5),\mathrm{nr}}(t) = 0.
   $$
4. **History-dependence of $\frac{d}{dt} L_{\mathrm{self}}(T)$ at a grazing endpoint:** Evaluated on a compactly accelerated $C^2$ grazing past trajectory $q(s) = 2 s^3 (s+1)^3$ on $[-1, 0]$ (extended by $0$ for $s < -1$, so $q(0) = v(0) = a(0) = 0$ and $|v(s)| < 0.2$ everywhere), the exact integral formula for $\frac{d}{dt} L_{\mathrm{self}}(0)$ matches one-sided finite differences to $< 10^{-8}$ and is strictly nonzero, demonstrating quantitatively why the balance $|a| = |b|$ involves the entire incoming history.

---

## 6. Theorem 5 — Full Coupled Relativistic 2-Body Numerical Cross-Check (`cpp/bltp_check.cpp`, `scripts/prove_theorem_5.py`)

An independent zero-dependency ISO C++17 verifier (`g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic`) implements:
- exact composite 32-point Gauss–Legendre quadrature with Wynn-$\varepsilon$ acceleration for oscillatory Bessel-$J_2$ tails;
- the full coupled relativistic 2-body symmetric 1D BLTP retarded-tail Cauchy problem (cubic Hermite history interpolation, bisection retarded-delay solver $\ell = z_1 + z(t-\ell)$, exact straight-past tail via $\frac{1}{3} - \int_0^{u_0} u^{-2} J_2(u)\,du$, and RK4 predictor-corrector time stepping);
- comparison against the exact analytical relativistic cone-only collision time $T_{\mathrm{cone}} = \sqrt{z_0^2 + 4 z_0}$ and independent SciPy `solve_ivp` integration of the static-Yukawa model;
- an external-field scan across $E_0 / E_{\mathrm{crit}} \in \{0.0, 0.5, 0.9, 1.0, 1.05, 1.2\}$ (noting that $E_{\mathrm{crit}} = \kappa^2 e/2$ is the *contact* threshold, strictly larger than the finite-distance Yukawa attraction at $r_0 = 2 z_0 = 1.0$);
- 2D critical-Stark RK4 sweeps providing numerical evidence consistent with the heuristic linearized scaling laws $r_{\min}(\epsilon) \sim (\ln(1/\epsilon))^{-6}$ (repulsive) and $r_{\min}(\epsilon) \sim \epsilon^{12/11}$ (attractive), plus the $g_1 = -1$ sign obstruction.

All numerical results and cross-check residuals are populated directly from `data/results_t1.json`–`data/results_t5.json` and `data/cpp_results.json` in `README.md`.

---

## 7. Remaining Open Obstruction

Even combining `#14242` Theorems 1–3 with Theorems 1–5 above, the full PC-1619 question remains **open**:
1. For $N = 2$ with $\alpha_1 \ne \alpha_2$, Theorems 1–2 establish the sign obstruction, normal form, exact Bessel transverse instability ($I_1/K_1$ and $J_1/Y_1$), heuristic linearized scaling laws (full nonlinear proofs with error bounds remain open), and the full-3D repulsive theorem ruling out $\liminf_{h\downarrow 0}(|b_{T-h}| - a_{T-h})/h > 0$. Turning the transverse-mode obstruction into a full countable Lipschitz cover (ruling out an open set of $|a|=|b|$, $|x|=o(h^2)$ collisions **including** $g_1 = 0$, $C^\infty$-flat $|b_t|-|a_t|$, and general coupled $\dot b_\perp \ne 0$ for $a < 0$) remains open.
2. For $N \ge 3$ with mixed bare-mass signs, the rescaled energy functional loses positive definiteness, so even ruling out $|q_i - q_j| = o(h^2)$ collisions in the common-ratio regime remains open.
3. No claim of global existence or non-existence of robust collisions is made outside the explicitly proved hypotheses above.
