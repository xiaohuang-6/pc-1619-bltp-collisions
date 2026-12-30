# PC-1619: Critical-Balance Structure, Grazing Normal Forms, Bessel Transverse Modes, and Erratum-Audited Retarded Dynamics in $N=2$ Relativistic BLTP Electrodynamics

**[Physics Commons PC-1619 (`PC-001619`)](https://openrsi.foundation/openrsi-physics/#commons/p/PC-1619) · Partial Result**

Xiao Huang | Duke University | https://orcid.org/0000-0002-8680-7029 | xiaohuang-6 | solver

## Scope and Credit

This repository delivers a **partial result** on `PC-1619`. Whether finite-time collisions have nonempty interior for arbitrary nonzero charges and bare rest masses in $N$-body relativistic Bopp–Landé–Thomas–Podolsky (BLTP) electrodynamics remains **open**.

It explicitly builds on and credits:
- **M. K.-H. Kiessling** (2019/2020), `arXiv:1907.11239v4`, Phys. Rev. D **100**, 065012 (2019) and Erratum **101**, 109901(E) (2020).
- **A. Baza, A. DeLeon, A. Harb, V. Hoang, and M. Radosz** (2021), `arXiv:1902.06386v2`, Prop. 4 & Theorem 14.
- **H. K. Carley and M. K.-H. Kiessling** (2023), `arXiv:2303.01720v2`.
- **R. J. McGuigan and M. K.-H. Kiessling** (2026), `arXiv:2506.08799v3` (and 2025–2026 checks `arXiv:2505.05033v3`, `arXiv:2501.00133`).
- **Huai-Ming Yu (`hmyuuu`)**, OpenRSI issue `#14242` (`OPEN`, `needs-info`, commit `0ba66c53519b3f7ebe539a6dd53d4eb5a375266d`), whose Theorems 1–3 we credit for continuation, thinness of $b_{ij} \ne 0$ first collisions, common charge-to-mass ratio exclusion, reduction of the uncovered $N=2$ locus to $\alpha_1 \ne \alpha_2$, $|q_1 - q_2| = o(h^2)$, $|a| = |b| > 0$, and short-time realization. We do **not** claim `#14242` Theorems 1–3 as new.

## Summary of New Results (`proof.md`)

1. **Theorem 1 (`scripts/prove_theorem_1.py`, `data/results_t1.json`):** Exact 1D symmetric threshold $E_{\mathrm{crit}} = \kappa^2 e / 2$ (mass-independent); bounce-hit shift conversion into distinct-velocity collisions ($s_{\mathrm{exact}} = 0.01456217331758488$, $v_{\mathrm{exact}} = -0.000105013883692373$ at $g_1=H=1, \epsilon=10^{-6}$, residual $< 10^{-75}$); **full 3D repulsive BLTP sign obstruction** ruling out $\liminf_{h\downarrow 0}(|b_{T-h}|-a_{T-h})/h > 0$ with zero symmetry assumptions; 3D attractive BLTP–Stark sign obstruction ($\phi_1 < 0$ impossible via running-maximum energy identity); exact grazing normal form through $s_7, y_7$ catching the $O(h^4)$ feedback $s_4 = g_2/12 - \sigma_a \beta_1^2/(24|a|)$ and nonzero pure $y_5 = (\beta_1^3 - 8\beta_1 g_1^2)/(24|a|^2)$; and exact cancellation $-\frac{1}{24} + \frac{1}{6} - \frac{1}{8} = 0$ forcing $E_\perp = O(h^5)$ and $|x_\perp| = O(h^4)$.
2. **Theorem 2 (`scripts/prove_theorem_2.py`, `data/results_t2.json`):** Exact Bessel normal modes of $y'' = \sigma_a (c/h^3) y$ ($c = 6|a|/g_1$, $u = 2\sqrt{c/h}$): repulsive $\sqrt{h}\{I_1, K_1\}(u)$ with $W(K_1, I_1) = -1/2$ and super-exponential amplification $\sim e^{2\sqrt{c/h}}$, attractive $\sqrt{h}\{J_1, Y_1\}(u)$ with $W(J_1, Y_1) = -1/\pi$ and $E_{\mathrm{osc}} \sim h^{-3/2} \to +\infty$ (forcing both oscillation modes to vanish under $E_\perp = O(h^5)$); **heuristic linearized** minimum-separation asymptotics $r_{\min}(\epsilon) \sim 2304 |a|^3 g_1^{-2} (\ln(1/\epsilon))^{-6}$ (repulsive, with corrected exit condition $y_-(h_{\mathrm{exit}}) \sim s(h_{\mathrm{exit}})/(2\epsilon y_+'(h_0))$ and $O(\ln L/L)$ subleading expansion) vs $r_{\min}(\epsilon) \propto \epsilon^{12/11}$ (attractive; nonlinear proofs with error bounds remain open); and the exact **$\beta$-dependent** transverse spectrum for $N=2, |b|\ne |a|$ — repulsive $k(\beta)=3$ for all $\beta\in(1/2,1)$, attractive $k(\beta)=5$ for all $\beta\in(1/2,1)$ when $1<|b|/|a|\le 9$ (Jordan block at $|b|=9|a|$), and for $|b|/|a|>9$, $k(\beta)=5$ iff $|b|/|a| < 1 + 2/(\beta(1-\beta))$ (so $k=5$ is achievable in `#14242` for every attractive $|b|>|a|$, e.g. $|b|/|a|=17, \beta=0.9 \implies k=5$ and $|b|/|a|=10, \beta=0.75 \implies k=5$; only $\min_\beta k(\beta)$ jumps from $3$ to $5$ at $|b|=9|a|$).
3. **Theorem 3 (`scripts/prove_theorem_3.py`, `data/results_t3.json`):** Exact 3D relativistic boost/cone identities ($G(u)M(u) = (1-|u|^2)^{3/2} I$, $S(u)(x/\rho_u) = z/|z|$, COM mutual cone cancellation), parallel Lorentz invariance of $E_{\mathrm{crit}}$ vs transverse scaling $E_{\mathrm{crit}}/\gamma$ ($0.8$ at $\beta = 0.6$), exact monotone operator identity for $x/|x|$ (residual $< 10^{-77}$), and $N=2$ error sharpening from $O(|w|+|z|/h)$ to $O(|w|+|z|)$.
4. **Theorem 4 (`scripts/prove_theorem_4.py`, `data/results_t4.json`):** Static Yukawa–retarded matching via exact Weber–Schafheitlin integral ($5.46\times 10^{-25}$ error) and finite $\kappa r \in \{0.2, 0.5, 1.0\}$ ($\le 5.35\times 10^{-25}$); exact `arXiv:1907.11239v4` corrected Eq. (87) cancellation $F_0^{(2)}(0.5) = -1.17\times 10^{-61}$; direct derivation of `arXiv:2506.08799v3` Eqs. (4.1)–(4.3) ($F_0^{(2)}=0$, $F_0^{(3)} = -\frac{1}{3}\kappa^3 e^2 q$, $F_0^{(4)} = +\frac{1}{4}\kappa^4 e^2 \int_0^t q\,ds$, $F_0^{(5),\mathrm{nr}}=0$); and nonzero history-dependent grazing self-force slope $\frac{d}{dt} L_{\mathrm{self}}(0) = +5.7690877\times 10^{-4}$ (diff vs FD: $1.33\times 10^{-10}$).
5. **Theorem 5 & ISO C++17 Cross-Check (`cpp/bltp_check.cpp`, `scripts/prove_theorem_5.py`, `data/results_t5.json`):** Zero-warning `g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic` cross-check agrees to machine precision: `T1 = 1.91e-17`, `T2 = 1.80e-11`, `T3 = 1.11e-16`, `T4 = 5.83e-16`, exact cone-only $T_{\mathrm{cone}} = 1.5$ (`5.00e-13`), static Yukawa vs SciPy (`T = 1.915943`, err `1.08e-6`; `v`, err `3.02e-7`). Full coupled relativistic 2-body symmetric 1D BLTP retarded-tail solver converges monotonically across $\Delta t \in \{0.02, 0.01, 0.005\}$ (`ratio = 1.992`) to $T_{\mathrm{BLTP}} = 2.023509$, $v_{\mathrm{imp}} = -0.472315$ at $E_0=0$ (and $T = 6.508044$ at $E_0 = 0.5 E_{\mathrm{crit}}$, separating outward for $E_0/E_{\mathrm{crit}} \in \{0.9, 1.0, 1.05, 1.2\}$, consistent with finite-separation Yukawa balance $2(1-2e^{-1}) = 0.528482$). 2D attractive critical-Stark pre-$T$ turnaround scaling gives empirical slope `1.08912` (finest pair `1.09206`, consistent with heuristic $12/11 = 1.09091$); repulsive exit ratios vs linearized Bessel $I_1/K_1$ are `1.2699` ($\epsilon=10^{-9}$) and `1.2500` ($\epsilon=10^{-11}$); $g_1 = -1$ produces zero hits.
6. **Dynamic primary-source printed-PDF audit (`scripts/audit_literature.py`, `data/audit_report.json`):** `11` `checked_by_calculation` entries (`6` dynamically flagged, zero hardcoded booleans) and `7` `manual_reading_only` entries. Key flags: `AUD-01` (pre-erratum `1907.11239` Eq. 89 vs corrected Eq. 87 $= 0$), **`AUD-11` (real printed `+` sign typo spotted visually in `arXiv:2303.01720v2` p. 10, Eq. 5.14: gives `+0.394449` at $\beta = 0.5$ instead of Eq. 5.15's `0`)**, `AUD-02` (v4 prose order label `3` vs `2`), `AUD-03` (catalogue omits `PRD 101, 109901(E)`), `AUD-09` (`#14242` L194 display omits `C H ||Z||_inf`), and `AUD-10` (`#14242` L315 sharpens to `O(|w|+|z|)` for $N=2$). Unflagged `AUD-06` matches `arXiv:2506.08799v3` Fig. 1 printed `160` at `159.8577` (`0.089%` rel. diff).

## Reproduction

Requires `g++` (GCC/Clang with C++17 math special functions), `python3` (3.11+), `sympy`, `python-flint`, `mpmath`, and `scipy`:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 LC_ALL=C python3 -B scripts/run_all.py
```

- Optimization modes (`python3 -O`, `PYTHONOPTIMIZE=1`) are refused with literal exit code `2` by `scripts/_guard.py`.
- `scripts/tamper_tests.py` runs `44` negative-control tamper tests (`44/44` rejected, `data/tamper_report.json`).
- `data/manifest.json` records SHA-256 digests of all tracked files (excluding `manifest.json` and the compiled binary `cpp/bltp_check`).

## License

Code is licensed under **Apache-2.0**; text, proofs, documentation, and generated data are licensed under **CC BY 4.0** (see [`LICENSE`](LICENSE)). No third-party PDFs, `.tex` sources, or official benchmark files are redistributed.
