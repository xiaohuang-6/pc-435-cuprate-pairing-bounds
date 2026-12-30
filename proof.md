# Proof and Verified Numerical Record for PC-435

**Problem:** [PC-435 · Microscopic pairing mechanism of high-temperature cuprate superconductors](https://openrsi.foundation/openrsi-physics/commons/p/PC-000435/)

**Scope statement (partial result):** This document establishes five analytical and finite-cluster results for the 2D extended Hubbard ($t$-$t'$-$U$-$V$) and Schrieffer–Wolff downfolded ($t$-$t'$-$J$-$J'$-$V$-$t_3$) cuprate models (with exact occupation-dependent 2nd-order denominators for nonzero $V$), together with a dynamic primary-source audit of 2025–2026 literature. It does **not** solve the thermodynamic-limit pairing mechanism, establish macroscopic $d$-wave ODLRO, or predict $T_c$ in real doped copper oxides. All finite-cluster results are strictly scoped to their stated lattices, fillings, and model Hamiltonians; prior kinematic obstruction submission `#1893` (and review `#1904`) is cited and has zero overlap with this work.

---

## Model Hamiltonians and Conventions

On a 2D square lattice (open $2\times 2$ or periodic torus $\mathbb{Z}^2 / (\mathbb{Z}\mathbf{a}_1 + \mathbb{Z}\mathbf{a}_2)$ with $N$ sites), counting each undirected nearest-neighbor (NN) bond $\langle i,j\rangle$ and next-nearest-neighbor (NNN) diagonal bond $\langle\langle i,j\rangle\rangle$ once (with periodic multiplicity preserving $\varepsilon(\mathbf{k}) = -2t(\cos k_x + \cos k_y) - 4t'\cos k_x \cos k_y$):

$$H_{t\text{-}t'\text{-}U\text{-}V} = -t \sum_{\langle i,j\rangle,\sigma}(c_{i\sigma}^\dagger c_{j\sigma} + \mathrm{h.c.}) - t' \sum_{\langle\langle i,j\rangle\rangle,\sigma}(c_{i\sigma}^\dagger c_{j\sigma} + \mathrm{h.c.}) + U \sum_i n_{i\uparrow} n_{i\downarrow} + V \sum_{\langle i,j\rangle} n_i n_j.$$

We work in units $t = 1$ throughout. Negative $V < 0$ is an attractive NN density–density interaction (as fitted in the doped cuprate ladder RIXS+DMRG study `arXiv:2501.10287`, $V \approx -1.0t$ to $-1.25t$ while adjusting $U$ to keep $U - V = 8t$ fixed; here we perform fixed-$U = 8t$ sweeps so the effect of $V$ on virtual-state denominators is tracked explicitly). The two-hole pair binding energy is

$$\Delta_p = 2 E_0(N_0 - 1) - E_0(N_0) - E_0(N_0 - 2),$$

so $\Delta_p > 0$ denotes net two-hole attraction. On the $4\times 4$ torus ($N_0 = 16$), the four-hole compressibility / phase-separation diagnostic is

$$\Delta_{\mathrm{PS}}^{(4)} = 2 E_0(14) - E_0(16) - E_0(12),$$

so $\Delta_{\mathrm{PS}}^{(4)} > 0$ signals a droplet / phase-separation instability where two 2-hole pairs lower energy by clustering into a 4-hole state. All pairing-symmetry gaps are written $s - d \equiv E_0(\mathbf{K}=0, A_1/s^*) - E_0(\mathbf{K}=0, B_1/d_{x^2-y^2})$ (or $C_4=+1$ minus $C_4=-1$ on chiral tilted tori $\sqrt{10}$), so $s - d > 0$ favors $d$-wave over extended $s$-wave.

---

## Theorem 1 — Exact 2nd-Order Schrieffer–Wolff Downfolding, Particle–Hole Map, Singlet Identity, and Five-Site Cross Symmetry Splitting

**Script & data:** `scripts/prove_theorem_1.py`, `data/results_t1.json` (`SymPy 1.14.0`, `python-flint 0.9.0` at 80 dps).

### 1.1 Exact Löwdin / Van Vleck Downfolding

Projecting $H_{t\text{-}t'\text{-}U\text{-}V}$ onto the no-double-occupancy subspace $P$ ($\prod_i (1 - n_{i\uparrow}n_{i\downarrow})$) via $H_{\mathrm{eff}} = P H P + \frac{1}{2} P T Q \left[(E_P - H_{QQ})^{-1} + \mathrm{h.c.}\right] Q T P$ yields exact **occupation-dependent** virtual-state energy denominators. For any configuration $|a\rangle \in P$ with NN neighbor-occupation sum $N_r = \sum_{s \in \mathcal{N}_{\mathrm{NN}}(r)} n_s$ and NN bond multiplicity $A_{rs} \in \{0,1\}$ (no self-loops):

$$\Delta_{ij} = E_Q - E_a = U + V(N_j - N_i - A_{ij}), \qquad \Delta_{jm} = E_Q - E_b = U + V(N_j - N_m - A_{ij} + A_{im}),$$

where $|Q\rangle$ has a doublon on $j$ created by $i \to j$ ($n_i = n_j = 1$) and $|b\rangle$ is obtained by $j \to m$ ($n_m = 0$). (For $m = i$ exchange, the reverse hop $j \to i \to j$ has $\Delta_{ji} = U + V(N_i - N_j - A_{ij})$.) Thus:

- **Exact 2-site exchange ($m = i$):** bond coupling $J_{ij}(a) = 2 t_{ij}^2 \left(\Delta_{ij}^{-1} + \Delta_{ji}^{-1}\right)$ multiplying $\mathbf{S}_i \cdot \mathbf{S}_j - \frac{1}{4} n_i n_j$:
  - Away from adjacent holes ($N_i = N_j$): $J_{\mathrm{NN}}(U, V) = \dfrac{4t^2}{U - V}$ and $J_{\mathrm{NNN}}(U) = \dfrac{4t'^2}{U}$ (unchanged by NN $V$).
  - On an NN bond with one site adjacent to a single hole on a coordination-$z$ square lattice ($N_i = z, N_j = z-1$): $\Delta_{ij} = U - 2V, \Delta_{ji} = U$, giving $J_{\mathrm{NN}}^{\mathrm{adj}} = 2t^2\!\left(\frac{1}{U} + \frac{1}{U-2V}\right) = \dfrac{4t^2(U-V)}{U(U-2V)}$, which differs from $\frac{4t^2}{U-V}$ by $+\dfrac{4t^2 V^2}{U(U-2V)(U-V)} = \mathcal{O}(t^2 V^2 / U^3)$.
- **Exact 3-site correlated hopping ($m \ne i$):** for every ordered triple $(m, j, i)$ with $n_i = n_j = 1, n_m = 0$, coefficient $-\frac{1}{2} t_{ij} t_{jm} \left(\Delta_{ij}^{-1} + \Delta_{jm}^{-1}\right)$:
  - **NN–NN beside a single hole** on a coordination-$z$ square lattice ($N_i = N_m = z, N_j = z-1, A_{ij} = A_{jm} = 1, A_{im} = 0$): $\Delta_{ij} = \Delta_{jm} = U - 2V$ (NOT $U - V$!), giving **$t_3^{\mathrm{1\text{-}hole}} = -\dfrac{t^2}{U - 2V}$** (independent of $z$). In the dilute two-electron limit ($N = 2$, all other sites empty, $N_i = N_j = N_m = 1$), $\Delta_{ij} = \Delta_{jm} = U - V$, giving $t_3^{\mathrm{dilute}} = -\dfrac{t^2}{U - V}$.
  - **NNN–NNN beside a single hole** ($A_{ij} = A_{jm} = A_{im} = 0$): $\Delta_{ij} = \Delta_{jm} = U$, giving $t_3'' = -\dfrac{t'^2}{U}$.
  - **Mixed NN–NNN beside a single hole** at $m$ ($A_{ij} = 1, A_{jm} = 0$): on a right triangle ($A_{im} = 1$), $N_i = z-1, N_j = N_m = z \implies \Delta_{ij} = \Delta_{jm} = U$ and $t_3^{\prime(\triangle)} = -\dfrac{tt'}{U}$; for non-adjacent $(i,m)$ ($A_{im} = 0$), $\Delta_{ij} = \Delta_{jm} = U - V$ and $t_3^{\prime(\mathrm{non}\text{-}\triangle)} = -\dfrac{tt'}{U - V}$. (On the dilute $N = 2$ 3-site triangle, $\Delta_{ij} = U, \Delta_{jm} = U - V$, giving $t_3^{\prime(\mathrm{tri},N=2)} = -\frac{tt'}{2}\!\left(\frac{1}{U - V} + \frac{1}{U}\right)$.)
- **Exact direct two-hole $V$-shift:** moving two isolated holes on a coordination-$z$ lattice to NN sites changes $\sum_{\langle ij\rangle} n_i n_j$ by $(2z) - (2z-1) = +1$, shifting energy by $\Delta E_V = +V$ (binding gain $-V = |V|$ for $V < 0$).

**Verification:** Exact symbolic matrix differences vanish identically (**zero nonzero entries**) using the occupation-dependent SW2 Hamiltonian on all **six** test clusters for arbitrary $(t, t', U, V)$:
1. 3-site triangle ($N=2$, NN+NNN),
2. open $2\times 2$ plaquette ($N=2$, $N=3$, and $N=4$),
3. 5-site cross ($N=2$ with NN+NNN, and $N=4$ single-hole NN background directly testing $\Delta = U - 2V$).

**Residual of the constant-denominator (`U - V` / `U`) approximation at $N = 3, V \ne 0$:** Replacing $\Delta_{ij}, \Delta_{jm}$ by constant `U - V` (NN) and `U` (NNN) matches exact SW2 at $V = 0$, at half-filling ($N = 4$), and for NN-only dilute $N = 2$, but fails at $N = 3$ with $V \ne 0$. On the open $2\times 2$ plaquette at $N = 3$, exactly `112` matrix entries differ (`100` off-diagonal, `12` diagonal):
- **Off-diagonal (leading $\mathcal{O}(V)$):** max residual is $-\dfrac{2V t^2}{(U - 2V)(U - V)} = -\dfrac{2V t^2}{U^2} + \mathcal{O}(V^2/U^3)$, evaluating to **`+0.025740t`** ($\approx 0.026t$) at $U = 8t, t' = -0.2t, V = -1.25t$ (alongside $\pm \frac{V t^2}{(U-2V)(U-V)} = \pm 0.012870t$ and mixed $\pm \frac{V tt'}{2U(U-V)}, \frac{V tt'}{U(U-V)}$).
- **Diagonal (leading $\mathcal{O}(V^2)$):** $\mathcal{O}(V)$ cancels across $i \to j$ and $j \to i$ exchange, leaving $-\dfrac{4V^2 t^2}{U(U - 2V)(U - V)}$ and $-\dfrac{2V^2 t^2}{U(U - 2V)(U - V)}$ (max **`-0.008044t`** at $U = 8t, V = -1.25t$).

Using the exact occupation-dependent denominators reduces all `112` residual entries identically to **`0`**.

### 1.2 Renormalization of $J$ by Attractive $V < 0$

Because $\partial J_{\mathrm{NN}}/\partial(-V) = -4t^2/(U-V)^2 < 0$, holding $U = 8t$ fixed while turning on attractive $V < 0$ weakens bulk antiferromagnetic superexchange even while supplying direct NN hole–hole attraction. (By contrast, `arXiv:2501.10287` Methods/SM Sec. 3 adjusts $U$ simultaneously to hold $U - V = 8t$ and thus $J_{\mathrm{NN}} = 0.500000t$ fixed.) At fixed $U = 8t$ (`data/results_t1.json`, 80-dps Arb; independent C++17 match to `<1e-12`):

| $V/t$ | $J_{\mathrm{NN}}/t = 4/(8-V)$ | $J_{\mathrm{NN}}^{\mathrm{adj}}/t$ (1-hole) | Change vs $V=0$ | $t_3^{\mathrm{1\text{-}hole}}/t = -1/(8-2V)$ | $t_3^{\mathrm{dilute}}/t = -1/(8-V)$ | $t_3^{\prime(\mathrm{non}\text{-}\triangle)}(t'=-0.2)/t$ |
|---:|---:|---:|---:|---:|---:|---:|
| $+0.50$ | `0.533333` | `0.535714` | `+6.67%` | `-0.142857` | `-0.133333` | `+0.026667` |
| $0.00$ | `0.500000` | `0.500000` | `0.00%` | `-0.125000` | `-0.125000` | `+0.025000` |
| $-0.50$ | `0.470588` | `0.472222` | `-5.88%` | `-0.111111` | `-0.117647` | `+0.023529` |
| $-1.00$ | `0.444444` | `0.450000` | `-11.11%` | `-0.100000` | `-0.111111` | `+0.022222` |
| $-1.25$ | `0.432432` | `0.440476` | **`-13.51%`** | **`-0.095238`** | `-0.108108` | `+0.021622` |
| $-1.50$ | `0.421053` | `0.431818` | `-15.79%` | `-0.090909` | `-0.105263` | `+0.021053` |

(On right triangles beside a single hole, $t_3^{\prime(\triangle)} = -t'/U = +0.025000t$ independent of $V$.)

### 1.3 Exact Particle–Hole Transformation and Full-Fock Singlet Identity

1. **Particle–hole map:** On any bipartite square lattice with coordination $z$, $c_{i\sigma} \mapsto (-1)^{i_x+i_y} c_{i\sigma}^\dagger$ maps $(t, t', U, V, \mu) \mapsto (t, -t', U, V, U + zV - \mu)$, relating hole doping ($\delta = 1-n$, $t'<0$) identically to electron doping ($\delta_e = n-1$, $t'>0$). On the open $2\times 2$ plaquette ($z=2$), the shifted $N=2$ ($t'=-0.2$) and $N=6$ ($t'=+0.2$) spectra differ by exact constant $2U + 8V$ with max eigenvalue error `0.0`.
2. **Exact singlet-bond identity:** Defining $b_{ij} = (c_{j\downarrow} c_{i\uparrow} - c_{j\uparrow} c_{i\downarrow})/\sqrt{2}$,
   $$b_{ij}^\dagger b_{ij} = \frac{1}{4} n_i n_j - \mathbf{S}_i \cdot \mathbf{S}_j$$
   holds identically on **all 16 two-site Fock states** (including singly occupied, doublon, and holon states; no projection required).

### 1.4 Exact Five-Site Cross Singlet Symmetry Splitting

On an isolated **dilute ($N = 2$)** NN singlet pair centered at site `0` with four outer sites $\{+x, -x, +y, -y\}$ (all outer sites empty, so $\Delta_{ij} = \Delta_{jm} = U - V$ exactly; correct singlet phase $|0\uparrow, a\downarrow\rangle + |a\uparrow, 0\downarrow\rangle$), SymPy evaluates exact expectation values in the extended $s^*$, $d_{x^2-y^2}$, and $p_x$ channels:

| Term | $s^*$ | $d_{x^2-y^2}$ | $p_x$ |
|---|---:|---:|---:|
| $J_{\mathrm{NN}}$ only | $-4t^2/(U-V)$ | $-4t^2/(U-V)$ | $-4t^2/(U-V)$ |
| $t'$ only | $-2t'$ | $+2t'$ | $0$ |
| $t_3$ (NN–NN) only | $-6t^2/(U-V)$ | $+2t^2/(U-V)$ | $+2t^2/(U-V)$ |

Thus, on an isolated singlet, $t_3$ *strongly penalizes* $d_{x^2-y^2}$ relative to $s^*$ by $8t^2/(U-V)$, while $t' < 0$ stabilizes $d_{x^2-y^2}$ relative to $s^*$ by $4|t'|$. On a dense half-filled antiferromagnetic background (Theorem 3), Pauli blocking flips the net $d$-vs-$s^*$ sign — demonstrating that $d_{x^2-y^2}$ dominance is a many-body correlation effect, not a two-body bond effect. (On the 5-site cross, $t_3'$ mixed NN–NNN hops map NN singlets to orthogonal diagonal pairs, leaving the diagonal expectation values unchanged.)

---

## Theorem 2 — Exact Open $2\times 2$ Plaquette Phase Diagram and Downfolding Truncation Scaling

**Script & data:** `scripts/prove_theorem_2.py`, `data/results_t2.json`, cross-checked to `<1e-11` against both `scripts/crosscheck.cpp` (dense Jacobi) and `scripts/ed_cuprate.cpp` (Lanczos).

At $t' = 0, V = 0$ on the open $2\times 2$ square plaquette (4 NN bonds, 2 NNN diagonal bonds, exact $D_4$ symmetry), the ground-state energies in $N=2$ ($A_1$), $N=3$ ($E$), and $N=4$ ($B_1$) satisfy the exact minimal polynomials:

- $N=2\ (A_1)$: $\lambda^3 - U\lambda^2 - 16\lambda + 8U = 0$,
- $N=3\ (E)$: $\lambda^4 - 2U\lambda^3 + (U^2 - 16)\lambda^2 + 16U\lambda - 3U^2 = 0$,
- $N=4\ (B_1)$: $\lambda^3 - 3U\lambda^2 + (2U^2 - 16)\lambda + 24U = 0$.

Solving $\Delta_p(U) = 2E_3 - E_4 - E_2 = 0$ in 80-dps Arb yields the certified Scalapino–Trugman pairing threshold:
$$U_c(t'=0, V=0) = 4.583999381584211026861365628401966474855\,t,$$
and at $U = 8t$: $\Delta_p = -0.121124739182236200884435738854564404\,t$ (unbound).

**Asymptotic downfolding truncation error ($t'=0, V=0$):**

| $U/t$ | $\Delta_p$ (Hubbard) | $\Delta_p$ ($t$-$J$-$t_3$) | err($t$-$J$-$t_3$) | $\Delta_p$ (plain $t$-$J$) | err(plain $t$-$J$) |
|---:|---:|---:|---:|---:|---:|
| 6 | `-0.049299` | `+0.194090` | `+0.243389` | `+0.320333` | `+0.369632` |
| 8 | `-0.121125` | `+0.016730` | `+0.137855` | `+0.089454` | `+0.210579` |
| 12 | `-0.236745` | `-0.179667` | `+0.057078` | `-0.146769` | `+0.089976` |
| 20 | `-0.406647` | `-0.364511` | `+0.042136` | `-0.469806` | `-0.063159` |
| 40 | `-0.778699` | `-0.769806` | `+0.008894` | `-0.821131` | `-0.042432` |

Both downfolded models produce **false-positive binding** at $U=8t$. Between $U=12t$ and $U=20t$, the plain $t$-$J$ error flips sign, explaining why plain $t$-$J$ can *fortuitously* appear closer to Hubbard than exact 2nd-order SW2 ($t$-$t'$-$J$-$J'$-$V$-$t_3$ with exact occupation-dependent denominators) at intermediate $U=8t, t'=-0.2t, V=-1.25t$: exact SW2 gives $\Delta_p = +0.584597t$ (err `+0.195632t`; constant-denominator `U-V` approximation gave `+0.557807t`, err `+0.168842t`, diff `+0.026790t`), vs plain $t$-$J$ `+0.438713t` (err `+0.049749t`) and Hubbard `+0.388965t`. Asymptotically at $U = 20 \to 40$ ($V = 0$, where exact SW2 and constant-denominator coincide identically), $|\mathrm{err}(t\text{-}J\text{-}t_3)|$ falls by **`4.74x`** (approaching $\mathcal{O}(1/U^2)$) vs **`1.49x`** for plain $t$-$J$ (approaching $\mathcal{O}(1/U)$), and at $U=40$, $t$-$J$-$t_3$ is **`4.77x` more accurate**.

---

## Theorem 3 — Exact Diagonalization (with Heuristic Kato–Temple Error Estimates) on 2D Square Tori

**Engine & data:** `scripts/ed_cuprate.cpp` (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`), `data/results_t3_bench.json`, `data/results_t3_10.json`, `data/results_t3_16.json`, `data/results_t3_18.json`.

For every symmetry-sector ground state $(\lambda_0, \psi_0)$, we compute the explicit residual norm $r_0 = \|H\psi_0 - \lambda_0\psi_0\|_2$ (which rigorously guarantees $\mathrm{dist}(\lambda_0, \mathrm{spec}(H)) \le r_0$ in exact arithmetic, plus double-precision rounding error) and report the **heuristic Kato–Temple-form error estimate** `kt_width` $= r_0^2 / (\gamma_1 - \lambda_0)$ with Lanczos gap estimate $\gamma_1 = \lambda_1 - r_1$. **Caveat:** a residual bound $r_1$ alone does *not* prove $\lambda_1^{\mathrm{true}} \ge \lambda_1 - r_1$ (the Krylov subspace could skip an intermediate eigenvalue), nor does $r_0$ alone rule out an un-sampled lower eigenstate; hence `kt_width` / `kt_lower` are **estimates**, not certified eigenvalue enclosures on the large sparse sectors (whereas open $2\times 2$ in Theorem 2 is fully certified by exact minimal polynomials and dense Jacobi). Post-Gram–Schmidt irrep re-projection prevents exponential rounding leakage into lower-energy irreps (verified on $4\times 4, V=+0.5t$: `A1` residual drops from `2.96` to `3.88e-12`, `B2` from `2.92` to `8.99e-13`; see `log.md`). All `t3=1` production runs at $V \ne 0$ have been **rerun with exact occupation-dependent 2nd-order SW2 denominators** (`exact_sw2=true`; round-0 constant-`U-V` values are retained in JSON for direct comparison).

### 3.1 Classic $4\times 4$ Pure $t$-$J$ Literature Benchmark ($t'=0, V=0$)

All four rows match the exact $4\times 4$ Heisenberg ground-state energy $(E_0 + 8J)/J = -11.228483$ (`AUD-09`, `rel_diff < 1e-4`), with single-hole minimum at the nodal point $\mathbf{k}=(\pi/2,\pi/2)$ and two-hole ground state at $\mathbf{k}=(0,0)$, $r_{\max} \le 1.67\times 10^{-12}$:

| $J/t$ | $E_0$ | $E_1$ ($(\pi/2,\pi/2)$) | $E_2$ ($(0,0)$) | $\Delta_p/t$ | $r_{\max}$ |
|---:|---:|---:|---:|---:|---:|
| 0.2 | `-3.845697` | `-5.944101` | `-8.211809` | `+0.169304` | `1.67e-12` |
| 0.3 | `-5.768545` | `-7.465384` | `-9.419957` | `+0.257733` | `4.88e-13` |
| 0.4 | `-7.691393` | `-9.013627` | `-10.683920` | `+0.348060` | `2.15e-13` |
| 0.5 | `-9.614242` | `-10.580532` | `-11.984323` | `+0.437501` | `1.06e-13` |

### 3.2 Full Hubbard vs Downfolded Models on $\sqrt{10}\times\sqrt{10}$ (36 points, $\delta = 0.20$)

Across all 36 points (`U=8`: $r_{\max} \le 3.30\times 10^{-10}$; `U=12`: $r_{\max} \le 9.47\times 10^{-13}$; Hellmann–Feynman sums exact to `<1e-10`), representative rows show:
- At $U=8, t'=-0.2$: $\Delta_p^{\mathrm{Hub}}$ rises from `+0.0560t` ($V=0$) to `+0.5865t` ($V=-1.25t$, `10.5x`) and drops to `-0.1548t` ($V=+0.5t$, unbound). Both downfolded models severely overestimate binding at $U=8, V=-1.25t$: exact SW2 gives $\Delta_p^{\mathrm{SW2}} = +1.0533t$ (round-0 constant-`U-V` approximation: `+1.0602t`, diff `-0.0069t`), and canonical constant-$J$ $t$-$J$-$V$ gives `+0.7316t`.
- At $U=12, t'=-0.2$: the $\mathbf{K}=0$ two-hole ground state flips from $d$ ($C_4=-1$) to $s^*$ ($C_4=+1$), with $s - d = -0.0182t$ ($V=0$) and $-0.0305t$ ($V=-1.25t$), whereas $t'=+0.2$ preserves $s - d = +0.6542t$ ($V=-1.25t$).

### 3.3 $4\times 4$ Canonical $t$-$t'$-$J$-$V$ vs Exact Occupation-Dependent SW2 (`t3=1`) (24 points, $\delta = 1/8$ & $\delta = 1/4$ Phase Separation)

All 24 points satisfy $r_{\max} \le 1.17\times 10^{-8}$, heuristic Kato–Temple error estimate `< 1e-9` (max `1.25e-22`), exact Hellmann–Feynman energy-decomposition closure `<1e-9`, and exact local singlet identity `b_singlet_2 = 0.25*nn_corr_2 - s_nn_2` to `<1e-12`. Rows with `t3=1` use **exact occupation-dependent 2nd-order SW2 denominators** (reducing to `U-2V` for NN–NN 3-site hops beside a single hole); rows with `t3=0` use canonical constant-$J = 4t^2/(U-V)$ $t$-$t'$-$J$-$V$ (omitting both $t_3$ and the $\mathcal{O}(t^2 V^2/U^3)$ neighbor-charge shift in $J_{ij}$ beside holes).

| Model | $t'/t$ | $V/t$ | $\Delta_p/t$ | $s - d$ ($A_1 - B_1$) | $\Delta_{\mathrm{PS}}^{(4)}/t$ | $S(\pi,\pi)$ | $r_{\max}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| $t$-$J$-$V$ ($t_3=0$) | `-0.2` | `-1.25` | `+0.70967` | `+0.42320` | **`+0.58440` (PS)** | `2.240` | `4.2e-11` |
| $t$-$J$-$V$ ($t_3=0$) | `-0.2` | `-0.50` | `+0.49330` | `+0.47452` | **`+0.07870` (PS)** | `2.214` | `8.5e-11` |
| $t$-$J$-$V$ ($t_3=0$) | `-0.2` | `0.00` | `+0.36873` | `+0.50943` | `-0.20644` | `2.208` | `1.2e-10` |
| $t$-$J$-$V$ ($t_3=0$) | `+0.2` | `-1.25` | `+0.78203` | `+1.04350` | **`+0.36263` (PS)** | `2.571` | `5.1e-12` |
| $t$-$J$-$V$ ($t_3=0$) | `+0.2` | `-0.50` | `+0.51652` | `+1.10872` | `-0.23146` | `2.559` | `4.0e-12` |
| exact SW2 ($t_3=1$) | `-0.2` | `-1.25` | `+0.69374` | **`+0.06209` (-85.3%)** | **`+0.52116` (PS)** | `2.118` | `4.9e-12` |
| exact SW2 ($t_3=1$) | `-0.2` | `-0.50` | `+0.47660` | `+0.05652` | `-0.03973` | `2.111` | `8.0e-12` |
| exact SW2 ($t_3=1$) | `-0.2` | `0.00` | `+0.33973` | `+0.05443` | `-0.40350` | `2.116` | `6.2e-12` |
| exact SW2 ($t_3=1$) | `0.0` | `-1.25` | `+0.72343` | `+0.70306` | **`+0.57376` (PS)** | `2.162` | `6.3e-11` |
| exact SW2 ($t_3=1$) | `0.0` | `-0.50` | `+0.48562` | `+0.73510` | **`+0.02235` (PS)** | `2.160` | `1.0e-10` |
| exact SW2 ($t_3=1$) | `+0.2` | `-1.25` | `+0.66212` | `+0.92096` | **`-0.26700` (stable)** | `2.512` | `1.7e-12` |
| exact SW2 ($t_3=1$) | `+0.2` | `-0.50` | `+0.42498` | `+0.98679` | `-0.89799` | `2.518` | `2.8e-12` |

*(Comparison vs round-0 constant-`U-V` approximation at `t'=-0.2, V=-1.25`: `s-d` rises from `+0.03896` to `+0.06209` (`+59%`), `Delta_p` from `+0.68926` to `+0.69374`, and `Delta_PS4` from `+0.47748` to `+0.52116` — all qualitative conclusions remain unchanged and sharpened.)*

**Exact operator energy decomposition ($4\times 4$, exact SW2 `t3=1`):**

| $t'/t$ | $V/t$ | $\Delta_p$ | $\Delta_p^{(t)}$ | $\Delta_p^{(t')}$ | $\Delta_p^{(J)}$ | $\Delta_p^{(J')}$ | $\Delta_p^{(t_3)}$ | $\Delta_p^{(V)}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `-0.2` | `0.00` | `+0.3397` | `+0.0081` | `-0.0054` | **`+0.4256`** | `+0.0050` | **`-0.0936`** | `0.0000` |
| `-0.2` | `-1.25` | `+0.6937` | **`-0.1763`** | `-0.0392` | **`+0.4747`** | `+0.0021` | **`-0.0306`** | **`+0.4631`** |
| `0.0` | `0.00` | `+0.3395` | `+0.0220` | `0.0000` | **`+0.4314`** | `0.0000` | **`-0.1139`** | `0.0000` |
| `0.0` | `-1.25` | `+0.7234` | **`-0.1845`** | `0.0000` | **`+0.4872`** | `0.0000` | **`-0.0739`** | **`+0.4947`** |
| `+0.2` | `0.00` | `+0.2786` | `-0.0002` | `-0.0127` | **`+0.3811`** | `+0.0013` | **`-0.0910`** | `0.0000` |
| `+0.2` | `-1.25` | `+0.6621` | **`-0.1827`** | `+0.0261` | **`+0.4062`** | `-0.0009` | **`-0.0740`** | **`+0.4874`** |

Three sharp microscopic conclusions follow immediately:
1. At $V=0$, **superexchange $J$ provides `125%–137%`** of $\Delta_p$, while **3-site correlated hopping $t_3$ is consistently pair-breaking** (`-0.091t` to `-0.114t`).
2. At fixed $U=8t, V=-1.25t$, tightening the pair increases the magnetic contribution $\Delta_p^{(J)}$ by `+0.025t` to `+0.056t` despite bulk $J_{\mathrm{NN}}$ falling `13.5%`, while the enlarged $U-2V=10.5t$ denominator weakens the pair-breaking $t_3$ penalty (`-0.0936t` $\to$ `-0.0306t` at $t'=-0.2$), and **kinetic frustration costs `-0.176t` to `-0.185t`**, reducing the direct `+0.463t` to `+0.495t` gain to a **`2.04x`–`2.38x` boost** (note `arXiv:2501.10287` runs a ladder at fixed $U-V=8t$).
3. Exact SW2 bifurcates hole-doped ($t'=-0.2$) vs electron-doped ($t'=+0.2$) behavior at $V=-1.25t$: on $4\times 4$, hole-doped $s-d$ collapses **`85.3%`** (`+0.4232t` $\to$ `+0.0621t`) while remaining PS-unstable ($\Delta_{\mathrm{PS}}^{(4)} = +0.5212t$, interpolated onset $V_{\mathrm{PS}}^{(4)} \approx -0.36t$ for `t3=0`, $-0.55t$ for exact SW2 `t3=1`), whereas electron-doped stays protected ($s-d = +0.9210t$) and flips **PS-stable** ($\Delta_{\mathrm{PS}}^{(4)} = -0.2670t$).

### 3.4 Non-Degenerate $\sqrt{18}\times\sqrt{18}$ Torus (12 points, $\delta = 1/9$, $r_{\max} \le 2.04\times 10^{-10}$)

All 12 ground states lie at $\mathbf{K}=(0,0)$ with $d_{x^2-y^2}$ symmetry ($s-d > 0$). Eliminating the $4\times 4$ hypercube degeneracy exposes a stark $t'$-asymmetry under exact SW2 (`t3=1`):
- At $V=0$: $\Delta_p(t'=+0.2) = +0.6587t$ is **`4.96x` stronger** than $\Delta_p(t'=-0.2) = +0.1328t$ (and $s-d$ is `+0.9738t` vs `+0.4918t`).
- At $V=-1.25t$ (exact SW2, $r_{\max} \le 6.22\times 10^{-12}$): $\Delta_p(t'=+0.2) = +0.9425t$ is **`3.60x` stronger** than $\Delta_p(t'=-0.2) = +0.2615t$ ($s-d = +1.0092t$ vs `+0.4166t`; round-0 const-`U-V` gave `+0.9404t`/`+0.2727t` and $s-d = +1.0082t$/`+0.4313t`). Unlike $4\times 4$'s `0.0621t` near-collapse, $\sqrt{18}$ retains robust $s-d = +0.4166t$ at $t'=-0.2$, demonstrating that quantitative $s-d$ collapse requires checking non-degenerate 2D geometries alongside $4\times 4$.

---

## Theorem 4 — Exact Lehmann Frequency-Resolved Pair and Spin Spectral Sum Rules (Zero MaxEnt)

**Engine & data:** `scripts/ed_cuprate.cpp` (`t4_lehmann`), `data/results_t4_lehmann.json` (full Hubbard $\sqrt{10}\times\sqrt{10}$ torus, 8 parameter points).

Using full double-Gram–Schmidt reorthogonalized Lanczos continued fractions directly on the real frequency axis (eliminating MaxEntAux analytic continuation), every spectrum satisfies:
- **Pair removal spectral sum rule** ($\sum_n w_n = \|\hat{\Delta}_d |\Psi_0\rangle\|^2$) to **`5.6e-17` – `3.3e-16`**,
- **Dynamic spin $f$-sum rule** ($\sum_n \omega_n w_n = -\frac{1}{2}\langle[[H, S^z_{\pi,\pi}], S^z_{\pi,\pi}]\rangle = -\langle H_{\mathrm{kin},t}\rangle/(2N)$) to **`8.9e-16` – `1.6e-13`**.

| $U/t$ | $t'/t$ | $V/t$ | $J_{\mathrm{eff}}/t$ | $w_d(\le 3t)$ | $w_d(\ge U-3t)$ | $\chi_d(\le 3t)/\chi_d(\infty)$ | $\Delta_s^{N=10}(\pi,\pi)$ | $\langle\omega_s\rangle^{N=8}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | `-0.2` | `0.00` | `0.5000` | `70.4%` | `20.8%` | `94.5%` | `0.2400` | `1.7203` |
| 8 | `0.0` | `0.00` | `0.5000` | `76.8%` | `14.7%` | `96.2%` | `0.2408` | `1.6377` |
| 8 | `+0.2` | `0.00` | `0.5000` | `79.9%` | `14.4%` | `96.9%` | `0.2400` | `1.5774` |
| 8 | `-0.2` | `-1.25` | `0.4324` | `73.0%` | `13.4%` | `94.5%` | **`0.2180` (-9.1%)** | `1.6012` |
| 8 | `+0.2` | `-1.25` | `0.4324` | `83.6%` | `8.1%` | `97.3%` | **`0.2180` (-9.1%)** | `1.4315` |
| 12 | `-0.2` | `0.00` | `0.3333` | `53.8%` | **`0.37%`** | **`85.7%`** | `0.1878` | `1.6314` |
| 12 | `-0.2` | `-1.25` | `0.3019` | `60.5%` | **`0.74%`** | **`87.5%`** | **`0.1771` (-5.7%)** | `1.5424` |
| 12 | `0.0` | `0.00` | `0.3333` | `64.1%` | `4.62%` | `90.8%` | `0.1881` | `1.5053` |

Directly confirming the low-frequency pairing conclusion of Sordi et al. (`arXiv:2512.01124`) *without* analytic continuation, upper-Hubbard-band weight ($\omega \ge U-3t$) at $U=12, t'=-0.2$ is only **`0.37%`**, while **`85.7%`** of the regularized pair-susceptibility proxy $\chi_d(\Omega) = \sum_{\omega_n-\omega_0 \le \Omega} w_n / (\omega_n - \omega_0 + 0.25t)$ comes from $\omega - \omega_0 \le 3t$. Simultaneously, attractive $V=-1.25t$ softens the half-filled $(\pi,\pi)$ spin gap by `-9.1%` ($U=8$) and `-5.7%` ($U=12$), matching the Schrieffer–Wolff $J_{\mathrm{eff}}(U,V)$ suppression predicted in Theorem 1.

---

## Theorem 5 — Exact Spin–Charge Singlet Identity, Gershgorin Kinetic Floor, Heuristic PS Estimate, and Connected $C_p(\mathbf{r})$

**Script & data:** `scripts/prove_theorem_5.py`, `data/results_t5.json`.

1. **Exact singlet-energy identity, Gram-matrix bound, and Gershgorin kinetic floor:** On any translation- and $C_4$-invariant constant-$J$ projected $t$-$t'$-$J$-$V$ lattice with $s_b = \langle b_{ij}^\dagger b_{ij}\rangle = \frac{1}{4}\langle n_i n_j\rangle - \langle\mathbf{S}_i\cdot\mathbf{S}_j\rangle$, the static interaction energy per site is $e_{\mathrm{int}} = 2(-J s_b + V\langle n_i n_j\rangle)$, and the $2N\times 2N$ singlet Gram matrix satisfies $\lambda_{\max}(\Gamma)/(2N) \le s_b \le \langle n_i n_j\rangle \le 1 - \delta$. By Gershgorin's row-sum bound on $P H_{\mathrm{kin}} P$ (each of $N_h = \delta N$ holes has at most $4$ NN hops of magnitude $|t|$ and $4$ NNN hops of magnitude $|t'|$), $e_{\mathrm{kin}} \ge -\delta(4|t| + 4|t'|)$ holds unconditionally for all spin backgrounds and fillings.
2. **Heuristic dilute-limit bare-band phase-separation estimate (NOT a rigorous bound or ceiling):** Equating two heuristic energy estimates — an isolated bare FM-background single-hole estimate $-4(t - t') + 4J(\frac{1}{4} - s_{\mathrm{AFM}}) + 4|V|$ (for $|t'/t| \le 1/2$, holding remaining-bond $\langle\mathbf{S}_i\cdot\mathbf{S}_j\rangle$ fixed at external Sandvik 1997 $s_{\mathrm{AFM}} = -0.334718$) against an interior bulk-droplet estimate $+2J(\frac{1}{4} - s_{\mathrm{AFM}}) + 2|V|$ (neglecting surface tension and finite-doping correlations) — yields the self-consistent quadratic $2(t - t') - |V| - \frac{4t^2}{U+|V|}(\frac{1}{4} - s_{\mathrm{AFM}}) = 0$. No operator inequality converts this root into a rigorous upper or lower bound on true phase separation; only the algebraic root-finding itself is certified in 80-dps Arb (residual `< 4.4e-80`, C++17 match `< 1e-12`): $|V|_{\mathrm{PS}}^{\mathrm{est}} = 2.1700t$ ($t'=-0.2$), $1.7604t$ ($t'=0$), $1.3498t$ ($t'=+0.2$). Comparing qualitatively against Theorem 3 ($4\times 4$ onset $|V|_{\mathrm{PS}}^{(4)} \approx 0.36t\text{–}0.55t$ at $t'=-0.2$) illustrates the strong suppression expected from dressed magnetic-polaron bandwidth narrowing ($\sim 2J \ll 4t$).
3. **Independent SciPy $\sqrt{8}\times\sqrt{8}$ Hubbard cross-check & connected $C_p(\mathbf{r})$:** At $U=8, t'=-0.2, V=-1.25$, SciPy matches `ed_cuprate.cpp` to `2.4e-14` (`E0=-23.479149468716834`), `4.4e-14` (`E1h`), and `8e-15` (`E2h`). Evaluating Eq. (6) of `arXiv:2611.16430` (exact Wick-subtracted $C_p(\mathbf{r}) = P_d(\mathbf{r}) - N_0(\mathbf{r})$) yields $C_p(d^2=1) = -0.0606$ ($t'=-0.2$) vs $+0.0309$ ($t'=+0.2$), virtually unchanged between $V=0$ and $V=-1.25t$ despite $\Delta_p$ jumping by $+0.69t$ to $+0.78t$ — showing on $\sqrt{8}$ that binding energy boosts from short-range $V$ need not amplify connected two-bond $d$-wave pairing correlations. (Note: at $t'=0, V=0$, the $\sqrt{8}$ two-hole ground state is degenerate, so `C_p` depends on the selected vector in that eigenspace; $t' = \pm 0.2$ are unique and reproducible to `<1e-15`.)

---

## Dynamic Primary-Source Literature Audit

**Script & data:** `scripts/audit_literature.py`, `data/audit_report.json` (`10` `checked_by_calculation`, **`1` programmatically flagged**, `16` `manual_reading_only`; zero hardcoded `verified`/`confirmed` booleans).

- **Revised & unflagged `AUD-03` (`0.0%` shift under paper's stated protocol):** Round 0 mistakenly compared bare `J = 4t^2/U = 190 meV` against fixed-$U=8t$ $J_{\mathrm{eff}}(U=8t, V=-1.25t) = 164.32\,\mathrm{meV}$. Re-reading `arXiv:2501.10287` Methods (p. 15) and SM Sec. 3 confirms that the `J = -4t^2/U = 190 meV` sentence (p. 4) describes the **undoped** ladder ($V = 0$), and once $V$ is introduced for doped ladders, $U$ is adjusted simultaneously to keep **$U - V = 8t$** (e.g. $U = 6.75t$ at $V = -1.25t$) and hence $J = 4t^2/(U-V) = 190.0\,\mathrm{meV}$ **fixed**. Thus the `-13.51%` shift applies only to our fixed-$U=8t$ sweep, **not** as an omission in `arXiv:2501.10287`. (`MAN-05` retains note of the minor printed minus-sign typo `J = -4t^2/U` on p. 4 and `J = -4t^2/(U-V)` on p. 15.)
- **Flagged `AUD-08` (`44.4%` scale offset):** `arXiv:2512.01124` at $U=12, t=350\,\mathrm{meV}$ has bare $J = 116.67\,\mathrm{meV}$ vs the `0.6t = 210 meV` boundary of its pair-forming window (`1.80x` ratio, confirming low-frequency pairing spans up to $\sim 1.8J\text{–}2J$).
- Unflagged checks match exact printed values (`AUD-01/02` `190`/`134.06 meV`, `AUD-03` `190.0 meV` fixed $U-V=8t$, `AUD-04` `4.9e-5` vs `0.05e-3`, `AUD-05` `3.94e-3t` vs `4e-3t`, `AUD-06/07` Yamada peaks `3/8`, `7/16`, `AUD-09` $4\times 4$ Heisenberg `-11.228483`, `AUD-10` open $2\times 2$ $U_c = 4.5840t$ vs `4.58t`).

---

## Honest Limitations

1. Finite clusters ($4, 8, 10$ sites Hubbard; $16, 18$ sites $t$-$t'$-$J$-$V$-$t_3$) cannot establish thermodynamic-limit long-range $d$-wave superconductivity or $T_c$, nor resolve period-8 stripe competition (which requires $L \ge 16\text{–}32$ as in `arXiv:2611.16430`).
2. Multi-orbital Cu $3d$/O $2p$ charge-transfer physics (Emery model) and retarded finite-$\omega_D$ SSH phonons (`arXiv:2612.32201`) lie outside the instantaneous single-band $t$-$t'$-$U$-$V$ reduction studied here.
3. The two Nature Physics URLs on the PC-435 card returned HTTP `503` (not bypassed); we verify Duffy et al. via Crossref metadata and the open-access arXiv preprint `arXiv:2502.13612` (HTTP `200`).
