# Proof and Certified Numerical Record for PC-435

**Problem:** [PC-435 · Microscopic pairing mechanism of high-temperature cuprate superconductors](https://openrsi.foundation/openrsi-physics/commons/p/PC-000435/)

**Scope statement (partial result):** This document establishes five certified analytical and finite-cluster exact theorems for the 2D extended Hubbard ($t$-$t'$-$U$-$V$) and Schrieffer–Wolff downfolded ($t$-$t'$-$J$-$J'$-$V$-$t_3$) cuprate models, together with a dynamic primary-source audit of 2025–2026 literature. It does **not** solve the thermodynamic-limit pairing mechanism, establish macroscopic $d$-wave ODLRO, or predict $T_c$ in real doped copper oxides. All finite-cluster results are strictly scoped to their stated lattices, fillings, and model Hamiltonians; prior kinematic obstruction submission `#1893` (and review `#1904`) is cited and has zero overlap with this work.

---

## Model Hamiltonians and Conventions

On a 2D square lattice (open $2\times 2$ or periodic torus $\mathbb{Z}^2 / (\mathbb{Z}\mathbf{a}_1 + \mathbb{Z}\mathbf{a}_2)$ with $N$ sites), counting each undirected nearest-neighbor (NN) bond $\langle i,j\rangle$ and next-nearest-neighbor (NNN) diagonal bond $\langle\langle i,j\rangle\rangle$ once (with periodic multiplicity preserving $\varepsilon(\mathbf{k}) = -2t(\cos k_x + \cos k_y) - 4t'\cos k_x \cos k_y$):

$$H_{t\text{-}t'\text{-}U\text{-}V} = -t \sum_{\langle i,j\rangle,\sigma}(c_{i\sigma}^\dagger c_{j\sigma} + \mathrm{h.c.}) - t' \sum_{\langle\langle i,j\rangle\rangle,\sigma}(c_{i\sigma}^\dagger c_{j\sigma} + \mathrm{h.c.}) + U \sum_i n_{i\uparrow} n_{i\downarrow} + V \sum_{\langle i,j\rangle} n_i n_j.$$

We work in units $t = 1$ throughout. Negative $V < 0$ is an attractive NN density–density interaction (as fitted in the cuprate ladder RIXS+DMRG study `arXiv:2501.10287`, $V \approx -1.0t$ to $-1.25t$ at $U = 8t$). The two-hole pair binding energy is

$$\Delta_p = 2 E_0(N_0 - 1) - E_0(N_0) - E_0(N_0 - 2),$$

so $\Delta_p > 0$ denotes net two-hole attraction. On the $4\times 4$ torus ($N_0 = 16$), the four-hole compressibility / phase-separation diagnostic is

$$\Delta_{\mathrm{PS}}^{(4)} = 2 E_0(14) - E_0(16) - E_0(12),$$

so $\Delta_{\mathrm{PS}}^{(4)} > 0$ signals a droplet / phase-separation instability where two 2-hole pairs lower energy by clustering into a 4-hole state. All pairing-symmetry gaps are written $s - d \equiv E_0(\mathbf{K}=0, A_1/s^*) - E_0(\mathbf{K}=0, B_1/d_{x^2-y^2})$ (or $C_4=+1$ minus $C_4=-1$ on chiral tilted tori $\sqrt{10}$), so $s - d > 0$ favors $d$-wave over extended $s$-wave.

---

## Theorem 1 — Exact 2nd-Order Schrieffer–Wolff Downfolding, Particle–Hole Map, Singlet Identity, and Five-Site Cross Symmetry Splitting

**Script & data:** `scripts/prove_theorem_1.py`, `data/results_t1.json` (`SymPy 1.14.0`, `python-flint 0.9.0` at 80 dps).

### 1.1 Exact Löwdin / Van Vleck Downfolding

Projecting $H_{t\text{-}t'\text{-}U\text{-}V}$ onto the no-double-occupancy subspace $P$ ($\prod_i (1 - n_{i\uparrow}n_{i\downarrow})$) via $H_{\mathrm{eff}} = P H P + \frac{1}{2} P T Q \left[(E_P - H_{QQ})^{-1} + \mathrm{h.c.}\right] Q T P$ yields:

- **NN superexchange:** $J_{\mathrm{NN}}(U, V) = \dfrac{4t^2}{U - V}$, with bond term $J_{\mathrm{NN}}(\mathbf{S}_i\cdot\mathbf{S}_j - \frac{1}{4} n_i n_j)$.
- **NNN diagonal superexchange:** $J_{\mathrm{NNN}}(U) = \dfrac{4t'^2}{U}$ (unchanged by NN $V$, because a diagonal doublon–holon pair sits at distance $\sqrt{2}$).
- **Exact 3-site correlated hopping:** for every ordered triple $(m, j, i)$ with $m \ne i$ and $n_i = n_j = 1, n_m = 0$, coefficient $-\frac{1}{2} t_{ij} t_{jm} \left(\Delta_{ij}^{-1} + \Delta_{jm}^{-1}\right)$ with $\Delta_{\mathrm{NN}} = U - V$ and $\Delta_{\mathrm{NNN}} = U$:
  - NN–NN: $t_3 = -\dfrac{t^2}{U - V}$,
  - NNN–NNN: $t_3'' = -\dfrac{t'^2}{U}$,
  - Mixed NN–NNN: $t_3' = -\dfrac{tt'}{2}\left(\dfrac{1}{U - V} + \dfrac{1}{U}\right)$.
- **Exact direct two-hole $V$-shift:** moving two isolated holes on a coordination-$z$ lattice to NN sites changes $\sum_{\langle ij\rangle} n_i n_j$ by $(2z) - (2z-1) = +1$, shifting energy by $\Delta E_V = +V$ (binding gain $-V = |V|$ for $V < 0$).

**Verification:** Exact symbolic matrix differences vanish identically (zero nonzero entries) on:
1. 3-site triangle ($N=2$, NN+NNN, arbitrary $t, t', U, V$),
2. open $2\times 2$ plaquette ($N=2$ and $N=4$, arbitrary $t, t', U, V$),
3. open $2\times 2$ plaquette ($N=3$, $V=0$, arbitrary $t, t', U$),
4. 5-site cross ($N=2$, arbitrary $t, U, V$).

**Doped neighbor-occupation denominator shift ($V \ne 0$):** Away from half-filling, $\Delta E(j\to i) = U - V + V(\nu_i - \nu_j)$ depends on the surrounding hole counts $\nu_i = \sum_{a\in\mathcal{N}(i)\setminus\{j\}} n_a$. On the open $2\times 2$ plaquette at $N=3$, exactly `112` matrix entries differ between exact Van Vleck partitioning and constant-denominator $t$-$t'$-$J$-$J'$-$V$-$t_3$, with sample diagonal residual $-\dfrac{2V^2 t^2}{U(U - 2V)(U - V)}$ (vanishing at $\mathcal{O}(V)$, leading order $\mathcal{O}(t^2 V^2 / U^3)$).

### 1.2 Renormalization of $J$ by Attractive $V < 0$

Because $\partial J_{\mathrm{NN}}/\partial(-V) = -4t^2/(U-V)^2 < 0$, attractive $V < 0$ *weakens* antiferromagnetic superexchange even while supplying direct NN hole–hole attraction. At $U = 8t$ (`data/results_t1.json`, 80-dps Arb; independent C++17 match to `<1e-12`):

| $V/t$ | $J_{\mathrm{eff}}/t = 4/(8-V)$ | Change vs $V=0$ | $t_{3,\mathrm{NN}}/t$ | $t'_{3,\mathrm{mix}}(t'=-0.2)/t$ |
|---:|---:|---:|---:|---:|
| $+0.50$ | `0.533333` | `+6.67%` | `-0.133333` | `+0.025833` |
| $0.00$ | `0.500000` | `0.00%` | `-0.125000` | `+0.025000` |
| $-0.50$ | `0.470588` | `-5.88%` | `-0.117647` | `+0.024265` |
| $-1.00$ | `0.444444` | `-11.11%` | `-0.111111` | `+0.023611` |
| $-1.25$ | `0.432432` | **`-13.51%`** | `-0.108108` | `+0.023311` |
| $-1.50$ | `0.421053` | `-15.79%` | `-0.105263` | `+0.023026` |

### 1.3 Exact Particle–Hole Transformation and Full-Fock Singlet Identity

1. **Particle–hole map:** On any bipartite square lattice with coordination $z$, $c_{i\sigma} \mapsto (-1)^{i_x+i_y} c_{i\sigma}^\dagger$ maps $(t, t', U, V, \mu) \mapsto (t, -t', U, V, U + zV - \mu)$, relating hole doping ($\delta = 1-n$, $t'<0$) identically to electron doping ($\delta_e = n-1$, $t'>0$). On the open $2\times 2$ plaquette ($z=2$), the shifted $N=2$ ($t'=-0.2$) and $N=6$ ($t'=+0.2$) spectra differ by exact constant $2U + 8V$ with max eigenvalue error `0.0`.
2. **Exact singlet-bond identity:** Defining $b_{ij} = (c_{j\downarrow} c_{i\uparrow} - c_{j\uparrow} c_{i\downarrow})/\sqrt{2}$,
   $$b_{ij}^\dagger b_{ij} = \frac{1}{4} n_i n_j - \mathbf{S}_i \cdot \mathbf{S}_j$$
   holds identically on **all 16 two-site Fock states** (including singly occupied, doublon, and holon states; no projection required).

### 1.4 Exact Five-Site Cross Singlet Symmetry Splitting

On an isolated NN singlet pair centered at site `0` with four outer sites $\{+x, -x, +y, -y\}$ (correct singlet phase $|0\uparrow, a\downarrow\rangle + |a\uparrow, 0\downarrow\rangle$), SymPy evaluates exact expectation values in the extended $s^*$, $d_{x^2-y^2}$, and $p_x$ channels:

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

Both downfolded models produce **false-positive binding** at $U=8t$. Between $U=12t$ and $U=20t$, the plain $t$-$J$ error flips sign, explaining why plain $t$-$J$ can *fortuitously* appear closer to Hubbard than $t$-$J$-$t_3$ at intermediate $U=8t, V=-1.25t$ (err `+0.0497t` vs `+0.1688t` at $t'=-0.2$). Asymptotically at $U = 20 \to 40$, $|\mathrm{err}(t\text{-}J\text{-}t_3)|$ falls by **`4.74x`** (approaching $\mathcal{O}(1/U^2)$) vs **`1.49x`** for plain $t$-$J$ (approaching $\mathcal{O}(1/U)$), and at $U=40$, $t$-$J$-$t_3$ is **`4.77x` more accurate**.

---

## Theorem 3 — Certified Exact Diagonalization with Kato–Temple Enclosures on 2D Square Tori

**Engine & data:** `scripts/ed_cuprate.cpp` (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`), `data/results_t3_bench.json`, `data/results_t3_10.json`, `data/results_t3_16.json`, `data/results_t3_18.json`.

For every symmetry-sector ground state $(\lambda_0, \psi_0)$, we compute the explicit residual norm $r_0 = \|H\psi_0 - \lambda_0\psi_0\|_2$ and Kato–Temple lower bound $\lambda_0 - r_0^2 / (\gamma_1 - \lambda_0)$ ($\gamma_1 = \lambda_1 - r_1$). Post-Gram–Schmidt irrep re-projection prevents exponential rounding leakage into lower-energy irreps (verified on $4\times 4, V=+0.5t$: `A1` residual drops from `2.96` to `3.88e-12`, `B2` from `2.92` to `8.99e-13`; see `log.md`).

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
- At $U=8, t'=-0.2$: $\Delta_p^{\mathrm{Hub}}$ rises from `+0.0560t` ($V=0$) to `+0.5865t` ($V=-1.25t$, `10.5x`) and drops to `-0.1548t` ($V=+0.5t$, unbound). Both downfolded models severely overestimate binding at $U=8, V=-1.25t$ ($\Delta_p^{t\text{-}J\text{-}t_3} = +1.0602t$, $\Delta_p^{t\text{-}J} = +0.7316t$).
- At $U=12, t'=-0.2$: the $\mathbf{K}=0$ two-hole ground state flips from $d$ ($C_4=-1$) to $s^*$ ($C_4=+1$), with $s - d = -0.0182t$ ($V=0$) and $-0.0305t$ ($V=-1.25t$), whereas $t'=+0.2$ preserves $s - d = +0.6542t$ ($V=-1.25t$).

### 3.3 $4\times 4$ $t$-$t'$-$J$-$V$ vs $t$-$t'$-$J$-$J'$-$V$-$t_3$ (24 points, $\delta = 1/8$ & $\delta = 1/4$ Phase Separation)

All 24 points satisfy $r_{\max} \le 1.17\times 10^{-8}$, Kato–Temple width $< 10^{-9}$, exact Hellmann–Feynman closure `<1e-9`, and exact local singlet identity `b_singlet_2 = 0.25*nn_corr_2 - s_nn_2` to `<1e-12`:

| Model | $t'/t$ | $V/t$ | $\Delta_p/t$ | $s - d$ ($A_1 - B_1$) | $\Delta_{\mathrm{PS}}^{(4)}/t$ | $S(\pi,\pi)$ | $r_{\max}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| $t$-$J$-$V$ ($t_3=0$) | `-0.2` | `-1.25` | `+0.70967` | `+0.42320` | **`+0.58440` (PS)** | `2.240` | `4.2e-11` |
| $t$-$J$-$V$ ($t_3=0$) | `-0.2` | `-0.50` | `+0.49330` | `+0.47452` | **`+0.07870` (PS)** | `2.214` | `8.5e-11` |
| $t$-$J$-$V$ ($t_3=0$) | `-0.2` | `0.00` | `+0.36873` | `+0.50943` | `-0.20644` | `2.208` | `1.2e-10` |
| $t$-$J$-$V$ ($t_3=0$) | `+0.2` | `-1.25` | `+0.78203` | `+1.04350` | **`+0.36263` (PS)** | `2.571` | `5.1e-12` |
| $t$-$J$-$V$ ($t_3=0$) | `+0.2` | `-0.50` | `+0.51652` | `+1.10872` | `-0.23146` | `2.559` | `4.0e-12` |
| $t$-$J$-$V$-$t_3$ ($t_3=1$) | `-0.2` | `-1.25` | `+0.68926` | **`+0.03896` (-91%)** | **`+0.47748` (PS)** | `2.093` | `6.5e-12` |
| $t$-$J$-$V$-$t_3$ ($t_3=1$) | `-0.2` | `-0.50` | `+0.46821` | `+0.04552` | `-0.07273` | `2.100` | `9.2e-12` |
| $t$-$J$-$V$-$t_3$ ($t_3=1$) | `-0.2` | `0.00` | `+0.33973` | `+0.05443` | `-0.40350` | `2.116` | `6.2e-12` |
| $t$-$J$-$V$-$t_3$ ($t_3=1$) | `0.0` | `-1.25` | `+0.71496` | `+0.67856` | **`+0.56575` (PS)** | `2.143` | `9.7e-11` |
| $t$-$J$-$V$-$t_3$ ($t_3=1$) | `0.0` | `-0.50` | `+0.47670` | `+0.72583` | **`+0.00696` (PS)** | `2.152` | `9.4e-11` |
| $t$-$J$-$V$-$t_3$ ($t_3=1$) | `+0.2` | `-1.25` | `+0.65807` | `+0.90582` | **`-0.26582` (stable)** | `2.511` | `1.6e-12` |
| $t$-$J$-$V$-$t_3$ ($t_3=1$) | `+0.2` | `-0.50` | `+0.41781` | `+0.98159` | `-0.90632` | `2.516` | `2.1e-12` |

**Exact Hellmann–Feynman pairing-energy decomposition ($4\times 4$, $t_3=1$):**

| $t'/t$ | $V/t$ | $\Delta_p$ | $\Delta_p^{(t)}$ | $\Delta_p^{(t')}$ | $\Delta_p^{(J)}$ | $\Delta_p^{(J')}$ | $\Delta_p^{(t_3)}$ | $\Delta_p^{(V)}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `-0.2` | `0.00` | `+0.3397` | `+0.0081` | `-0.0054` | **`+0.4256`** | `+0.0050` | **`-0.0936`** | `0.0000` |
| `-0.2` | `-1.25` | `+0.6893` | **`-0.1650`** | `-0.0354` | **`+0.5061`** | `+0.0023` | **`-0.0746`** | **`+0.4559`** |
| `0.0` | `0.00` | `+0.3395` | `+0.0220` | `0.0000` | **`+0.4314`** | `0.0000` | **`-0.1139`** | `0.0000` |
| `0.0` | `-1.25` | `+0.7150` | **`-0.1666`** | `0.0000` | **`+0.5112`** | `0.0000` | **`-0.1148`** | **`+0.4851`** |
| `+0.2` | `0.00` | `+0.2786` | `-0.0002` | `-0.0127` | **`+0.3811`** | `+0.0013` | **`-0.0910`** | `0.0000` |
| `+0.2` | `-1.25` | `+0.6581` | **`-0.1712`** | `+0.0242` | **`+0.4343`** | `-0.0011` | **`-0.1084`** | **`+0.4803`** |

Three sharp microscopic conclusions follow immediately:
1. At $V=0$, **superexchange $J$ provides `125%–137%`** of $\Delta_p$, while **3-site correlated hopping $t_3$ is consistently pair-breaking** (`-0.091t` to `-0.114t`).
2. At $V=-1.25t$, tightening the pair increases the magnetic contribution $\Delta_p^{(J)}$ by `+0.053t` to `+0.080t` despite $J_{\mathrm{eff}}$ falling `13.5%`, while **kinetic frustration costs `-0.165t` to `-0.171t`**, reducing the direct `+0.456t` to `+0.485t` gain to a **`~2.0x`–`2.4x` boost** (substantially smaller than the `~10x` ladder boost reported in `arXiv:2501.10287`).
3. Adding exact $t_3$ bifurcates hole-doped ($t'=-0.2$) vs electron-doped ($t'=+0.2$) behavior at $V=-1.25t$: on $4\times 4$, hole-doped $s-d$ collapses **`91%`** (`+0.4232t` $\to$ `+0.0390t`) while remaining PS-unstable ($\Delta_{\mathrm{PS}}^{(4)} = +0.4775t$), whereas electron-doped stays protected ($s-d = +0.9058t$) and flips **PS-stable** ($\Delta_{\mathrm{PS}}^{(4)} = -0.2658t$).

### 3.4 Non-Degenerate $\sqrt{18}\times\sqrt{18}$ Torus (12 points, $\delta = 1/9$, $r_{\max} \le 2.04\times 10^{-10}$)

All 12 ground states lie at $\mathbf{K}=(0,0)$ with $d_{x^2-y^2}$ symmetry ($s-d > 0$). Eliminating the $4\times 4$ hypercube degeneracy exposes a stark $t'$-asymmetry with `t3=1`:
- At $V=0$: $\Delta_p(t'=+0.2) = +0.6587t$ is **`4.96x` stronger** than $\Delta_p(t'=-0.2) = +0.1328t$ (and $s-d$ is `+0.9738t` vs `+0.4918t`).
- At $V=-1.25t$: $\Delta_p(t'=+0.2) = +0.9404t$ is **`3.45x` stronger** than $\Delta_p(t'=-0.2) = +0.2727t$ ($s-d = +1.0082t$ vs `+0.4313t`). Unlike $4\times 4$'s `0.0390t` near-collapse, $\sqrt{18}$ retains robust $s-d = +0.4313t$ at $t'=-0.2$, demonstrating that quantitative $s-d$ collapse requires checking non-degenerate 2D geometries alongside $4\times 4$.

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

## Theorem 5 — Exact Spin–Charge Singlet Ceiling, Kinematic Phase-Separation Bound, and Connected $C_p(\mathbf{r})$

**Script & data:** `scripts/prove_theorem_5.py`, `data/results_t5.json`.

1. **Exact singlet-energy identity & Gram-matrix ceiling:** On any translation- and $C_4$-invariant projected $t$-$t'$-$J$-$V$ lattice with $s_b = \langle b_{ij}^\dagger b_{ij}\rangle = \frac{1}{4}\langle n_i n_j\rangle - \langle\mathbf{S}_i\cdot\mathbf{S}_j\rangle$, the static interaction energy per site is $e_{\mathrm{int}} = 2(-J s_b + V\langle n_i n_j\rangle)$, and the $2N\times 2N$ singlet Gram matrix satisfies $\lambda_{\max}(\Gamma)/(2N) \le s_b \le \langle n_i n_j\rangle \le 1 - \delta$.
2. **Rigorous kinematic phase-separation ceiling:** Equating the bare free-hole band bottom $-(4t - 4t')$ against the 2-bond static AFM+$V$ droplet saving yields the self-consistent quadratic $2(t - t') - |V| - \frac{4t^2}{U+|V|}(\frac{1}{4} - s_{\mathrm{AFM}}) = 0$. Using Sandvik (1997) `s_AFM = -0.334718` (external reference) at $U=8t$ in 80-dps Arb (residual `< 4.4e-80`, exact C++17 match `< 1e-12`): $|V|_{\mathrm{PS}}^{\mathrm{kin}} = 2.1700t$ ($t'=-0.2$), $1.7604t$ ($t'=0$), $1.3498t$ ($t'=+0.2$). Comparing with Theorem 3 ($4\times 4$ onset $|V|_{\mathrm{PS}}^{(4)} \approx 0.37t\text{–}0.58t$ at $t'=-0.2$) quantifies the huge renormalization caused by dressed magnetic polaron bandwidth narrowing ($\sim 2J \ll 4t$).
3. **Independent SciPy $\sqrt{8}\times\sqrt{8}$ Hubbard cross-check & connected $C_p(\mathbf{r})$:** At $U=8, t'=-0.2, V=-1.25$, SciPy matches `ed_cuprate.cpp` to `2.4e-14` (`E0=-23.479149468716834`), `4.4e-14` (`E1h`), and `8e-15` (`E2h`). Evaluating Eq. (6) of `arXiv:2611.16430` (exact Wick-subtracted $C_p(\mathbf{r}) = P_d(\mathbf{r}) - N_0(\mathbf{r})$) yields $C_p(d^2=1) = -0.0606$ ($t'=-0.2$) vs $+0.0309$ ($t'=+0.2$), virtually unchanged between $V=0$ and $V=-1.25t$ despite $\Delta_p$ jumping by $+0.69t$ to $+0.78t$ — showing on $\sqrt{8}$ that binding energy boosts from short-range $V$ need not amplify connected two-bond $d$-wave pairing correlations.

---

## Dynamic Primary-Source Literature Audit

**Script & data:** `scripts/audit_literature.py`, `data/audit_report.json` (`10` `checked_by_calculation`, **`2` programmatically flagged**, `16` `manual_reading_only`; zero hardcoded `verified`/`confirmed` booleans).

- **Flagged `AUD-03` (`13.51%` shift):** `arXiv:2501.10287` fits $V = -1.0t$ to $-1.25t$ at $U=8t, t=380\,\mathrm{meV}$ while quoting bare $J = 4t^2/U = 190\,\mathrm{meV}$; including $V=-1.25t$ in the virtual doublon–holon denominator reduces $J_{\mathrm{eff}} = 4t^2/(U-V)$ to `164.32 meV`. Also notes minor printed sign typo `J = -4t^2/U = 190 meV` on rendered p. 4 PNG.
- **Flagged `AUD-08` (`44.4%` scale offset):** `arXiv:2512.01124` at $U=12, t=350\,\mathrm{meV}$ has bare $J = 116.67\,\mathrm{meV}$ vs the `0.6t = 210 meV` boundary of its pair-forming window (`1.80x` ratio, confirming low-frequency pairing spans up to $\sim 1.8J\text{–}2J$).
- Unflagged checks match exact printed values (`AUD-01/02` `190`/`134.06 meV`, `AUD-04` `4.9e-5` vs `0.05e-3`, `AUD-05` `3.94e-3t` vs `4e-3t`, `AUD-06/07` Yamada peaks `3/8`, `7/16`, `AUD-09` $4\times 4$ Heisenberg `-11.228483`, `AUD-10` open $2\times 2$ $U_c = 4.5840t$ vs `4.58t`).

---

## Honest Limitations

1. Finite clusters ($4, 8, 10$ sites Hubbard; $16, 18$ sites $t$-$t'$-$J$-$V$-$t_3$) cannot establish thermodynamic-limit long-range $d$-wave superconductivity or $T_c$, nor resolve period-8 stripe competition (which requires $L \ge 16\text{–}32$ as in `arXiv:2611.16430`).
2. Multi-orbital Cu $3d$/O $2p$ charge-transfer physics (Emery model) and retarded finite-$\omega_D$ SSH phonons (`arXiv:2612.32201`) lie outside the instantaneous single-band $t$-$t'$-$U$-$V$ reduction studied here.
3. The two Nature Physics URLs on the PC-435 card returned HTTP `503` (not bypassed); we verify Duffy et al. via Crossref metadata and the open-access arXiv preprint `arXiv:2502.13612` (HTTP `200`).
