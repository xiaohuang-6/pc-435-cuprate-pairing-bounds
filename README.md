# PC-435 — Certified Pairing Energetics, Beyond-Hubbard $V$ Competition, Particle–Hole Asymmetry, and Exact Spectral Sum Rules in 2D Cuprate Models

This repository provides a **self-contained, rigorously verified partial result** toward OpenRSI Physics Commons problem **[PC-435 · Microscopic pairing mechanism of high-temperature cuprate superconductors](https://openrsi.foundation/openrsi-physics/commons/p/PC-000435/)**.

**Honest scope:** Determining the complete thermodynamic-limit microscopic pairing mechanism and predicting $T_c$ across real doped copper-oxide families remains strictly **open**. Rather than surveying textbook BCS/FLEX theory or overclaiming finite-size extrapolation, this work establishes **five mathematically certified, machine-verified theorems** combining exact SymPy/80-dps `python-flint` Arb proofs, a zero-dependency ISO C++17 symmetry-sector Lanczos engine with Kato–Temple eigenvalue enclosures, an independent dense Jacobi C++17 cross-check, an independent SciPy sparse exact diagonalizer, and a dynamic primary-source audit of 2025–2026 arXiv literature (including `arXiv:2501.10287`, `arXiv:2502.13612`, `arXiv:2512.01124`, `arXiv:2611.16430`, and `arXiv:2612.32201`).

## Quick reproduction

```bash
./verify.sh
```

`verify.sh` refuses `python3 -O` and `PYTHONOPTIMIZE` (exit code `2`), compiles both `scripts/crosscheck.cpp` and `scripts/ed_cuprate.cpp` with `-std=c++17 -O2 -Wall -Wextra -Werror`, asserts byte-identical C++17 cross-check outputs, checks all physics/spectral/Hellmann–Feynman invariants across `data/*.json`, executes `30/30` adversarial tamper tests (27 invariant mutations + 2 `-O`/`PYTHONOPTIMIZE` refusal checks + 1 manifest SHA-256 tamper check), verifies `PYC_COUNT=0` and `LEAK_HITS=0`, and checks every SHA-256 entry in `manifest.json`.

## Repository layout

- `proof.md` — Complete mathematical statements, derivations, exact tables, scoping, and limitations for Theorems 1–5 and the primary-source audit.
- `scripts/prove_theorem_1.py` — Exact 2nd-order Schrieffer–Wolff downfolding of the 2D $t$-$t'$-$U$-$V$ Hubbard model (3-, 4-, 5-site motifs), particle–hole map, full 16-state singlet identity, and 5-site cross symmetry splitting.
- `scripts/prove_theorem_2.py` — Exact minimal polynomials and 80-dps Arb roots on the open $2\times 2$ cuprate plaquette, plus truncation-error scaling of $t$-$t'$-$J$-$J'$-$V$-$t_3$ vs plain $t$-$t'$-$J$-$V$ across $U/t = 6\text{–}40$.
- `scripts/ed_cuprate.cpp` — Zero-dependency ISO C++17 exact symmetry-sector Lanczos + Kato–Temple + Hellmann–Feynman + Lehmann spectral engine (cached sectors, shared CSR, post-Gram–Schmidt irrep re-projection, Jacobi tridiagonal solver) covering open $2\times 2$, $\sqrt{8}\times\sqrt{8}$, $\sqrt{10}\times\sqrt{10}$, $4\times 4$, and $\sqrt{18}\times\sqrt{18}$.
- `scripts/prove_theorem_5.py` — Exact spin–charge singlet energy bounds, rigorous kinematic phase-separation ceiling (80-dps Arb), independent SciPy $\sqrt{8}\times\sqrt{8}$ Hubbard cross-check, and Wick-subtracted connected $d_{x^2-y^2}$ pair correlator $C_p(\mathbf{r})$ (matching Eq. (6) of `arXiv:2611.16430`).
- `scripts/crosscheck.cpp` — Independent dense Fock-space Jacobi C++17 cross-check (zero symmetry code shared with `ed_cuprate.cpp`).
- `scripts/audit_literature.py` — Dynamic primary-source audit (`10` `checked_by_calculation` checks, `2` programmatically flagged: `AUD-03` and `AUD-08`; `16` `manual_reading_only` entries; zero hardcoded `verified`/`confirmed` booleans).
- `scripts/check_all.py`, `scripts/build_manifest.py`, `verify.sh`, `manifest.json` — Automated verification and SHA-256 integrity suite.
- `data/*.json` — Certified numerical outputs and audit report.
- `log.md`, `trace/events.jsonl` — Chronological derivation log including all caught and fixed bugs, and redacted `pc-trace/1` provenance record.

## Licensing

- Code: Apache-2.0
- Text and data: CC BY 4.0
- Zero redistributed PDFs, `.tex` sources, or private files are stored in this repository.
