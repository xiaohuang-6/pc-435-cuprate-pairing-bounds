#!/usr/bin/env python3
"""Master verification suite for PC-435 ("Microscopic pairing mechanism of
high-temperature cuprate superconductors").

Checks:
  - Refuses python3 -O / PYTHONOPTIMIZE with exit code 2.
  - Compiles both scripts/crosscheck.cpp (dense Jacobi, zero symmetry reuse)
    and scripts/ed_cuprate.cpp (symmetry-sector Lanczos + heuristic Kato-Temple
    error estimates) with -std=c++17 -O2 -Wall -Wextra -Werror (zero warnings).
  - Validates all physics invariants across T1-T5, audit_report.json, and
    C++17 cross-check residuals.
  - Runs 34 adversarial tamper tests (math/physics invariants + manifest SHA-256).
  - Verifies PYC_COUNT=0 and LEAK_HITS=0 across repo files.
  - Verifies manifest.json SHA-256 digests.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

if not __debug__ or sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", ""):
    sys.stderr.write("ERROR: python3 -O / PYTHONOPTIMIZE is refused.\n")
    sys.exit(2)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
DATA = os.path.join(ROOT, "data")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: list[str], cwd: str = ROOT, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)


def must_run(cmd: list[str], cwd: str = ROOT) -> None:
    res = run_cmd(cmd, cwd=cwd)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")


def load_json(name: str) -> dict:
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)


def validate_data(d1: dict, d2: dict, db: dict, d10: dict, d16: dict, d18: dict, d4: dict, d5: dict, da: dict, dc: dict, de: dict) -> None:
    # --- T1: Exact Schrieffer-Wolff, PH map, singlet identity, V-vs-J ---
    sw = d1["schrieffer_wolff_exact_checks"]
    assert sw["triangle_3site_N2_all_terms_zero_diff"] is True
    assert sw["plaquette_4site_N2_all_terms_zero_diff"] is True
    assert sw["plaquette_4site_N3_V0_all_terms_zero_diff"] is True
    assert sw["plaquette_4site_N3_exact_sw2_all_V_zero_diff"] is True
    assert sw["plaquette_4site_N4_all_terms_zero_diff"] is True
    assert sw["cross_5site_N2_all_terms_zero_diff"] is True
    assert sw["cross_5site_N4_exact_sw2_all_V_zero_diff"] is True
    assert sw["effective_parameters"]["J_NN"] == "4*t**2/(U - V)"
    assert sw["effective_parameters"]["J_NN_adj_1hole"] == "4*t**2*(U - V)/(U*(U - 2*V))"
    assert sw["effective_parameters"]["J_NNN"] == "4*tp**2/U"
    assert sw["effective_parameters"]["t3_NN_NN_1hole"] == "-t**2/(U - 2*V)"
    assert sw["effective_parameters"]["t3_NN_NN_dilute_N2"] == "-t**2/(U - V)"
    nc = sw["doped_N3_nonzero_V_neighbor_correction"]
    assert nc["nonzero_matrix_entries_4site_N3_vs_const_UV"] == 112
    assert nc["diag_nonzero_entries"] == 12 and nc["off_diag_nonzero_entries"] == 100
    assert nc["exact_sw2_residual_entries"] == 0
    assert nc["max_off_diag_leading_order_V"] == "-2*V*t**2/U**2"
    assert abs(nc["max_off_diag_val_U8_tpm0p2_Vm1p25"] - (2.0 * 1.25 / (10.5 * 9.25))) < 1e-12
    assert nc["max_diag_leading_order_V"] == "0"
    assert d1["particle_hole_transformation"]["plaquette_N2_vs_N6_max_eig_error"] < 1e-11
    assert d1["exact_singlet_bond_identity"]["verified_full_16_state_two_site_Fock_space"] is True
    assert abs(d1["crossover_analysis"]["J_drop_at_V_m1p25_U8_pct"] - (-100.0 * 1.25 / 9.25)) < 1e-9
    assert abs(d1["crossover_analysis"]["J_drop_fixed_UV_8t_pct"]) < 1e-12
    assert float(d1["crossover_analysis"]["arb80_J0_residual_upper"]) < 1e-75
    assert abs(d1["v_vs_j_table_U8"][4]["J_eff_over_t"] - dc["t1_J_eff_U8_Vm1p25"]) < 1e-12
    assert abs(d1["v_vs_j_table_U8"][4]["t3_NN_1hole_over_t"] - (-1.0 / 10.5)) < 1e-12
    assert abs(d1["crossover_analysis"]["J_drop_at_V_m1p25_U8_pct"] - dc["t1_J_drop_pct"]) < 1e-10
    # Verify exact sign difference between s* and d_{x^2-y^2} from t' and t3 on 5-site cross (true singlet!)
    bp = d1["cross_5site_bond_pair_energies"]
    assert bp["J_only"]["s_star"] == bp["J_only"]["d_x2y2"] == "-4*t**2/(U - V)"
    assert bp["tp_only"]["s_star"] == "-2*tp" and bp["tp_only"]["d_x2y2"] == "2*tp"
    assert bp["t3_NN_only"]["s_star"] == "-6*t**2/(U - V)" and bp["t3_NN_only"]["d_x2y2"] == "2*t**2/(U - V)"

    # --- T2: Exact 2x2 plaquette phase diagram & O(1/U^2) vs O(1/U) SW scaling ---
    mp = d2["exact_minimal_polynomials_tp0_V0"]
    assert 4.50 < mp["U_c_tp0_V0_float"] < 4.65
    assert mp["Delta_p_U8_tp0_V0_float"] < 0.0
    sc = d2["truncation_scaling_U20_to_U40_tp0_V0"]
    assert 3.5 < sc["ratio_tjt3_20_over_40"] < 5.2, f"Expected O(1/U^2) ~4, got {sc['ratio_tjt3_20_over_40']}"
    assert 1.2 < sc["ratio_tj_20_over_40"] < 2.2, f"Expected O(1/U) ~2, got {sc['ratio_tj_20_over_40']}"
    assert sc["err_tjt3_U40"] * 4.0 < sc["err_tj_U40"], "Expected tjt3 >4x tighter than plain tj at U=40"
    # Cross-check T2 against BOTH independent C++17 solvers (dense Jacobi dc & Lanczos de)!
    assert abs(mp["Delta_p_U8_tp0_V0_float"] - dc["hub_U8_tp0_V0"]["Delta_p"]) < 1e-11
    assert abs(mp["Delta_p_U8_tp0_V0_float"] - de["hub_U8_tp0_V0"]["Delta_p"]) < 1e-11
    for key in ("hub_U8_tp0_V0", "hub_U8_tpm0p2_Vm1p25", "tjt3_U8_tpm0p2_Vm1p25", "tjt3_const_U8_tpm0p2_Vm1p25", "tj_U8_tpm0p2_Vm1p25"):
        assert abs(dc[key]["Delta_p"] - de[key]["Delta_p"]) < 1e-11, f"C++ mismatch on {key}"
        assert abs(dc[key]["E4"] - de[key]["E4"]) < 1e-11
        assert abs(dc[key]["E3"] - de[key]["E3"]) < 1e-11
        assert abs(dc[key]["E2"] - de[key]["E2"]) < 1e-11
        assert de[key]["r_max"] < 1e-11
    # Check T2 table row at U=8, tp=-0.2, V=-1.25 matches dense C++17 (both exact SW2 and const-UV!)
    row_t2 = next(r for r in d2["truncation_table"] if r["U"] == 8.0 and r["tp"] == -0.2 and r["V"] == -1.25)
    assert abs(row_t2["Delta_p_hubbard"] - dc["hub_U8_tpm0p2_Vm1p25"]["Delta_p"]) < 1e-11
    assert abs(row_t2["Delta_p_tjt3"] - dc["tjt3_U8_tpm0p2_Vm1p25"]["Delta_p"]) < 1e-11
    assert abs(row_t2["Delta_p_tjt3_const_UV"] - dc["tjt3_const_U8_tpm0p2_Vm1p25"]["Delta_p"]) < 1e-11
    assert abs(row_t2["Delta_p_tj"] - dc["tj_U8_tpm0p2_Vm1p25"]["Delta_p"]) < 1e-11
    row_p2 = next(r for r in d2["U8_tp_V_phase_boundaries"] if r["tp"] == 0.2)
    assert abs(row_p2["Delta_p_Vm1p25"] - dc["hub_U8_tpp0p2_Vm1p25"]["Delta_p"]) < 1e-11

    # --- T3: Classic 4x4 Heisenberg benchmark + Lanczos residuals / heuristic Kato-Temple estimates ---
    bench = db["benchmark_4x4_pure_tj"]
    assert len(bench) == 4
    for r in bench:
        assert r["r_max"] < 1e-9, f"Residual too large in 4x4 bench: {r['r_max']}"
        e_heis_per_bond_sum = (r["E0"] + 8.0 * r["J"]) / r["J"]
        assert abs(e_heis_per_bond_sum - (-11.228483)) < 1e-4, f"4x4 Heisenberg mismatch: {e_heis_per_bond_sum}"

    # sqrt(10) Hubbard vs SW: Hellmann-Feynman sums EXACTLY to E0, E1, E2, residual < 1e-9
    rows10 = d10["sqrt10_hubbard_vs_sw"]
    assert len(rows10) == 36
    for r in rows10:
        assert r["r_max"] < 1e-8, f"sqrt10 residual {r['r_max']}"
        assert r["E0_kt_width"] < 1e-10 and r["E2_kt_width"] < 1e-10
        assert abs(sum(r["hf_0"].values()) - r["E0_hub"]) < 1e-10
        assert abs(sum(r["hf_1"].values()) - r["E1_hub"]) < 1e-10
        assert abs(sum(r["hf_2"].values()) - r["E2_hub"]) < 1e-10
        dp_hf = 2.0 * sum(r["hf_1"].values()) - sum(r["hf_0"].values()) - sum(r["hf_2"].values())
        assert abs(dp_hf - r["Delta_p_hub"]) < 1e-10
        # Exact local singlet identity on N=8: b_singlet_2 = (1/4)*nn_corr_2 - s_nn_2
        assert abs(r["b_singlet_2"] - (0.25 * r["nn_corr_2"] - r["s_nn_2"])) < 1e-12
        # Spin-1/2 bond floor: S_i.S_j >= -3/4
        assert r["s_nn_2"] >= -0.75 - 1e-10

    # 4x4 t-t'-J-V[-t3] (24 points: tp in {-0.2,0,+0.2}, t3 in {0,1}, V in {-1.25,-0.5,0,+0.5}, all with 4-hole Delta_PS4!)
    rows16 = d16["grid_4x4_tjv"]
    assert len(rows16) == 24
    for r in rows16:
        assert r["r_max"] < 2e-8, f"4x4 residual {r['r_max']}"
        assert r["E2_kt_width"] < 1e-9
        assert abs(sum(r["hf_0"].values()) - r["E0"]) < 1e-9
        assert abs(sum(r["hf_1"].values()) - r["E1"]) < 1e-9
        assert abs(sum(r["hf_2"].values()) - r["E2"]) < 1e-9
        assert abs(r["b_singlet_2"] - (0.25 * r["nn_corr_2"] - r["s_nn_2"])) < 1e-12
        assert 0.0 <= r["b_singlet_2"] <= r["nn_corr_2"] + 1e-10
        assert r["s_nn_2"] >= -0.75 - 1e-10
        if r["has_4h"]:
            assert abs(r["Delta_PS4"] - (2.0 * r["E2"] - r["E0"] - r["E4h"])) < 1e-10

    # sqrt(18) t-t'-J-V[-t3] (12 points: tp in {-0.2,0,+0.2}, t3 in {0,1}, V in {-1.25,0})
    rows18 = d18["grid_sqrt18_tjv"]
    assert len(rows18) == 12
    for r in rows18:
        assert r["r_max"] < 1e-7, f"sqrt18 residual {r['r_max']}"
        assert r["E2_kt_width"] < 1e-8
        assert abs(r["b_singlet_2"] - (0.25 * r["nn_corr_2"] - r["s_nn_2"])) < 1e-12
        assert r["s_nn_2"] >= -0.75 - 1e-10

    # --- T4: Exact Lehmann spectral sum rules & spin f-sum rules ---
    specs = d4["spectra"]
    assert len(specs) == 8
    for s in specs:
        assert s["pair_d_sum_rule_err"] < 1e-10, f"pair sum rule err {s['pair_d_sum_rule_err']}"
        assert s["spin_N10_sr_err"] < 1e-10, f"spin0 sr err {s['spin_N10_sr_err']}"
        assert s["spin_N8_sr_err"] < 1e-10, f"spin2 sr err {s['spin_N8_sr_err']}"
        assert s["spin_N10_fsum_err"] < 1e-9, f"spin0 f-sum err {s['spin_N10_fsum_err']}"
        assert s["spin_N8_fsum_err"] < 1e-9, f"spin2 f-sum err {s['spin_N8_fsum_err']}"
        assert 0.0 <= s["pair_d_frac_le_3t"] <= 1.0 + 1e-12
        assert 0.0 <= s["pair_d_frac_ge_U_minus_3t"] <= 1.0 + 1e-12
        assert s["spin_N10_gap"] > 0.0

    # --- T5: Exact singlet identity + heuristic dilute-limit PS estimate + SciPy vs C++17 sqrt(8) + connected C_p ---
    ps_map = {r["tp"]: r for r in d5["ps_heuristic_estimates_U8"]}
    assert abs(ps_map[-0.2]["V_PS_abs_heuristic_est_U8"] - dc["t5_ps_root_tpm0p2"]) < 1e-12
    assert abs(ps_map[0.0]["V_PS_abs_heuristic_est_U8"] - dc["t5_ps_root_tp0"]) < 1e-12
    assert abs(ps_map[0.2]["V_PS_abs_heuristic_est_U8"] - dc["t5_ps_root_tpp0p2"]) < 1e-12
    assert ps_map[-0.2]["V_PS_abs_heuristic_est_U8"] > ps_map[0.2]["V_PS_abs_heuristic_est_U8"]
    # Independent SciPy sqrt(8) vs C++17 ed_cuprate.cpp
    c8 = d5["sqrt8_crosscheck_ref"]
    e8 = de["sqrt8_hub_U8_tpm0p2_Vm1p25_K0"]
    assert abs(c8["E0"] - e8["E0"]) < 1e-10
    assert abs(c8["E1h"] - e8["E1h"]) < 1e-10
    assert abs(c8["E2h"] - e8["E2h"]) < 1e-10
    assert len(d5["sqrt8_hubbard_connected_cp"]) == 5
    for r in d5["sqrt8_hubbard_connected_cp"]:
        assert abs((r["P_d_d2_0"] - r["N_0_d2_0"]) - r["C_p_d2_0"]) < 1e-12
        assert r["r0"] < 1e-10 and r["r2"] < 1e-10
        assert r["lambda_max_Gamma"] >= 0.0

    # --- Dynamic primary-source audit ---
    assert da["checked_by_calculation_count"] >= 10
    assert da["manual_reading_only_count"] >= 15
    assert da["flagged_count"] >= 1  # real computed flag: AUD-08!
    aud_by_id = {c["id"]: c for c in da["checked_by_calculation"]}
    assert aud_by_id["AUD-03"]["flagged"] is False  # revised per arXiv:2501.10287 Methods/SM Sec. 3
    assert aud_by_id["AUD-08"]["flagged"] is True
    for c in da["checked_by_calculation"]:
        assert "verified" not in c and "confirmed" not in c
        expected_flag = (abs(c["computed"] - c["reported"]) / max(abs(c["reported"]), 1e-30)) > c["tolerance_rel"]
        assert c["flagged"] == expected_flag


def verify_manifest() -> int:
    mpath = os.path.join(ROOT, "manifest.json")
    with open(mpath, encoding="utf-8") as f:
        m = json.load(f)
    assert m["schema"] == "pc-manifest/1" and m["problem"] == "PC-435"
    files = m["files"]
    assert m["file_count"] == len(files)
    # Check no extra unmanifested tracked files (excluding .git, work, binaries, manifest.json)
    actual = set()
    for dp, dns, fns in os.walk(ROOT):
        dns[:] = [d for d in dns if d not in {".git", "__pycache__", "work"}]
        for fn in fns:
            if fn in {"manifest.json", "ed_bin", "crosscheck_bin"} or fn.endswith((".pyc", ".pyo", ".o")):
                continue
            rel = os.path.relpath(os.path.join(dp, fn), ROOT).replace(os.sep, "/")
            actual.add(rel)
    assert actual == set(files.keys()), f"Manifest mismatch: extra={actual - set(files)}, missing={set(files) - actual}"
    for rel, digest in files.items():
        got = sha256_file(os.path.join(ROOT, rel))
        assert got == digest, f"SHA-256 mismatch on {rel}: {got} != {digest}"
    return len(files)


def check_hygiene() -> tuple[int, int]:
    pyc = 0
    leaks = 0
    # Scan for forbidden leaked patterns (local paths, tokens, emails, pdfs/tex)
    bad_patterns = [
        re.compile(r"ghp_[A-Za-z0-9]{20,}"),
        re.compile(r"sk-[A-Za-z0-9]{20,}"),
        re.compile(r"/pscratch/sd/x/xhuang6/"),
        re.compile(r"/global/homes/x/xhuang6/"),
        re.compile(r"answer_keys"),
    ]
    for dp, dns, fns in os.walk(ROOT):
        dns[:] = [d for d in dns if d not in {".git", "work"}]
        if "__pycache__" in dp:
            pyc += len(fns)
        for fn in fns:
            if fn.endswith((".pyc", ".pyo")):
                pyc += 1
            if fn.endswith((".pdf", ".tex", ".bib")):
                leaks += 1
            if fn in {"ed_bin", "crosscheck_bin", "check_all.py"}:
                continue
            full = os.path.join(dp, fn)
            if os.path.getsize(full) > 2_000_000:
                continue
            try:
                txt = open(full, encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            for pat in bad_patterns:
                if pat.search(txt):
                    sys.stderr.write(f"LEAK HIT in {full}: {pat.pattern}\n")
                    leaks += 1
    return pyc, leaks


def run_tamper_tests(d1, d2, db, d10, d16, d18, d4, d5, da, dc, de) -> int:
    """Run 34 adversarial tamper tests ensuring every critical invariant fails loudly."""
    passed = 0

    def expect_reject(name: str, mut_fn) -> None:
        nonlocal passed
        c = [copy.deepcopy(x) for x in (d1, d2, db, d10, d16, d18, d4, d5, da, dc, de)]
        mut_fn(*c)
        try:
            validate_data(*c)
        except (AssertionError, KeyError, ValueError, TypeError, StopIteration):
            passed += 1
            return
        raise RuntimeError(f"TAMPER TEST FAILED TO REJECT: {name}")

    # 31 data/physics invariant tamper tests
    expect_reject("T1_SW_triangle_fail", lambda a, *_: a["schrieffer_wolff_exact_checks"].__setitem__("triangle_3site_N2_all_terms_zero_diff", False))
    expect_reject("T1_SW_J_formula_drop_V", lambda a, *_: a["schrieffer_wolff_exact_checks"]["effective_parameters"].__setitem__("J_NN", "4*t**2/U"))
    expect_reject("T1_SW_t3_1hole_wrong_denom", lambda a, *_: a["schrieffer_wolff_exact_checks"]["effective_parameters"].__setitem__("t3_NN_NN_1hole", "-t**2/(U - V)"))
    expect_reject("T1_SW_N3_offdiag_order_wrong", lambda a, *_: a["schrieffer_wolff_exact_checks"]["doped_N3_nonzero_V_neighbor_correction"].__setitem__("max_off_diag_leading_order_V", "0"))
    expect_reject("T1_SW_N3_exact_sw2_nonzero", lambda a, *_: a["schrieffer_wolff_exact_checks"]["doped_N3_nonzero_V_neighbor_correction"].__setitem__("exact_sw2_residual_entries", 4))
    expect_reject("T1_PH_error_large", lambda a, *_: a["particle_hole_transformation"].__setitem__("plaquette_N2_vs_N6_max_eig_error", 1e-4))
    expect_reject("T1_singlet_16state_false", lambda a, *_: a["exact_singlet_bond_identity"].__setitem__("verified_full_16_state_two_site_Fock_space", False))
    expect_reject("T1_J_drop_sign_flip", lambda a, *_: a["crossover_analysis"].__setitem__("J_drop_at_V_m1p25_U8_pct", +13.51351351351351))
    expect_reject("T1_arb_residual_bad", lambda a, *_: a["crossover_analysis"].__setitem__("arb80_J0_residual_upper", "1e-5"))
    expect_reject("T2_Uc_shifted", lambda a, b, *_: b["exact_minimal_polynomials_tp0_V0"].__setitem__("U_c_tp0_V0_float", 8.0))
    expect_reject("T2_tjt3_scaling_wrong", lambda a, b, *_: b["truncation_scaling_U20_to_U40_tp0_V0"].__setitem__("ratio_tjt3_20_over_40", 2.0))
    expect_reject("T2_tj_scaling_wrong", lambda a, b, *_: b["truncation_scaling_U20_to_U40_tp0_V0"].__setitem__("ratio_tj_20_over_40", 4.0))
    expect_reject("T2_cpp_dense_vs_ed_dp", lambda a, b, c, d, e, f, g, h, i, j, k: j["hub_U8_tpm0p2_Vm1p25"].__setitem__("Delta_p", j["hub_U8_tpm0p2_Vm1p25"]["Delta_p"] + 1e-6))
    expect_reject("T2_ed_residual_blowup", lambda a, b, c, d, e, f, g, h, i, j, k: k["hub_U8_tp0_V0"].__setitem__("r_max", 1e-6))
    expect_reject("T3_4x4_heis_bad", lambda a, b, c, *_: c["benchmark_4x4_pure_tj"][0].__setitem__("E0", c["benchmark_4x4_pure_tj"][0]["E0"] + 0.05))
    expect_reject("T3_sqrt10_hf_broken", lambda a, b, c, d, *_: d["sqrt10_hubbard_vs_sw"][0]["hf_0"].__setitem__("U", d["sqrt10_hubbard_vs_sw"][0]["hf_0"]["U"] + 0.01))
    expect_reject("T3_sqrt10_kt_wide", lambda a, b, c, d, *_: d["sqrt10_hubbard_vs_sw"][0].__setitem__("E0_kt_width", 1e-4))
    expect_reject("T3_sqrt10_singlet_id", lambda a, b, c, d, *_: d["sqrt10_hubbard_vs_sw"][0].__setitem__("b_singlet_2", 0.999))
    expect_reject("T3_4x4_ps4_mismatch", lambda a, b, c, d, e, *_: next(x for x in e["grid_4x4_tjv"] if x["has_4h"]).__setitem__("Delta_PS4", 9.99))
    expect_reject("T3_4x4_spin_floor", lambda a, b, c, d, e, *_: e["grid_4x4_tjv"][0].__setitem__("s_nn_2", -0.9))
    expect_reject("T3_4x4_residual_bad", lambda a, b, c, d, e, *_: e["grid_4x4_tjv"][0].__setitem__("r_max", 1e-3))
    expect_reject("T3_sqrt18_singlet_bad", lambda a, b, c, d, e, f, *_: f["grid_sqrt18_tjv"][0].__setitem__("b_singlet_2", -0.5))
    expect_reject("T4_pair_sum_rule_bad", lambda a, b, c, d, e, f, g, *_: g["spectra"][0].__setitem__("pair_d_sum_rule_err", 1e-4))
    expect_reject("T4_spin_fsum_bad", lambda a, b, c, d, e, f, g, *_: g["spectra"][0].__setitem__("spin_N10_fsum_err", 1e-3))
    expect_reject("T4_spin_gap_neg", lambda a, b, c, d, e, f, g, *_: g["spectra"][0].__setitem__("spin_N10_gap", -0.1))
    expect_reject("T5_ps_root_cpp_mismatch", lambda a, b, c, d, e, f, g, h, *_: h["ps_heuristic_estimates_U8"][1].__setitem__("V_PS_abs_heuristic_est_U8", 1.5))
    expect_reject("T5_sqrt8_scipy_vs_ed", lambda a, b, c, d, e, f, g, h, *_: h["sqrt8_crosscheck_ref"].__setitem__("E0", h["sqrt8_crosscheck_ref"]["E0"] + 1e-5))
    expect_reject("T5_cp_wick_sub_bad", lambda a, b, c, d, e, f, g, h, *_: h["sqrt8_hubbard_connected_cp"][0].__setitem__("C_p_d2_0", 0.5))
    expect_reject("AUD_hardcoded_verified", lambda a, b, c, d, e, f, g, h, i, *_: i["checked_by_calculation"][0].__setitem__("verified", True))
    expect_reject("AUD_flag_tampered", lambda a, b, c, d, e, f, g, h, i, *_: i["checked_by_calculation"][0].__setitem__("flagged", not i["checked_by_calculation"][0]["flagged"]))
    expect_reject("AUD_03_reflagged", lambda a, b, c, d, e, f, g, h, i, *_: i["checked_by_calculation"][2].__setitem__("flagged", True))

    # 2 optimization-refusal tamper tests (must exit with code 2!)
    for label, cmd, env in [
        ("OPT_flag_refused", [sys.executable, "-O", os.path.join(SCRIPTS, "prove_theorem_1.py")], os.environ.copy()),
        ("PYTHONOPTIMIZE_refused", ["bash", os.path.join(ROOT, "verify.sh")], {**os.environ, "PYTHONOPTIMIZE": "1"}),
    ]:
        r = run_cmd(cmd, env=env)
        assert r.returncode == 2, f"{label} expected exit 2, got {r.returncode}: {r.stderr}"
        passed += 1

    # 1 manifest SHA-256 tamper test in isolated tempdir
    with tempfile.TemporaryDirectory() as td:
        for rel in ("manifest.json", "data/results_t1.json"):
            dst = os.path.join(td, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(os.path.join(ROOT, rel), dst)
        with open(os.path.join(td, "data/results_t1.json"), "a", encoding="utf-8") as f:
            f.write(" ")
        m = json.load(open(os.path.join(td, "manifest.json"), encoding="utf-8"))
        got = sha256_file(os.path.join(td, "data/results_t1.json"))
        assert got != m["files"]["data/results_t1.json"], "Manifest tamper failed!"
        passed += 1

    return passed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute-fast", action="store_true", help="Re-run C++17 crosscheck & audit_literature.py")
    ap.add_argument("--skip-manifest", action="store_true")
    args = ap.parse_args()

    work = os.path.join(ROOT, "work")
    os.makedirs(work, exist_ok=True)
    cc_bin = os.path.join(work, "crosscheck_bin")
    ed_bin = os.path.join(work, "ed_bin")
    must_run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-o", cc_bin, "scripts/crosscheck.cpp"])
    must_run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-o", ed_bin, "scripts/ed_cuprate.cpp"])
    must_run([ed_bin, "selftest"])

    if args.recompute_fast:
        must_run([cc_bin, "data/crosscheck_cpp.json"])
        must_run([ed_bin, "crosscheck", "data/crosscheck_ed.json"])
        must_run([sys.executable, "-B", "scripts/audit_literature.py"])

    # Re-run C++17 binaries into temp files and assert byte-identical with committed JSON!
    with tempfile.TemporaryDirectory() as td:
        cc_tmp = os.path.join(td, "cc.json")
        ed_tmp = os.path.join(td, "ed.json")
        must_run([cc_bin, cc_tmp])
        must_run([ed_bin, "crosscheck", ed_tmp])
        assert open(cc_tmp, "rb").read() == open(os.path.join(DATA, "crosscheck_cpp.json"), "rb").read(), "C++ crosscheck mismatch vs committed!"
        assert open(ed_tmp, "rb").read() == open(os.path.join(DATA, "crosscheck_ed.json"), "rb").read(), "ed_bin crosscheck mismatch vs committed!"

    d1 = load_json("results_t1.json")
    d2 = load_json("results_t2.json")
    db = load_json("results_t3_bench.json")
    d10 = load_json("results_t3_10.json")
    d16 = load_json("results_t3_16.json")
    d18 = load_json("results_t3_18.json")
    d4 = load_json("results_t4_lehmann.json")
    d5 = load_json("results_t5.json")
    da = load_json("audit_report.json")
    dc = load_json("crosscheck_cpp.json")
    de = load_json("crosscheck_ed.json")

    validate_data(d1, d2, db, d10, d16, d18, d4, d5, da, dc, de)
    tamper_ok = run_tamper_tests(d1, d2, db, d10, d16, d18, d4, d5, da, dc, de)
    pyc, leaks = check_hygiene()
    assert pyc == 0, f"PYC_COUNT={pyc} != 0"
    assert leaks == 0, f"LEAK_HITS={leaks} != 0"
    n_files = 0 if args.skip_manifest else verify_manifest()
    print(f"CHECK_ALL PASS | TAMPER={tamper_ok}/34 | MANIFEST={n_files} files | PYC_COUNT={pyc} | LEAK_HITS={leaks}")


if __name__ == "__main__":
    main()
