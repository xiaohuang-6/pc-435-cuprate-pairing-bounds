// Independent zero-dependency ISO C++17 dense exact cross-check for PC-435.
// Uses NO translation/symmetry code from ed_cuprate.cpp: builds full Fock-space
// dense matrices directly and solves via Jacobi symmetric diagonalization.
//
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror -o crosscheck_bin scripts/crosscheck.cpp

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <utility>
#include <vector>

namespace {

inline int popc(int x) { return __builtin_popcount(x); }

inline int fsign(int mask, int i, int j) {
    int lo = std::min(i, j), hi = std::max(i, j);
    if (hi <= lo + 1) return 1;
    int bet = mask & (((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1));
    return (popc(bet) & 1) ? -1 : 1;
}

// Dense Jacobi eigensolver for small real symmetric matrices (n <= 40)
double jacobi_min_eval(std::vector<std::vector<double>> A) {
    int n = static_cast<int>(A.size());
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j)
                off += A[i][j] * A[i][j];
        if (off < 1e-28) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = A[p][q];
                if (std::abs(apq) < 1e-16) continue;
                double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::hypot(1.0, tau)))
                                        : (-1.0 / (-tau + std::hypot(1.0, tau)));
                double c = 1.0 / std::hypot(1.0, t);
                double s = t * c;
                double app = A[p][p], aqq = A[q][q];
                A[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                A[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                A[p][q] = A[q][p] = 0.0;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r][p], arq = A[r][q];
                    A[r][p] = A[p][r] = c * arp - s * arq;
                    A[r][q] = A[q][r] = s * arp + c * arq;
                }
            }
        }
    }
    double mn = A[0][0];
    for (int i = 1; i < n; ++i) mn = std::min(mn, A[i][i]);
    return mn;
}

double solve_2x2_dense(bool is_hub, int nup, int ndn, double tp, double U, double V, bool use_t3, bool exact_sw2 = false) {
    const std::vector<std::pair<int, int>> nn{{0, 1}, {1, 3}, {3, 2}, {2, 0}};
    const std::vector<std::pair<int, int>> nnn{{0, 3}, {1, 2}};
    int A_nn[4][4] = {};
    for (auto [i, j] : nn) { A_nn[i][j] += 1; A_nn[j][i] += 1; }
    std::vector<std::pair<int, int>> basis;
    std::map<std::pair<int, int>, int> idx;
    for (int u = 0; u < 16; ++u) {
        if (popc(u) != nup) continue;
        for (int d = 0; d < 16; ++d) {
            if (popc(d) != ndn) continue;
            if (!is_hub && (u & d)) continue;
            idx[{u, d}] = static_cast<int>(basis.size());
            basis.push_back({u, d});
        }
    }
    int dim = static_cast<int>(basis.size());
    std::vector<std::vector<double>> H(dim, std::vector<double>(dim, 0.0));
    double J = 4.0 / (U - V);
    double Jp = use_t3 ? (4.0 * tp * tp / U) : 0.0;

    for (int k = 0; k < dim; ++k) {
        auto [u, d] = basis[k];
        int nocc[4], N_nn[4] = {};
        for (int r = 0; r < 4; ++r) nocc[r] = ((u >> r) & 1) + ((d >> r) & 1);
        for (int r = 0; r < 4; ++r)
            for (int s = 0; s < 4; ++s) N_nn[r] += A_nn[r][s] * nocc[s];
        if (is_hub) H[k][k] += U * popc(u & d);
        for (auto [i, j] : nn) {
            H[k][k] += V * nocc[i] * nocc[j];
        }
        auto add_ex = [&](const std::vector<std::pair<int, int>>& es, double amp, double hop_amp, bool is_nn_e) {
            if (amp == 0.0 && (!exact_sw2 || hop_amp == 0.0)) return;
            for (auto [i, j] : es) {
                int ui = (u >> i) & 1, di = (d >> i) & 1;
                int uj = (u >> j) & 1, dj = (d >> j) & 1;
                if (ui + di == 1 && uj + dj == 1) {
                    double j_val = amp;
                    if (exact_sw2) {
                        int aij = is_nn_e ? 1 : 0;
                        double Dij = U + V * (N_nn[j] - N_nn[i] - aij);
                        double Dji = U + V * (N_nn[i] - N_nn[j] - aij);
                        j_val = 2.0 * hop_amp * hop_amp * (1.0 / Dij + 1.0 / Dji);
                    }
                    double szi = ui ? 0.5 : -0.5, szj = uj ? 0.5 : -0.5;
                    H[k][k] += j_val * (szi * szj - 0.25);
                    if (ui != uj) {
                        int nu = u ^ (1 << i) ^ (1 << j);
                        int nd = d ^ (1 << i) ^ (1 << j);
                        H[idx[{nu, nd}]][k] += j_val * 0.5 * (-fsign(u, i, j) * fsign(d, i, j));
                    }
                }
            }
        };
        if (!is_hub) {
            add_ex(nn, J, 1.0, true);
            add_ex(nnn, Jp, tp, false);
        }
        auto add_hop = [&](const std::vector<std::pair<int, int>>& es, double amp) {
            if (amp == 0.0) return;
            for (auto [i, j] : es) {
                for (auto [a, b] : std::vector<std::pair<int, int>>{{i, j}, {j, i}}) {
                    if (((u >> b) & 1) && !((u >> a) & 1) && (is_hub || !((d >> a) & 1)))
                        H[idx[{(u ^ (1 << b)) | (1 << a), d}]][k] += amp * fsign(u, a, b);
                    if (((d >> b) & 1) && !((d >> a) & 1) && (is_hub || !((u >> a) & 1)))
                        H[idx[{u, (d ^ (1 << b)) | (1 << a)}]][k] += amp * fsign(d, a, b);
                }
            }
        };
        add_hop(nn, -1.0);
        add_hop(nnn, -tp);
        if (!is_hub && use_t3) {
            std::vector<std::vector<std::tuple<int, double, double>>> adj(4);
            for (auto [i, j] : nn) {
                adj[i].push_back({j, 1.0, U - V});
                adj[j].push_back({i, 1.0, U - V});
            }
            for (auto [i, j] : nnn) {
                adj[i].push_back({j, tp, U});
                adj[j].push_back({i, tp, U});
            }
            for (int j = 0; j < 4; ++j) {
                if (nocc[j] != 1) continue;
                for (auto [i, tij, Dij_c] : adj[j]) {
                    if (nocc[i] != 1) continue;
                    double Dij = exact_sw2 ? (U + V * (N_nn[j] - N_nn[i] - A_nn[i][j])) : Dij_c;
                    for (auto [m, tjm, Djm_c] : adj[j]) {
                        if (m == i || nocc[m] != 0) continue;
                        double Djm = exact_sw2 ? (U + V * (N_nn[j] - N_nn[m] - A_nn[i][j] + A_nn[i][m])) : Djm_c;
                        double coef = -0.5 * tij * tjm * (1.0 / Dij + 1.0 / Djm);
                        if (((u >> i) & 1) && ((d >> j) & 1)) {
                            int u1 = (u ^ (1 << i)) | (1 << j);
                            int s1 = fsign(u, j, i);
                            int u2 = (u1 ^ (1 << j)) | (1 << m);
                            int s2 = fsign(u1, m, j);
                            H[idx[{u2, d}]][k] += coef * (s1 * s2);
                            int d2 = (d ^ (1 << j)) | (1 << m);
                            H[idx[{u1, d2}]][k] += coef * (s1 * fsign(d, m, j));
                        }
                        if (((d >> i) & 1) && ((u >> j) & 1)) {
                            int d1 = (d ^ (1 << i)) | (1 << j);
                            int s1 = fsign(d, j, i);
                            int d2 = (d1 ^ (1 << j)) | (1 << m);
                            int s2 = fsign(d1, m, j);
                            H[idx[{u, d2}]][k] += coef * (s1 * s2);
                            int u2 = (u ^ (1 << j)) | (1 << m);
                            H[idx[{u2, d1}]][k] += coef * (s1 * fsign(u, m, j));
                        }
                    }
                }
            }
        }
    }
    return jacobi_min_eval(std::move(H));
}

} // namespace

int main(int argc, char** argv) {
    std::string out = (argc >= 2) ? argv[1] : "data/crosscheck_cpp.json";
    std::ofstream ofs(out);
    ofs << std::setprecision(16) << "{\n";
    // 1. T1 analytic checks
    double J0 = 4.0 / 8.0;
    double JV = 4.0 / (8.0 - (-1.25));
    double J_drop_pct = 100.0 * (JV - J0) / J0;
    // 2. T2 dense 2x2 cross-checks
    auto emit_2x2 = [&](const char* nm, bool is_hub, double tp, double U, double V, bool use_t3, bool exact_sw2, bool comma) {
        double e4 = solve_2x2_dense(is_hub, 2, 2, tp, U, V, use_t3, exact_sw2);
        double e3 = solve_2x2_dense(is_hub, 2, 1, tp, U, V, use_t3, exact_sw2);
        double e2 = solve_2x2_dense(is_hub, 1, 1, tp, U, V, use_t3, exact_sw2);
        double dp = 2.0 * e3 - e4 - e2;
        ofs << "  \"" << nm << "\": {\"E4\": " << e4 << ", \"E3\": " << e3
            << ", \"E2\": " << e2 << ", \"Delta_p\": " << dp << "}" << (comma ? "," : "") << "\n";
    };
    ofs << "  \"t1_J_eff_U8_Vm1p25\": " << JV << ",\n";
    ofs << "  \"t1_J_drop_pct\": " << J_drop_pct << ",\n";
    // 3. T5 heuristic dilute-limit bare-band PS estimate quadratic root at U=8, tp=-0.2, 0.0, +0.2 (s_afm = -0.334718)
    auto ps_root = [](double tp) {
        double s = 0.25 + 0.334718;
        double b = 8.0 - 2.0 * (1.0 - tp);
        double c = 4.0 * s - 16.0 * (1.0 - tp);
        return (-b + std::sqrt(b * b - 4.0 * c)) / 2.0;
    };
    ofs << "  \"t5_ps_root_tpm0p2\": " << ps_root(-0.2) << ",\n";
    ofs << "  \"t5_ps_root_tp0\": " << ps_root(0.0) << ",\n";
    ofs << "  \"t5_ps_root_tpp0p2\": " << ps_root(0.2) << ",\n";
    emit_2x2("hub_U8_tp0_V0", true, 0.0, 8.0, 0.0, false, false, true);
    emit_2x2("hub_U8_tpm0p2_Vm1p25", true, -0.2, 8.0, -1.25, false, false, true);
    emit_2x2("hub_U8_tpp0p2_Vm1p25", true, 0.2, 8.0, -1.25, false, false, true);
    emit_2x2("tjt3_U8_tpm0p2_Vm1p25", false, -0.2, 8.0, -1.25, true, true, true);
    emit_2x2("tjt3_const_U8_tpm0p2_Vm1p25", false, -0.2, 8.0, -1.25, true, false, true);
    emit_2x2("tj_U8_tpm0p2_Vm1p25", false, -0.2, 8.0, -1.25, false, false, false);
    ofs << "}\n";
    return 0;
}
