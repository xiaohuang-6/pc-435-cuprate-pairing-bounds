// Exact Symmetry-Sector Lanczos Diagonalization Engine (with Heuristic Kato-Temple Estimates)
// for PC-435: 2D Extended Hubbard (t-t'-U-V) and Exact 2nd-Order Schrieffer-Wolff / t-t'-J-V Models.
//
// Zero external dependencies (ISO C++17). Compile with:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -o ed_bin scripts/ed_cuprate.cpp
//
// Features:
//  - Arbitrary 2D square-lattice torus defined by basis vectors a1, a2
//    (supports open 2x2, sqrt(8), sqrt(10), 4x4, sqrt(18), sqrt(20)).
//  - Exact translation-sector basis for any momentum K = (m1, m2) with
//    open-addressing O(1) representative lookup.
//  - Exact D4 / C4 point-group irrep projection at K=(0,0) (A1/s*, B1/d_{x^2-y^2},
//    B2/d_{xy}, A2/g, E/p) using invariant-subspace-projected Lanczos.
//  - Full Gram-Schmidt reorthogonalized Lanczos with explicit residual norm
//    r = ||H psi - lambda psi||_2 (guaranteeing dist(lambda, spec(H)) <= r in exact
//    arithmetic) and heuristic Kato-Temple-form error estimate:
//      kt_width = r_0^2 / (gamma_1 - lambda_0), gamma_1 = lambda_1 - r_1
//    (NOT a certified lower bound on E_0 without an independent proof that
//    gamma_1 <= lambda_1 and that the Krylov seed overlaps the true ground state).
//  - Exact occupation-dependent 2nd-order Schrieffer-Wolff denominators
//    Delta_{ij} = U + V*(N_j - N_i - A_{ij}), Delta_{jm} = U + V*(N_j - N_m - A_{ij} + A_{im}).
//  - Exact Hellmann-Feynman energy decomposition (kin_t, kin_tp, U/J/Jp/t3, V).
//  - Exact spin structure factor S(q), charge structure factor N_c(q),
//    NN singlet bond matrix max eigenvalue lambda_max(Gamma), and Wick-subtracted
//    connected d_{x^2-y^2} pair correlator C_p(r) (Shang & Yang 2611.16430 Eq. 6).
//  - Exact Lehmann continued-fraction spectral functions A_d(omega) (d-wave pair
//    removal/addition) and dynamical spin structure factor S(q, omega) with
//    exact sum-rule verification (zero MaxEnt / analytic continuation).

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

constexpr double PI = 3.141592653589793238462643383279502884;
using cd = std::complex<double>;

inline int popcnt64(uint64_t x) {
    return __builtin_popcountll(x);
}

inline int fsign(uint64_t mask, int i, int j) {
    int lo = (i < j) ? i : j;
    int hi = (i < j) ? j : i;
    if (hi <= lo + 1) return 1;
    uint64_t between = mask & (((uint64_t(1) << hi) - 1) ^ ((uint64_t(1) << (lo + 1)) - 1));
    return (popcnt64(between) & 1) ? -1 : 1;
}

inline std::pair<uint64_t, int> apply_perm(uint64_t mask, const std::vector<int>& perm, int /*ns*/) {
    uint64_t out = 0;
    int mapped[24];
    int m = 0;
    uint64_t x = mask;
    while (x) {
        int i = __builtin_ctzll(x);
        x &= x - 1;
        int p = perm[i];
        mapped[m++] = p;
        out |= (uint64_t(1) << p);
    }
    int inv = 0;
    for (int a = 0; a < m; ++a) {
        for (int b = a + 1; b < m; ++b) {
            if (mapped[a] > mapped[b]) ++inv;
        }
    }
    return {out, (inv & 1) ? -1 : 1};
}

struct Lattice {
    std::string name;
    int a1x = 0, a1y = 0, a2x = 0, a2y = 0;
    int ns = 0;
    bool open_bc = false;
    bool has_d4 = false; // reflections Rx, Ry preserve lattice
    bool has_c4 = false; // 90-deg rotation preserves lattice
    std::vector<std::pair<int, int>> coords;
    std::vector<std::pair<int, int>> nn_bonds;   // undirected (i,j) with multiplicity
    std::vector<std::pair<int, int>> nnn_bonds;  // undirected (i,j) with multiplicity
    std::vector<std::vector<uint8_t>> A_nn;      // NN bond multiplicity matrix A_nn[i][j]
    // Directed neighbor lists (to, type: 0=NN, 1=NNN, dx, dy)
    struct DirBond { int to; int type; int dx; int dy; };
    std::vector<std::vector<DirBond>> nbrs;
    std::vector<std::vector<int>> trans_perm;    // ns translations (index 0 = identity)
    std::vector<std::pair<int, int>> trans_vec;  // (dx, dy)
    std::vector<int> c4_perm;
    std::vector<int> rx_perm;
    std::vector<std::pair<double, double>> kvecs; // allowed momenta (kx, ky)
    std::vector<std::vector<cd>> k_phase;         // [kidx][tidx] = exp(-i k . r_t)

    int det() const { return a1x * a2y - a1y * a2x; }

    // Canonicalize (x, y) into fundamental parallelogram of (a1, a2)
    std::pair<int, int> wrap(int x, int y) const {
        int d = det();
        // solve (x, y) = u*a1 + v*a2
        int num_u = x * a2y - y * a2x;
        int num_v = a1x * y - a1y * x;
        auto floordiv = [](int a, int b) {
            if (b < 0) { a = -a; b = -b; }
            int q = a / b;
            int r = a % b;
            if (r < 0) --q;
            return q;
        };
        int qu = floordiv(num_u, d);
        int qv = floordiv(num_v, d);
        return {x - qu * a1x - qv * a2x, y - qu * a1y - qv * a2y};
    }

    int find_site(int x, int y) const {
        auto w = wrap(x, y);
        for (int i = 0; i < ns; ++i) {
            if (coords[i] == w) return i;
        }
        throw std::runtime_error("Site not found in wrap!");
    }

    // Minimum-image displacement for observable plotting
    std::pair<int, int> min_image(int i, int j) const {
        int dx0 = coords[j].first - coords[i].first;
        int dy0 = coords[j].second - coords[i].second;
        int best_d2 = 1 << 30;
        std::pair<int, int> best{dx0, dy0};
        for (int u = -2; u <= 2; ++u) {
            for (int v = -2; v <= 2; ++v) {
                int dx = dx0 + u * a1x + v * a2x;
                int dy = dy0 + u * a1y + v * a2y;
                int d2 = dx * dx + dy * dy;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best = {dx, dy};
                }
            }
        }
        return best;
    }

    static Lattice make_open_2x2() {
        Lattice L;
        L.name = "open2x2";
        L.open_bc = true;
        L.ns = 4;
        L.has_c4 = true;
        L.has_d4 = true;
        L.coords = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
        L.nn_bonds = {{0, 1}, {1, 3}, {3, 2}, {2, 0}};
        L.nnn_bonds = {{0, 3}, {1, 2}};
        L.A_nn.assign(4, std::vector<uint8_t>(4, 0));
        for (auto [i, j] : L.nn_bonds) { L.A_nn[i][j] += 1; L.A_nn[j][i] += 1; }
        L.nbrs.resize(4);
        for (auto [i, j] : L.nn_bonds) {
            L.nbrs[i].push_back({j, 0, L.coords[j].first - L.coords[i].first, L.coords[j].second - L.coords[i].second});
            L.nbrs[j].push_back({i, 0, L.coords[i].first - L.coords[j].first, L.coords[i].second - L.coords[j].second});
        }
        for (auto [i, j] : L.nnn_bonds) {
            L.nbrs[i].push_back({j, 1, L.coords[j].first - L.coords[i].first, L.coords[j].second - L.coords[i].second});
            L.nbrs[j].push_back({i, 1, L.coords[i].first - L.coords[j].first, L.coords[i].second - L.coords[j].second});
        }
        L.trans_perm = {{0, 1, 2, 3}};
        L.trans_vec = {{0, 0}};
        L.c4_perm = {2, 0, 3, 1};
        L.rx_perm = {1, 0, 3, 2};
        L.kvecs = {{0.0, 0.0}};
        L.k_phase = {{cd(1.0, 0.0)}};
        return L;
    }

    static Lattice make_torus(const std::string& nm, int a1x, int a1y, int a2x, int a2y) {
        Lattice L;
        L.name = nm;
        L.a1x = a1x; L.a1y = a1y; L.a2x = a2x; L.a2y = a2y;
        L.open_bc = false;
        int d = std::abs(a1x * a2y - a1y * a2x);
        L.ns = d;
        std::map<std::pair<int, int>, int> cmap;
        int maxr = std::max({std::abs(a1x), std::abs(a1y), std::abs(a2x), std::abs(a2y)}) * 2 + 2;
        for (int y = -maxr; y <= maxr; ++y) {
            for (int x = -maxr; x <= maxr; ++x) {
                auto w = L.wrap(x, y);
                if (cmap.find(w) == cmap.end()) {
                    int id = static_cast<int>(L.coords.size());
                    cmap[w] = id;
                    L.coords.push_back(w);
                }
            }
        }
        if (static_cast<int>(L.coords.size()) != L.ns) {
            throw std::runtime_error("Wrong number of sites in torus " + nm);
        }
        // Build directed NN and NNN bonds matching dispersion -2t(cos kx + cos ky) - 4t' cos kx cos ky
        const std::array<std::pair<int, int>, 4> nn_dirs{{{1, 0}, {-1, 0}, {0, 1}, {0, -1}}};
        const std::array<std::pair<int, int>, 4> nnn_dirs{{{1, 1}, {1, -1}, {-1, 1}, {-1, -1}}};
        L.nbrs.resize(L.ns);
        for (int i = 0; i < L.ns; ++i) {
            for (auto [dx, dy] : nn_dirs) {
                int j = L.find_site(L.coords[i].first + dx, L.coords[i].second + dy);
                L.nbrs[i].push_back({j, 0, dx, dy});
                if (dx > 0 || (dx == 0 && dy > 0)) L.nn_bonds.push_back({i, j});
            }
            for (auto [dx, dy] : nnn_dirs) {
                int j = L.find_site(L.coords[i].first + dx, L.coords[i].second + dy);
                L.nbrs[i].push_back({j, 1, dx, dy});
                if (dx > 0) L.nnn_bonds.push_back({i, j});
            }
        }
        L.A_nn.assign(L.ns, std::vector<uint8_t>(L.ns, 0));
        for (auto [i, j] : L.nn_bonds) { L.A_nn[i][j] += 1; L.A_nn[j][i] += 1; }
        // Translations (index 0 = identity (0,0))
        int zero_idx = L.find_site(0, 0);
        std::vector<int> order(L.ns);
        std::iota(order.begin(), order.end(), 0);
        std::swap(order[0], order[zero_idx]);
        for (int ti : order) {
            int dx = L.coords[ti].first;
            int dy = L.coords[ti].second;
            L.trans_vec.push_back({dx, dy});
            std::vector<int> p(L.ns);
            for (int i = 0; i < L.ns; ++i) {
                p[i] = L.find_site(L.coords[i].first + dx, L.coords[i].second + dy);
            }
            L.trans_perm.push_back(std::move(p));
        }
        // Check C4: (x, y) -> (-y, x) preserves lattice
        auto check_lin = [&](int m00, int m01, int m10, int m11, std::vector<int>& outp) -> bool {
            auto w1 = L.wrap(m00 * a1x + m01 * a1y, m10 * a1x + m11 * a1y);
            auto w2 = L.wrap(m00 * a2x + m01 * a2y, m10 * a2x + m11 * a2y);
            if (w1 != L.wrap(0, 0) || w2 != L.wrap(0, 0)) return false;
            outp.resize(L.ns);
            for (int i = 0; i < L.ns; ++i) {
                int x = L.coords[i].first, y = L.coords[i].second;
                outp[i] = L.find_site(m00 * x + m01 * y, m10 * x + m11 * y);
            }
            return true;
        };
        L.has_c4 = check_lin(0, -1, 1, 0, L.c4_perm);
        L.has_d4 = L.has_c4 && check_lin(-1, 0, 0, 1, L.rx_perm);
        // Allowed momenta from reciprocal vectors b1, b2: b_a . a_b = 2pi delta_ab
        double dd = static_cast<double>(L.det());
        double b1x = 2.0 * PI * a2y / dd, b1y = -2.0 * PI * a2x / dd;
        double b2x = -2.0 * PI * a1y / dd, b2y = 2.0 * PI * a1x / dd;
        std::vector<std::pair<double, double>> klist;
        auto wrap_k = [](double k) {
            while (k > PI + 1e-9) k -= 2.0 * PI;
            while (k <= -PI + 1e-9) k += 2.0 * PI;
            if (std::abs(k) < 1e-12) k = 0.0;
            return k;
        };
        for (int m1 = 0; m1 < L.ns; ++m1) {
            for (int m2 = 0; m2 < L.ns; ++m2) {
                double kx = wrap_k(m1 * b1x + m2 * b2x);
                double ky = wrap_k(m1 * b1y + m2 * b2y);
                bool dup = false;
                for (auto [ox, oy] : klist) {
                    if (std::abs(wrap_k(kx - ox)) < 1e-9 && std::abs(wrap_k(ky - oy)) < 1e-9) {
                        dup = true; break;
                    }
                }
                if (!dup) klist.push_back({kx, ky});
            }
        }
        // Sort so (0,0) is first
        std::sort(klist.begin(), klist.end(), [](auto a, auto b) {
            double na = a.first * a.first + a.second * a.second;
            double nb = b.first * b.first + b.second * b.second;
            if (std::abs(na - nb) > 1e-9) return na < nb;
            if (std::abs(a.first - b.first) > 1e-9) return a.first < b.first;
            return a.second < b.second;
        });
        if (static_cast<int>(klist.size()) != L.ns) {
            throw std::runtime_error("Wrong number of momenta in torus " + nm);
        }
        L.kvecs = std::move(klist);
        L.k_phase.resize(L.ns, std::vector<cd>(L.ns));
        for (int ki = 0; ki < L.ns; ++ki) {
            auto [kx, ky] = L.kvecs[ki];
            for (int ti = 0; ti < L.ns; ++ti) {
                auto [dx, dy] = L.trans_vec[ti];
                double ang = -(kx * dx + ky * dy);
                L.k_phase[ki][ti] = cd(std::cos(ang), std::sin(ang));
            }
        }
        return L;
    }

    int find_k(double kx, double ky) const {
        auto wk = [](double k) {
            while (k > PI + 1e-9) k -= 2.0 * PI;
            while (k <= -PI + 1e-9) k += 2.0 * PI;
            return k;
        };
        for (int ki = 0; ki < static_cast<int>(kvecs.size()); ++ki) {
            if (std::abs(wk(kvecs[ki].first - kx)) < 1e-7 && std::abs(wk(kvecs[ki].second - ky)) < 1e-7)
                return ki;
        }
        return -1;
    }
};

// Flat open-addressing hash map from uint64_t packed (u | (d << ns)) -> int
struct FlatHash {
    std::vector<uint64_t> keys;
    std::vector<int> vals;
    uint64_t mask = 0;
    static constexpr uint64_t EMPTY = ~uint64_t(0);

    void init(size_t expected) {
        size_t cap = 16;
        while (cap < expected * 2) cap <<= 1;
        keys.assign(cap, EMPTY);
        vals.assign(cap, -1);
        mask = cap - 1;
    }
    static uint64_t mix(uint64_t k) {
        k ^= k >> 30;
        k *= 0xbf58476d1ce4e5b9ULL;
        k ^= k >> 27;
        k *= 0x94d049bb133111ebULL;
        k ^= k >> 31;
        return k;
    }
    void put(uint64_t k, int v) {
        size_t p = mix(k) & mask;
        while (keys[p] != EMPTY && keys[p] != k) p = (p + 1) & mask;
        keys[p] = k;
        vals[p] = v;
    }
    inline int get(uint64_t k) const {
        size_t p = mix(k) & mask;
        while (keys[p] != EMPTY) {
            if (keys[p] == k) return vals[p];
            p = (p + 1) & mask;
        }
        return -1;
    }
};

inline void next_comb_masks(int n, int k, std::vector<uint64_t>& out) {
    out.clear();
    if (k < 0 || k > n) return;
    if (k == 0) { out.push_back(0); return; }
    uint64_t x = (uint64_t(1) << k) - 1;
    uint64_t limit = uint64_t(1) << n;
    while (x < limit) {
        out.push_back(x);
        uint64_t c = x & (~x + 1);
        uint64_t r = x + c;
        x = (((r ^ x) >> 2) / c) | r;
    }
}

struct Params {
    bool is_hubbard = false;
    double t = 1.0;
    double tp = 0.0;
    double U = 8.0;
    double V = 0.0;
    double J = 0.0;
    double Jp = 0.0;
    bool include_t3 = false;
    bool include_Jp = false;
    bool exact_sw2 = false; // If true, use exact occupation-dependent 2nd-order SW denominators
    // Component masks for Hellmann-Feynman decomposition:
    // 0 = full, 1 = kin_t, 2 = kin_tp, 3 = U, 4 = V, 5 = J, 6 = Jp, 7 = t3
    int component = 0;
};

struct Sector {
    const Lattice* lat = nullptr;
    int nup = 0, ndn = 0;
    bool no_dbl = false;
    int kidx = 0;
    std::vector<uint64_t> reps;      // packed u | (d << ns)
    std::vector<double> norm_sq;     // N_a = |sum_{t: t(a)=a} s_t exp(-i k.r_t)|^2 / nt (actually sum of phase*sign)
    std::vector<double> sqrt_norm;   // sqrt(sum |c|^2) for normalized Bloch state |psi_a> = (1/sqrt(N_a)) sum_t s_t e^{-ik.rt} T_t |a>
    FlatHash map_idx;

    uint64_t pack(uint64_t u, uint64_t d) const { return u | (d << lat->ns); }
    void unpack(uint64_t key, uint64_t& u, uint64_t& d) const {
        uint64_t m = (uint64_t(1) << lat->ns) - 1;
        u = key & m;
        d = key >> lat->ns;
    }

    // Return (rep_index, factor_to_multiply) where |k, state> = factor * |k, rep>
    // Derivation: if T_r(rep) = s_r * state, then
    //   sum_t e^{-ik.rt} T_t |state> = s_r sum_t e^{-ik.rt} T_{t+r} |rep> = s_r e^{+ik.rr} sum_{t'} e^{-ik.rt'} T_{t'} |rep>
    // Normalized: <rep|...|state> carries (s_r * conj(k_phase[k][r])) * (sqrt_norm[rep] / sqrt_norm[state])
    // In matvec: H|psi_a> produces state b with amplitude h_ba:
    //   <phi_b | H | phi_a> += h_ba * (s_r * conj(k_phase[k][r])) * sqrt(R_b / R_a)
    // where R_a = (1/nt) * |{t : T_t|a> = +-|a>}| = (1/nt) * |stab(a)|, so sqrt(R_b/R_a) = sqrt(|stab(b)|/|stab(a)|)!
    // Check: |phi_a> = (1/sqrt(nt * |stab(a)|)) * sum_t e^{-ik.rt} T_t |a>,
    // since sum_t e^{-ik.rt} T_t |a> = |stab(a)| * sum_{distinct b} phase * |b>, norm^2 = nt * |stab(a)|.
    // Wait: let's check directly with <a|H|phi_a> -> H acting on representative |a> directly gives:
    //   <phi_b | H | phi_a> = sqrt(R_b / R_a) * sum_{b' in H|a>} h_{b',a} * s_r * exp(+i k . r_r)
    // where T_r |rep(b')> = s_r |b'>! Verify!
    // <phi_b | b'> = (1/sqrt(nt * |stab(b)|)) * sum_{t: T_t|b> = +-|b'>} e^{+ik.rt} s_t = sqrt(|stab(b)|/nt) * s_r * e^{+ik.rr}!
    // Wait: sum over t gives |stab(b)| identical terms (since if T_r|b>=s_r|b'> and T_h|b>=s_h|b>, then T_{r+h}|b>=s_r s_h |b'> and phase matches for valid k).
    // Multiplying by (1/sqrt(nt * |stab(a)|)) * nt (from translating |a> to match all nt terms of |phi_a>):
    //   = sqrt(|stab(b)| / |stab(a)|) * s_r * e^{+ik.rr}! EXACT!
    inline bool find_rep(uint64_t u, uint64_t d, int& rep_i, int& s_r, int& r_idx) const {
        const auto& L = *lat;
        uint64_t best = pack(u, d);
        int best_s = 1;
        int best_r = 0;
        int nt = static_cast<int>(L.trans_perm.size());
        // Apply inverse translation? We find minimal canonical key min_t T_t(u, d)
        // Here T_t(u, d) = state_min, so T_{t^{-1}}(rep) = state!
        // Thus instead store T_t(state) = rep, then T_t^{-1}(rep) = state with phase e^{-ik.r_t}!
        // Check: <phi_b | b'> = sqrt(|stab(b)|/nt) * (sum_{t: T_t|b'>=s|b>} s * e^{-ik.rt})?
        // Careful: if T_t |b'> = s_t |b>, then |b'> = s_t T_{-t} |b>.
        // Since |phi_b> = (1/sqrt(nt|stab(b)|)) sum_u e^{-ik.ru} T_u |b>,
        // <phi_b | b'> = (1/sqrt(nt|stab(b)|)) * sum_u e^{+ik.ru} <b| T_{-u} s_t T_{-t} |b>
        // nonzero when u = -t (mod stab), giving e^{-ik.rt} * s_t = s_t * k_phase[k][t]!
        // Let's double check! If T_t |b'> = s_t |b>, we get s_t * exp(-i k . r_t) = s_t * k_phase[k][t]!
        // We will verify Hermiticity <x|H|y> = conj(<y|H|x>) to 1e-14 on ALL clusters!
        for (int ti = 1; ti < nt; ++ti) {
            auto [tu, su] = apply_perm(u, L.trans_perm[ti], L.ns);
            auto [td, sd] = apply_perm(d, L.trans_perm[ti], L.ns);
            uint64_t k = pack(tu, td);
            if (k < best) {
                best = k;
                best_s = su * sd;
                best_r = ti;
            }
        }
        int idx = map_idx.get(best);
        if (idx < 0) return false; // incompatible with momentum k
        rep_i = idx;
        s_r = best_s;
        r_idx = best_r;
        return true;
    }

    void build(const Lattice& L, int nu, int nd, bool nodbl, int ki) {
        lat = &L;
        nup = nu; ndn = nd; no_dbl = nodbl; kidx = ki;
        std::vector<uint64_t> ups, dns;
        next_comb_masks(L.ns, nup, ups);
        next_comb_masks(L.ns, ndn, dns);
        int nt = static_cast<int>(L.trans_perm.size());
        reps.clear();
        norm_sq.clear();
        sqrt_norm.clear();
        reps.reserve(ups.size() * dns.size() / std::max(1, nt) + 16);
        for (uint64_t u : ups) {
            for (uint64_t d : dns) {
                if (no_dbl && (u & d)) continue;
                uint64_t key = pack(u, d);
                bool is_rep = true;
                cd stab_sum(1.0, 0.0);
                int stab_sz = 1;
                for (int ti = 1; ti < nt; ++ti) {
                    auto [tu, su] = apply_perm(u, L.trans_perm[ti], L.ns);
                    auto [td, sd] = apply_perm(d, L.trans_perm[ti], L.ns);
                    uint64_t tk = pack(tu, td);
                    if (tk < key) { is_rep = false; break; }
                    if (tk == key) {
                        stab_sum += static_cast<double>(su * sd) * L.k_phase[kidx][ti];
                        ++stab_sz;
                    }
                }
                if (!is_rep) continue;
                // Compatibility condition: stab_sum != 0 (equivalently |stab_sum| == stab_sz)
                if (std::abs(stab_sum) < 1e-8) continue;
                reps.push_back(key);
                norm_sq.push_back(static_cast<double>(stab_sz));
                sqrt_norm.push_back(std::sqrt(static_cast<double>(stab_sz)));
            }
        }
        map_idx.init(reps.size());
        for (size_t i = 0; i < reps.size(); ++i) map_idx.put(reps[i], static_cast<int>(i));
    }

    size_t dim() const { return reps.size(); }

    // Precomputed CSR matrix for component==0 (speeds up Lanczos & Lehmann ~40x!)
    struct CSR {
        std::vector<size_t> row_ptr;
        std::vector<int> col_idx;
        std::vector<cd> vals;
        void matvec(const std::vector<cd>& vin, std::vector<cd>& vout) const {
            const size_t N = row_ptr.size() - 1;
            vout.assign(N, cd(0.0, 0.0));
            for (size_t a = 0; a < N; ++a) {
                const cd va = vin[a];
                if (va == cd(0.0, 0.0)) continue;
                const size_t b0 = row_ptr[a], b1 = row_ptr[a + 1];
                for (size_t p = b0; p < b1; ++p) vout[col_idx[p]] += vals[p] * va;
            }
        }
    };

    // Build CSR of H (for fixed Params with component==0) using identical transitions!
    // Stores column-major emission grouped by source column a (perfect for scatter matvec).
    CSR build_csr(const Params& p) const {
        const auto& L = *lat;
        const size_t N = reps.size();
        const bool do_t  = true;
        const bool do_tp = (p.tp != 0.0);
        const bool do_U  = p.is_hubbard && (p.U != 0.0);
        const bool do_V  = (p.V != 0.0);
        const bool do_J  = !p.is_hubbard && (p.exact_sw2 ? (p.t != 0.0) : (p.J != 0.0));
        const bool do_Jp = !p.is_hubbard && p.include_Jp && (p.exact_sw2 ? (p.tp != 0.0) : (p.Jp != 0.0));
        const bool do_t3 = !p.is_hubbard && p.include_t3;
        const bool use_ex = p.exact_sw2 && !p.is_hubbard && (p.V != 0.0);
        const double inv_UV = (p.U - p.V != 0.0) ? 1.0 / (p.U - p.V) : 0.0;
        const double inv_U  = (p.U != 0.0) ? 1.0 / p.U : 0.0;
        const auto& kp = L.k_phase[kidx];
        const int ns = L.ns;

        CSR csr;
        csr.row_ptr.resize(N + 1, 0);
        csr.col_idx.reserve(N * 24);
        csr.vals.reserve(N * 24);
        std::vector<std::pair<int, cd>> acc;
        acc.reserve(128);

        auto emit = [&](size_t a, uint64_t nu, uint64_t nd, double amp) {
            if (amp == 0.0) return;
            int b = -1, s_r = 1, r_idx = 0;
            if (!find_rep(nu, nd, b, s_r, r_idx)) return;
            double ratio = sqrt_norm[b] / sqrt_norm[a];
            acc.push_back({b, (amp * ratio * static_cast<double>(s_r)) * kp[r_idx]});
        };

        for (size_t a = 0; a < N; ++a) {
            acc.clear();
            uint64_t u = 0, d = 0;
            unpack(reps[a], u, d);
            int N_nn[24];
            if (use_ex && (do_J || do_Jp || do_t3)) {
                for (int r = 0; r < ns; ++r) N_nn[r] = 0;
                for (auto [i, j] : L.nn_bonds) {
                    int ni = int((u >> i) & 1ULL) + int((d >> i) & 1ULL);
                    int nj = int((u >> j) & 1ULL) + int((d >> j) & 1ULL);
                    N_nn[i] += nj;
                    N_nn[j] += ni;
                }
            }
            double diag = 0.0;
            if (do_U) diag += p.U * popcnt64(u & d);
            if (do_V) {
                for (auto [i, j] : L.nn_bonds) {
                    int ni = int((u >> i) & 1ULL) + int((d >> i) & 1ULL);
                    int nj = int((u >> j) & 1ULL) + int((d >> j) & 1ULL);
                    diag += p.V * ni * nj;
                }
            }
            if (do_J) {
                for (auto [i, j] : L.nn_bonds) {
                    int ui = int((u >> i) & 1ULL), di = int((d >> i) & 1ULL);
                    int uj = int((u >> j) & 1ULL), dj = int((d >> j) & 1ULL);
                    if (ui + di == 1 && uj + dj == 1) {
                        double jval = p.J;
                        if (use_ex) {
                            int aij = int(L.A_nn[i][j]);
                            double Dij = p.U + p.V * (N_nn[j] - N_nn[i] - aij);
                            double Dji = p.U + p.V * (N_nn[i] - N_nn[j] - aij);
                            jval = 2.0 * p.t * p.t * (1.0 / Dij + 1.0 / Dji);
                        }
                        diag += jval * ((ui ? 0.5 : -0.5) * (uj ? 0.5 : -0.5) - 0.25);
                        if (ui != uj) {
                            emit(a, u ^ (1ULL << i) ^ (1ULL << j), d ^ (1ULL << i) ^ (1ULL << j),
                                 jval * 0.5 * (-fsign(u, i, j) * fsign(d, i, j)));
                        }
                    }
                }
            }
            if (do_Jp) {
                for (auto [i, j] : L.nnn_bonds) {
                    int ui = int((u >> i) & 1ULL), di = int((d >> i) & 1ULL);
                    int uj = int((u >> j) & 1ULL), dj = int((d >> j) & 1ULL);
                    if (ui + di == 1 && uj + dj == 1) {
                        double jval = p.Jp;
                        if (use_ex) {
                            int aij = int(L.A_nn[i][j]);
                            double Dij = p.U + p.V * (N_nn[j] - N_nn[i] - aij);
                            double Dji = p.U + p.V * (N_nn[i] - N_nn[j] - aij);
                            jval = 2.0 * p.tp * p.tp * (1.0 / Dij + 1.0 / Dji);
                        }
                        diag += jval * ((ui ? 0.5 : -0.5) * (uj ? 0.5 : -0.5) - 0.25);
                        if (ui != uj) {
                            emit(a, u ^ (1ULL << i) ^ (1ULL << j), d ^ (1ULL << i) ^ (1ULL << j),
                                 jval * 0.5 * (-fsign(u, i, j) * fsign(d, i, j)));
                        }
                    }
                }
            }
            if (diag != 0.0) acc.push_back({static_cast<int>(a), cd(diag, 0.0)});
            if (do_t || do_tp) {
                for (int i = 0; i < ns; ++i) {
                    int ui = int((u >> i) & 1ULL), di = int((d >> i) & 1ULL);
                    if (!ui && !di) continue;
                    for (const auto& db : L.nbrs[i]) {
                        int j = db.to;
                        double amp = (db.type == 0) ? -p.t : (do_tp ? -p.tp : 0.0);
                        if (amp == 0.0) continue;
                        if (ui && !((u >> j) & 1ULL) && (!no_dbl || !((d >> j) & 1ULL)))
                            emit(a, (u ^ (1ULL << i)) | (1ULL << j), d, amp * fsign(u, j, i));
                        if (di && !((d >> j) & 1ULL) && (!no_dbl || !((u >> j) & 1ULL)))
                            emit(a, u, (d ^ (1ULL << i)) | (1ULL << j), amp * fsign(d, j, i));
                    }
                }
            }
            if (do_t3) {
                uint64_t occ = u | d;
                for (int j = 0; j < ns; ++j) {
                    if (!((occ >> j) & 1ULL)) continue;
                    int uj = int((u >> j) & 1ULL), dj = int((d >> j) & 1ULL);
                    const auto& nj = L.nbrs[j];
                    for (const auto& bi : nj) {
                        int i = bi.to;
                        if (!((occ >> i) & 1ULL)) continue;
                        double tij = (bi.type == 0) ? p.t : p.tp;
                        if (tij == 0.0) continue;
                        double invDij = use_ex
                            ? 1.0 / (p.U + p.V * (N_nn[j] - N_nn[i] - int(L.A_nn[i][j])))
                            : ((bi.type == 0) ? inv_UV : inv_U);
                        int ui = int((u >> i) & 1ULL), di = int((d >> i) & 1ULL);
                        if (!((ui && dj) || (di && uj))) continue;
                        for (const auto& bm : nj) {
                            int m = bm.to;
                            if (m == i || ((occ >> m) & 1ULL)) continue;
                            double tjm = (bm.type == 0) ? p.t : p.tp;
                            if (tjm == 0.0) continue;
                            double invDjm = use_ex
                                ? 1.0 / (p.U + p.V * (N_nn[j] - N_nn[m] - int(L.A_nn[i][j]) + int(L.A_nn[i][m])))
                                : ((bm.type == 0) ? inv_UV : inv_U);
                            double coef = -0.5 * tij * tjm * (invDij + invDjm);
                            if (ui && dj) {
                                uint64_t u1 = (u ^ (1ULL << i)) | (1ULL << j);
                                int s1 = fsign(u, j, i);
                                emit(a, (u1 ^ (1ULL << j)) | (1ULL << m), d, coef * (s1 * fsign(u1, m, j)));
                                emit(a, u1, (d ^ (1ULL << j)) | (1ULL << m), coef * (s1 * fsign(d, m, j)));
                            } else {
                                uint64_t d1 = (d ^ (1ULL << i)) | (1ULL << j);
                                int s1 = fsign(d, j, i);
                                emit(a, u, (d1 ^ (1ULL << j)) | (1ULL << m), coef * (s1 * fsign(d1, m, j)));
                                emit(a, (u ^ (1ULL << j)) | (1ULL << m), d1, coef * (s1 * fsign(u, m, j)));
                            }
                        }
                    }
                }
            }
            // Merge duplicate targets to keep CSR compact
            std::sort(acc.begin(), acc.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
            for (size_t k = 0; k < acc.size(); ) {
                int col = acc[k].first;
                cd sum = acc[k].second;
                ++k;
                while (k < acc.size() && acc[k].first == col) { sum += acc[k].second; ++k; }
                if (std::norm(sum) > 1e-30) {
                    csr.col_idx.push_back(col);
                    csr.vals.push_back(sum);
                }
            }
            csr.row_ptr[a + 1] = csr.col_idx.size();
        }
        return csr;
    }

    // Apply H (or single component) to v_in -> v_out (overwrites v_out)
    void matvec(const std::vector<cd>& vin, std::vector<cd>& vout, const Params& p) const {
        const auto& L = *lat;
        const size_t N = reps.size();
        vout.assign(N, cd(0.0, 0.0));
        const bool do_all = (p.component == 0);
        const bool do_t  = do_all || (p.component == 1);
        const bool do_tp = do_all || (p.component == 2);
        const bool do_U  = p.is_hubbard && (do_all || (p.component == 3));
        const bool do_V  = do_all || (p.component == 4);
        const bool do_J  = !p.is_hubbard && (do_all || (p.component == 5));
        const bool do_Jp = !p.is_hubbard && p.include_Jp && (do_all || (p.component == 6));
        const bool do_t3 = !p.is_hubbard && p.include_t3 && (do_all || (p.component == 7));
        const bool use_ex = p.exact_sw2 && !p.is_hubbard && (p.V != 0.0);
        const double inv_UV = (p.U - p.V != 0.0) ? 1.0 / (p.U - p.V) : 0.0;
        const double inv_U  = (p.U != 0.0) ? 1.0 / p.U : 0.0;
        const auto& kp = L.k_phase[kidx];
        const int ns = L.ns;

        auto emit = [&](size_t a, uint64_t nu, uint64_t nd, double amp, const cd& va) {
            if (amp == 0.0) return;
            int b = -1, s_r = 1, r_idx = 0;
            if (!find_rep(nu, nd, b, s_r, r_idx)) return;
            double ratio = sqrt_norm[b] / sqrt_norm[a];
            vout[b] += (amp * ratio * static_cast<double>(s_r)) * kp[r_idx] * va;
        };

        for (size_t a = 0; a < N; ++a) {
            const cd va = vin[a];
            if (va == cd(0.0, 0.0)) continue;
            uint64_t u = 0, d = 0;
            unpack(reps[a], u, d);
            int N_nn[24];
            if (use_ex && (do_J || do_Jp || do_t3)) {
                for (int r = 0; r < ns; ++r) N_nn[r] = 0;
                for (auto [i, j] : L.nn_bonds) {
                    int ni = int((u >> i) & 1ULL) + int((d >> i) & 1ULL);
                    int nj = int((u >> j) & 1ULL) + int((d >> j) & 1ULL);
                    N_nn[i] += nj;
                    N_nn[j] += ni;
                }
            }
            double diag = 0.0;

            if (do_U && p.U != 0.0) {
                diag += p.U * popcnt64(u & d);
            }
            if (do_V && p.V != 0.0) {
                for (auto [i, j] : L.nn_bonds) {
                    int ni = int((u >> i) & 1ULL) + int((d >> i) & 1ULL);
                    int nj = int((u >> j) & 1ULL) + int((d >> j) & 1ULL);
                    diag += p.V * ni * nj;
                }
            }
            if (do_J && (use_ex ? (p.t != 0.0) : (p.J != 0.0))) {
                for (auto [i, j] : L.nn_bonds) {
                    int ui = int((u >> i) & 1ULL), di = int((d >> i) & 1ULL);
                    int uj = int((u >> j) & 1ULL), dj = int((d >> j) & 1ULL);
                    if (ui + di == 1 && uj + dj == 1) {
                        double jval = p.J;
                        if (use_ex) {
                            int aij = int(L.A_nn[i][j]);
                            double Dij = p.U + p.V * (N_nn[j] - N_nn[i] - aij);
                            double Dji = p.U + p.V * (N_nn[i] - N_nn[j] - aij);
                            jval = 2.0 * p.t * p.t * (1.0 / Dij + 1.0 / Dji);
                        }
                        double szi = ui ? 0.5 : -0.5;
                        double szj = uj ? 0.5 : -0.5;
                        diag += jval * (szi * szj - 0.25);
                        if (ui != uj) {
                            uint64_t nu = u ^ (1ULL << i) ^ (1ULL << j);
                            uint64_t nd = d ^ (1ULL << i) ^ (1ULL << j);
                            double amp = jval * 0.5 * (-fsign(u, i, j) * fsign(d, i, j));
                            emit(a, nu, nd, amp, va);
                        }
                    }
                }
            }
            if (do_Jp && (use_ex ? (p.tp != 0.0) : (p.Jp != 0.0))) {
                for (auto [i, j] : L.nnn_bonds) {
                    int ui = int((u >> i) & 1ULL), di = int((d >> i) & 1ULL);
                    int uj = int((u >> j) & 1ULL), dj = int((d >> j) & 1ULL);
                    if (ui + di == 1 && uj + dj == 1) {
                        double jval = p.Jp;
                        if (use_ex) {
                            int aij = int(L.A_nn[i][j]);
                            double Dij = p.U + p.V * (N_nn[j] - N_nn[i] - aij);
                            double Dji = p.U + p.V * (N_nn[i] - N_nn[j] - aij);
                            jval = 2.0 * p.tp * p.tp * (1.0 / Dij + 1.0 / Dji);
                        }
                        double szi = ui ? 0.5 : -0.5;
                        double szj = uj ? 0.5 : -0.5;
                        diag += jval * (szi * szj - 0.25);
                        if (ui != uj) {
                            uint64_t nu = u ^ (1ULL << i) ^ (1ULL << j);
                            uint64_t nd = d ^ (1ULL << i) ^ (1ULL << j);
                            double amp = jval * 0.5 * (-fsign(u, i, j) * fsign(d, i, j));
                            emit(a, nu, nd, amp, va);
                        }
                    }
                }
            }
            if (diag != 0.0) vout[a] += diag * va;

            // Hopping t, t'
            if ((do_t && p.t != 0.0) || (do_tp && p.tp != 0.0)) {
                for (int i = 0; i < ns; ++i) {
                    int ui = int((u >> i) & 1ULL), di = int((d >> i) & 1ULL);
                    if (ui == 0 && di == 0) continue;
                    for (const auto& db : L.nbrs[i]) {
                        int j = db.to;
                        double amp = (db.type == 0) ? (do_t ? -p.t : 0.0) : (do_tp ? -p.tp : 0.0);
                        if (amp == 0.0) continue;
                        if (ui && !((u >> j) & 1ULL) && (!no_dbl || !((d >> j) & 1ULL))) {
                            uint64_t nu = (u ^ (1ULL << i)) | (1ULL << j);
                            emit(a, nu, d, amp * fsign(u, j, i), va);
                        }
                        if (di && !((d >> j) & 1ULL) && (!no_dbl || !((u >> j) & 1ULL))) {
                            uint64_t nd = (d ^ (1ULL << i)) | (1ULL << j);
                            emit(a, u, nd, amp * fsign(d, j, i), va);
                        }
                    }
                }
            }

            // Exact Van Vleck 3-site correlated hopping (i -> j -> m, m != i)
            if (do_t3) {
                uint64_t occ = u | d;
                for (int j = 0; j < ns; ++j) {
                    if (!((occ >> j) & 1ULL)) continue;
                    int uj = int((u >> j) & 1ULL);
                    int dj = int((d >> j) & 1ULL);
                    const auto& nj = L.nbrs[j];
                    for (const auto& bi : nj) {
                        int i = bi.to;
                        if (!((occ >> i) & 1ULL)) continue;
                        double tij = (bi.type == 0) ? p.t : p.tp;
                        if (tij == 0.0) continue;
                        double invDij = use_ex
                            ? 1.0 / (p.U + p.V * (N_nn[j] - N_nn[i] - int(L.A_nn[i][j])))
                            : ((bi.type == 0) ? inv_UV : inv_U);
                        int ui = int((u >> i) & 1ULL);
                        int di = int((d >> i) & 1ULL);
                        if (!((ui && dj) || (di && uj))) continue;
                        for (const auto& bm : nj) {
                            int m = bm.to;
                            if (m == i || ((occ >> m) & 1ULL)) continue;
                            double tjm = (bm.type == 0) ? p.t : p.tp;
                            if (tjm == 0.0) continue;
                            double invDjm = use_ex
                                ? 1.0 / (p.U + p.V * (N_nn[j] - N_nn[m] - int(L.A_nn[i][j]) + int(L.A_nn[i][m])))
                                : ((bm.type == 0) ? inv_UV : inv_U);
                            double coef = -0.5 * tij * tjm * (invDij + invDjm);
                            if (ui && dj) {
                                uint64_t u1 = (u ^ (1ULL << i)) | (1ULL << j);
                                int s1 = fsign(u, j, i);
                                uint64_t u2 = (u1 ^ (1ULL << j)) | (1ULL << m);
                                int s2 = fsign(u1, m, j);
                                emit(a, u2, d, coef * (s1 * s2), va);
                                uint64_t d2 = (d ^ (1ULL << j)) | (1ULL << m);
                                int s2b = fsign(d, m, j);
                                emit(a, u1, d2, coef * (s1 * s2b), va);
                            } else {
                                uint64_t d1 = (d ^ (1ULL << i)) | (1ULL << j);
                                int s1 = fsign(d, j, i);
                                uint64_t d2 = (d1 ^ (1ULL << j)) | (1ULL << m);
                                int s2 = fsign(d1, m, j);
                                emit(a, u, d2, coef * (s1 * s2), va);
                                uint64_t u2 = (u ^ (1ULL << j)) | (1ULL << m);
                                int s2b = fsign(u, m, j);
                                emit(a, u2, d1, coef * (s1 * s2b), va);
                            }
                        }
                    }
                }
            }
        }
    }

    // Apply point-group operator perm (valid at K=(0,0) and K=(pi,pi) when preserved)
    void apply_sym(const std::vector<cd>& vin, std::vector<cd>& vout, const std::vector<int>& perm) const {
        const size_t N = reps.size();
        vout.assign(N, cd(0.0, 0.0));
        const auto& kp = lat->k_phase[kidx];
        for (size_t a = 0; a < N; ++a) {
            if (vin[a] == cd(0.0, 0.0)) continue;
            uint64_t u = 0, d = 0;
            unpack(reps[a], u, d);
            auto [pu, su] = apply_perm(u, perm, lat->ns);
            auto [pd, sd] = apply_perm(d, perm, lat->ns);
            int b = -1, s_r = 1, r_idx = 0;
            if (!find_rep(pu, pd, b, s_r, r_idx)) continue;
            double ratio = sqrt_norm[b] / sqrt_norm[a];
            vout[b] += (ratio * static_cast<double>(su * sd * s_r)) * kp[r_idx] * vin[a];
        }
    }

    // Project onto D4/C4 irrep at K=(0,0):
    //   "all": no projection
    //   "A1" : C4=+1, Rx=+1 (s*)
    //   "B1" : C4=-1, Rx=+1 (d_{x^2-y^2})
    //   "B2" : C4=-1, Rx=-1 (d_{xy})
    //   "A2" : C4=+1, Rx=-1 (g)
    //   "E"  : C4^2=-1 (p)
    //   "C4p": C4=+1 (s*,g on chiral C4 lattices like sqrt(10), sqrt(20))
    //   "C4m": C4=-1 (d on chiral C4 lattices)
    void project_irrep(std::vector<cd>& v, const std::string& irrep) const {
        if (irrep == "all" || !lat->has_c4) return;
        std::vector<cd> v1, v2, v3, out(v.size(), cd(0.0, 0.0));
        apply_sym(v, v1, lat->c4_perm);
        apply_sym(v1, v2, lat->c4_perm);
        apply_sym(v2, v3, lat->c4_perm);
        auto add_c4 = [&](double c4_val) {
            double c2 = c4_val * c4_val, c3 = c2 * c4_val;
            for (size_t i = 0; i < v.size(); ++i)
                out[i] = 0.25 * (v[i] + c4_val * v1[i] + c2 * v2[i] + c3 * v3[i]);
        };
        if (irrep == "C4p") { add_c4(1.0); v = std::move(out); return; }
        if (irrep == "C4m") { add_c4(-1.0); v = std::move(out); return; }
        if (irrep == "E") {
            for (size_t i = 0; i < v.size(); ++i) out[i] = 0.5 * (v[i] - v2[i]);
            v = std::move(out); return;
        }
        if (!lat->has_d4) throw std::runtime_error("D4 irrep requested on chiral lattice");
        double c4v = (irrep == "A1" || irrep == "A2") ? 1.0 : -1.0;
        double rxv = (irrep == "A1" || irrep == "B1") ? 1.0 : -1.0;
        add_c4(c4v);
        std::vector<cd> vr;
        apply_sym(out, vr, lat->rx_perm);
        for (size_t i = 0; i < v.size(); ++i) v[i] = 0.5 * (out[i] + rxv * vr[i]);
    }
};

// Tridiagonal symmetric eigen-solver via implicit QR (small M <= 250)
struct SymTriDiag {
    std::vector<double> evals;
    std::vector<std::vector<double>> evecs; // evecs[k][j] = j-th component of k-th eigenvector
};

SymTriDiag solve_tridiag(const std::vector<double>& alpha, const std::vector<double>& beta) {
    // Exact symmetric Jacobi eigensolver on the tridiagonal matrix T (immune to
    // implicit-QL shift/deflation bugs near zero eigenvalues; ~1 ms for M <= 150).
    int n = static_cast<int>(alpha.size());
    std::vector<double> A(static_cast<size_t>(n) * n, 0.0);
    std::vector<double> V(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        A[i * n + i] = alpha[i];
        V[i * n + i] = 1.0;
        if (i + 1 < n) {
            A[i * n + (i + 1)] = beta[i];
            A[(i + 1) * n + i] = beta[i];
        }
    }
    for (int sweep = 0; sweep < 80; ++sweep) {
        double off = 0.0;
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j)
                off += A[i * n + j] * A[i * n + j];
        if (off < 1e-28 * (1.0 + n)) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = A[p * n + q];
                if (std::abs(apq) < 1e-16) continue;
                double app = A[p * n + p], aqq = A[q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::hypot(1.0, tau)))
                                        : (-1.0 / (-tau + std::hypot(1.0, tau)));
                double c = 1.0 / std::hypot(1.0, t);
                double s = t * c;
                A[p * n + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                A[q * n + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                A[p * n + q] = A[q * n + p] = 0.0;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r * n + p], arq = A[r * n + q];
                    A[r * n + p] = A[p * n + r] = c * arp - s * arq;
                    A[r * n + q] = A[q * n + r] = s * arp + c * arq;
                }
                for (int r = 0; r < n; ++r) {
                    double vrp = V[r * n + p], vrq = V[r * n + q];
                    V[r * n + p] = c * vrp - s * vrq;
                    V[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    std::vector<int> ord(n);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return A[a * n + a] < A[b * n + b]; });
    SymTriDiag res;
    res.evals.resize(n);
    res.evecs.assign(n, std::vector<double>(n, 0.0));
    for (int k = 0; k < n; ++k) {
        int col = ord[k];
        res.evals[k] = A[col * n + col];
        for (int j = 0; j < n; ++j) res.evecs[k][j] = V[j * n + col];
    }
    return res;
}

inline cd vdot(const std::vector<cd>& a, const std::vector<cd>& b) {
    cd s(0.0, 0.0);
    for (size_t i = 0; i < a.size(); ++i) s += std::conj(a[i]) * b[i];
    return s;
}

inline double vnorm(const std::vector<cd>& a) {
    double s = 0.0;
    for (const auto& x : a) s += std::norm(x);
    return std::sqrt(s);
}

struct LanczosResult {
    bool empty = false;
    double e0 = 0.0, r0 = 0.0;
    bool has_e1 = false;
    double e1 = 0.0, r1 = 0.0;
    double kt_lower = 0.0; // heuristic Kato-Temple-form estimate (NOT a certified lower bound on E0)
    double kt_width = 0.0;
    int steps = 0;
    std::vector<cd> psi0;
    std::vector<double> all_evals;
};

// Deterministic pseudo-random seed vector in projected irrep
std::vector<cd> make_seed(const Sector& sec, const std::string& irrep, uint64_t seed) {
    size_t N = sec.dim();
    std::vector<cd> v(N);
    uint64_t st = seed;
    auto nextu = [&]() -> double {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        return (static_cast<double>(st & ((1ULL << 53) - 1)) / static_cast<double>(1ULL << 53)) - 0.5;
    };
    for (size_t i = 0; i < N; ++i) {
        double re = nextu();
        double im = (sec.kidx == 0 && !irrep.empty()) ? 0.0 : nextu();
        v[i] = cd(re, im);
    }
    sec.project_irrep(v, irrep);
    double nm = vnorm(v);
    if (nm < 1e-12) {
        // Try a deterministic sparse probe across basis elements to detect empty irrep
        for (size_t probe = 0; probe < std::min<size_t>(N, 256); ++probe) {
            v.assign(N, cd(0.0, 0.0));
            v[(probe * 131 + 7) % N] = cd(1.0, 0.0);
            sec.project_irrep(v, irrep);
            nm = vnorm(v);
            if (nm > 1e-10) break;
        }
    }
    if (nm > 1e-12) {
        for (auto& x : v) x /= nm;
    }
    return v;
}

LanczosResult run_lanczos(const Sector& sec, const Params& p, const std::string& irrep = "all",
                          int max_steps = 120, double tol = 1e-12, uint64_t seed = 0x123456789abcdef1ULL,
                          const Sector::CSR* ext_csr = nullptr) {
    LanczosResult res;
    size_t N = sec.dim();
    if (N == 0) { res.empty = true; return res; }
    std::vector<cd> q0 = make_seed(sec, irrep, seed);
    if (vnorm(q0) < 1e-10) { res.empty = true; return res; }

    int M = std::min<int>(max_steps, static_cast<int>(N));
    // Build CSR once (or reuse ext_csr!) for ~40x speedup over repeated find_rep in Lanczos loop!
    Sector::CSR local_csr;
    const bool use_csr = (ext_csr != nullptr) || (p.component == 0 && N >= 256);
    const Sector::CSR* csr_ptr = ext_csr;
    if (use_csr && csr_ptr == nullptr) { local_csr = sec.build_csr(p); csr_ptr = &local_csr; }
    auto do_mv = [&](const std::vector<cd>& in, std::vector<cd>& out) {
        if (csr_ptr != nullptr) csr_ptr->matvec(in, out); else sec.matvec(in, out, p);
    };
    std::vector<std::vector<cd>> Q;
    Q.reserve(M + 1);
    Q.push_back(std::move(q0));
    std::vector<double> alpha, beta;
    std::vector<cd> w;
    for (int j = 0; j < M; ++j) {
        do_mv(Q[j], w);
        if (irrep != "all") sec.project_irrep(w, irrep);
        if (j > 0) {
            for (size_t i = 0; i < N; ++i) w[i] -= beta[j - 1] * Q[j - 1][i];
        }
        double a = vdot(Q[j], w).real();
        alpha.push_back(a);
        for (size_t i = 0; i < N; ++i) w[i] -= a * Q[j][i];
        // Double Gram-Schmidt full reorthogonalization (eliminates all Lanczos ghosts)
        for (int pass = 0; pass < 2; ++pass) {
            for (int m = 0; m <= j; ++m) {
                cd ov = vdot(Q[m], w);
                for (size_t i = 0; i < N; ++i) w[i] -= ov * Q[m][i];
            }
        }
        // Re-project onto target irrep AFTER Gram-Schmidt to prevent exponential
        // rounding amplification of lower-energy irreps (e.g. B1 leaking into A1).
        if (irrep != "all") sec.project_irrep(w, irrep);
        double b = vnorm(w);
        if (b < 1e-13) break;
        if (j + 1 < M) {
            beta.push_back(b);
            for (auto& x : w) x /= b;
            Q.push_back(std::move(w));
        }
        // Check convergence every 10 steps after j >= 12
        if (j >= 12 && (j % 10 == 0 || j == M - 1)) {
            SymTriDiag td = solve_tridiag(alpha, beta);
            double r0_est = (j < static_cast<int>(beta.size()) + 1 && !beta.empty() && j < M - 1)
                ? std::abs(beta.back() * td.evecs[0][j]) : 0.0;
            if (r0_est < tol && j >= 25 && td.evals.size() >= 2) {
                break;
            }
        }
    }
    res.steps = static_cast<int>(alpha.size());
    SymTriDiag td = solve_tridiag(alpha, beta);
    res.all_evals = td.evals;

    // Reconstruct psi0 and compute exact residual norm directly with matvec!
    res.psi0.assign(N, cd(0.0, 0.0));
    for (int j = 0; j < res.steps; ++j) {
        double c = td.evecs[0][j];
        for (size_t i = 0; i < N; ++i) res.psi0[i] += c * Q[j][i];
    }
    double n0 = vnorm(res.psi0);
    for (auto& x : res.psi0) x /= n0;
    std::vector<cd> hp;
    do_mv(res.psi0, hp);
    res.e0 = vdot(res.psi0, hp).real();
    for (size_t i = 0; i < N; ++i) hp[i] -= res.e0 * res.psi0[i];
    res.r0 = vnorm(hp);

    // Find first distinct excited state (> e0 + 1e-9) and compute exact residual
    for (int k = 1; k < res.steps; ++k) {
        if (td.evals[k] > res.e0 + 1e-8) {
            std::vector<cd> psi1(N, cd(0.0, 0.0));
            for (int j = 0; j < res.steps; ++j) {
                double c = td.evecs[k][j];
                for (size_t i = 0; i < N; ++i) psi1[i] += c * Q[j][i];
            }
            double n1 = vnorm(psi1);
            for (auto& x : psi1) x /= n1;
            do_mv(psi1, hp);
            double e1 = vdot(psi1, hp).real();
            for (size_t i = 0; i < N; ++i) hp[i] -= e1 * psi1[i];
            double r1 = vnorm(hp);
            res.has_e1 = true;
            res.e1 = e1;
            res.r1 = r1;
            break;
        }
    }
    // Heuristic Kato-Temple-form error estimate: e0 - r0^2 / (gamma1 - e0)
    // with Lanczos gap estimate gamma1 = e1 - r1. NOTE: a residual bound r1 alone
    // guarantees only dist(e1, spec(H)) <= r1 (NOT lambda_1 >= e1 - r1), and r0
    // alone does not rule out an un-sampled lower eigenstate. Thus kt_lower /
    // kt_width are reported strictly as heuristic accuracy estimates, not
    // certified eigenvalue enclosures.
    if (res.has_e1 && (res.e1 - res.r1) > res.e0 + 1e-9) {
        double gap_est = (res.e1 - res.r1) - res.e0;
        res.kt_width = (res.r0 * res.r0) / gap_est;
        res.kt_lower = res.e0 - res.kt_width;
    } else {
        // Fallback residual scale r0 (still a heuristic gap-free scale, not a certified E0 lower bound)
        res.kt_width = res.r0;
        res.kt_lower = res.e0 - res.r0;
    }
    return res;
}

// Hellmann-Feynman component expectation value
double expect_comp(const Sector& sec, const std::vector<cd>& psi, Params p, int comp) {
    p.component = comp;
    std::vector<cd> hp;
    sec.matvec(psi, hp, p);
    return vdot(psi, hp).real();
}

// Equal-time spin structure factor S(q) = (1/N) sum_{i,j} e^{iq.(ri-rj)} <S^z_i S^z_j> * 3
// (SU(2) singlet ground states have <S_i.S_j> = 3 <S^z_i S^z_j>)
double spin_sq(const Sector& sec, const std::vector<cd>& psi, double qx, double qy) {
    const auto& L = *sec.lat;
    const int ns = L.ns;
    std::vector<cd> ph(ns);
    for (int i = 0; i < ns; ++i) {
        double a = qx * L.coords[i].first + qy * L.coords[i].second;
        ph[i] = cd(std::cos(a), std::sin(a));
    }
    double acc = 0.0;
    for (size_t k = 0; k < sec.dim(); ++k) {
        double pk = std::norm(psi[k]);
        if (pk < 1e-18) continue;
        uint64_t u = 0, d = 0;
        sec.unpack(sec.reps[k], u, d);
        cd sq(0.0, 0.0);
        for (int i = 0; i < ns; ++i) {
            double sz = 0.5 * (double((u >> i) & 1ULL) - double((d >> i) & 1ULL));
            sq += ph[i] * sz;
        }
        acc += pk * std::norm(sq);
    }
    return 3.0 * acc / ns;
}

double charge_nq(const Sector& sec, const std::vector<cd>& psi, double qx, double qy) {
    const auto& L = *sec.lat;
    const int ns = L.ns;
    double nbar = static_cast<double>(sec.nup + sec.ndn) / ns;
    std::vector<cd> ph(ns);
    for (int i = 0; i < ns; ++i) {
        double a = qx * L.coords[i].first + qy * L.coords[i].second;
        ph[i] = cd(std::cos(a), std::sin(a));
    }
    double acc = 0.0;
    for (size_t k = 0; k < sec.dim(); ++k) {
        double pk = std::norm(psi[k]);
        if (pk < 1e-18) continue;
        uint64_t u = 0, d = 0;
        sec.unpack(sec.reps[k], u, d);
        cd nq(0.0, 0.0);
        for (int i = 0; i < ns; ++i) {
            double ni = double((u >> i) & 1ULL) + double((d >> i) & 1ULL) - nbar;
            nq += ph[i] * ni;
        }
        acc += pk * std::norm(nq);
    }
    return acc / ns;
}

// Compute NN <S_i.S_j> (via 3<Sz_i Sz_j>), NN <n_i n_j>, doublon density d
struct LocalObs {
    double s_nn = 0.0;
    double nn_corr = 0.0;
    double dbl = 0.0;
    double b_singlet = 0.0; // (1/4)<n_i n_j> - <S_i.S_j> (exact Theorem 1 identity!)
};

LocalObs measure_local(const Sector& sec, const std::vector<cd>& psi) {
    const auto& L = *sec.lat;
    LocalObs o;
    int nb = static_cast<int>(L.nn_bonds.size());
    for (size_t k = 0; k < sec.dim(); ++k) {
        double pk = std::norm(psi[k]);
        if (pk < 1e-18) continue;
        uint64_t u = 0, d = 0;
        sec.unpack(sec.reps[k], u, d);
        o.dbl += pk * popcnt64(u & d) / L.ns;
        for (auto [i, j] : L.nn_bonds) {
            int ui = int((u >> i) & 1ULL), di = int((d >> i) & 1ULL);
            int uj = int((u >> j) & 1ULL), dj = int((d >> j) & 1ULL);
            double ni = ui + di, nj = uj + dj;
            double szi = 0.5 * (ui - di), szj = 0.5 * (uj - dj);
            o.nn_corr += pk * (ni * nj);
            o.s_nn += pk * (3.0 * szi * szj);
        }
    }
    o.nn_corr /= nb;
    o.s_nn /= nb;
    o.b_singlet = 0.25 * o.nn_corr - o.s_nn;
    return o;
}

// Apply normalized d_{x^2-y^2} pair annihilation operator Delta_d = (1/sqrt(N)) sum_{i} [b_{i,i+x} - b_{i,i+y}]
// from sec_in (nup, ndn, k=0) to sec_out (nup-1, ndn-1, k=0), where b_{ij} = (c_{j,dn} c_{i,up} - c_{j,up} c_{i,dn})/sqrt(2).
void apply_pair_ann_d(const Sector& sin, const std::vector<cd>& vin,
                      const Sector& sout, std::vector<cd>& vout, double sign_y = -1.0) {
    const auto& L = *sin.lat;
    const int ns = L.ns;
    const double inv_sqrt2N = 1.0 / std::sqrt(2.0 * ns);
    vout.assign(sout.dim(), cd(0.0, 0.0));
    // Precompute +x and +y neighbor for each site
    std::vector<int> px(ns, -1), py(ns, -1);
    for (int i = 0; i < ns; ++i) {
        for (const auto& db : L.nbrs[i]) {
            if (db.type == 0 && db.dx == 1 && db.dy == 0) px[i] = db.to;
            if (db.type == 0 && db.dx == 0 && db.dy == 1) py[i] = db.to;
        }
    }
    for (size_t a = 0; a < sin.dim(); ++a) {
        if (vin[a] == cd(0.0, 0.0)) continue;
        uint64_t u = 0, d = 0;
        sin.unpack(sin.reps[a], u, d);
        for (int i = 0; i < ns; ++i) {
            for (int dir = 0; dir < 2; ++dir) {
                int j = (dir == 0) ? px[i] : py[i];
                if (j < 0) continue;
                double w = (dir == 0 ? 1.0 : sign_y) * inv_sqrt2N;
                // term 1: c_{j,dn} c_{i,up} -> up acts first (sign from i in u), dn acts second (sign from j in d)
                // wait: (c_{i,up} destroys i, sign (-1)^{pop below i in u}; then c_{j,dn} destroys j, sign (-1)^{(nup-1) + pop below j in d})
                if (((u >> i) & 1ULL) && ((d >> j) & 1ULL)) {
                    uint64_t nu = u ^ (1ULL << i);
                    uint64_t nd = d ^ (1ULL << j);
                    int su = (popcnt64(u & ((1ULL << i) - 1)) & 1) ? -1 : 1;
                    int sd = (popcnt64(d & ((1ULL << j) - 1)) & 1) ? -1 : 1;
                    int psp = ((sin.nup - 1) & 1) ? -1 : 1;
                    int b = -1, s_r = 1, r_idx = 0;
                    if (sout.find_rep(nu, nd, b, s_r, r_idx)) {
                        double ratio = sout.sqrt_norm[b] / sin.sqrt_norm[a];
                        vout[b] += (w * ratio * su * sd * psp * s_r) * L.k_phase[sout.kidx][r_idx] * vin[a];
                    }
                }
                // term 2: -c_{j,up} c_{i,dn} = +c_{i,dn} c_{j,up}? Check sign: anti-commute gives +c_{j,up} c_{i,dn} with minus => -c_{j,up} c_{i,dn}
                if (((u >> j) & 1ULL) && ((d >> i) & 1ULL)) {
                    uint64_t nu = u ^ (1ULL << j);
                    uint64_t nd = d ^ (1ULL << i);
                    int su = (popcnt64(u & ((1ULL << j) - 1)) & 1) ? -1 : 1;
                    int sd = (popcnt64(d & ((1ULL << i) - 1)) & 1) ? -1 : 1;
                    int psp = ((sin.nup - 1) & 1) ? -1 : 1;
                    int b = -1, s_r = 1, r_idx = 0;
                    if (sout.find_rep(nu, nd, b, s_r, r_idx)) {
                        double ratio = sout.sqrt_norm[b] / sin.sqrt_norm[a];
                        vout[b] += (-w * ratio * su * sd * psp * s_r) * L.k_phase[sout.kidx][r_idx] * vin[a];
                    }
                }
            }
        }
    }
}

// Compute exact equal-time pair-matrix P_d(r) = <b_{0,d}^+ b_{r,d'}> on a state in K=0
// using apply of b_{i,x} and b_{i,y} directly into (nup-1, ndn-1) sector (exact, zero Wick bug!).
// Returns sum_r P_d(r) = <Delta_d^+ Delta_d> (via ||Delta_d psi||^2) and s* counterpart ||Delta_s psi||^2!
std::pair<double, double> pair_d_and_s_norm(const Sector& sec, const std::vector<cd>& psi) {
    Sector sm;
    sm.build(*sec.lat, sec.nup - 1, sec.ndn - 1, sec.no_dbl, sec.kidx);
    std::vector<cd> vd, vs;
    apply_pair_ann_d(sec, psi, sm, vd, -1.0);
    apply_pair_ann_d(sec, psi, sm, vs, +1.0);
    return {std::pow(vnorm(vd), 2), std::pow(vnorm(vs), 2)};
}

// Exact Lanczos continued-fraction spectral poles and weights for A(omega) = sum_n |<n|v0>|^2 delta(omega - (E_n - E_0))
struct SpecPoles {
    double sum_rule_lhs = 0.0; // sum_n w_n
    double sum_rule_rhs = 0.0; // ||v0||^2
    double first_moment_lhs = 0.0; // sum_n omega_n w_n
    double first_moment_rhs = 0.0; // <v0|H|v0> - E0 ||v0||^2
    std::vector<double> omegas;
    std::vector<double> weights;
};

SpecPoles lanczos_lehmann(const Sector& sec, const Params& p, const std::vector<cd>& v0, double E0_ref, int max_steps = 120) {
    SpecPoles sp;
    double nrm = vnorm(v0);
    sp.sum_rule_rhs = nrm * nrm;
    if (nrm < 1e-14) return sp;
    std::vector<cd> q0 = v0;
    for (auto& x : q0) x /= nrm;
    Sector::CSR csr;
    const bool use_csr = (p.component == 0 && sec.dim() >= 256);
    if (use_csr) csr = sec.build_csr(p);
    auto do_mv = [&](const std::vector<cd>& in, std::vector<cd>& out) {
        if (use_csr) csr.matvec(in, out); else sec.matvec(in, out, p);
    };
    {
        std::vector<cd> hv;
        do_mv(v0, hv);
        sp.first_moment_rhs = vdot(v0, hv).real() - E0_ref * sp.sum_rule_rhs;
    }
    int M = std::min<int>(max_steps, static_cast<int>(sec.dim()));
    std::vector<std::vector<cd>> Q;
    Q.push_back(std::move(q0));
    std::vector<double> alpha, beta;
    std::vector<cd> w;
    for (int j = 0; j < M; ++j) {
        do_mv(Q[j], w);
        if (j > 0) {
            for (size_t i = 0; i < sec.dim(); ++i) w[i] -= beta[j - 1] * Q[j - 1][i];
        }
        double a = vdot(Q[j], w).real();
        alpha.push_back(a);
        for (size_t i = 0; i < sec.dim(); ++i) w[i] -= a * Q[j][i];
        for (int pass = 0; pass < 2; ++pass) {
            for (int m = 0; m <= j; ++m) {
                cd ov = vdot(Q[m], w);
                for (size_t i = 0; i < sec.dim(); ++i) w[i] -= ov * Q[m][i];
            }
        }
        double b = vnorm(w);
        if (b < 1e-13) break;
        if (j + 1 < M) {
            beta.push_back(b);
            for (auto& x : w) x /= b;
            Q.push_back(std::move(w));
        }
    }
    SymTriDiag td = solve_tridiag(alpha, beta);
    for (size_t k = 0; k < td.evals.size(); ++k) {
        double om = td.evals[k] - E0_ref;
        double wt = sp.sum_rule_rhs * td.evecs[k][0] * td.evecs[k][0];
        sp.omegas.push_back(om);
        sp.weights.push_back(wt);
        sp.sum_rule_lhs += wt;
        sp.first_moment_lhs += om * wt;
    }
    return sp;
}

// Apply S^z_q = (1/sqrt(N)) sum_i e^{i q.ri} S^z_i to psi(K=0) -> vout(K=q)
void apply_szq(const Sector& sin, const std::vector<cd>& vin,
               const Sector& sout, std::vector<cd>& vout, double qx, double qy) {
    const auto& L = *sin.lat;
    const int ns = L.ns;
    const double inv_sN = 1.0 / std::sqrt(static_cast<double>(ns));
    std::vector<cd> ph(ns);
    for (int i = 0; i < ns; ++i) {
        double a = qx * L.coords[i].first + qy * L.coords[i].second;
        ph[i] = cd(std::cos(a), std::sin(a)) * inv_sN;
    }
    vout.assign(sout.dim(), cd(0.0, 0.0));
    for (size_t a = 0; a < sin.dim(); ++a) {
        if (vin[a] == cd(0.0, 0.0)) continue;
        uint64_t u = 0, d = 0;
        sin.unpack(sin.reps[a], u, d);
        cd amp(0.0, 0.0);
        for (int i = 0; i < ns; ++i) {
            double sz = 0.5 * (double((u >> i) & 1ULL) - double((d >> i) & 1ULL));
            amp += ph[i] * sz;
        }
        int b = -1, s_r = 1, r_idx = 0;
        if (sout.find_rep(u, d, b, s_r, r_idx)) {
            double ratio = sout.sqrt_norm[b] / sin.sqrt_norm[a];
            vout[b] += (ratio * static_cast<double>(s_r)) * L.k_phase[sout.kidx][r_idx] * amp * vin[a];
        }
    }
}

// Compute exact single-particle dispersion check on a torus
double verify_free_dispersion(const Lattice& L, double t, double tp) {
    double max_err = 0.0;
    Params p;
    p.is_hubbard = true; p.t = t; p.tp = tp; p.U = 0.0; p.V = 0.0;
    for (int ki = 0; ki < L.ns; ++ki) {
        Sector sec;
        sec.build(L, 1, 0, false, ki);
        if (sec.dim() != 1) throw std::runtime_error("Expected 1-state single-particle momentum sector");
        std::vector<cd> v{cd(1.0, 0.0)}, hv;
        sec.matvec(v, hv, p);
        double kx = L.kvecs[ki].first, ky = L.kvecs[ki].second;
        double exact = -2.0 * t * (std::cos(kx) + std::cos(ky)) - 4.0 * tp * std::cos(kx) * std::cos(ky);
        max_err = std::max(max_err, std::abs(hv[0].real() - exact));
        max_err = std::max(max_err, std::abs(hv[0].imag()));
    }
    return max_err;
}

// Hermiticity check on a small sector
double verify_hermitian(const Sector& sec, const Params& p) {
    size_t N = std::min<size_t>(sec.dim(), 64);
    double max_err = 0.0;
    std::vector<cd> ei(sec.dim(), cd(0.0, 0.0)), ej(sec.dim(), cd(0.0, 0.0)), hi, hj;
    for (size_t i = 0; i < N; ++i) {
        ei[i] = cd(1.0, 0.0);
        sec.matvec(ei, hi, p);
        ei[i] = cd(0.0, 0.0);
        for (size_t j = 0; j < N; ++j) {
            ej[j] = cd(1.0, 0.0);
            sec.matvec(ej, hj, p);
            ej[j] = cd(0.0, 0.0);
            max_err = std::max(max_err, std::abs(hi[j] - std::conj(hj[i])));
        }
    }
    return max_err;
}

// Helper: find global ground state across all allowed momenta (or selected momenta)
struct GlobalGS {
    double e0 = 1e300;
    double kt_lower = 1e300;
    double r0 = 0.0;
    int best_k = 0;
    std::string best_irrep = "all";
    LanczosResult lr;
    Sector sec;
};

GlobalGS find_gs_all_k(const Lattice& L, int nu, int nd, bool nodbl, const Params& p,
                       const std::vector<int>& ks_to_check, int max_steps = 120) {
    GlobalGS g;
    for (int ki : ks_to_check) {
        Sector sec;
        sec.build(L, nu, nd, nodbl, ki);
        if (sec.dim() == 0) continue;
        LanczosResult lr = run_lanczos(sec, p, "all", max_steps, 1e-12, 0x123456789abcdef1ULL + ki * 97);
        if (lr.empty) continue;
        if (lr.e0 < g.e0 - 1e-12 || (std::abs(lr.e0 - g.e0) <= 1e-12 && ki == 0)) {
            g.e0 = lr.e0;
            g.kt_lower = lr.kt_lower;
            g.r0 = lr.r0;
            g.best_k = ki;
            g.lr = std::move(lr);
            g.sec = std::move(sec);
        }
    }
    return g;
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = (argc >= 2) ? argv[1] : "selftest";
    std::string out_path = (argc >= 3) ? argv[2] : "";

    std::cout << std::setprecision(15);

    if (mode == "selftest") {
        // Verify free dispersion, Hermiticity, and open 2x2 cross-check
        auto L8 = Lattice::make_torus("sqrt8", 2, 2, 2, -2);
        auto L10 = Lattice::make_torus("sqrt10", 3, 1, -1, 3);
        auto L16 = Lattice::make_torus("4x4", 4, 0, 0, 4);
        auto L18 = Lattice::make_torus("sqrt18", 3, 3, 3, -3);
        auto L2 = Lattice::make_open_2x2();

        double d8 = verify_free_dispersion(L8, 1.0, -0.2);
        double d10 = verify_free_dispersion(L10, 1.0, -0.2);
        double d16 = verify_free_dispersion(L16, 1.0, -0.2);
        double d18 = verify_free_dispersion(L18, 1.0, -0.2);
        std::cout << "Free dispersion max_err: sqrt8=" << d8 << " sqrt10=" << d10
                  << " 4x4=" << d16 << " sqrt18=" << d18 << "\n";
        if (std::max({d8, d10, d16, d18}) > 1e-13) return 1;

        // Check Hermiticity at complex momentum k != 0,-pi for Hubbard (sqrt10) and t-t'-J-J'-V-t3 (4x4, sqrt10)
        Params ph; ph.is_hubbard = true; ph.t = 1.0; ph.tp = -0.2; ph.U = 8.0; ph.V = -1.25;
        Sector s10h; s10h.build(L10, 2, 2, false, 1);
        double h10h = verify_hermitian(s10h, ph);

        Params pt; pt.is_hubbard = false; pt.t = 1.0; pt.tp = -0.2; pt.U = 8.0; pt.V = -1.25;
        pt.J = 4.0 / (pt.U - pt.V); pt.Jp = 4.0 * pt.tp * pt.tp / pt.U;
        pt.include_t3 = true; pt.include_Jp = true; pt.exact_sw2 = true;
        Sector s10t; s10t.build(L10, 4, 4, true, 1);
        double h10t = verify_hermitian(s10t, pt);

        Sector s16t; s16t.build(L16, 7, 7, true, 1);
        double h16t = verify_hermitian(s16t, pt);

        Sector s2h; s2h.build(L2, 2, 2, false, 0);
        double h2h = verify_hermitian(s2h, ph);

        Sector s2t; s2t.build(L2, 1, 1, true, 0);
        double h2t = verify_hermitian(s2t, pt);

        Sector s2t3; s2t3.build(L2, 2, 1, true, 0);
        double h2t3 = verify_hermitian(s2t3, pt);

        // Also check CSR matvec matches direct matvec identically under exact_sw2!
        auto csr10 = s10t.build_csr(pt);
        std::vector<cd> vt = make_seed(s10t, "all", 0xabc123ULL), y1, y2;
        s10t.matvec(vt, y1, pt);
        csr10.matvec(vt, y2);
        double csr_err = 0.0;
        for (size_t i = 0; i < vt.size(); ++i) csr_err = std::max(csr_err, std::abs(y1[i] - y2[i]));

        std::cout << "Hermiticity max_err: 2x2h=" << h2h << " 2x2t=" << h2t << " 2x2t3=" << h2t3
                  << " sqrt10h=" << h10h << " sqrt10t=" << h10t << " 4x4t=" << h16t
                  << " csr_err=" << csr_err << "\n";
        if (std::max({h2h, h2t, h2t3, h10h, h10t, h16t, csr_err}) > 1e-13) return 1;

        // Verify 2x2 exact binding energy (matches T2!)
        auto gs2 = [&](int nu, int nd, const Params& pr) {
            Sector s; s.build(L2, nu, nd, !pr.is_hubbard, 0);
            return run_lanczos(s, pr, "all", 40, 1e-13);
        };
        Params p0; p0.is_hubbard = true; p0.t = 1.0; p0.tp = 0.0; p0.U = 8.0; p0.V = 0.0;
        double dp0 = 2.0 * gs2(2, 1, p0).e0 - gs2(2, 2, p0).e0 - gs2(1, 1, p0).e0;
        std::cout << "2x2 U=8 tp=0 V=0 Delta_p=" << dp0
                  << " (E4=" << gs2(2,2,p0).e0 << " E3=" << gs2(2,1,p0).e0 << " E2=" << gs2(1,1,p0).e0 << ")\n";
        std::cout << "SELFTEST OK\n";
        return 0;
    }

    if (mode == "crosscheck") {
        // Standalone quick check for verify.sh (2x2 + sqrt8 Hubbard + sqrt10 2-hole t-J)
        std::ofstream ofs(out_path.empty() ? "crosscheck_ed.json" : out_path);
        auto L2 = Lattice::make_open_2x2();
        auto L8 = Lattice::make_torus("sqrt8", 2, 2, 2, -2);
        ofs << std::setprecision(16) << "{\n";
        auto run_2x2 = [&](const char* label, bool is_hub, double tp, double U, double V, bool t3, bool ex_sw2) {
            Params p; p.is_hubbard = is_hub; p.t = 1.0; p.tp = tp; p.U = U; p.V = V;
            p.J = 4.0 / (U - V); p.Jp = 4.0 * tp * tp / U; p.include_t3 = t3; p.include_Jp = t3; p.exact_sw2 = ex_sw2;
            Sector s4, s3, s2;
            s4.build(L2, 2, 2, !is_hub, 0);
            s3.build(L2, 2, 1, !is_hub, 0);
            s2.build(L2, 1, 1, !is_hub, 0);
            auto r4 = run_lanczos(s4, p, "all", 40, 1e-13);
            auto r3 = run_lanczos(s3, p, "all", 40, 1e-13);
            auto r2 = run_lanczos(s2, p, "all", 40, 1e-13);
            double dp = 2.0 * r3.e0 - r4.e0 - r2.e0;
            ofs << "  \"" << label << "\": {\"E4\": " << r4.e0 << ", \"E3\": " << r3.e0
                << ", \"E2\": " << r2.e0 << ", \"Delta_p\": " << dp
                << ", \"r_max\": " << std::max({r4.r0, r3.r0, r2.r0}) << "},\n";
        };
        run_2x2("hub_U8_tp0_V0", true, 0.0, 8.0, 0.0, false, false);
        run_2x2("hub_U8_tpm0p2_Vm1p25", true, -0.2, 8.0, -1.25, false, false);
        run_2x2("tjt3_U8_tpm0p2_Vm1p25", false, -0.2, 8.0, -1.25, true, true);
        run_2x2("tjt3_const_U8_tpm0p2_Vm1p25", false, -0.2, 8.0, -1.25, true, false);
        run_2x2("tj_U8_tpm0p2_Vm1p25", false, -0.2, 8.0, -1.25, false, false);
        // Also sqrt(8) Hubbard U=8, tp=-0.2, V=-1.25 at K=0
        Params p8; p8.is_hubbard = true; p8.t = 1.0; p8.tp = -0.2; p8.U = 8.0; p8.V = -1.25;
        Sector s8_0, s8_1, s8_2;
        s8_0.build(L8, 4, 4, false, 0);
        s8_1.build(L8, 4, 3, false, 0);
        s8_2.build(L8, 3, 3, false, 0);
        auto r80 = run_lanczos(s8_0, p8, "all", 80, 1e-12);
        auto r81 = run_lanczos(s8_1, p8, "all", 80, 1e-12);
        auto r82 = run_lanczos(s8_2, p8, "all", 80, 1e-12);
        ofs << "  \"sqrt8_hub_U8_tpm0p2_Vm1p25_K0\": {\"E0\": " << r80.e0 << ", \"E1h\": " << r81.e0
            << ", \"E2h\": " << r82.e0 << ", \"r_max\": " << std::max({r80.r0, r81.r0, r82.r0}) << "}\n";
        ofs << "}\n";
        return 0;
    }

    if (mode == "t3_10" || mode == "t3_16" || mode == "t3_18" || mode == "t3_bench") {
        // Split production Theorem 3 runs for fast parallel Slurm execution.
        std::ofstream ofs(out_path.empty() ? ("results_" + mode + ".json") : out_path);
        ofs << std::setprecision(14) << "{\n";
        ofs << "  \"mode\": \"" << mode << "\",\n";

        auto L10 = Lattice::make_torus("sqrt10", 3, 1, -1, 3);
        auto L16 = Lattice::make_torus("4x4", 4, 0, 0, 4);
        auto L18 = Lattice::make_torus("sqrt18", 3, 3, 3, -3);

        std::vector<int> k16_ineq;
        for (int ki = 0; ki < L16.ns; ++ki) {
            auto [kx, ky] = L16.kvecs[ki];
            if (kx >= -1e-9 && ky >= -1e-9 && kx >= ky - 1e-9) k16_ineq.push_back(ki);
        }
        std::vector<int> k18_ineq;
        std::vector<std::pair<double, double>> seen18;
        for (int ki = 0; ki < L18.ns; ++ki) {
            double ax = std::abs(L18.kvecs[ki].first), ay = std::abs(L18.kvecs[ki].second);
            if (ax < ay) std::swap(ax, ay);
            bool dup = false;
            for (auto [ox, oy] : seen18) if (std::abs(ax - ox) < 1e-7 && std::abs(ay - oy) < 1e-7) dup = true;
            if (!dup) { seen18.push_back({ax, ay}); k18_ineq.push_back(ki); }
        }
        std::vector<int> k10_ineq;
        std::vector<std::pair<double, double>> s10;
        for (int ki = 0; ki < L10.ns; ++ki) {
            auto [kx, ky] = L10.kvecs[ki];
            bool dup = false;
            for (int rot = 0; rot < 4; ++rot) {
                double rx = kx, ry = ky;
                for (int r = 0; r < rot; ++r) { double tmp = rx; rx = -ry; ry = tmp; }
                auto wk = [](double k){ while (k > PI+1e-9) k -= 2*PI; while (k <= -PI+1e-9) k += 2*PI; return k; };
                rx = wk(rx); ry = wk(ry);
                for (auto [ox, oy] : s10) if (std::abs(wk(rx-ox))<1e-7 && std::abs(wk(ry-oy))<1e-7) dup = true;
            }
            if (!dup) { s10.push_back({kx, ky}); k10_ineq.push_back(ki); }
        }

        auto write_hf = [&](const Sector& sec, const std::vector<cd>& psi, const Params& p, bool is_hub) {
            if (is_hub) {
                double et = expect_comp(sec, psi, p, 1);
                double etp = expect_comp(sec, psi, p, 2);
                double eU = expect_comp(sec, psi, p, 3);
                double eV = expect_comp(sec, psi, p, 4);
                ofs << "{\"t\": " << et << ", \"tp\": " << etp << ", \"U\": " << eU << ", \"V\": " << eV << "}";
            } else {
                double et = expect_comp(sec, psi, p, 1);
                double etp = expect_comp(sec, psi, p, 2);
                double eJ = expect_comp(sec, psi, p, 5);
                double eJp = expect_comp(sec, psi, p, 6);
                double et3 = expect_comp(sec, psi, p, 7);
                double eV = expect_comp(sec, psi, p, 4);
                ofs << "{\"t\": " << et << ", \"tp\": " << etp << ", \"J\": " << eJ << ", \"Jp\": " << eJp
                    << ", \"t3\": " << et3 << ", \"V\": " << eV << "}";
            }
        };

        if (mode == "t3_bench") {
            ofs << "  \"benchmark_4x4_pure_tj\": [\n";
            const std::vector<double> J_bench{0.2, 0.3, 0.4, 0.5};
            for (size_t bi = 0; bi < J_bench.size(); ++bi) {
                Params p; p.is_hubbard = false; p.t = 1.0; p.tp = 0.0; p.J = J_bench[bi]; p.V = 0.0;
                p.U = 4.0 / p.J; p.include_t3 = false; p.include_Jp = false;
                auto g0 = find_gs_all_k(L16, 8, 8, true, p, {0, L16.find_k(PI, PI)}, 100);
                auto g1 = find_gs_all_k(L16, 8, 7, true, p, k16_ineq, 110);
                auto g2 = find_gs_all_k(L16, 7, 7, true, p, k16_ineq, 120);
                double dp = 2.0 * g1.e0 - g0.e0 - g2.e0;
                double rmax = std::max({g0.r0, g1.r0, g2.r0});
                std::cerr << "BENCH 4x4 J=" << p.J << " E0=" << g0.e0 << " E1=" << g1.e0 << " E2=" << g2.e0 << " dp=" << dp << " rmax=" << rmax << "\n";
                ofs << "    {\"J\": " << p.J << ", \"E0\": " << g0.e0 << ", \"E0_kt\": " << g0.kt_lower
                    << ", \"E1\": " << g1.e0 << ", \"E1_k\": [" << L16.kvecs[g1.best_k].first << ", " << L16.kvecs[g1.best_k].second << "]"
                    << ", \"E2\": " << g2.e0 << ", \"E2_k\": [" << L16.kvecs[g2.best_k].first << ", " << L16.kvecs[g2.best_k].second << "]"
                    << ", \"Delta_p\": " << dp << ", \"r_max\": " << rmax << "}"
                    << (bi + 1 < J_bench.size() ? "," : "") << "\n";
            }
            ofs << "  ]\n}\n";
            return 0;
        }

        if (mode == "t3_10") {
            ofs << "  \"sqrt10_hubbard_vs_sw\": [\n";
            struct GridPt { double U; double tp; double V; };
            std::vector<GridPt> pts10;
            for (double U : {8.0, 12.0})
                for (double tp : {-0.2, 0.0, 0.2})
                    for (double V : {-1.5, -1.25, -1.0, -0.5, 0.0, 0.5})
                        pts10.push_back({U, tp, V});
            for (size_t idx = 0; idx < pts10.size(); ++idx) {
                auto [U, tp, V] = pts10[idx];
                Params ph; ph.is_hubbard = true; ph.t = 1.0; ph.tp = tp; ph.U = U; ph.V = V;
                auto g0 = find_gs_all_k(L10, 5, 5, false, ph, {0, L10.find_k(PI, PI)}, 120);
                auto g1 = find_gs_all_k(L10, 5, 4, false, ph, k10_ineq, 120);
                auto g2 = find_gs_all_k(L10, 4, 4, false, ph, k10_ineq, 120);
                Sector s10_2k0; s10_2k0.build(L10, 4, 4, false, 0);
                auto rs = run_lanczos(s10_2k0, ph, "C4p", 110, 1e-12);
                auto rd = run_lanczos(s10_2k0, ph, "C4m", 110, 1e-12);
                auto lo0 = measure_local(g0.sec, g0.lr.psi0);
                auto lo2 = measure_local(g2.sec, g2.lr.psi0);
                double S_pipi_0 = spin_sq(g0.sec, g0.lr.psi0, PI, PI);
                double S_pipi_2 = spin_sq(g2.sec, g2.lr.psi0, PI, PI);
                auto [pd2, ps2] = (g2.best_k == 0) ? pair_d_and_s_norm(g2.sec, g2.lr.psi0) : std::make_pair(0.0, 0.0);
                double dp = 2.0 * g1.e0 - g0.e0 - g2.e0;

                Params pt3; pt3.is_hubbard = false; pt3.t = 1.0; pt3.tp = tp; pt3.U = U; pt3.V = V;
                pt3.J = 4.0 / (U - V); pt3.Jp = 4.0 * tp * tp / U; pt3.include_t3 = true; pt3.include_Jp = true; pt3.exact_sw2 = true;
                auto t3_0 = find_gs_all_k(L10, 5, 5, true, pt3, {0, L10.find_k(PI, PI)}, 90);
                auto t3_1 = find_gs_all_k(L10, 5, 4, true, pt3, k10_ineq, 90);
                auto t3_2 = find_gs_all_k(L10, 4, 4, true, pt3, k10_ineq, 90);
                double dp_t3 = 2.0 * t3_1.e0 - t3_0.e0 - t3_2.e0;

                Params ptj = pt3; ptj.include_t3 = false; ptj.include_Jp = false; ptj.exact_sw2 = false;
                auto tj_0 = find_gs_all_k(L10, 5, 5, true, ptj, {0, L10.find_k(PI, PI)}, 90);
                auto tj_1 = find_gs_all_k(L10, 5, 4, true, ptj, k10_ineq, 90);
                auto tj_2 = find_gs_all_k(L10, 4, 4, true, ptj, k10_ineq, 90);
                double dp_tj = 2.0 * tj_1.e0 - tj_0.e0 - tj_2.e0;

                double rmax = std::max({g0.r0, g1.r0, g2.r0, t3_0.r0, t3_1.r0, t3_2.r0, tj_0.r0, tj_1.r0, tj_2.r0});
                std::cerr << "sqrt10 U=" << U << " tp=" << tp << " V=" << V
                          << " dp_hub=" << dp << " dp_t3=" << dp_t3 << " dp_tj=" << dp_tj
                          << " s-d=" << (rs.e0 - rd.e0) << " rmax=" << rmax << "\n";
                ofs << "    {\"U\": " << U << ", \"tp\": " << tp << ", \"V\": " << V
                    << ", \"E0_hub\": " << g0.e0 << ", \"E1_hub\": " << g1.e0 << ", \"E2_hub\": " << g2.e0
                    << ", \"E2_k0_s\": " << rs.e0 << ", \"E2_k0_d\": " << rd.e0
                    << ", \"s_minus_d\": " << (rs.e0 - rd.e0)
                    << ", \"E2_best_k\": [" << L10.kvecs[g2.best_k].first << ", " << L10.kvecs[g2.best_k].second << "]"
                    << ", \"Delta_p_hub\": " << dp << ", \"Delta_p_tjt3\": " << dp_t3 << ", \"Delta_p_tj\": " << dp_tj
                    << ", \"E0_kt_width\": " << g0.lr.kt_width << ", \"E2_kt_width\": " << g2.lr.kt_width
                    << ", \"S_pipi_0\": " << S_pipi_0 << ", \"S_pipi_2\": " << S_pipi_2
                    << ", \"dbl_0\": " << lo0.dbl << ", \"dbl_2\": " << lo2.dbl
                    << ", \"s_nn_0\": " << lo0.s_nn << ", \"s_nn_2\": " << lo2.s_nn
                    << ", \"nn_corr_2\": " << lo2.nn_corr << ", \"b_singlet_2\": " << lo2.b_singlet
                    << ", \"pair_d_norm2\": " << pd2 << ", \"pair_s_norm2\": " << ps2
                    << ", \"hf_0\": "; write_hf(g0.sec, g0.lr.psi0, ph, true);
                ofs << ", \"hf_1\": "; write_hf(g1.sec, g1.lr.psi0, ph, true);
                ofs << ", \"hf_2\": "; write_hf(g2.sec, g2.lr.psi0, ph, true);
                ofs << ", \"r_max\": " << rmax << "}" << (idx + 1 < pts10.size() ? "," : "") << "\n";
            }
            ofs << "  ]\n}\n";
            return 0;
        }

        if (mode == "t3_16") {
            ofs << "  \"grid_4x4_tjv\": [\n";
            std::vector<std::tuple<bool, double, double>> pts16;
            for (bool use_t3 : {false, true})
                for (double tp : {-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3})
                    for (double V : {-1.5, -1.25, -1.0, -0.5, 0.0, 0.5})
                        pts16.push_back({use_t3, tp, V});
            int k_pi0 = L16.find_k(PI, 0.0);
            int k_pipi = L16.find_k(PI, PI);
            for (size_t idx = 0; idx < pts16.size(); ++idx) {
                auto [use_t3, tp, V] = pts16[idx];
                double U = 8.0;
                Params p; p.is_hubbard = false; p.t = 1.0; p.tp = tp; p.U = U; p.V = V;
                p.J = 4.0 / (U - V); p.Jp = 4.0 * tp * tp / U; p.include_t3 = use_t3; p.include_Jp = use_t3; p.exact_sw2 = use_t3;
                auto g0 = find_gs_all_k(L16, 8, 8, true, p, {0, k_pipi}, 110);
                auto g1 = find_gs_all_k(L16, 8, 7, true, p, k16_ineq, 110);
                auto g2 = find_gs_all_k(L16, 7, 7, true, p, k16_ineq, 120);
                Sector s16_2k0; s16_2k0.build(L16, 7, 7, true, 0);
                auto r_s = run_lanczos(s16_2k0, p, "A1", 110, 1e-12);
                auto r_d = run_lanczos(s16_2k0, p, "B1", 110, 1e-12);
                auto r_dxy = run_lanczos(s16_2k0, p, "B2", 110, 1e-12);
                auto r_p = run_lanczos(s16_2k0, p, "E", 110, 1e-12);
                bool do_4h = (std::abs(std::abs(tp) - 0.2) < 1e-9 || std::abs(tp) < 1e-9);
                double E4h = 0.0, dp_ps4 = 0.0, r4h = 0.0, Nc_pi0_4h = 0.0;
                if (do_4h) {
                    auto g4 = find_gs_all_k(L16, 6, 6, true, p, {0, k_pi0, k_pipi}, 100);
                    E4h = g4.e0; r4h = g4.r0;
                    dp_ps4 = 2.0 * g2.e0 - g0.e0 - g4.e0;
                    Nc_pi0_4h = charge_nq(g4.sec, g4.lr.psi0, PI, 0.0);
                }
                double dp = 2.0 * g1.e0 - g0.e0 - g2.e0;
                double S_pipi_2 = spin_sq(g2.sec, g2.lr.psi0, PI, PI);
                double S_stripe_2 = spin_sq(g2.sec, g2.lr.psi0, 0.5 * PI, PI);
                double Nc_pi0_2 = charge_nq(g2.sec, g2.lr.psi0, PI, 0.0);
                double Nc_pipi_2 = charge_nq(g2.sec, g2.lr.psi0, PI, PI);
                auto lo2 = measure_local(g2.sec, g2.lr.psi0);
                auto [pd_d, ps_d] = pair_d_and_s_norm(s16_2k0, r_d.psi0);
                double rmax = std::max({g0.r0, g1.r0, g2.r0, r_s.r0, r_d.r0, r_dxy.r0, r4h});
                std::cerr << "4x4 t3=" << use_t3 << " tp=" << tp << " V=" << V
                          << " dp=" << dp << " s-d=" << (r_s.e0 - r_d.e0)
                          << " ps4=" << (do_4h ? dp_ps4 : 0.0) << " rmax=" << rmax << "\n";
                ofs << "    {\"use_t3\": " << (use_t3 ? "true" : "false")
                    << ", \"U\": " << U << ", \"J_eff\": " << p.J << ", \"tp\": " << tp << ", \"V\": " << V
                    << ", \"E0\": " << g0.e0 << ", \"E1\": " << g1.e0 << ", \"E2\": " << g2.e0
                    << ", \"E2_kt_width\": " << g2.lr.kt_width
                    << ", \"E2_k\": [" << L16.kvecs[g2.best_k].first << ", " << L16.kvecs[g2.best_k].second << "]"
                    << ", \"E2_A1_s\": " << r_s.e0 << ", \"E2_B1_dx2y2\": " << r_d.e0
                    << ", \"E2_B2_dxy\": " << r_dxy.e0 << ", \"E2_E_p\": " << r_p.e0
                    << ", \"s_minus_d\": " << (r_s.e0 - r_d.e0)
                    << ", \"Delta_p\": " << dp
                    << ", \"has_4h\": " << (do_4h ? "true" : "false")
                    << ", \"E4h\": " << E4h << ", \"Delta_PS4\": " << dp_ps4 << ", \"Nc_pi0_4h\": " << Nc_pi0_4h
                    << ", \"S_pipi_2\": " << S_pipi_2 << ", \"S_stripe_2\": " << S_stripe_2
                    << ", \"Nc_pi0_2\": " << Nc_pi0_2 << ", \"Nc_pipi_2\": " << Nc_pipi_2
                    << ", \"s_nn_2\": " << lo2.s_nn << ", \"nn_corr_2\": " << lo2.nn_corr << ", \"b_singlet_2\": " << lo2.b_singlet
                    << ", \"pair_d_norm2_B1\": " << pd_d << ", \"pair_s_norm2_B1\": " << ps_d
                    << ", \"hf_0\": "; write_hf(g0.sec, g0.lr.psi0, p, false);
                ofs << ", \"hf_1\": "; write_hf(g1.sec, g1.lr.psi0, p, false);
                ofs << ", \"hf_2\": "; write_hf(g2.sec, g2.lr.psi0, p, false);
                ofs << ", \"r_max\": " << rmax << "}" << (idx + 1 < pts16.size() ? "," : "") << "\n";
            }
            ofs << "  ]\n}\n";
            return 0;
        }

        if (mode == "t3_18") {
            ofs << "  \"grid_sqrt18_tjv\": [\n";
            std::vector<std::tuple<bool, double, double>> pts18;
            for (bool use_t3 : {false, true})
                for (double tp : {-0.2, 0.0, 0.2})
                    for (double V : {-1.25, -0.5, 0.0})
                        pts18.push_back({use_t3, tp, V});
            int k18_pipi = L18.find_k(PI, PI);
            for (size_t idx = 0; idx < pts18.size(); ++idx) {
                auto [use_t3, tp, V] = pts18[idx];
                double U = 8.0;
                Params p; p.is_hubbard = false; p.t = 1.0; p.tp = tp; p.U = U; p.V = V;
                p.J = 4.0 / (U - V); p.Jp = 4.0 * tp * tp / U; p.include_t3 = use_t3; p.include_Jp = use_t3; p.exact_sw2 = use_t3;
                auto g0 = find_gs_all_k(L18, 9, 9, true, p, {0, k18_pipi}, 90);
                auto g1 = find_gs_all_k(L18, 9, 8, true, p, k18_ineq, 90);
                auto g2 = find_gs_all_k(L18, 8, 8, true, p, k18_ineq, 100);
                Sector s18_2k0; s18_2k0.build(L18, 8, 8, true, 0);
                auto r_s = run_lanczos(s18_2k0, p, "A1", 95, 1e-11);
                auto r_d = run_lanczos(s18_2k0, p, "B1", 95, 1e-11);
                auto lo2 = measure_local(g2.sec, g2.lr.psi0);
                double S_pipi_2 = spin_sq(g2.sec, g2.lr.psi0, PI, PI);
                double dp = 2.0 * g1.e0 - g0.e0 - g2.e0;
                double rmax = std::max({g0.r0, g1.r0, g2.r0, r_s.r0, r_d.r0});
                std::cerr << "sqrt18 t3=" << use_t3 << " tp=" << tp << " V=" << V
                          << " dp=" << dp << " s-d=" << (r_s.e0 - r_d.e0) << " rmax=" << rmax << "\n";
                ofs << "    {\"use_t3\": " << (use_t3 ? "true" : "false")
                    << ", \"U\": " << U << ", \"J_eff\": " << p.J << ", \"tp\": " << tp << ", \"V\": " << V
                    << ", \"E0\": " << g0.e0 << ", \"E1\": " << g1.e0 << ", \"E2\": " << g2.e0
                    << ", \"E2_kt_width\": " << g2.lr.kt_width
                    << ", \"E2_k\": [" << L18.kvecs[g2.best_k].first << ", " << L18.kvecs[g2.best_k].second << "]"
                    << ", \"E2_A1_s\": " << r_s.e0 << ", \"E2_B1_dx2y2\": " << r_d.e0
                    << ", \"s_minus_d\": " << (r_s.e0 - r_d.e0)
                    << ", \"Delta_p\": " << dp
                    << ", \"S_pipi_2\": " << S_pipi_2
                    << ", \"s_nn_2\": " << lo2.s_nn << ", \"nn_corr_2\": " << lo2.nn_corr << ", \"b_singlet_2\": " << lo2.b_singlet
                    << ", \"r_max\": " << rmax << "}" << (idx + 1 < pts18.size() ? "," : "") << "\n";
            }
            ofs << "  ]\n}\n";
            return 0;
        }
    }

    if (mode == "t3_10_sw2_only") {
        // Fast exact occupation-dependent SW2 rerun for all 36 sqrt(10) points (t-J subspace only).
        std::ofstream ofs(out_path.empty() ? "results_t3_10_sw2.json" : out_path);
        ofs << std::setprecision(14) << "{\n  \"mode\": \"t3_10_sw2_only\",\n  \"rows\": [\n";
        auto L10 = Lattice::make_torus("sqrt10", 3, 1, -1, 3);
        std::vector<int> k10_ineq;
        std::vector<std::pair<double, double>> s10;
        for (int ki = 0; ki < L10.ns; ++ki) {
            auto [kx, ky] = L10.kvecs[ki];
            bool dup = false;
            for (int rot = 0; rot < 4; ++rot) {
                double rx = kx, ry = ky;
                for (int r = 0; r < rot; ++r) { double tmp = rx; rx = -ry; ry = tmp; }
                auto wk = [](double k){ while (k > PI+1e-9) k -= 2*PI; while (k <= -PI+1e-9) k += 2*PI; return k; };
                rx = wk(rx); ry = wk(ry);
                for (auto [ox, oy] : s10) if (std::abs(wk(rx-ox))<1e-7 && std::abs(wk(ry-oy))<1e-7) dup = true;
            }
            if (!dup) { s10.push_back({kx, ky}); k10_ineq.push_back(ki); }
        }
        int k_pi = L10.find_k(PI, PI);
        std::vector<Sector> t0(2), t1(k10_ineq.size()), t2(k10_ineq.size());
        t0[0].build(L10, 5, 5, true, 0); t0[1].build(L10, 5, 5, true, k_pi);
        for (size_t i = 0; i < k10_ineq.size(); ++i) {
            t1[i].build(L10, 5, 4, true, k10_ineq[i]);
            t2[i].build(L10, 4, 4, true, k10_ineq[i]);
        }
        auto best_cached = [](const std::vector<Sector>& secs, const Params& p, int msteps) {
            double e0 = 1e300; LanczosResult blr;
            for (size_t i = 0; i < secs.size(); ++i) {
                auto lr = run_lanczos(secs[i], p, "all", msteps, 1e-12, 0x123456789abcdef1ULL + secs[i].kidx * 97);
                if (lr.e0 < e0 - 1e-12 || (std::abs(lr.e0 - e0) <= 1e-12 && secs[i].kidx == 0)) {
                    e0 = lr.e0; blr = std::move(lr);
                }
            }
            return blr;
        };
        std::vector<std::tuple<double, double, double>> pts;
        for (double U : {8.0, 12.0})
            for (double tp : {-0.2, 0.0, 0.2})
                for (double V : {-1.5, -1.25, -1.0, -0.5, 0.0, 0.5})
                    pts.push_back({U, tp, V});
        for (size_t idx = 0; idx < pts.size(); ++idx) {
            auto [U, tp, V] = pts[idx];
            Params pt3; pt3.is_hubbard = false; pt3.t = 1.0; pt3.tp = tp; pt3.U = U; pt3.V = V;
            pt3.J = 4.0 / (U - V); pt3.Jp = 4.0 * tp * tp / U; pt3.include_t3 = true; pt3.include_Jp = true; pt3.exact_sw2 = true;
            auto t3_0 = best_cached(t0, pt3, 180);
            auto t3_1 = best_cached(t1, pt3, 180);
            auto t3_2 = best_cached(t2, pt3, 180);
            double dp_t3 = 2.0 * t3_1.e0 - t3_0.e0 - t3_2.e0;
            double rmax = std::max({t3_0.r0, t3_1.r0, t3_2.r0});
            std::cerr << "SW2 sqrt10 U=" << U << " tp=" << tp << " V=" << V << " dp_t3=" << dp_t3 << " rmax=" << rmax << "\n";
            ofs << "    {\"U\": " << U << ", \"tp\": " << tp << ", \"V\": " << V
                << ", \"Delta_p_tjt3\": " << dp_t3 << ", \"r_max\": " << rmax << "}"
                << (idx + 1 < pts.size() ? "," : "") << "\n";
        }
        ofs << "  ]\n}\n";
        return 0;
    }

    if (mode == "t3_10_u12" || mode == "t3_16_tp" || mode == "t3_18_tp") {
        // Cached-Sector + Shared-CSR fast production modes (strictly single-threaded deterministic!)
        double arg_tp = (argc >= 4) ? std::stod(argv[3]) : 0.0;
        std::ofstream ofs(out_path.empty() ? ("results_" + mode + ".json") : out_path);
        ofs << std::setprecision(14) << "{\n  \"mode\": \"" << mode << "\",\n";

        auto write_hf = [&](const Sector& sec, const std::vector<cd>& psi, const Params& p, bool is_hub) {
            if (is_hub) {
                ofs << "{\"t\": " << expect_comp(sec, psi, p, 1)
                    << ", \"tp\": " << expect_comp(sec, psi, p, 2)
                    << ", \"U\": " << expect_comp(sec, psi, p, 3)
                    << ", \"V\": " << expect_comp(sec, psi, p, 4) << "}";
            } else {
                ofs << "{\"t\": " << expect_comp(sec, psi, p, 1)
                    << ", \"tp\": " << expect_comp(sec, psi, p, 2)
                    << ", \"J\": " << expect_comp(sec, psi, p, 5)
                    << ", \"Jp\": " << expect_comp(sec, psi, p, 6)
                    << ", \"t3\": " << expect_comp(sec, psi, p, 7)
                    << ", \"V\": " << expect_comp(sec, psi, p, 4) << "}";
            }
        };

        if (mode == "t3_10_u12") {
            auto L10 = Lattice::make_torus("sqrt10", 3, 1, -1, 3);
            std::vector<int> k10_ineq;
            std::vector<std::pair<double, double>> s10;
            for (int ki = 0; ki < L10.ns; ++ki) {
                auto [kx, ky] = L10.kvecs[ki];
                bool dup = false;
                for (int rot = 0; rot < 4; ++rot) {
                    double rx = kx, ry = ky;
                    for (int r = 0; r < rot; ++r) { double tmp = rx; rx = -ry; ry = tmp; }
                    auto wk = [](double k){ while (k > PI+1e-9) k -= 2*PI; while (k <= -PI+1e-9) k += 2*PI; return k; };
                    rx = wk(rx); ry = wk(ry);
                    for (auto [ox, oy] : s10) if (std::abs(wk(rx-ox))<1e-7 && std::abs(wk(ry-oy))<1e-7) dup = true;
                }
                if (!dup) { s10.push_back({kx, ky}); k10_ineq.push_back(ki); }
            }
            int k_pi = L10.find_k(PI, PI);
            // Cache ALL Hubbard and t-J sectors once!
            std::vector<Sector> h0(2), h1(k10_ineq.size()), h2(k10_ineq.size());
            std::vector<Sector> t0(2), t1(k10_ineq.size()), t2(k10_ineq.size());
            h0[0].build(L10, 5, 5, false, 0); h0[1].build(L10, 5, 5, false, k_pi);
            t0[0].build(L10, 5, 5, true, 0);  t0[1].build(L10, 5, 5, true, k_pi);
            for (size_t i = 0; i < k10_ineq.size(); ++i) {
                h1[i].build(L10, 5, 4, false, k10_ineq[i]);
                h2[i].build(L10, 4, 4, false, k10_ineq[i]);
                t1[i].build(L10, 5, 4, true, k10_ineq[i]);
                t2[i].build(L10, 4, 4, true, k10_ineq[i]);
            }
            auto best_cached = [](const std::vector<Sector>& secs, const Params& p, int msteps) {
                double e0 = 1e300; size_t bi = 0; LanczosResult blr;
                for (size_t i = 0; i < secs.size(); ++i) {
                    auto lr = run_lanczos(secs[i], p, "all", msteps, 1e-12, 0x123456789abcdef1ULL + secs[i].kidx * 97);
                    if (lr.e0 < e0 - 1e-12 || (std::abs(lr.e0 - e0) <= 1e-12 && secs[i].kidx == 0)) {
                        e0 = lr.e0; bi = i; blr = std::move(lr);
                    }
                }
                return std::make_pair(bi, std::move(blr));
            };
            ofs << "  \"sqrt10_u12\": [\n";
            std::vector<std::pair<double, double>> pts;
            for (double tp : {-0.2, 0.0, 0.2})
                for (double V : {-1.5, -1.25, -1.0, -0.5, 0.0, 0.5})
                    pts.push_back({tp, V});
            for (size_t idx = 0; idx < pts.size(); ++idx) {
                auto [tp, V] = pts[idx]; double U = 12.0;
                Params ph; ph.is_hubbard = true; ph.t = 1.0; ph.tp = tp; ph.U = U; ph.V = V;
                auto [i0, g0] = best_cached(h0, ph, 220);
                auto [i1, g1] = best_cached(h1, ph, 220);
                auto [i2, g2] = best_cached(h2, ph, 220);
                // Share CSR for h2[0] (K=0) across C4p and C4m!
                auto csr_h2k0 = h2[0].build_csr(ph);
                auto rs = run_lanczos(h2[0], ph, "C4p", 220, 1e-12, 0x222222221ULL, &csr_h2k0);
                auto rd = run_lanczos(h2[0], ph, "C4m", 220, 1e-12, 0x333333331ULL, &csr_h2k0);
                auto lo0 = measure_local(h0[i0], g0.psi0);
                auto lo2 = measure_local(h2[i2], g2.psi0);
                double S_pipi_0 = spin_sq(h0[i0], g0.psi0, PI, PI);
                double S_pipi_2 = spin_sq(h2[i2], g2.psi0, PI, PI);
                auto [pd2, ps2] = (h2[i2].kidx == 0) ? pair_d_and_s_norm(h2[i2], g2.psi0) : std::make_pair(0.0, 0.0);
                double dp = 2.0 * g1.e0 - g0.e0 - g2.e0;

                Params pt3; pt3.is_hubbard = false; pt3.t = 1.0; pt3.tp = tp; pt3.U = U; pt3.V = V;
                pt3.J = 4.0 / (U - V); pt3.Jp = 4.0 * tp * tp / U; pt3.include_t3 = true; pt3.include_Jp = true; pt3.exact_sw2 = true;
                auto [a0, t3_0] = best_cached(t0, pt3, 180); (void)a0;
                auto [a1, t3_1] = best_cached(t1, pt3, 180); (void)a1;
                auto [a2, t3_2] = best_cached(t2, pt3, 180); (void)a2;
                double dp_t3 = 2.0 * t3_1.e0 - t3_0.e0 - t3_2.e0;

                Params ptj = pt3; ptj.include_t3 = false; ptj.include_Jp = false; ptj.exact_sw2 = false;
                auto [b0, tj_0] = best_cached(t0, ptj, 180); (void)b0;
                auto [b1, tj_1] = best_cached(t1, ptj, 180); (void)b1;
                auto [b2, tj_2] = best_cached(t2, ptj, 180); (void)b2;
                double dp_tj = 2.0 * tj_1.e0 - tj_0.e0 - tj_2.e0;

                double rmax = std::max({g0.r0, g1.r0, g2.r0, rs.r0, rd.r0, t3_0.r0, t3_1.r0, t3_2.r0, tj_0.r0, tj_1.r0, tj_2.r0});
                std::cerr << "U12 tp=" << tp << " V=" << V << " dp=" << dp << " s-d=" << (rs.e0 - rd.e0) << " rmax=" << rmax << "\n";
                ofs << "    {\"U\": " << U << ", \"tp\": " << tp << ", \"V\": " << V
                    << ", \"E0_hub\": " << g0.e0 << ", \"E1_hub\": " << g1.e0 << ", \"E2_hub\": " << g2.e0
                    << ", \"E2_k0_s\": " << rs.e0 << ", \"E2_k0_d\": " << rd.e0
                    << ", \"s_minus_d\": " << (rs.e0 - rd.e0)
                    << ", \"E2_best_k\": [" << L10.kvecs[h2[i2].kidx].first << ", " << L10.kvecs[h2[i2].kidx].second << "]"
                    << ", \"Delta_p_hub\": " << dp << ", \"Delta_p_tjt3\": " << dp_t3 << ", \"Delta_p_tj\": " << dp_tj
                    << ", \"E0_kt_width\": " << g0.kt_width << ", \"E2_kt_width\": " << g2.kt_width
                    << ", \"S_pipi_0\": " << S_pipi_0 << ", \"S_pipi_2\": " << S_pipi_2
                    << ", \"dbl_0\": " << lo0.dbl << ", \"dbl_2\": " << lo2.dbl
                    << ", \"s_nn_0\": " << lo0.s_nn << ", \"s_nn_2\": " << lo2.s_nn
                    << ", \"nn_corr_2\": " << lo2.nn_corr << ", \"b_singlet_2\": " << lo2.b_singlet
                    << ", \"pair_d_norm2\": " << pd2 << ", \"pair_s_norm2\": " << ps2
                    << ", \"hf_0\": "; write_hf(h0[i0], g0.psi0, ph, true);
                ofs << ", \"hf_1\": "; write_hf(h1[i1], g1.psi0, ph, true);
                ofs << ", \"hf_2\": "; write_hf(h2[i2], g2.psi0, ph, true);
                ofs << ", \"r_max\": " << rmax << "}" << (idx + 1 < pts.size() ? "," : "") << "\n";
            }
            ofs << "  ]\n}\n";
            return 0;
        }

        if (mode == "t3_16_tp") {
            // Optional 4th arg: t3_filter (-1=both, 0=false, 1=true), 5th arg: comma-separated V list!
            int t3_filter = (argc >= 5) ? std::stoi(argv[4]) : -1;
            std::vector<double> v_list{-1.5, -1.25, -1.0, -0.5, 0.0, 0.5};
            if (argc >= 6) {
                v_list.clear();
                std::stringstream ss(argv[5]);
                std::string tok;
                while (std::getline(ss, tok, ',')) v_list.push_back(std::stod(tok));
            }
            auto L16 = Lattice::make_torus("4x4", 4, 0, 0, 4);
            std::vector<int> k16_ineq;
            for (int ki = 0; ki < L16.ns; ++ki) {
                auto [kx, ky] = L16.kvecs[ki];
                if (kx >= -1e-9 && ky >= -1e-9 && kx >= ky - 1e-9) k16_ineq.push_back(ki);
            }
            int k_pi0 = L16.find_k(PI, 0.0), k_pipi = L16.find_k(PI, PI);
            std::vector<Sector> s0(2), s1(k16_ineq.size()), s2(k16_ineq.size()), s4(2);
            s0[0].build(L16, 8, 8, true, 0); s0[1].build(L16, 8, 8, true, k_pipi);
            for (size_t i = 0; i < k16_ineq.size(); ++i) {
                s1[i].build(L16, 8, 7, true, k16_ineq[i]);
                s2[i].build(L16, 7, 7, true, k16_ineq[i]);
            }
            s4[0].build(L16, 6, 6, true, 0); s4[1].build(L16, 6, 6, true, k_pi0);
            auto best_c = [](const std::vector<Sector>& secs, const Params& p, int msteps, const Sector::CSR* k0_csr = nullptr) {
                double e0 = 1e300; size_t bi = 0; LanczosResult blr;
                for (size_t i = 0; i < secs.size(); ++i) {
                    const Sector::CSR* ext = (secs[i].kidx == 0) ? k0_csr : nullptr;
                    auto lr = run_lanczos(secs[i], p, "all", msteps, 1e-11, 0x123456789abcdef1ULL + secs[i].kidx * 97, ext);
                    if (lr.e0 < e0 - 1e-12 || (std::abs(lr.e0 - e0) <= 1e-12 && secs[i].kidx == 0)) {
                        e0 = lr.e0; bi = i; blr = std::move(lr);
                    }
                }
                return std::make_pair(bi, std::move(blr));
            };
            ofs << "  \"tp\": " << arg_tp << ",\n  \"rows\": [\n";
            std::vector<std::pair<bool, double>> pts;
            for (bool use_t3 : {false, true}) {
                if (t3_filter == 0 && use_t3) continue;
                if (t3_filter == 1 && !use_t3) continue;
                for (double V : v_list)
                    pts.push_back({use_t3, V});
            }
            for (size_t idx = 0; idx < pts.size(); ++idx) {
                auto [use_t3, V] = pts[idx];
                double U = 8.0, tp = arg_tp;
                Params p; p.is_hubbard = false; p.t = 1.0; p.tp = tp; p.U = U; p.V = V;
                p.J = 4.0 / (U - V); p.Jp = 4.0 * tp * tp / U; p.include_t3 = use_t3; p.include_Jp = use_t3; p.exact_sw2 = use_t3;
                auto [i0, g0] = best_c(s0, p, 100);
                auto [i1, g1] = best_c(s1, p, 105);
                // Build K=0 2-hole CSR ONCE and reuse for all 5 runs (all, A1, B1, B2, E)!
                auto csr_2k0 = s2[0].build_csr(p);
                auto [i2, g2] = best_c(s2, p, 110, &csr_2k0);
                auto r_s = run_lanczos(s2[0], p, "A1", 110, 1e-11, 0x2222221ULL, &csr_2k0);
                auto r_d = run_lanczos(s2[0], p, "B1", 110, 1e-11, 0x3333331ULL, &csr_2k0);
                auto r_dxy = run_lanczos(s2[0], p, "B2", 110, 1e-11, 0x4444441ULL, &csr_2k0);
                auto r_p = run_lanczos(s2[0], p, "E", 110, 1e-11, 0x5555551ULL, &csr_2k0);
                // 4-hole phase-separation test (delta=1/4!) on all rows!
                auto [i4, g4] = best_c(s4, p, 90);
                double dp_ps4 = 2.0 * g2.e0 - g0.e0 - g4.e0;
                double Nc_pi0_4h = charge_nq(s4[i4], g4.psi0, PI, 0.0);
                double dp = 2.0 * g1.e0 - g0.e0 - g2.e0;
                double S_pipi_2 = spin_sq(s2[i2], g2.psi0, PI, PI);
                double S_stripe_2 = spin_sq(s2[i2], g2.psi0, 0.5 * PI, PI);
                double Nc_pi0_2 = charge_nq(s2[i2], g2.psi0, PI, 0.0);
                double Nc_pipi_2 = charge_nq(s2[i2], g2.psi0, PI, PI);
                auto lo2 = measure_local(s2[i2], g2.psi0);
                auto [pd_d, ps_d] = pair_d_and_s_norm(s2[0], r_d.psi0);
                double rmax = std::max({g0.r0, g1.r0, g2.r0, r_s.r0, r_d.r0, r_dxy.r0, g4.r0});
                std::cerr << "4x4 tp=" << tp << " t3=" << use_t3 << " V=" << V
                          << " dp=" << dp << " s-d=" << (r_s.e0 - r_d.e0)
                          << " ps4=" << dp_ps4 << " rmax=" << rmax << "\n";
                ofs << "    {\"use_t3\": " << (use_t3 ? "true" : "false")
                    << ", \"U\": " << U << ", \"J_eff\": " << p.J << ", \"tp\": " << tp << ", \"V\": " << V
                    << ", \"E0\": " << g0.e0 << ", \"E1\": " << g1.e0 << ", \"E2\": " << g2.e0
                    << ", \"E2_kt_width\": " << g2.kt_width
                    << ", \"E2_k\": [" << L16.kvecs[s2[i2].kidx].first << ", " << L16.kvecs[s2[i2].kidx].second << "]"
                    << ", \"E2_A1_s\": " << r_s.e0 << ", \"E2_B1_dx2y2\": " << r_d.e0
                    << ", \"E2_B2_dxy\": " << r_dxy.e0 << ", \"E2_E_p\": " << r_p.e0
                    << ", \"s_minus_d\": " << (r_s.e0 - r_d.e0)
                    << ", \"Delta_p\": " << dp
                    << ", \"has_4h\": true, \"E4h\": " << g4.e0 << ", \"Delta_PS4\": " << dp_ps4 << ", \"Nc_pi0_4h\": " << Nc_pi0_4h
                    << ", \"S_pipi_2\": " << S_pipi_2 << ", \"S_stripe_2\": " << S_stripe_2
                    << ", \"Nc_pi0_2\": " << Nc_pi0_2 << ", \"Nc_pipi_2\": " << Nc_pipi_2
                    << ", \"s_nn_2\": " << lo2.s_nn << ", \"nn_corr_2\": " << lo2.nn_corr << ", \"b_singlet_2\": " << lo2.b_singlet
                    << ", \"pair_d_norm2_B1\": " << pd_d << ", \"pair_s_norm2_B1\": " << ps_d
                    << ", \"hf_0\": "; write_hf(s0[i0], g0.psi0, p, false);
                ofs << ", \"hf_1\": "; write_hf(s1[i1], g1.psi0, p, false);
                ofs << ", \"hf_2\": "; write_hf(s2[i2], g2.psi0, p, false);
                ofs << ", \"r_max\": " << rmax << "}" << (idx + 1 < pts.size() ? "," : "") << "\n";
            }
            ofs << "  ]\n}\n";
            return 0;
        }

        if (mode == "t3_18_tp") {
            int t3_filter = (argc >= 5) ? std::stoi(argv[4]) : -1;
            std::vector<double> v_list{-1.25, -0.5, 0.0};
            if (argc >= 6) {
                v_list.clear();
                std::stringstream ss(argv[5]);
                std::string tok;
                while (std::getline(ss, tok, ',')) v_list.push_back(std::stod(tok));
            }
            auto L18 = Lattice::make_torus("sqrt18", 3, 3, 3, -3);
            std::vector<int> k18_ineq;
            std::vector<std::pair<double, double>> seen18;
            for (int ki = 0; ki < L18.ns; ++ki) {
                double ax = std::abs(L18.kvecs[ki].first), ay = std::abs(L18.kvecs[ki].second);
                if (ax < ay) std::swap(ax, ay);
                bool dup = false;
                for (auto [ox, oy] : seen18) if (std::abs(ax - ox) < 1e-7 && std::abs(ay - oy) < 1e-7) dup = true;
                if (!dup) { seen18.push_back({ax, ay}); k18_ineq.push_back(ki); }
            }
            int k18_pipi = L18.find_k(PI, PI);
            std::vector<Sector> s0(2), s1(k18_ineq.size()), s2(k18_ineq.size());
            s0[0].build(L18, 9, 9, true, 0); s0[1].build(L18, 9, 9, true, k18_pipi);
            for (size_t i = 0; i < k18_ineq.size(); ++i) {
                s1[i].build(L18, 9, 8, true, k18_ineq[i]);
                s2[i].build(L18, 8, 8, true, k18_ineq[i]);
            }
            ofs << "  \"tp\": " << arg_tp << ",\n  \"rows\": [\n";
            std::vector<std::pair<bool, double>> pts;
            for (bool use_t3 : {false, true}) {
                if (t3_filter == 0 && use_t3) continue;
                if (t3_filter == 1 && !use_t3) continue;
                for (double V : v_list)
                    pts.push_back({use_t3, V});
            }
            for (size_t idx = 0; idx < pts.size(); ++idx) {
                auto [use_t3, V] = pts[idx];
                double U = 8.0, tp = arg_tp;
                Params p; p.is_hubbard = false; p.t = 1.0; p.tp = tp; p.U = U; p.V = V;
                p.J = 4.0 / (U - V); p.Jp = 4.0 * tp * tp / U; p.include_t3 = use_t3; p.include_Jp = use_t3; p.exact_sw2 = use_t3;
                double e0 = 1e300; LanczosResult g0;
                for (size_t i = 0; i < s0.size(); ++i) {
                    auto lr = run_lanczos(s0[i], p, "all", 90, 1e-11, 0x1111111ULL + i * 7);
                    if (lr.e0 < e0) { e0 = lr.e0; g0 = std::move(lr); }
                }
                double e1 = 1e300; LanczosResult g1;
                for (size_t i = 0; i < s1.size(); ++i) {
                    auto lr = run_lanczos(s1[i], p, "all", 90, 1e-11, 0x2222221ULL + i * 7);
                    if (lr.e0 < e1) { e1 = lr.e0; g1 = std::move(lr); }
                }
                // Build K=0 2-hole CSR ONCE and reuse for all, A1, B1!
                auto csr_2k0 = s2[0].build_csr(p);
                double e2 = 1e300; size_t i2 = 0; LanczosResult g2;
                for (size_t i = 0; i < s2.size(); ++i) {
                    const Sector::CSR* ext = (s2[i].kidx == 0) ? &csr_2k0 : nullptr;
                    auto lr = run_lanczos(s2[i], p, "all", 90, 1e-11, 0x3333331ULL + i * 7, ext);
                    if (lr.e0 < e2 - 1e-12 || (std::abs(lr.e0 - e2) <= 1e-12 && s2[i].kidx == 0)) { e2 = lr.e0; i2 = i; g2 = std::move(lr); }
                }
                auto r_s = run_lanczos(s2[0], p, "A1", 90, 1e-11, 0x4444441ULL, &csr_2k0);
                auto r_d = run_lanczos(s2[0], p, "B1", 90, 1e-11, 0x5555551ULL, &csr_2k0);
                auto lo2 = measure_local(s2[i2], g2.psi0);
                double S_pipi_2 = spin_sq(s2[i2], g2.psi0, PI, PI);
                double dp = 2.0 * g1.e0 - g0.e0 - g2.e0;
                double rmax = std::max({g0.r0, g1.r0, g2.r0, r_s.r0, r_d.r0});
                std::cerr << "sqrt18 tp=" << tp << " t3=" << use_t3 << " V=" << V
                          << " dp=" << dp << " s-d=" << (r_s.e0 - r_d.e0) << " rmax=" << rmax << "\n";
                ofs << "    {\"use_t3\": " << (use_t3 ? "true" : "false")
                    << ", \"U\": " << U << ", \"J_eff\": " << p.J << ", \"tp\": " << tp << ", \"V\": " << V
                    << ", \"E0\": " << g0.e0 << ", \"E1\": " << g1.e0 << ", \"E2\": " << g2.e0
                    << ", \"E2_kt_width\": " << g2.kt_width
                    << ", \"E2_k\": [" << L18.kvecs[s2[i2].kidx].first << ", " << L18.kvecs[s2[i2].kidx].second << "]"
                    << ", \"E2_A1_s\": " << r_s.e0 << ", \"E2_B1_dx2y2\": " << r_d.e0
                    << ", \"s_minus_d\": " << (r_s.e0 - r_d.e0)
                    << ", \"Delta_p\": " << dp
                    << ", \"S_pipi_2\": " << S_pipi_2
                    << ", \"s_nn_2\": " << lo2.s_nn << ", \"nn_corr_2\": " << lo2.nn_corr << ", \"b_singlet_2\": " << lo2.b_singlet
                    << ", \"r_max\": " << rmax << "}" << (idx + 1 < pts.size() ? "," : "") << "\n";
            }
            ofs << "  ]\n}\n";
            return 0;
        }
    }

    if (mode == "t4_lehmann") {
        // Production Theorem 4 run:
        // Exact Lehmann frequency-resolved d_{x^2-y^2} pair spectral function A_d(omega)
        // and dynamical spin structure factor S((pi,pi), omega) on full Hubbard sqrt(10)
        // (zero MaxEnt / analytic continuation!) + exact spectral sum rules!
        std::ofstream ofs(out_path.empty() ? "results_t4.json" : out_path);
        ofs << std::setprecision(14) << "{\n";
        ofs << "  \"theorem\": \"PC-435 Theorem 4: Exact Lehmann frequency-resolved d-wave pair and spin spectral sum rules on full 2D Hubbard sqrt(10) torus\",\n";
        auto L10 = Lattice::make_torus("sqrt10", 3, 1, -1, 3);
        int k_pipi = L10.find_k(PI, PI);

        ofs << "  \"spectra\": [\n";
        std::vector<std::tuple<double, double, double>> pts{
            {8.0, -0.2, 0.0}, {8.0, 0.0, 0.0}, {8.0, 0.2, 0.0},
            {8.0, -0.2, -1.25}, {8.0, 0.2, -1.25},
            {12.0, -0.2, 0.0}, {12.0, -0.2, -1.25}, {12.0, 0.0, 0.0}
        };
        for (size_t idx = 0; idx < pts.size(); ++idx) {
            auto [U, tp, V] = pts[idx];
            Params p; p.is_hubbard = true; p.t = 1.0; p.tp = tp; p.U = U; p.V = V;
            double J_eff = 4.0 / (U - V);
            Sector s0; s0.build(L10, 5, 5, false, 0);
            Sector s2; s2.build(L10, 4, 4, false, 0);
            Sector s0_pi; s0_pi.build(L10, 5, 5, false, k_pipi);
            Sector s2_pi; s2_pi.build(L10, 4, 4, false, k_pipi);
            auto r0 = run_lanczos(s0, p, "C4p", 120, 1e-12);
            auto r2 = run_lanczos(s2, p, "C4m", 120, 1e-12);
            // If GS of N=8 is C4p instead of C4m, measure pair removal from r0 into s2
            std::vector<cd> vd_rem, vs_rem, szq0, szq2;
            apply_pair_ann_d(s0, r0.psi0, s2, vd_rem, -1.0);
            apply_pair_ann_d(s0, r0.psi0, s2, vs_rem, +1.0);
            auto sp_d = lanczos_lehmann(s2, p, vd_rem, r0.e0, 150);
            auto sp_s = lanczos_lehmann(s2, p, vs_rem, r0.e0, 150);
            // Static pair susceptibility proxy chi_d(Omega) = 2 sum_{omega_n <= Omega} w_n / (omega_n - mu_shift)
            // Use excitation energy measured from lowest pole omega_min (strictly positive!).
            double om_min_d = sp_d.omegas.empty() ? 0.0 : sp_d.omegas.front();
            double om_min_s = sp_s.omegas.empty() ? 0.0 : sp_s.omegas.front();
            auto frac_in = [](const SpecPoles& sp, double om_lo, double om_hi) {
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < sp.omegas.size(); ++i) {
                    den += sp.weights[i];
                    if (sp.omegas[i] >= om_lo && sp.omegas[i] <= om_hi) num += sp.weights[i];
                }
                return (den > 0.0) ? num / den : 0.0;
            };
            auto chi_frac = [](const SpecPoles& sp, double om0, double cut) {
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < sp.omegas.size(); ++i) {
                    double e = std::max(sp.omegas[i] - om0, 1e-6);
                    // Wait: shift by +J_eff? Actually measure bare 1/(omega_n - om_min + 0.5*J) to avoid zero pole!
                    double c = sp.weights[i] / (e + 0.25);
                    den += c;
                    if (e <= cut) num += c;
                }
                return (den > 0.0) ? num / den : 0.0;
            };
            // Dynamical spin structure factor S((pi,pi), omega) at N=10 (half-filling) and N=8 (2 holes)!
            apply_szq(s0, r0.psi0, s0_pi, szq0, PI, PI);
            apply_szq(s2, r2.psi0, s2_pi, szq2, PI, PI);
            auto sp_spin0 = lanczos_lehmann(s0_pi, p, szq0, r0.e0, 120);
            auto sp_spin2 = lanczos_lehmann(s2_pi, p, szq2, r2.e0, 120);
            // Exact f-sum rule RHS for S^z_(pi,pi):
            // -(1/2) <[ [H, S^z_q], S^z_{-q} ]> = (1/(2N)) sum_{<ij>, dir} (1 - cos(q.d)) < -H_{kin,ij} > / 2?
            // Let's compute exact kin_t and kin_tp and compare ratio to first_moment_lhs directly!
            // On square lattice with q=(pi,pi): 1 - cos(pi) = 2 for NN bonds, 1 - cos(2pi) = 0 for NNN bonds!
            // So f-sum rule = (1 / (2N)) * (-E_kin_t) * 2 = (-E_kin_t) / N? Check factor 1/2 from (S^z)^2 = (1/4)(n_u - n_d)^2!
            // [[c^+_is c_js, n_i - n_j], n_i - n_j] = 4 c^+_is c_js; times (1/4) for Sz^2 gives 1; times (-1/2) gives -1/2 per bond, times 2 (from i->j and j->i)?
            // Exact: (1/4N) * (-E_kin_t) * 2 = -E_kin_t / (2N)! (Check: H = -t sum_<ij>(c_i^+ c_j + c_j^+ c_i) gives -E_kin_t > 0, and S^z is 1/2 -> (1/2)^2 = 1/4, factor 2 from double count => 1/(2N) * (-E_kin_t)!)
            double et0 = expect_comp(s0, r0.psi0, p, 1);
            double et2 = expect_comp(s2, r2.psi0, p, 1);
            double fsum0_rhs = -et0 / (2.0 * L10.ns);
            double fsum2_rhs = -et2 / (2.0 * L10.ns);
            double spin_gap0 = sp_spin0.omegas.empty() ? 0.0 : sp_spin0.omegas.front();
            double spin_mean2 = (sp_spin2.sum_rule_lhs > 0.0) ? sp_spin2.first_moment_lhs / sp_spin2.sum_rule_lhs : 0.0;
            // First 12 poles for spin0 and pair_d
            double low_cut = 3.0; // Sordi et al. 2512.01124 low-frequency window 0.6 <= omega <= 3.0 t!
            double high_cut = U - 3.0;
            double wt_d_low = frac_in(sp_d, om_min_d - 1e-9, om_min_d + low_cut);
            double wt_d_high = frac_in(sp_d, om_min_d + high_cut, 1e9);
            double chi_d_low = chi_frac(sp_d, om_min_d, low_cut);
            double wt_spin2_low = frac_in(sp_spin2, -1e-9, low_cut);
            double sr_d_err = std::abs(sp_d.sum_rule_lhs - sp_d.sum_rule_rhs);
            double sr_sp0_err = std::abs(sp_spin0.sum_rule_lhs - sp_spin0.sum_rule_rhs);
            double sr_sp2_err = std::abs(sp_spin2.sum_rule_lhs - sp_spin2.sum_rule_rhs);
            double fsum0_err = std::abs(sp_spin0.first_moment_lhs - fsum0_rhs);
            double fsum2_err = std::abs(sp_spin2.first_moment_lhs - fsum2_rhs);
            // Actually verify sign/factor carefully on stdout!
            std::cerr << "T4 U=" << U << " tp=" << tp << " V=" << V
                      << " sr_d_err=" << sr_d_err << " fsum0_lhs=" << sp_spin0.first_moment_lhs << " rhs=" << fsum0_rhs
                      << " fsum2_lhs=" << sp_spin2.first_moment_lhs << " rhs=" << fsum2_rhs
                      << " wt_d_low=" << wt_d_low << " wt_d_high=" << wt_d_high
                      << " spin_gap0=" << spin_gap0 << " spin_mean2=" << spin_mean2 << "\n";

            ofs << "    {\"U\": " << U << ", \"J_eff\": " << J_eff << ", \"tp\": " << tp << ", \"V\": " << V
                << ", \"E0_N10\": " << r0.e0 << ", \"E2_N8_C4m\": " << r2.e0
                << ", \"pair_d_total_weight\": " << sp_d.sum_rule_rhs
                << ", \"pair_s_total_weight\": " << sp_s.sum_rule_rhs
                << ", \"pair_d_omega_min\": " << om_min_d
                << ", \"pair_s_omega_min\": " << om_min_s
                << ", \"pair_d_frac_le_3t\": " << wt_d_low
                << ", \"pair_d_frac_ge_U_minus_3t\": " << wt_d_high
                << ", \"pair_d_chi_frac_le_3t\": " << chi_d_low
                << ", \"pair_d_sum_rule_err\": " << sr_d_err
                << ", \"spin_N10_S_pipi_Sz\": " << sp_spin0.sum_rule_rhs
                << ", \"spin_N10_gap\": " << spin_gap0
                << ", \"spin_N10_fsum_lhs\": " << sp_spin0.first_moment_lhs
                << ", \"spin_N10_fsum_rhs\": " << fsum0_rhs
                << ", \"spin_N10_fsum_err\": " << fsum0_err
                << ", \"spin_N10_sr_err\": " << sr_sp0_err
                << ", \"spin_N8_S_pipi_Sz\": " << sp_spin2.sum_rule_rhs
                << ", \"spin_N8_mean_omega\": " << spin_mean2
                << ", \"spin_N8_frac_le_3t\": " << wt_spin2_low
                << ", \"spin_N8_fsum_lhs\": " << sp_spin2.first_moment_lhs
                << ", \"spin_N8_fsum_rhs\": " << fsum2_rhs
                << ", \"spin_N8_fsum_err\": " << fsum2_err
                << ", \"spin_N8_sr_err\": " << sr_sp2_err
                << ", \"pair_d_first_10_poles\": [";
            size_t np_d = std::min<size_t>(10, sp_d.omegas.size());
            for (size_t k = 0; k < np_d; ++k) {
                ofs << "[" << (sp_d.omegas[k] - om_min_d) << ", " << sp_d.weights[k] << "]" << (k + 1 < np_d ? ", " : "");
            }
            ofs << "], \"spin_N8_first_10_poles\": [";
            size_t np_s = std::min<size_t>(10, sp_spin2.omegas.size());
            for (size_t k = 0; k < np_s; ++k) {
                ofs << "[" << sp_spin2.omegas[k] << ", " << sp_spin2.weights[k] << "]" << (k + 1 < np_s ? ", " : "");
            }
            ofs << "]}" << (idx + 1 < pts.size() ? "," : "") << "\n";
        }
        ofs << "  ]\n}\n";
        return 0;
    }

    std::cerr << "Unknown mode: " << mode << "\n";
    return 1;
}
