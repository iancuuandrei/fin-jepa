// High-throughput C++20 + OpenMP native kernel suite for NAVL-AW-JEPA.
//
// Compiles in ~1s with zero external dependencies:
//   Windows (MinGW): g++ -O3 -fopenmp -std=c++20 -shared fin_jepa_native.cpp -o fin_jepa_native.dll
//   Linux (Colab):   g++ -O3 -march=native -fopenmp -std=c++20 -shared -fPIC fin_jepa_native.cpp -o libfin_jepa_native.so
//
// Exports (C ABI):
//   1. bs_implied_vol_batch       — Halley + Brent safeguarded BS IV solver (1e-9 accuracy)
//   2. bin_surface_and_gex_batch_v3  — Raw option quotes -> (T, 4, N_k, N_tau) grid + Dealer GEX
//   3. scattering_logsig_batch    — Multi-scale Haar scattering + Depth-2 Log-Signature (Levy areas)
//   4. moving_block_bootstrap     — Fold-stratified 10,000-rep paired moving-block bootstrap CI & p-value
//   5. aggregate_bbo_subbars_chunk — Streaming ITCH bbo-1s/mbp-1 -> RTH sub-bars + Cont-Kukanov OFI
//   6. accumulate_opra_chunk_batch_v3 — Streaming OPRA cbbo-1m -> as-of spot + BS IV + 2D surface/GEX
//   7. finalize_surface_accum_batch — Convert streaming accumulators -> float32 (T, 4, N_k, N_tau)
//   8. causal_subbar_ffill & causal_ema_stats — Strictly causal forward-fill & EMA normalizers

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define FIN_EXPORT extern "C" __declspec(dllexport)
#else
#define FIN_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr double kInvSqrt2 = 0.70710678118654752440;
constexpr double kInvSqrt2Pi = 0.39894228040143267794;

inline double norm_cdf(double x) noexcept {
    return 0.5 * std::erfc(-x * kInvSqrt2);
}

inline double norm_pdf(double x) noexcept {
    return kInvSqrt2Pi * std::exp(-0.5 * x * x);
}

inline double bs_price(double s, double k, double tau, double vol, double r, int is_call) noexcept {
    const double disc = std::exp(-r * tau);
    if (tau <= 1e-12 || vol <= 1e-12) {
        const double intrinsic = is_call ? std::max(s - k * disc, 0.0) : std::max(k * disc - s, 0.0);
        return intrinsic;
    }
    const double sqrt_t = std::sqrt(tau);
    const double vst = vol * sqrt_t;
    const double d1 = (std::log(s / k) + (r + 0.5 * vol * vol) * tau) / vst;
    const double d2 = d1 - vst;
    const double call = s * norm_cdf(d1) - k * disc * norm_cdf(d2);
    return is_call ? call : (call - s + k * disc);
}

inline double bs_gamma(double s, double k, double tau, double vol, double r) noexcept {
    if (s <= 1e-12 || k <= 1e-12 || tau <= 1e-12 || vol <= 1e-12) {
        return 0.0;
    }
    const double sqrt_t = std::sqrt(tau);
    const double vst = vol * sqrt_t;
    const double d1 = (std::log(s / k) + (r + 0.5 * vol * vol) * tau) / vst;
    return norm_pdf(d1) / (s * vst);
}

inline double solve_iv_single(
    double price, double s, double k, double tau, double r, int is_call, double tol, int max_iter
) noexcept {
    if (!(std::isfinite(price) && std::isfinite(s) && std::isfinite(k) && std::isfinite(tau))) {
        return -1.0;
    }
    if (s <= 1e-10 || k <= 1e-10 || tau <= 1e-10 || price <= 0.0) {
        return -1.0;
    }
    const double disc = std::exp(-r * tau);
    const double intrinsic = is_call ? std::max(s - k * disc, 0.0) : std::max(k * disc - s, 0.0);
    const double upper_bound = is_call ? s : k * disc;
    if (price <= intrinsic + 1e-12 || price >= upper_bound - 1e-12) {
        return -1.0;
    }

    double lo = 1e-5;
    double hi = 5.0;
    if (bs_price(s, k, tau, hi, r, is_call) < price) {
        hi = 15.0;
        if (bs_price(s, k, tau, hi, r, is_call) < price) {
            return -1.0;
        }
    }

    // Brenner-Subrahmanyam / Manaster-Koehler initial guess clamped inside [lo, hi]
    const double sqrt_t = std::sqrt(tau);
    double sigma = std::sqrt(2.0 * std::abs(std::log(s / (k * disc))) / tau);
    if (!std::isfinite(sigma) || sigma < 0.05 || sigma > 3.0) {
        sigma = 0.25;
    }
    sigma = std::clamp(sigma, lo * 2.0, hi * 0.5);

    for (int iter = 0; iter < max_iter; ++iter) {
        const double vst = sigma * sqrt_t;
        const double d1 = (std::log(s / k) + (r + 0.5 * sigma * sigma) * tau) / vst;
        const double d2 = d1 - vst;
        const double call = s * norm_cdf(d1) - k * disc * norm_cdf(d2);
        const double model_p = is_call ? call : (call - s + k * disc);
        const double diff = model_p - price;

        if (diff > 0.0) {
            hi = std::min(hi, sigma);
        } else {
            lo = std::max(lo, sigma);
        }
        if (std::abs(diff) <= tol || (hi - lo) <= tol) {
            return sigma;
        }

        const double vega = s * norm_pdf(d1) * sqrt_t;
        if (vega > 1e-12) {
            // Halley cubic step using volga = vega * d1 * d2 / sigma
            const double newton = diff / vega;
            const double volga_over_vega = (d1 * d2) / sigma;
            const double denom = 1.0 - 0.5 * newton * volga_over_vega;
            const double step = (std::abs(denom) > 0.25) ? (newton / denom) : newton;
            const double next = sigma - step;
            if (next > lo && next < hi) {
                sigma = next;
                continue;
            }
        }
        // Guaranteed bisection fallback
        sigma = 0.5 * (lo + hi);
    }
    return 0.5 * (lo + hi);
}

// Fast deterministic SplitMix64 PRNG (thread-local, zero contention)
inline uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

}  // namespace

// -----------------------------------------------------------------------------
// 1. Multi-threaded Halley+Brent Black-Scholes Implied Volatility Solver
// -----------------------------------------------------------------------------
FIN_EXPORT void bs_implied_vol_batch(
    const double* prices,
    const double* spots,
    const double* strikes,
    const double* taus,
    const int32_t* is_call,
    double rate,
    int64_t n,
    double tol,
    int32_t max_iter,
    double* out_iv
) {
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        out_iv[i] = solve_iv_single(
            prices[i], spots[i], strikes[i], taus[i], rate, is_call[i], tol, max_iter
        );
    }
}

// -----------------------------------------------------------------------------
// 2. Multi-threaded 2D Surface Gridding + Dealer GEX Assembly
//    Input: sorted or unsorted option rows with time_idx in [0, n_steps).
//    Output: out_surface [n_steps, 4, n_k, n_tau] (w, ba_iv_spread, signed_gex, log_oi)
//            out_mask    [n_steps, n_k, n_tau]    (1.0 where >=1 quote observed, else 0.0)
//            out_gex     [n_steps]                (total dollar GEX per 1% spot move)
// -----------------------------------------------------------------------------
FIN_EXPORT void bin_surface_and_gex_batch_v3(
    const int32_t* time_idx,
    const double* spots,
    const double* strikes,
    const double* taus,
    const double* ivs,
    const double* ba_iv_spreads,
    const double* signed_oi,
    double contract_multiplier,
    int64_t n_rows,
    int32_t n_steps,
    const double* k_edges,    // length n_k + 1
    const double* tau_edges,  // length n_tau + 1
    const double* tau_centers,  // nominal grid maturities, length n_tau
    int32_t n_k,
    int32_t n_tau,
    float* out_surface,
    float* out_mask,
    float* out_gex
) {
    const int64_t cells_per_step = static_cast<int64_t>(n_k) * n_tau;
    const int64_t total_cells = static_cast<int64_t>(n_steps) * cells_per_step;

    // Partition row indices by time_idx so each time bucket runs lock-free in parallel
    std::vector<int64_t> counts(static_cast<size_t>(n_steps) + 1, 0);
    for (int64_t r = 0; r < n_rows; ++r) {
        const int32_t t = time_idx[r];
        if (t >= 0 && t < n_steps) {
            counts[static_cast<size_t>(t) + 1]++;
        }
    }
    for (int32_t t = 1; t <= n_steps; ++t) {
        counts[static_cast<size_t>(t)] += counts[static_cast<size_t>(t) - 1];
    }
    std::vector<int64_t> cursor = counts;
    std::vector<int64_t> order(static_cast<size_t>(counts[static_cast<size_t>(n_steps)]), 0);
    for (int64_t r = 0; r < n_rows; ++r) {
        const int32_t t = time_idx[r];
        if (t >= 0 && t < n_steps) {
            order[static_cast<size_t>(cursor[static_cast<size_t>(t)]++)] = r;
        }
    }

    std::memset(out_surface, 0, static_cast<size_t>(total_cells * 4) * sizeof(float));
    std::memset(out_mask, 0, static_cast<size_t>(total_cells) * sizeof(float));
    std::memset(out_gex, 0, static_cast<size_t>(n_steps) * sizeof(float));

#pragma omp parallel for schedule(dynamic, 16)
    for (int32_t t = 0; t < n_steps; ++t) {
        const int64_t begin = counts[static_cast<size_t>(t)];
        const int64_t end = counts[static_cast<size_t>(t) + 1];
        if (begin >= end) {
            continue;
        }
        std::vector<double> sum_w(static_cast<size_t>(cells_per_step), 0.0);
        std::vector<double> sum_spd(static_cast<size_t>(cells_per_step), 0.0);
        std::vector<double> sum_gex(static_cast<size_t>(cells_per_step), 0.0);
        std::vector<double> sum_abs_oi(static_cast<size_t>(cells_per_step), 0.0);
        std::vector<int32_t> cell_cnt(static_cast<size_t>(cells_per_step), 0);
        double step_gex = 0.0;

        for (int64_t idx = begin; idx < end; ++idx) {
            const int64_t r = order[static_cast<size_t>(idx)];
            const double s = spots[r];
            const double k = strikes[r];
            const double tau = taus[r];
            const double iv = ivs[r];
            if (!(s > 0.0 && k > 0.0 && tau > 0.0 && iv > 0.0 && std::isfinite(iv))) {
                continue;
            }
            const double log_m = std::log(k / s);
            const double gam = bs_gamma(s, k, tau, iv, 0.0);
            const double row_gex = signed_oi[r] * gam * contract_multiplier * s * s * 0.01;
            step_gex += row_gex;

            // Binary search bin indices
            const double* k_it = std::upper_bound(k_edges, k_edges + n_k + 1, log_m);
            const int32_t ki = static_cast<int32_t>(k_it - k_edges) - 1;
            const double* tau_it = std::upper_bound(tau_edges, tau_edges + n_tau + 1, tau);
            const int32_t ti = static_cast<int32_t>(tau_it - tau_edges) - 1;
            if (ki < 0 || ki >= n_k || ti < 0 || ti >= n_tau) {
                continue;
            }
            const size_t c_idx = static_cast<size_t>(ki * n_tau + ti);
            sum_w[c_idx] += iv * iv * tau_centers[ti];
            sum_spd[c_idx] += std::max(ba_iv_spreads[r], 0.0);
            sum_gex[c_idx] += row_gex;
            sum_abs_oi[c_idx] += std::abs(signed_oi[r]);
            cell_cnt[c_idx] += 1;
        }

        out_gex[t] = static_cast<float>(step_gex);
        const int64_t base_step = static_cast<int64_t>(t) * cells_per_step;
        const int64_t base_surf = static_cast<int64_t>(t) * 4 * cells_per_step;
        for (int64_t c = 0; c < cells_per_step; ++c) {
            const int32_t cnt = cell_cnt[static_cast<size_t>(c)];
            if (cnt > 0) {
                const double inv = 1.0 / static_cast<double>(cnt);
                out_mask[base_step + c] = 1.0f;
                out_surface[base_surf + 0 * cells_per_step + c] =
                    static_cast<float>(sum_w[static_cast<size_t>(c)] * inv);
                out_surface[base_surf + 1 * cells_per_step + c] =
                    static_cast<float>(sum_spd[static_cast<size_t>(c)] * inv);
                const double g_cell = sum_gex[static_cast<size_t>(c)];
                const double g_sgn = (g_cell > 0.0) ? 1.0 : ((g_cell < 0.0) ? -1.0 : 0.0);
                out_surface[base_surf + 2 * cells_per_step + c] =
                    static_cast<float>(g_sgn * std::log1p(std::abs(g_cell)));
                out_surface[base_surf + 3 * cells_per_step + c] =
                    static_cast<float>(std::log1p(sum_abs_oi[static_cast<size_t>(c)]));
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Multi-threaded Multi-Scale Haar Scattering + Depth-2 Log-Signature
//    Matches WaveletScatteringLogSig in src/fin_jepa/models/encoders.py bit-for-bit!
//    Input:  x [n_windows, l_steps, c] float32
//    Output: out [n_windows, out_dim]  float32
// -----------------------------------------------------------------------------
FIN_EXPORT void scattering_logsig_batch(
    const float* x,
    int64_t n_windows,
    int32_t l_steps,
    int32_t c,
    int32_t num_scales,
    float* out
) {
    const int32_t n_pairs = (c * (c - 1)) / 2;
    const int32_t out_dim = (2 * num_scales + std::max(num_scales - 1, 0) + 3) * c + n_pairs;

#pragma omp parallel for schedule(static)
    for (int64_t n = 0; n < n_windows; ++n) {
        const float* win = x + n * l_steps * c;
        float* dst = out + n * out_dim;

        // Per-window scratch buffers
        std::vector<double> s1(static_cast<size_t>(num_scales * c), 0.0);
        std::vector<double> s2(static_cast<size_t>(std::max(num_scales - 1, 0) * c), 0.0);
        std::vector<double> lev(static_cast<size_t>(num_scales * c), 0.0);
        std::vector<double> mean_v(static_cast<size_t>(c), 0.0);
        std::vector<double> var_v(static_cast<size_t>(c), 0.0);
        std::vector<double> inc_v(static_cast<size_t>(c), 0.0);
        std::vector<double> levy(static_cast<size_t>(n_pairs), 0.0);

        // Mean, std, increments, and Depth-2 Levy areas
        for (int32_t ch = 0; ch < c; ++ch) {
            double sm = 0.0;
            for (int32_t t = 0; t < l_steps; ++t) {
                sm += static_cast<double>(win[t * c + ch]);
            }
            const double mu = sm / static_cast<double>(l_steps);
            mean_v[static_cast<size_t>(ch)] = mu;
            double v = 0.0;
            for (int32_t t = 0; t < l_steps; ++t) {
                const double d = static_cast<double>(win[t * c + ch]) - mu;
                v += d * d;
            }
            var_v[static_cast<size_t>(ch)] = std::sqrt(v / static_cast<double>(l_steps));
            inc_v[static_cast<size_t>(ch)] =
                static_cast<double>(win[(l_steps - 1) * c + ch]) - static_cast<double>(win[ch]);
        }

        int32_t p_idx = 0;
        for (int32_t a = 0; a < c; ++a) {
            const double x0a = static_cast<double>(win[a]);
            for (int32_t b = a + 1; b < c; ++b) {
                const double x0b = static_cast<double>(win[b]);
                double area = 0.0;
                for (int32_t t = 0; t < l_steps - 1; ++t) {
                    const double xa0 = static_cast<double>(win[t * c + a]) - x0a;
                    const double xa1 = static_cast<double>(win[(t + 1) * c + a]) - x0a;
                    const double xb0 = static_cast<double>(win[t * c + b]) - x0b;
                    const double xb1 = static_cast<double>(win[(t + 1) * c + b]) - x0b;
                    const double xam = 0.5 * (xa0 + xa1);
                    const double xbm = 0.5 * (xb0 + xb1);
                    area += 0.5 * (xam * (xb1 - xb0) - xbm * (xa1 - xa0));
                }
                const double sgn = (area > 0.0) ? 1.0 : ((area < 0.0) ? -1.0 : 0.0);
                levy[static_cast<size_t>(p_idx++)] = sgn * std::log1p(std::abs(area));
            }
        }

        // Dyadic Haar scattering per channel
        std::vector<double> cur(static_cast<size_t>(l_steps));
        std::vector<double> next_buf(static_cast<size_t>(l_steps));
        std::vector<double> detail(static_cast<size_t>(l_steps));
        std::vector<double> prev_mod(static_cast<size_t>(l_steps));

        for (int32_t ch = 0; ch < c; ++ch) {
            int32_t cur_len = l_steps;
            int32_t prev_len = 0;
            for (int32_t t = 0; t < l_steps; ++t) {
                cur[static_cast<size_t>(t)] = static_cast<double>(win[t * c + ch]);
            }
            for (int32_t sc = 0; sc < num_scales; ++sc) {
                if (cur_len < 2) {
                    break;
                }
                const int32_t half = cur_len / 2;
                double mod_sum = 0.0;
                for (int32_t i = 0; i < half; ++i) {
                    const double ev = cur[static_cast<size_t>(2 * i)];
                    const double od = cur[static_cast<size_t>(2 * i + 1)];
                    next_buf[static_cast<size_t>(i)] = 0.5 * (ev + od);
                    const double det = 0.5 * (od - ev);
                    detail[static_cast<size_t>(i)] = det;
                    mod_sum += std::abs(det);
                }
                s1[static_cast<size_t>(sc * c + ch)] = mod_sum / static_cast<double>(half);
                if (half > 1) {
                    double lsum = 0.0;
                    for (int32_t i = 0; i < half - 1; ++i) {
                        lsum += detail[static_cast<size_t>(i)] * std::abs(detail[static_cast<size_t>(i + 1)]);
                    }
                    lev[static_cast<size_t>(sc * c + ch)] = lsum / static_cast<double>(half - 1);
                }
                if (sc > 0 && prev_len >= 2) {
                    const int32_t phalf = prev_len / 2;
                    double s2sum = 0.0;
                    for (int32_t i = 0; i < phalf; ++i) {
                        s2sum += std::abs(
                            0.5 * (prev_mod[static_cast<size_t>(2 * i + 1)] - prev_mod[static_cast<size_t>(2 * i)])
                        );
                    }
                    s2[static_cast<size_t>((sc - 1) * c + ch)] = s2sum / static_cast<double>(phalf);
                }
                for (int32_t i = 0; i < half; ++i) {
                    prev_mod[static_cast<size_t>(i)] = std::abs(detail[static_cast<size_t>(i)]);
                    cur[static_cast<size_t>(i)] = next_buf[static_cast<size_t>(i)];
                }
                prev_len = half;
                cur_len = half;
            }
        }

        // Write concatenated feature vector in exact Python order:
        // [s1..., s2..., lev..., mean, std, inc, levy]
        int32_t offset = 0;
        for (double v : s1) dst[offset++] = static_cast<float>(v);
        for (double v : s2) dst[offset++] = static_cast<float>(v);
        for (double v : lev) dst[offset++] = static_cast<float>(v);
        for (double v : mean_v) dst[offset++] = static_cast<float>(v);
        for (double v : var_v) dst[offset++] = static_cast<float>(v);
        for (double v : inc_v) dst[offset++] = static_cast<float>(v);
        for (double v : levy) dst[offset++] = static_cast<float>(v);
    }
}

// -----------------------------------------------------------------------------
// 4. Multi-threaded Fold-Stratified Moving-Block Bootstrap (10,000 replicates)
//    Matches sparse-fin-jepa's confirmatory statistical contract!
// -----------------------------------------------------------------------------
FIN_EXPORT void moving_block_bootstrap(
    const double* diffs,
    const int32_t* fold_offsets,  // length n_folds + 1 (contiguous sorted by fold)
    int32_t n_folds,
    int32_t block_len,
    int32_t n_replicates,
    uint64_t seed,
    double* out_mean,
    double* out_ci_lo,
    double* out_ci_hi,
    double* out_p_two_sided
) {
    const int32_t n_total = fold_offsets[n_folds];
    if (n_total <= 0 || n_replicates <= 0) {
        *out_mean = 0.0;
        *out_ci_lo = 0.0;
        *out_ci_hi = 0.0;
        *out_p_two_sided = 1.0;
        return;
    }

    double obs_sum = 0.0;
    for (int32_t i = 0; i < n_total; ++i) {
        obs_sum += diffs[i];
    }
    const double obs_mean = obs_sum / static_cast<double>(n_total);
    std::vector<double> centered(static_cast<size_t>(n_total));
    for (int32_t i = 0; i < n_total; ++i) {
        centered[static_cast<size_t>(i)] = diffs[i] - obs_mean;
    }

    std::vector<double> boot_means(static_cast<size_t>(n_replicates), 0.0);
    int64_t extreme_count = 0;
    const double abs_obs = std::abs(obs_mean);

#pragma omp parallel for reduction(+ : extreme_count) schedule(static)
    for (int32_t rep = 0; rep < n_replicates; ++rep) {
        uint64_t rng = seed ^ (static_cast<uint64_t>(rep + 1) * 0x9e3779b97f4a7c15ULL);
        double rep_sum = 0.0;
        double null_sum = 0.0;
        for (int32_t f = 0; f < n_folds; ++f) {
            const int32_t start = fold_offsets[f];
            const int32_t len = fold_offsets[f + 1] - start;
            if (len <= 0) {
                continue;
            }
            const int32_t bl = std::min(std::max(block_len, 1), len);
            const int32_t max_start = len - bl + 1;
            int32_t filled = 0;
            while (filled < len) {
                const int32_t b0 = static_cast<int32_t>(splitmix64(rng) % static_cast<uint64_t>(max_start));
                const int32_t take = std::min(bl, len - filled);
                for (int32_t k = 0; k < take; ++k) {
                    const int32_t idx = start + b0 + k;
                    rep_sum += diffs[idx];
                    null_sum += centered[static_cast<size_t>(idx)];
                }
                filled += take;
            }
        }
        boot_means[static_cast<size_t>(rep)] = rep_sum / static_cast<double>(n_total);
        if (std::abs(null_sum / static_cast<double>(n_total)) >= abs_obs) {
            extreme_count += 1;
        }
    }

    std::sort(boot_means.begin(), boot_means.end());
    const size_t lo_idx = static_cast<size_t>(0.025 * static_cast<double>(n_replicates));
    const size_t hi_idx = std::min(
        static_cast<size_t>(n_replicates - 1),
        static_cast<size_t>(0.975 * static_cast<double>(n_replicates))
    );
    *out_mean = obs_mean;
    *out_ci_lo = boot_means[lo_idx];
    *out_ci_hi = boot_means[hi_idx];
    *out_p_two_sided = static_cast<double>(1 + extreme_count) / static_cast<double>(n_replicates + 1);
}

// -----------------------------------------------------------------------------
// 5. Streaming Underlying BBO (XNAS.ITCH bbo-1s / mbp-1) -> RTH Sub-Bar Accumulator
//    Stateful across chunks; resets Cont-Kukanov OFI across overnight/session gaps.
// -----------------------------------------------------------------------------
FIN_EXPORT void aggregate_bbo_subbars_chunk(
    const int64_t* ts_ns,
    const double* bid_px,
    const double* ask_px,
    const double* bid_sz,
    const double* ask_sz,
    int64_t n_rows,
    const int64_t* bar_start_ns,
    int32_t n_bars,
    int64_t bar_ns,
    int32_t sub_steps,
    double* prev_state,   // [5]: has_prev, prev_bid, prev_ask, prev_bq, prev_aq
    int64_t* prev_ts_ns,  // [1]
    double* sub_last_mid,
    int64_t* sub_last_ts,
    double* sub_spd_sum,
    double* sub_imb_sum,
    double* sub_ofi_sum,
    double* sub_dv_sum,
    int64_t* sub_cnt
) {
    if (n_rows <= 0 || n_bars <= 0 || bar_ns <= 0 || sub_steps <= 0) {
        return;
    }

    bool has_prev = prev_state[0] > 0.5;
    double p_bid = prev_state[1];
    double p_ask = prev_state[2];
    double p_bq = prev_state[3];
    double p_aq = prev_state[4];
    int64_t p_ts = prev_ts_ns[0];
    int32_t cur_bar = 0;

    for (int64_t i = 0; i < n_rows; ++i) {
        const int64_t ts = ts_ns[i];
        const double b = bid_px[i];
        const double a = ask_px[i];
        if (!(std::isfinite(b) && std::isfinite(a) && b > 0.0 && a >= b && a < 1e9)) {
            continue;
        }
        const double bq = (std::isfinite(bid_sz[i]) && bid_sz[i] > 0.0) ? bid_sz[i] : 0.0;
        const double aq = (std::isfinite(ask_sz[i]) && ask_sz[i] > 0.0) ? ask_sz[i] : 0.0;

        // O(1) fast path when timestamps advance monotonically; O(log n_bars) fallback otherwise
        if (cur_bar >= n_bars || ts < bar_start_ns[cur_bar] || ts >= bar_start_ns[cur_bar] + bar_ns) {
            const int64_t* it = std::upper_bound(bar_start_ns, bar_start_ns + n_bars, ts);
            if (it == bar_start_ns) {
                continue;
            }
            cur_bar = static_cast<int32_t>((it - bar_start_ns) - 1);
            if (cur_bar < 0 || cur_bar >= n_bars || ts >= bar_start_ns[cur_bar] + bar_ns) {
                continue;
            }
        }

        const int64_t bar_offset = ts - bar_start_ns[cur_bar];
        int32_t sub_k = static_cast<int32_t>((bar_offset * static_cast<int64_t>(sub_steps)) / bar_ns);
        if (sub_k < 0) sub_k = 0;
        if (sub_k >= sub_steps) sub_k = sub_steps - 1;

        double ofi = 0.0;
        if (has_prev && ts >= p_ts && (ts - p_ts) <= bar_ns) {
            const double db = b - p_bid;
            const double da = a - p_ask;
            const double e_bid = (db > 0.0) ? bq : ((db == 0.0) ? (bq - p_bq) : -p_bq);
            const double e_ask = (da < 0.0) ? aq : ((da == 0.0) ? (aq - p_aq) : -p_aq);
            ofi = e_bid - e_ask;
        }
        has_prev = true;
        p_bid = b;
        p_ask = a;
        p_bq = bq;
        p_aq = aq;
        p_ts = ts;

        const double mid = 0.5 * (b + a);
        const double rel_spd = std::clamp((a - b) / std::max(mid, 1e-8), 1e-6, 0.05);
        const double imb = (bq - aq) / (bq + aq + 1e-8);
        const int64_t slot = static_cast<int64_t>(cur_bar) * sub_steps + sub_k;

        if (ts >= sub_last_ts[slot]) {
            sub_last_ts[slot] = ts;
            sub_last_mid[slot] = mid;
        }
        sub_spd_sum[slot] += rel_spd;
        sub_imb_sum[slot] += imb;
        sub_ofi_sum[slot] += ofi;
        sub_dv_sum[slot] += std::abs(ofi) * mid;
        sub_cnt[slot] += 1;
    }

    prev_state[0] = has_prev ? 1.0 : 0.0;
    prev_state[1] = p_bid;
    prev_state[2] = p_ask;
    prev_state[3] = p_bq;
    prev_state[4] = p_aq;
    prev_ts_ns[0] = p_ts;
}

// -----------------------------------------------------------------------------
// 6. Streaming OPRA cbbo-1m Chunk -> As-Of Spot Join + BS IV + 2D Surface & GEX
//    Lock-free OpenMP across bar buckets; accumulates in-place across chunks.
// -----------------------------------------------------------------------------
FIN_EXPORT void accumulate_opra_chunk_batch_v3(
    const int64_t* ts_ns,
    const double* bid_px,
    const double* ask_px,
    const double* strikes,
    const int64_t* expiry_ns,
    const int32_t* is_call,
    const double* signed_oi,
    int64_t n_rows,
    const int64_t* bar_start_ns,
    int32_t n_bars,
    int64_t bar_ns,
    const int64_t* spot_ts_ns,
    const double* spot_mid,
    int64_t n_spot,
    const double* k_edges,
    const double* tau_edges,
    const double* tau_centers,
    const int64_t* contract_ids,
    int32_t n_k,
    int32_t n_tau,
    double contract_multiplier,
    double* acc_sum_w,
    double* acc_sum_spd,
    double* acc_sum_gex,
    double* acc_sum_abs_oi,
    int32_t* acc_cnt,
    double* acc_bar_gex
) {
    if (n_rows <= 0 || n_bars <= 0 || n_spot <= 0 || bar_ns <= 0) {
        return;
    }

    const int64_t cells_per_step = static_cast<int64_t>(n_k) * n_tau;
    constexpr double kInvYearNs = 1.0 / (365.0 * 86400.0 * 1e9);
    constexpr int64_t kMaxSpotAgeNs = 3600LL * 1000000000LL;  // 1h max backward as-of staleness

    // Step A: Map every valid quote to its RTH bar index (invalid/off-hours -> -1)
    std::vector<int32_t> row_bar(static_cast<size_t>(n_rows), -1);
    std::vector<int64_t> counts(static_cast<size_t>(n_bars) + 1, 0);
    int32_t cur_bar = 0;

    for (int64_t r = 0; r < n_rows; ++r) {
        const double b = bid_px[r];
        const double a = ask_px[r];
        const double k = strikes[r];
        if (!(std::isfinite(b) && std::isfinite(a) && std::isfinite(k) &&
              b > 0.0 && a >= b && a < 1e9 && k > 0.0)) {
            continue;
        }
        const int64_t ts = ts_ns[r];
        if (expiry_ns[r] <= ts) {
            continue;
        }
        if (cur_bar >= n_bars || ts < bar_start_ns[cur_bar] || ts >= bar_start_ns[cur_bar] + bar_ns) {
            const int64_t* it = std::upper_bound(bar_start_ns, bar_start_ns + n_bars, ts);
            if (it == bar_start_ns) {
                continue;
            }
            cur_bar = static_cast<int32_t>((it - bar_start_ns) - 1);
            if (cur_bar < 0 || cur_bar >= n_bars || ts >= bar_start_ns[cur_bar] + bar_ns) {
                continue;
            }
        }
        row_bar[static_cast<size_t>(r)] = cur_bar;
        counts[static_cast<size_t>(cur_bar) + 1]++;
    }

    for (int32_t t = 1; t <= n_bars; ++t) {
        counts[static_cast<size_t>(t)] += counts[static_cast<size_t>(t) - 1];
    }
    const int64_t total_valid = counts[static_cast<size_t>(n_bars)];
    if (total_valid <= 0) {
        return;
    }

    std::vector<int64_t> cursor = counts;
    std::vector<int64_t> order(static_cast<size_t>(total_valid), 0);
    for (int64_t r = 0; r < n_rows; ++r) {
        const int32_t t = row_bar[static_cast<size_t>(r)];
        if (t >= 0) {
            order[static_cast<size_t>(cursor[static_cast<size_t>(t)]++)] = r;
        }
    }

    // Step B: Lock-free OpenMP parallel BS IV + 2D grid + GEX accumulation per bar
#pragma omp parallel for schedule(dynamic, 16)
    for (int32_t t = 0; t < n_bars; ++t) {
        const int64_t begin = counts[static_cast<size_t>(t)];
        const int64_t end = counts[static_cast<size_t>(t) + 1];
        if (begin >= end) {
            continue;
        }
        const int64_t base_cell = static_cast<int64_t>(t) * cells_per_step;
        // The caller supplies complete bars. IV/spread use every valid quote,
        // but each contract contributes a single last valid exposure mark.
        struct Mark { int64_t ts; int64_t cell; double gex; double abs_oi; };
        std::unordered_map<int64_t, Mark> marks;

        for (int64_t idx = begin; idx < end; ++idx) {
            const int64_t r = order[static_cast<size_t>(idx)];
            const int64_t ts = ts_ns[r];
            const double tau = static_cast<double>(expiry_ns[r] - ts) * kInvYearNs;
            if (tau <= 1e-5 || tau > 5.0) {
                continue;
            }

            // Strictly causal backward as-of spot lookup
            const int64_t* sp_it = std::upper_bound(spot_ts_ns, spot_ts_ns + n_spot, ts);
            if (sp_it == spot_ts_ns) {
                continue;
            }
            const int64_t sp_idx = static_cast<int64_t>((sp_it - spot_ts_ns) - 1);
            if ((ts - spot_ts_ns[sp_idx]) > kMaxSpotAgeNs) {
                continue;
            }
            const double s = spot_mid[sp_idx];
            if (!(std::isfinite(s) && s > 0.0)) {
                continue;
            }

            const double k = strikes[r];
            const double b = bid_px[r];
            const double a = ask_px[r];
            const double mid = 0.5 * (b + a);
            const int32_t call_f = is_call[r];

            const double iv_mid = solve_iv_single(mid, s, k, tau, 0.0, call_f, 1e-7, 48);
            if (!(std::isfinite(iv_mid) && iv_mid >= 0.005 && iv_mid <= 5.0)) {
                continue;
            }
            const double iv_bid = solve_iv_single(b, s, k, tau, 0.0, call_f, 1e-6, 36);
            const double iv_ask = solve_iv_single(a, s, k, tau, 0.0, call_f, 1e-6, 36);
            const double ba_iv_spd =
                (iv_ask > 0.0 && iv_bid > 0.0) ? std::clamp(iv_ask - iv_bid, 0.0, 5.0) : 0.01;

            const double oi_r = std::isfinite(signed_oi[r]) ? signed_oi[r] : 0.0;
            const double gam = bs_gamma(s, k, tau, iv_mid, 0.0);
            const double row_gex = oi_r * gam * contract_multiplier * s * s * 0.01;

            const double log_m = std::log(k / s);
            const double* k_it = std::upper_bound(k_edges, k_edges + n_k + 1, log_m);
            const int32_t ki = static_cast<int32_t>(k_it - k_edges) - 1;
            const double* tau_it = std::upper_bound(tau_edges, tau_edges + n_tau + 1, tau);
            const int32_t ti = static_cast<int32_t>(tau_it - tau_edges) - 1;
            int64_t cell = -1;
            if (ki >= 0 && ki < n_k && ti >= 0 && ti < n_tau) {
                cell = base_cell + static_cast<int64_t>(ki) * n_tau + ti;
                acc_sum_w[cell] += iv_mid * iv_mid * tau_centers[ti];
                acc_sum_spd[cell] += ba_iv_spd;
                acc_cnt[cell] += 1;
            }
            const auto key = contract_ids[r];
            auto it = marks.find(key);
            if (it == marks.end() || ts >= it->second.ts) {
                marks[key] = {ts, cell, row_gex, std::abs(oi_r)};
            }
        }
        for (const auto& [key, mark] : marks) {
            acc_bar_gex[t] += mark.gex;
            if (mark.cell >= 0) {
                acc_sum_gex[mark.cell] += mark.gex;
                acc_sum_abs_oi[mark.cell] += mark.abs_oi;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 7. Finalize Streaming Surface Accumulators -> float32 (T, 4, N_k, N_tau)
// -----------------------------------------------------------------------------
FIN_EXPORT void finalize_surface_accum_batch(
    const double* acc_sum_w,
    const double* acc_sum_spd,
    const double* acc_sum_gex,
    const double* acc_sum_abs_oi,
    const int32_t* acc_cnt,
    const double* acc_bar_gex,
    int32_t n_bars,
    int32_t n_k,
    int32_t n_tau,
    float* out_surface,
    float* out_mask,
    float* out_gex
) {
    const int64_t cells_per_step = static_cast<int64_t>(n_k) * n_tau;
    const int64_t total_cells = static_cast<int64_t>(n_bars) * cells_per_step;
    std::memset(out_surface, 0, static_cast<size_t>(total_cells * 4) * sizeof(float));
    std::memset(out_mask, 0, static_cast<size_t>(total_cells) * sizeof(float));

#pragma omp parallel for schedule(static)
    for (int32_t t = 0; t < n_bars; ++t) {
        out_gex[t] = static_cast<float>(acc_bar_gex[t]);
        const int64_t base_step = static_cast<int64_t>(t) * cells_per_step;
        const int64_t base_surf = static_cast<int64_t>(t) * 4 * cells_per_step;
        for (int64_t c = 0; c < cells_per_step; ++c) {
            const int32_t cnt = acc_cnt[base_step + c];
            if (cnt > 0) {
                const double inv = 1.0 / static_cast<double>(cnt);
                out_mask[base_step + c] = 1.0f;
                out_surface[base_surf + 0 * cells_per_step + c] =
                    static_cast<float>(acc_sum_w[base_step + c] * inv);
                out_surface[base_surf + 1 * cells_per_step + c] =
                    static_cast<float>(acc_sum_spd[base_step + c] * inv);
                const double g_cell = acc_sum_gex[base_step + c];
                const double g_sgn = (g_cell > 0.0) ? 1.0 : ((g_cell < 0.0) ? -1.0 : 0.0);
                out_surface[base_surf + 2 * cells_per_step + c] =
                    static_cast<float>(g_sgn * std::log1p(std::abs(g_cell)));
                out_surface[base_surf + 3 * cells_per_step + c] =
                    static_cast<float>(std::log1p(acc_sum_abs_oi[base_step + c]));
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 8. Strictly Causal Sub-Bar Forward-Fill (with gap/overnight return reset)
//    & Causal EMA Abs-Scale / Z-Score (shared by both Crypto and US Equities ETL)
// -----------------------------------------------------------------------------
FIN_EXPORT void causal_subbar_ffill(
    const double* raw_mid,
    const double* raw_spd,
    const int8_t* session_reset,  // optional (nullable): 1 at market open resets return to 0
    int64_t total_sub,
    int32_t max_gap_steps,
    double default_spread,
    double* out_mid,
    double* out_ret,
    double* out_spd
) {
    double last_p = std::nan("");
    int64_t last_seen = -1;
    double last_spd = default_spread;

    for (int64_t i = 0; i < total_sub; ++i) {
        const bool reset = (session_reset != nullptr) && (session_reset[i] != 0);
        if (reset) {
            last_seen = -1;
        }
        const double p = raw_mid[i];
        double ret_i = 0.0;
        if (std::isfinite(p) && p > 0.0) {
            if (std::isfinite(last_p) && last_seen >= 0 && (i - last_seen) <= max_gap_steps) {
                ret_i = std::clamp(std::log(p / last_p), -0.5, 0.5);
            }
            last_p = p;
            last_seen = i;
            out_mid[i] = p;
        } else {
            out_mid[i] = std::isfinite(last_p) ? last_p : 1.0;
        }
        out_ret[i] = ret_i;

        const double s = raw_spd[i];
        if (std::isfinite(s) && s > 0.0) {
            last_spd = s;
        }
        out_spd[i] = last_spd;
    }
}

FIN_EXPORT void causal_ema_stats(
    const double* x,
    int64_t n,
    double halflife,
    double prior_mean,
    double prior_std,
    double floor_val,
    int32_t mode,  // 0 = abs_scale, 1 = zscore
    double* out
) {
    if (n <= 0) {
        return;
    }
    const double alpha = 1.0 - std::exp(-std::log(2.0) / std::max(halflife, 1.0));
    if (mode == 0) {
        double state = std::max(std::abs(prior_mean), floor_val);
        for (int64_t i = 0; i < n; ++i) {
            const double v = std::abs(x[i]);
            if (std::isfinite(v)) {
                state = (1.0 - alpha) * state + alpha * v;
            }
            out[i] = std::max(state, floor_val);
        }
    } else {
        double mean_s = std::isfinite(prior_mean) ? prior_mean : (std::isfinite(x[0]) ? x[0] : 0.0);
        double var_s = std::max(prior_std * prior_std, floor_val * floor_val);
        for (int64_t i = 0; i < n; ++i) {
            const double v = x[i];
            if (!std::isfinite(v)) {
                out[i] = 0.0;
                continue;
            }
            const double diff = v - mean_s;
            mean_s = mean_s + alpha * diff;
            var_s = (1.0 - alpha) * (var_s + alpha * diff * diff);
            out[i] = (v - mean_s) / std::max(std::sqrt(std::max(var_s, 0.0)), floor_val);
        }
    }
}
