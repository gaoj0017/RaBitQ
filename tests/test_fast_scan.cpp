#define EIGEN_DONT_PARALLELIZE
#define USE_AVX2
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifndef DIM
#define DIM 128
#endif
#ifndef BB
#define BB 128
#endif
#ifndef numC
#define numC 256
#endif
#ifndef B_QUERY
#define B_QUERY 4
#endif
#ifndef FAST_SCAN
#define FAST_SCAN
#endif

#include "ivf_rabitq.h"

namespace {

void ref_pack_lut(const uint8_t *bq, uint8_t *lut, uint32_t B) {
    const uint32_t M = B / 4;
    for (uint32_t i = 0; i < M; ++i) {
        const uint8_t *q = bq + 4 * i;
        uint8_t *dst = lut + 16 * i;
        for (uint32_t mask = 0; mask < 16; ++mask) {
            uint8_t s = 0;
            if (mask & 1u) s = static_cast<uint8_t>(s + q[3]);
            if (mask & 2u) s = static_cast<uint8_t>(s + q[2]);
            if (mask & 4u) s = static_cast<uint8_t>(s + q[1]);
            if (mask & 8u) s = static_cast<uint8_t>(s + q[0]);
            dst[mask] = s;
        }
    }
}

template <uint32_t B>
void test_pack_lut_size(std::mt19937 &rng, uint32_t cases) {
    constexpr uint32_t L = (B / 4) * 16;
    alignas(64) uint8_t bq[B + 8];
    alignas(64) uint8_t lut[L + 64];
    uint8_t ref[L];
    for (uint32_t c = 0; c < cases; ++c) {
        for (uint32_t i = 0; i < B; ++i) {
            bq[i] = (c & 1u) ? static_cast<uint8_t>(rng() & 0xFFu)
                             : static_cast<uint8_t>(rng() & 0x0Fu);
        }
        std::memset(lut, 0xA5, sizeof(lut));
        pack_LUT<B>(bq, lut);
        ref_pack_lut(bq, ref, B);
        if (std::memcmp(lut, ref, L) != 0) {
            std::fprintf(stderr, "FAIL pack_LUT<%u> case %u\n", B, c);
            std::exit(1);
        }
        for (uint32_t g = L; g < L + 64; ++g) {
            if (lut[g] != 0xA5) {
                std::fprintf(stderr, "FAIL pack_LUT<%u> guard overwrite at %u\n", B, g);
                std::exit(1);
            }
        }
    }
}

void test_pack_lut_exhaustive() {
    alignas(64) uint8_t bq[64];
    alignas(64) uint8_t lut[(64 / 4) * 16 + 64];
    uint8_t ref[(64 / 4) * 16];
    for (uint32_t base = 0; base < 65536; base += 16) {
        for (uint32_t t = 0; t < 16; ++t) {
            uint32_t code = base + t;
            bq[4 * t + 0] = static_cast<uint8_t>((code >> 12) & 0xFu);
            bq[4 * t + 1] = static_cast<uint8_t>((code >> 8) & 0xFu);
            bq[4 * t + 2] = static_cast<uint8_t>((code >> 4) & 0xFu);
            bq[4 * t + 3] = static_cast<uint8_t>(code & 0xFu);
        }
        std::memset(lut, 0x5A, sizeof(lut));
        pack_LUT<64>(bq, lut);
        ref_pack_lut(bq, ref, 64);
        if (std::memcmp(lut, ref, (64 / 4) * 16) != 0) {
            std::fprintf(stderr, "FAIL pack_LUT exhaustive base=%u\n", base);
            std::exit(1);
        }
    }
    // Exercise odd M (B = 12 => M = 3)
    std::mt19937 rng(99u);
    test_pack_lut_size<12>(rng, 256);
    test_pack_lut_size<64>(rng, 256);
    test_pack_lut_size<128>(rng, 256);
    test_pack_lut_size<384>(rng, 128);
    test_pack_lut_size<960>(rng, 64);
}

template <uint32_t D, uint32_t B>
void ref_fast_scan_scalar(ResultHeap &KNNs, float &distK, uint32_t k,
                          uint8_t *LUT, uint8_t *packed_code, uint32_t len,
                          typename IVFRN<D, B>::Factor *ptr_fac,
                          const float sqr_y, const float vl, const float width, const float sumq,
                          float *query, float *data, uint32_t *id) {
    for (uint32_t i = 0; i < (B / 4) * 16; ++i) LUT[i] *= 2;
    float y = std::sqrt(sqr_y);
    constexpr uint32_t SIZE = 32;
    uint32_t it = len / SIZE;
    uint32_t remain = len - it * SIZE;
    uint32_t nblk_remain = (remain + 31) / 32;

    while (it--) {
        float low_dist[SIZE];
        uint16_t PORTABLE_ALIGN32 result[SIZE];
        accumulate<B>(1, packed_code, LUT, result);
        packed_code += SIZE * B / 8;
        for (uint32_t i = 0; i < SIZE; ++i) {
            float tmp_dist = (ptr_fac->sqr_x) + sqr_y + ptr_fac->factor_ppc * vl
                           + (result[i] - sumq) * (ptr_fac->factor_ip) * width;
            float error_bound = y * (ptr_fac->error);
            low_dist[i] = tmp_dist - error_bound;
            ptr_fac++;
        }
        for (uint32_t j = 0; j < SIZE; ++j) {
            if (low_dist[j] < distK) {
                float gt_dist = sqr_dist<D>(query, data);
                if (gt_dist < distK) {
                    KNNs.emplace(gt_dist, *id);
                    if (KNNs.size() > k) KNNs.pop();
                    if (KNNs.size() == k) distK = KNNs.top().first;
                }
            }
            data += D;
            id++;
        }
    }
    if (nblk_remain > 0) {
        float low_dist[SIZE];
        uint16_t PORTABLE_ALIGN32 result[SIZE];
        accumulate<B>(nblk_remain, packed_code, LUT, result);
        for (uint32_t i = 0; i < remain; ++i) {
            float tmp_dist = (ptr_fac->sqr_x) + sqr_y + ptr_fac->factor_ppc * vl
                           + (result[i] - sumq) * ptr_fac->factor_ip * width;
            float error_bound = y * (ptr_fac->error);
            low_dist[i] = tmp_dist - error_bound;
            ptr_fac++;
        }
        for (uint32_t i = 0; i < remain; ++i) {
            if (low_dist[i] < distK) {
                float gt_dist = sqr_dist<D>(query, data);
                if (gt_dist < distK) {
                    KNNs.emplace(gt_dist, *id);
                    if (KNNs.size() > k) KNNs.pop();
                    if (KNNs.size() == k) distK = KNNs.top().first;
                }
            }
            data += D;
            id++;
        }
    }
}

std::vector<Result> drain_heap(ResultHeap h) {
    std::vector<Result> out;
    while (!h.empty()) {
        out.push_back(h.top());
        h.pop();
    }
    std::sort(out.begin(), out.end(), [](const Result &a, const Result &b) {
        if (a.second != b.second) return a.second < b.second;
        return a.first < b.first;
    });
    return out;
}

bool heaps_match(const std::vector<Result> &a, const std::vector<Result> &b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].second != b[i].second) return false;
#ifdef __FAST_MATH__
        float scale = std::max(1.0f, std::fabs(b[i].first));
        if (std::fabs(a[i].first - b[i].first) > 1e-5f * scale) return false;
#else
        uint32_t ab, bb;
        std::memcpy(&ab, &a[i].first, 4);
        std::memcpy(&bb, &b[i].first, 4);
        if (ab != bb) return false;
#endif
    }
    return true;
}

void test_fast_scan_boundaries() {
    std::mt19937 rng(2027u);
    std::uniform_real_distribution<float> uf(-2.0f, 2.0f);
    std::uniform_real_distribution<float> up(0.1f, 3.0f);

    const uint32_t lens[] = {0, 1, 2, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 63, 64, 65, 95};
    const uint32_t ks[] = {1, 5, 16};

    for (uint32_t len : lens) {
        uint32_t nblk = (len + 31) / 32;
        uint32_t pad_bytes = std::max<uint32_t>(1, nblk) * 32 * (BB / 8);
        uint8_t *packed = static_cast<uint8_t *>(std::aligned_alloc(32, ((pad_bytes + 31) / 32) * 32));
        std::vector<uint64_t> raw_bin(std::max<uint32_t>(1, len) * (BB / 64));
        for (auto &w : raw_bin) w = (static_cast<uint64_t>(rng()) << 32) | rng();
        if (len > 0) pack_codes<BB>(raw_bin.data(), len, packed);
        else std::memset(packed, 0, pad_bytes);

        std::vector<IVFRN<DIM, BB>::Factor> fac(std::max<uint32_t>(1, len));
        std::vector<float> data(std::max<uint32_t>(1, len) * DIM);
        std::vector<uint32_t> ids(std::max<uint32_t>(1, len));
        std::vector<float> query(DIM);
        for (uint32_t d = 0; d < DIM; ++d) query[d] = uf(rng);

        for (uint32_t i = 0; i < len; ++i) {
            // Mix tight and loose factors so mid-block distK tightening is always hit
            fac[i].sqr_x = up(rng) * (i % 5 == 0 ? 0.5f : 4.0f);
            fac[i].error = up(rng) * 0.8f;
            fac[i].factor_ppc = -up(rng) * 0.3f;
            fac[i].factor_ip = -up(rng) * 0.05f;
            ids[i] = 1000u + i;
            for (uint32_t d = 0; d < DIM; ++d) {
                data[i * DIM + d] = query[d] + uf(rng) * (i % 5 == 0 ? 0.1f : 1.0f);
            }
        }

        alignas(64) uint8_t bq[BB];
        for (uint32_t i = 0; i < BB; ++i) bq[i] = static_cast<uint8_t>(rng() & 0xFu);
        alignas(32) uint8_t lut_a[(BB / 4) * 16];
        alignas(32) uint8_t lut_b[(BB / 4) * 16];
        pack_LUT<BB>(bq, lut_a);
        std::memcpy(lut_b, lut_a, sizeof(lut_a));

        float sqr_y = 2.5f, vl = -1.2f, width = 0.25f, sumq = 480.0f;

        for (uint32_t k : ks) {
            std::memcpy(lut_b, lut_a, sizeof(lut_a));
            alignas(32) uint8_t lut_ref[(BB / 4) * 16];
            std::memcpy(lut_ref, lut_a, sizeof(lut_a));

            ResultHeap h_opt, h_ref;
            float dk_opt = std::numeric_limits<float>::max();
            float dk_ref = std::numeric_limits<float>::max();

            IVFRN<DIM, BB>::fast_scan(h_opt, dk_opt, k, lut_b, packed, len, fac.data(),
                                      sqr_y, vl, width, sumq, query.data(), data.data(), ids.data());
            ref_fast_scan_scalar<DIM, BB>(h_ref, dk_ref, k, lut_ref, packed, len, fac.data(),
                                          sqr_y, vl, width, sumq, query.data(), data.data(), ids.data());

            auto vo = drain_heap(h_opt);
            auto vr = drain_heap(h_ref);
#ifdef __FAST_MATH__
            bool dk_ok = (dk_opt == dk_ref) ||
                         (std::fabs(dk_opt - dk_ref) <= 1e-5f * std::max(1.0f, std::fabs(dk_ref)));
#else
            bool dk_ok = (dk_opt == dk_ref);
#endif
            if (!heaps_match(vo, vr) || !dk_ok) {
                std::fprintf(stderr, "FAIL fast_scan len=%u k=%u (size %zu vs %zu, dk %g vs %g)\n",
                             len, k, vo.size(), vr.size(), dk_opt, dk_ref);
                std::exit(1);
            }
        }
        std::free(packed);
    }
}

void test_search_nprobe_selection() {
    // Build a small in-memory IVFRN with C = numC (256) and exact distance ties
    constexpr uint32_t C = numC;
    constexpr uint32_t per_c = 17;
    constexpr uint32_t N = C * per_c;
    std::mt19937 rng(31415u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    IVFRN<DIM, BB> ivf;
    ivf.N = N;
    ivf.C = C;
    ivf.u = new float[BB];
    for (uint32_t i = 0; i < BB; ++i) ivf.u[i] = 0.5f;
    ivf.centroid = static_cast<float *>(std::malloc(C * BB * sizeof(float)));
    ivf.data = new float[N * DIM];
    ivf.binary_code = static_cast<uint64_t *>(std::aligned_alloc(256, N * (BB / 64) * sizeof(uint64_t)));
    ivf.start = new uint32_t[C];
    ivf.len = new uint32_t[C];
    ivf.id = new uint32_t[N];
    ivf.dist_to_c = new float[N];
    ivf.x0 = new float[N];
    ivf.fac = new IVFRN<DIM, BB>::Factor[N];
    ivf.packed_start = new uint32_t[C];

    uint32_t cur = 0;
    for (uint32_t c = 0; c < C; ++c) {
        ivf.start[c] = c * per_c;
        ivf.len[c] = per_c;
        ivf.packed_start[c] = cur;
        cur += ((per_c + 31) / 32) * 32 * (BB / 8);
        for (uint32_t d = 0; d < BB; ++d) {
            // Create deliberate duplicate centroids for tie-breaking check
            if (c > 0 && c % 16 == 0) ivf.centroid[c * BB + d] = ivf.centroid[(c - 1) * BB + d];
            else ivf.centroid[c * BB + d] = nd(rng);
        }
    }
    ivf.packed_code = static_cast<uint8_t *>(std::aligned_alloc(32, cur));
    for (uint32_t i = 0; i < N; ++i) {
        uint32_t c = i / per_c;
        ivf.id[i] = i;
        float d2 = 0.0f;
        for (uint32_t d = 0; d < DIM; ++d) {
            float r = nd(rng) * 0.25f;
            ivf.data[i * DIM + d] = ivf.centroid[c * BB + d] + r;
            d2 += r * r;
        }
        ivf.dist_to_c[i] = std::sqrt(d2);
        ivf.x0[i] = 0.8f;
        for (uint32_t w = 0; w < BB / 64; ++w) {
            ivf.binary_code[i * (BB / 64) + w] = (static_cast<uint64_t>(rng()) << 32) | rng();
        }
        long double x_x0 = static_cast<long double>(ivf.dist_to_c[i]) / ivf.x0[i];
        ivf.fac[i].sqr_x = ivf.dist_to_c[i] * ivf.dist_to_c[i];
        ivf.fac[i].error = 2.0f * IVFRN<DIM, BB>::max_x1 * std::sqrt(x_x0 * x_x0 - ivf.dist_to_c[i] * ivf.dist_to_c[i]);
        ivf.fac[i].factor_ppc = -2.0f / IVFRN<DIM, BB>::fac_norm * x_x0 * ((float)Space<DIM, BB>::popcount(ivf.binary_code + i * (BB / 64)) * 2.0f - BB);
        ivf.fac[i].factor_ip = -2.0f / IVFRN<DIM, BB>::fac_norm * x_x0;
    }
    for (uint32_t c = 0; c < C; ++c) {
        pack_codes<BB>(ivf.binary_code + static_cast<size_t>(ivf.start[c]) * (BB / 64),
                       ivf.len[c], ivf.packed_code + ivf.packed_start[c]);
    }

    std::vector<float> q(DIM);
    // Place query near the last cluster (C - 1) so omitting nth_element misses it completely
    for (uint32_t d = 0; d < DIM; ++d) q[d] = ivf.centroid[(C - 1) * BB + d] + nd(rng) * 0.2f;

    // Test across threshold numC/32: below, at, above, and full numC
    const uint32_t thr = std::max<uint32_t>(1, C / 32);
    const uint32_t nprobes[] = {1, thr, thr + 1, std::min<uint32_t>(C, thr * 4), C / 2, C};
    for (uint32_t np : nprobes) {
        if (np == 0 || np > C) continue;
        ResultHeap got = ivf.search(q.data(), q.data(), 10, np);

        // Reference via full sort + scalar fast_scan
        std::vector<Result> cd(C);
        for (uint32_t c = 0; c < C; ++c) cd[c] = {sqr_dist<BB>(q.data(), ivf.centroid + c * BB), c};
        std::sort(cd.begin(), cd.end());
        ResultHeap ref;
        float distK = std::numeric_limits<float>::max();
        alignas(64) uint8_t bq[BB];
        for (uint32_t pb = 0; pb < np; ++pb) {
            uint32_t c = cd[pb].second;
            float sqr_y = cd[pb].first;
            float vl, vr;
            Space<DIM, BB>::range(q.data(), ivf.centroid + c * BB, vl, vr);
            float width = (vr - vl) / ((1 << B_QUERY) - 1);
            uint32_t sum_q = 0;
            Space<DIM, BB>::quantize(bq, q.data(), ivf.centroid + c * BB, ivf.u, vl, width, sum_q);
            alignas(32) uint8_t lut[(BB / 4) * 16];
            ref_pack_lut(bq, lut, BB);
            ref_fast_scan_scalar<DIM, BB>(ref, distK, 10, lut, ivf.packed_code + ivf.packed_start[c],
                                          ivf.len[c], ivf.fac + ivf.start[c], sqr_y, vl, width, sum_q,
                                          q.data(), ivf.data + ivf.start[c] * DIM, ivf.id + ivf.start[c]);
        }
        if (!heaps_match(drain_heap(got), drain_heap(ref))) {
            std::fprintf(stderr, "FAIL IVFRN::search nprobe=%u\n", np);
            std::exit(1);
        }
    }
    delete[] ivf.packed_start;
    std::free(ivf.packed_code);
}

} // namespace

void test_fast_scan_factor_sensitivity() {
    // Craft a 32-vector block where candidate 5 has true gt_dist = 0.0 (exact match)
    // and sits strictly below pre-seeded distK = 2.0 ONLY when sqr_x, error, factor_ppc,
    // and factor_ip are all decoded in their exact AoS->SoA lanes.
    constexpr uint32_t len = 32;
    uint8_t *packed = static_cast<uint8_t *>(std::aligned_alloc(32, 32 * (BB / 8)));
    std::memset(packed, 0xFF, 32 * (BB / 8));

    std::vector<IVFRN<DIM, BB>::Factor> fac(len);
    std::vector<float> data(len * DIM, 100.0f);
    std::vector<uint32_t> ids(len);
    std::vector<float> query(DIM, 0.0f);

    for (uint32_t i = 0; i < len; ++i) {
        fac[i].sqr_x = 50.0f;
        fac[i].error = 0.0f;
        fac[i].factor_ppc = 0.0f;
        fac[i].factor_ip = 0.0f;
        ids[i] = 5000u + i;
    }
    // Candidate 5: sqr_x=10, sqr_y=1 (y=1), vl=1, width=0, sumq=0, error=9.5
    // => tmp_dist = 11.0, low_dist = 11.0 - 9.5 = 1.5 < distK(2.0).
    // If error were replaced by sqr_x (10.0) or 0.0, low_dist != 1.5 (e.g. 1.0 or 11.0).
    // Better: set sqr_x = 1.0, sqr_y = 1.0 (y=1), error = 0.25 => low_dist = 1.75 < 1.9,
    // while candidate 6 has sqr_x = 1.0, sqr_y = 1.0, error = 0.0 => low_dist = 2.0 >= 1.9 (must be PRUNED!).
    // If error were replaced by sqr_x (= 1.0), candidate 6 would get low_dist = 1.0 < 1.9 and ENTER the heap!
    fac[5] = {1.0f, 0.25f, 0.0f, 0.0f};
    fac[6] = {1.0f, 0.0f,  0.0f, 0.0f};
    for (uint32_t d = 0; d < DIM; ++d) {
        data[5 * DIM + d] = 0.0f; // gt_dist = 0.0
        data[6 * DIM + d] = 0.0f; // gt_dist = 0.0 (MUST be pruned because low_dist = 2.0 >= 1.9!)
    }

    alignas(32) uint8_t lut_opt[(BB / 4) * 16];
    alignas(32) uint8_t lut_ref[(BB / 4) * 16];
    std::memset(lut_opt, 0, sizeof(lut_opt));
    std::memset(lut_ref, 0, sizeof(lut_ref));

    ResultHeap h_opt, h_ref;
    h_opt.emplace(1.9f, 9999u);
    h_ref.emplace(1.9f, 9999u);
    float dk_opt = 1.9f, dk_ref = 1.9f;

    IVFRN<DIM, BB>::fast_scan(h_opt, dk_opt, 2, lut_opt, packed, len, fac.data(),
                              1.0f, 1.0f, 0.0f, 0.0f, query.data(), data.data(), ids.data());
    ref_fast_scan_scalar<DIM, BB>(h_ref, dk_ref, 2, lut_ref, packed, len, fac.data(),
                                  1.0f, 1.0f, 0.0f, 0.0f, query.data(), data.data(), ids.data());
    if (!heaps_match(drain_heap(h_opt), drain_heap(h_ref))) {
        std::fprintf(stderr, "FAIL fast_scan factor sensitivity\n");
        std::exit(1);
    }
    std::free(packed);
}

int main() {
    test_pack_lut_exhaustive();
    test_fast_scan_boundaries();
    test_fast_scan_factor_sensitivity();
    test_search_nprobe_selection();
    std::printf("ALL TESTS PASSED\n");
    return 0;
}
