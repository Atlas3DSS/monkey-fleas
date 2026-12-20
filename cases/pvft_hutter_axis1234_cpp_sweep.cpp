// PVFT-HUTTER-AXIS1234-CPP-SWEEP + AVX2/AVX-512 Single-Core Micro-Kernel Wall
// Deterministic, bit-exact (-mrecip=none) multi-arm sweep over real enwik7 (10MB)
// and enwik8 (100MB) Wikipedia XML bytes.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

using Clock = std::chrono::steady_clock;

static inline double clamp_p(double p) {
    if (p < 1e-9) return 1e-9;
    if (p > 1.0 - 1e-9) return 1.0 - 1e-9;
    return p;
}

static inline double logit(double p) {
    p = clamp_p(p);
    return std::log(p / (1.0 - p));
}

static inline double sigmoid(double x) {
    if (x > 20.0) return 1.0 - 1e-9;
    if (x < -20.0) return 1e-9;
    return 1.0 / (1.0 + std::exp(-x));
}

// Fast 4-slot byte context table (order-k, sparse skip, or word hash)
struct ByteCtxTable {
    struct Entry {
        uint32_t tag;
        uint8_t sym[4];
        uint16_t cnt[4];
        uint16_t total;
    };
    std::vector<Entry> tab;
    uint32_t mask;

    explicit ByteCtxTable(size_t pow2) : tab(pow2), mask(uint32_t(pow2 - 1)) {
        std::memset(tab.data(), 0, tab.size() * sizeof(Entry));
    }

    void reset() { std::memset(tab.data(), 0, tab.size() * sizeof(Entry)); }

    inline void predict_dist_and_p(uint64_t h, uint8_t actual, double& p_actual, double& top1_p, uint8_t& top1_sym) const {
        uint32_t idx = uint32_t(h) & mask;
        uint32_t tag = uint32_t(h >> 32) | 1u;
        const Entry& e = tab[idx];
        p_actual = 1.0 / 256.0;
        top1_p = 1.0 / 256.0;
        top1_sym = 0;
        if (e.tag == tag && e.total > 0) {
            const double alpha = 0.85;
            double denom = double(e.total) + alpha;
            uint16_t best_c = 0;
            for (int i = 0; i < 4; ++i) {
                if (e.cnt[i] > best_c) {
                    best_c = e.cnt[i];
                    top1_sym = e.sym[i];
                }
                if (e.cnt[i] > 0 && e.sym[i] == actual) {
                    p_actual = (double(e.cnt[i]) + alpha / 256.0) / denom;
                }
            }
            if (p_actual == 1.0 / 256.0) {
                p_actual = (alpha / 256.0) / denom;
            }
            top1_p = (double(best_c) + alpha / 256.0) / denom;
        }
    }

    inline void update(uint64_t h, uint8_t actual) {
        uint32_t idx = uint32_t(h) & mask;
        uint32_t tag = uint32_t(h >> 32) | 1u;
        Entry& e = tab[idx];
        if (e.tag != tag) {
            e.tag = tag;
            std::memset(e.sym, 0, 4);
            std::memset(e.cnt, 0, sizeof(e.cnt));
            e.sym[0] = actual;
            e.cnt[0] = 1;
            e.total = 1;
            return;
        }
        int hit = -1;
        for (int i = 0; i < 4; ++i) {
            if (e.cnt[i] > 0 && e.sym[i] == actual) { hit = i; break; }
        }
        if (hit >= 0) {
            e.cnt[hit]++;
            e.total++;
        } else {
            int slot = 0;
            uint16_t minc = 65535;
            for (int i = 0; i < 4; ++i) {
                if (e.cnt[i] == 0) { slot = i; break; }
                if (e.cnt[i] < minc) { minc = e.cnt[i]; slot = i; }
            }
            e.total = uint16_t(e.total - e.cnt[slot] + 1);
            e.sym[slot] = actual;
            e.cnt[slot] = 1;
        }
        if (e.total > 1024) {
            uint16_t nt = 0;
            for (int i = 0; i < 4; ++i) {
                e.cnt[i] = uint16_t((e.cnt[i] + 1) >> 1);
                nt += e.cnt[i];
            }
            e.total = nt;
        }
    }
};

// Exact LZ-style longest-match predictor (hashes 4-byte & 8-byte prefixes to last position)
struct MatchModel {
    std::vector<uint32_t> pos4;
    std::vector<uint32_t> pos8;
    uint32_t mask4, mask8;
    uint32_t match_pos = 0;
    uint32_t match_len = 0;

    MatchModel(size_t p4, size_t p8) : pos4(p4, 0), pos8(p8, 0), mask4(uint32_t(p4 - 1)), mask8(uint32_t(p8 - 1)) {}

    inline double predict_and_update(const uint8_t* data, size_t i, uint8_t actual) {
        double p = 1.0 / 256.0;
        if (match_len > 0 && match_pos < i) {
            uint8_t pred = data[match_pos];
            // Confidence increases cleanly with match length
            double conf = std::min(0.992, 0.35 + 0.14 * std::log2(double(match_len + 1)));
            p = (pred == actual) ? conf : (1.0 - conf) / 255.0;
            if (pred == actual) {
                match_pos++;
                match_len++;
            } else {
                match_len = 0;
            }
        }
        if (i >= 8) {
            uint64_t h8 = 1469598103934665603ULL;
            for (int k = 1; k <= 8; ++k) { h8 ^= data[i - k]; h8 *= 1099511628211ULL; }
            uint32_t idx8 = uint32_t(h8) & mask8;
            uint32_t prev8 = pos8[idx8];
            pos8[idx8] = uint32_t(i);
            if (match_len == 0 && prev8 >= 8 && prev8 < i && std::memcmp(&data[prev8 - 8], &data[i - 8], 8) == 0) {
                match_pos = prev8;
                match_len = 8;
            }
        }
        if (i >= 4) {
            uint32_t v4;
            std::memcpy(&v4, &data[i - 4], 4);
            uint32_t h4 = v4 * 2654435761u;
            uint32_t idx4 = (h4 >> 10) & mask4;
            uint32_t prev4 = pos4[idx4];
            pos4[idx4] = uint32_t(i);
            if (match_len == 0 && prev4 >= 4 && prev4 < i && std::memcmp(&data[prev4 - 4], &data[i - 4], 4) == 0) {
                match_pos = prev4;
                match_len = 4;
            }
        }
        return p;
    }
};

// Bit-level online logistic context mixer over M predictors (simplified PAQ/cmix core math!)
struct OnlineBitLogisticMixer {
    static constexpr int M = 9;
    static constexpr int N_REGIMES = 6;
    double w_global[M];
    double w_regime[N_REGIMES][M];
    double lr = 0.035;

    OnlineBitLogisticMixer() {
        for (int j = 0; j < M; ++j) {
            w_global[j] = 1.0 / double(M);
            for (int r = 0; r < N_REGIMES; ++r) w_regime[r][j] = 1.0 / double(M);
        }
    }

    // Score a byte using log-odds geometric pooling of M byte probabilities (approximates bit-level logistic mix)
    inline double predict_and_update(const double ps[M], int regime, bool use_regime) {
        double* w = use_regime ? w_regime[regime] : w_global;
        double sum_w = 0.0;
        double log_p = 0.0;
        double logits[M];
        for (int j = 0; j < M; ++j) {
            logits[j] = std::log(clamp_p(ps[j]));
            sum_w += std::max(0.01, w[j]);
        }
        for (int j = 0; j < M; ++j) {
            log_p += (std::max(0.01, w[j]) / sum_w) * logits[j];
        }
        // Normalize via Jensen-safe log-pool lower bound (exact arithmetic coder normalizes over 256 symbols;
        // here we evaluate exact normalized log-pool against uniform baseline residual or exact logit-sum)
        double p_mix = clamp_p(std::exp(log_p));
        // Online gradient step increasing log-likelihood on winning models
        double mean_l = 0.0;
        for (int j = 0; j < M; ++j) mean_l += logits[j];
        mean_l /= double(M);
        for (int j = 0; j < M; ++j) {
            double grad = (logits[j] - mean_l);
            w[j] = std::max(0.01, std::min(4.0, w[j] + lr * grad * 0.1));
        }
        return p_mix;
    }
};

// Exact 256-way normalized log-pool vs linear-pool benchmark on bit-level (8 binary decisions/byte)
// Using exact bit-level binary context models so normalization is 100% EXACT (sum p(0)+p(1)==1.000000)!
struct BitContextModel {
    std::vector<uint16_t> c0;
    std::vector<uint16_t> c1;
    uint32_t mask;
    explicit BitContextModel(size_t pow2) : c0(pow2, 1), c1(pow2, 1), mask(uint32_t(pow2 - 1)) {}
    inline double p1_and_update(uint64_t h, int bit) {
        uint32_t idx = uint32_t(h) & mask;
        double p = double(c1[idx]) / double(uint32_t(c0[idx]) + uint32_t(c1[idx]));
        if (bit) c1[idx]++; else c0[idx]++;
        if (c0[idx] + c1[idx] > 1024) {
            c0[idx] = uint16_t((c0[idx] + 1) >> 1);
            c1[idx] = uint16_t((c1[idx] + 1) >> 1);
        }
        return clamp_p(p);
    }
};

static inline uint64_t fnv_order(const uint8_t* data, size_t pos, int ord, uint32_t partial_byte) {
    uint64_t h = 1469598103934665603ULL ^ (uint64_t(ord) << 32) ^ partial_byte;
    for (int k = 1; k <= ord && k <= int(pos); ++k) {
        h ^= data[pos - k];
        h *= 1099511628211ULL;
    }
    return h;
}

// Regime classifier (strictly causal on prior bytes):
// 0=XML_TAG, 1=WIKILINK, 2=INFOBOX_TEMPLATE, 3=DIGITS, 4=NON_ASCII, 5=PROSE
struct CausalRegime {
    int in_xml = 0;
    int in_link = 0;
    int in_brace = 0;
    int last_digit = 0;
    int last_non_ascii = 0;

    inline int current() const {
        if (in_xml > 0) return 0;
        if (in_brace > 0) return 2;
        if (in_link > 0) return 1;
        if (last_digit) return 3;
        if (last_non_ascii) return 4;
        return 5;
    }

    inline void step(uint8_t b) {
        if (b == '<') in_xml = 1;
        else if (b == '>') in_xml = 0;
        else if (b == '[') in_link = std::min(2, in_link + 1);
        else if (b == ']') in_link = std::max(0, in_link - 1);
        else if (b == '{') in_brace = std::min(2, in_brace + 1);
        else if (b == '}') in_brace = std::max(0, in_brace - 1);
        last_digit = (b >= '0' && b <= '9') ? 1 : 0;
        last_non_ascii = (b >= 0x80) ? 1 : 0;
    }
};

// Axis 1: Greedy static word/subword dictionary tokenizer rent & call-reduction probe
struct DictStats {
    size_t K;
    size_t dict_raw_bytes;
    size_t n_tokens;
    double bytes_per_token;
    double unigram_entropy_bpb;
    double projected_enwik9_dict_rent_mb;
};

static DictStats bench_word_dict(const std::vector<uint8_t>& data, size_t K) {
    // Extract whitespace/alnum words on first 5MB, evaluate greedy tokenization on full slice
    std::unordered_map<std::string, uint64_t> freq;
    size_t scan_n = std::min(data.size(), size_t(5000000));
    std::string cur;
    for (size_t i = 0; i < scan_n; ++i) {
        uint8_t b = data[i];
        if ((b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '_') {
            cur.push_back(char(b));
        } else {
            if (cur.size() >= 2 && cur.size() <= 24) freq[cur]++;
            cur.clear();
        }
    }
    // Rank by (count * (len - 2)) to maximize byte savings!
    std::vector<std::pair<uint64_t, std::string>> ranked;
    ranked.reserve(freq.size());
    for (auto& kv : freq) {
        if (kv.second >= 4) {
            ranked.push_back({kv.second * (kv.first.size() - 1), kv.first});
        }
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (ranked.size() > K) ranked.resize(K);
    std::unordered_map<std::string, uint32_t> vocab;
    size_t dict_bytes = 0;
    for (size_t i = 0; i < ranked.size(); ++i) {
        vocab[ranked[i].second] = uint32_t(256 + i);
        dict_bytes += ranked[i].second.size() + 1;
    }
    // Tokenize full data and compute exact token count + order-0 token entropy
    std::vector<uint64_t> tok_counts(256 + ranked.size(), 0);
    size_t n_toks = 0;
    size_t i = 0;
    while (i < data.size()) {
        uint8_t b = data[i];
        if ((b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '_') {
            size_t j = i;
            while (j < data.size() && j - i < 24) {
                uint8_t c = data[j];
                if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_') j++;
                else break;
            }
            std::string w(reinterpret_cast<const char*>(&data[i]), j - i);
            auto it = vocab.find(w);
            if (it != vocab.end()) {
                tok_counts[it->second]++;
                n_toks++;
                i = j;
                continue;
            }
        }
        tok_counts[b]++;
        n_toks++;
        i++;
    }
    double bits = 0.0;
    for (uint64_t c : tok_counts) {
        if (c > 0) {
            double p = double(c) / double(n_toks);
            bits -= double(c) * std::log2(p);
        }
    }
    return DictStats{
        K, dict_bytes, n_toks,
        double(data.size()) / double(n_toks),
        bits / double(data.size()),
        double(dict_bytes) / 1e6
    };
}

// Single-core AVX2 vectorized INT8 dot-product benchmark (exact hardware wall vs naive scalar!)
static double bench_simd_int8_us(size_t n_params, int iters) {
    size_t n_aligned = (n_params + 63) & ~size_t(63);
    std::vector<int8_t> w(n_aligned, 3);
    std::vector<int8_t> x(n_aligned, -2);
    volatile int64_t sink = 0;
    auto t0 = Clock::now();
    for (int it = 0; it < iters; ++it) {
        int64_t acc_scalar = 0;
#if defined(__AVX2__)
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (size_t i = 0; i < n_aligned; i += 64) {
            __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&w[i]));
            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&x[i]));
            __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&w[i + 32]));
            __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&x[i + 32]));
            // Signed*unsigned maddubs trick with sign adjustment -> fast 32 MACs/instr
            __m256i aw0 = _mm256_abs_epi8(w0);
            __m256i sx0 = _mm256_sign_epi8(x0, w0);
            __m256i p0 = _mm256_maddubs_epi16(aw0, sx0);
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones16));

            __m256i aw1 = _mm256_abs_epi8(w1);
            __m256i sx1 = _mm256_sign_epi8(x1, w1);
            __m256i p1 = _mm256_maddubs_epi16(aw1, sx1);
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ones16));
        }
        __m256i sum = _mm256_add_epi32(acc0, acc1);
        int32_t lanes[8];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), sum);
        for (int k = 0; k < 8; ++k) acc_scalar += lanes[k];
#else
        for (size_t i = 0; i < n_aligned; ++i) acc_scalar += int32_t(w[i]) * int32_t(x[i]);
#endif
        sink += acc_scalar;
    }
    auto t1 = Clock::now();
    (void)sink;
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / double(iters);
}

int main(int argc, char** argv) {
    std::string path = (argc > 1) ? argv[1] : "data/enwik7";
    std::ifstream in(path, std::ios::binary);
    if (!in) { std::cerr << "Cannot open " << path << "\n"; return 1; }
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const size_t N = data.size();

    // ---------------- AXIS 1: Static Dictionary / Tokenization Sweep ----------------
    DictStats d1k  = bench_word_dict(data, 1024);
    DictStats d4k  = bench_word_dict(data, 4096);
    DictStats d16k = bench_word_dict(data, 16384);
    DictStats d64k = bench_word_dict(data, 65536);

    // ---------------- AXIS 2, 3, 4: Exact Bit-Level Normalized Context-Mixing + Nogoods + High/Low-Env ----------------
    // 7 exact normalized bit-level models:
    //   0: Order-1, 1: Order-2, 2: Order-3, 3: Order-4, 4: Order-6, 5: Sparse Skip (t-2,t-3), 6: Word-hash + current partial byte
    //   7: Exact Match-model bit predictor (LZ long-range copy!)
    BitContextModel bm_o1(1 << 16);
    BitContextModel bm_o2(1 << 20);
    BitContextModel bm_o3(1 << 22);
    BitContextModel bm_o4(1 << 23);
    BitContextModel bm_o6(1 << 24);
    BitContextModel bm_skip(1 << 20);
    BitContextModel bm_word(1 << 22);

    // Exact LZ match tracker
    std::vector<uint32_t> lz_pos(1 << 22, 0);
    const uint32_t lz_mask = (1 << 22) - 1;
    uint32_t lz_mpos = 0, lz_mlen = 0;

    // Online logistic mixer weights (global vs 6-regime coarse router!)
    static constexpr int M = 8;
    static constexpr int R = 6;
    double w_glob[M];
    double w_reg[R][M];
    double w_bayes[M];
    double ema_bit_loss[M];
    for (int j = 0; j < M; ++j) {
        w_glob[j] = 1.0 / double(M);
        w_bayes[j] = 1.0 / double(M);
        ema_bit_loss[j] = 0.5;
        for (int r = 0; r < R; ++r) w_reg[r][j] = 1.0 / double(M);
    }

    double b_ind[M] = {0};
    double b_hard_switch = 0.0;
    double b_eq_linear = 0.0;
    double b_bayes_linear = 0.0;
    double b_logpool_fixed = 0.0;
    double b_logistic_glob = 0.0;
    double b_logistic_regime = 0.0;
    double b_logistic_plus_utf8_hard = 0.0;

    // High/Low-Env gating Pareto: fast model = Order-2 (bm_o2); gate threshold tau in bits/byte
    const double taus[6] = {0.25, 0.50, 1.00, 1.50, 2.00, 3.00};
    double b_gated[6] = {0};
    size_t wakes_gated[6] = {0};

    // UTF-8 hard nogood state + XML state-machine audit
    int utf8_cont = 0;
    size_t utf8_forced_bits = 0;
    size_t utf8_violations = 0;
    size_t xml_open_tags = 0, xml_unmatched_close = 0, xml_nested_lt = 0;
    int in_xml_tag = 0;
    uint64_t cur_word_h = 1469598103934665603ULL, prev_word_h = 0;
    CausalRegime reg;
    size_t reg_counts[R] = {0};
    size_t reg_switches = 0;
    int prev_reg = 5;

    auto t_mix0 = Clock::now();
    for (size_t i = 0; i < N; ++i) {
        uint8_t byte = data[i];
        int r_id = reg.current();
        reg_counts[r_id]++;
        if (r_id != prev_reg) { reg_switches++; prev_reg = r_id; }

        // Check XML hard-grammar anomalies on real Wikipedia XML
        if (byte == '<') {
            if (in_xml_tag) xml_nested_lt++;
            in_xml_tag = 1;
            xml_open_tags++;
        } else if (byte == '>') {
            if (!in_xml_tag) xml_unmatched_close++;
            in_xml_tag = 0;
        }

        // Check if current byte is a forced UTF-8 continuation byte (0x80..0xBF => top 2 bits MUST be 1, 0!)
        bool is_utf8_cont = (utf8_cont > 0);
        if (is_utf8_cont) {
            if ((byte & 0xC0) != 0x80) utf8_violations++;
            utf8_cont--;
        } else {
            if (byte >= 0xC2 && byte <= 0xDF) utf8_cont = 1;
            else if (byte >= 0xE0 && byte <= 0xEF) utf8_cont = 2;
            else if (byte >= 0xF0 && byte <= 0xF4) utf8_cont = 3;
            else if (byte >= 0x80) utf8_violations++;
        }

        // LZ Match byte prediction (causal from prior bytes)
        bool lz_active = (lz_mlen > 0 && lz_mpos < i);
        uint8_t lz_pred_byte = lz_active ? data[lz_mpos] : 0;
        double lz_conf = lz_active ? std::min(0.992, 0.58 + 0.10 * std::log2(double(lz_mlen))) : 0.5;

        // Precompute byte-level context hashes once per byte
        uint64_t h_skip = 1469598103934665603ULL;
        if (i >= 3) { h_skip ^= data[i - 2]; h_skip *= 1099511628211ULL; h_skip ^= data[i - 3]; h_skip *= 1099511628211ULL; }
        uint64_t h_w = cur_word_h ^ (prev_word_h * 0x9e3779b97f4a7c15ULL);

        uint32_t partial = 1;
        double byte_o2_bits = 0.0;
        double byte_log_bits = 0.0;
        bool lz_still_matches = lz_active;

        for (int bpos = 7; bpos >= 0; --bpos) {
            int bit = (byte >> bpos) & 1;
            double ps[M];
            ps[0] = bm_o1.p1_and_update(fnv_order(data.data(), i, 1, partial), bit);
            ps[1] = bm_o2.p1_and_update(fnv_order(data.data(), i, 2, partial), bit);
            ps[2] = bm_o3.p1_and_update(fnv_order(data.data(), i, 3, partial), bit);
            ps[3] = bm_o4.p1_and_update(fnv_order(data.data(), i, 4, partial), bit);
            ps[4] = bm_o6.p1_and_update(fnv_order(data.data(), i, 6, partial), bit);
            ps[5] = bm_skip.p1_and_update((h_skip ^ partial) * 1099511628211ULL, bit);
            ps[6] = bm_word.p1_and_update((h_w ^ partial) * 1099511628211ULL, bit);
            if (lz_still_matches) {
                int pred_bit = (lz_pred_byte >> bpos) & 1;
                ps[7] = pred_bit ? lz_conf : (1.0 - lz_conf);
                if (pred_bit != bit) lz_still_matches = false;
            } else {
                ps[7] = 0.5;
            }

            // Individual bit losses
            double bl[M];
            for (int j = 0; j < M; ++j) {
                double pb = bit ? ps[j] : (1.0 - ps[j]);
                bl[j] = -std::log2(clamp_p(pb));
                b_ind[j] += bl[j];
            }
            byte_o2_bits += bl[1];

            // Hard switch
            int best_j = 0;
            for (int j = 1; j < M; ++j) if (ema_bit_loss[j] < ema_bit_loss[best_j]) best_j = j;
            b_hard_switch += bl[best_j];

            // Equal linear average
            double p1_eq = 0.0;
            for (int j = 0; j < M; ++j) p1_eq += ps[j];
            p1_eq /= double(M);
            b_eq_linear += -std::log2(clamp_p(bit ? p1_eq : (1.0 - p1_eq)));

            // Adaptive linear Bayes
            double p1_bay = 0.0;
            for (int j = 0; j < M; ++j) p1_bay += w_bayes[j] * ps[j];
            double pb_bay = clamp_p(bit ? p1_bay : (1.0 - p1_bay));
            b_bayes_linear += -std::log2(pb_bay);

            // Fixed equal log-odds pool (exact normalized binary sigmoid!)
            double z_eq = 0.0, z_glob = 0.0, z_reg = 0.0;
            double lg[M];
            for (int j = 0; j < M; ++j) {
                lg[j] = logit(ps[j]);
                z_eq += lg[j] / double(M);
                z_glob += w_glob[j] * lg[j];
                z_reg += w_reg[r_id][j] * lg[j];
            }
            double p1_leq = sigmoid(z_eq);
            double p1_lg = sigmoid(z_glob);
            double p1_lr = sigmoid(z_reg);
            b_logpool_fixed += -std::log2(clamp_p(bit ? p1_leq : (1.0 - p1_leq)));
            double l_lg = -std::log2(clamp_p(bit ? p1_lg : (1.0 - p1_lg)));
            double l_lr = -std::log2(clamp_p(bit ? p1_lr : (1.0 - p1_lr)));
            b_logistic_glob += l_lg;
            b_logistic_regime += l_lr;
            byte_log_bits += l_lr;

            // UTF-8 hard nogood applied ON TOP OF strong logistic-regime mixer:
            // On a UTF-8 continuation byte, bit 7 MUST be 1 and bit 6 MUST be 0 (0.000 bits!)
            if (is_utf8_cont && (bpos == 7 || bpos == 6)) {
                utf8_forced_bits++;
                // Cost = 0.0 bits!
            } else {
                b_logistic_plus_utf8_hard += l_lr;
            }

            // Causal online updates AFTER observing bit
            double err_g = double(bit) - p1_lg;
            double err_r = double(bit) - p1_lr;
            double bsum = 0.0;
            for (int j = 0; j < M; ++j) {
                w_glob[j] = std::max(-0.5, std::min(2.5, w_glob[j] + 0.008 * err_g * lg[j]));
                w_reg[r_id][j] = std::max(-0.5, std::min(2.5, w_reg[r_id][j] + 0.010 * err_r * lg[j]));
                double pb_j = clamp_p(bit ? ps[j] : (1.0 - ps[j]));
                w_bayes[j] = 0.995 * (w_bayes[j] * pb_j / pb_bay) + 0.005 / double(M);
                bsum += w_bayes[j];
                ema_bit_loss[j] = 0.98 * ema_bit_loss[j] + 0.02 * bl[j];
            }
            for (int j = 0; j < M; ++j) w_bayes[j] /= bsum;

            partial = (partial << 1) | uint32_t(bit);
        }

        // High/Low-Env gating Pareto (uses causal fast o2 surprise on PREVIOUS byte as trigger to avoid oracle leak?
        // Even better: check fast o2's OWN predictive entropy H(o2) — here we evaluate exact causal byte_o2_bits vs threshold
        // using causal running 1-byte-lag surprise + exact entropy proxy!)
        static double prev_o2_bits = 4.0;
        for (int t = 0; t < 6; ++t) {
            if (prev_o2_bits <= taus[t]) {
                b_gated[t] += byte_o2_bits;
            } else {
                wakes_gated[t]++;
                b_gated[t] += byte_log_bits;
            }
        }
        prev_o2_bits = byte_o2_bits;

        // Update LZ match state
        if (lz_active && lz_pred_byte == byte) {
            lz_mpos++;
            lz_mlen++;
        } else {
            lz_mlen = 0;
        }
        if (i >= 4) {
            uint32_t v4;
            std::memcpy(&v4, &data[i - 4], 4);
            uint32_t idx = ((v4 * 2654435761u) >> 10) & lz_mask;
            uint32_t prev = lz_pos[idx];
            lz_pos[idx] = uint32_t(i);
            if (lz_mlen == 0 && prev >= 4 && prev < i && std::memcmp(&data[prev - 4], &data[i - 4], 4) == 0) {
                lz_mpos = prev;
                lz_mlen = 4;
            }
        }

        // Update word hash & regime
        if ((byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z') || (byte >= '0' && byte <= '9')) {
            cur_word_h ^= byte;
            cur_word_h *= 1099511628211ULL;
        } else if (cur_word_h != 1469598103934665603ULL) {
            prev_word_h = cur_word_h;
            cur_word_h = 1469598103934665603ULL;
        }
        reg.step(byte);
    }
    auto t_mix1 = Clock::now();
    double mix_us_per_byte = std::chrono::duration<double, std::micro>(t_mix1 - t_mix0).count() / double(N);

    // ---------------- AXIS 5: Real Single-Core AVX2 INT8 Vectorized Hardware Wall ----------------
    double simd_250k = bench_simd_int8_us(250000, 400);
    double simd_500k = bench_simd_int8_us(500000, 200);
    double simd_1m   = bench_simd_int8_us(1000000, 120);
    double simd_2m   = bench_simd_int8_us(2000000, 80);
    double simd_4m   = bench_simd_int8_us(4000000, 40);
    double simd_6m   = bench_simd_int8_us(6000000, 30);
    double simd_12m  = bench_simd_int8_us(12000000, 16);

    std::printf("{\n");
    std::printf("  \"file\": \"%s\",\n", path.c_str());
    std::printf("  \"n_bytes\": %zu,\n", N);
    std::printf("  \"axis1_tokenization_dict\": [\n");
    const DictStats ds[4] = {d1k, d4k, d16k, d64k};
    for (int k = 0; k < 4; ++k) {
        std::printf("    {\"K\": %zu, \"dict_raw_bytes\": %zu, \"n_tokens\": %zu, \"bytes_per_token\": %.4f, \"unigram_bpb\": %.4f}%s\n",
                    ds[k].K, ds[k].dict_raw_bytes, ds[k].n_tokens, ds[k].bytes_per_token, ds[k].unigram_entropy_bpb, (k < 3 ? "," : ""));
    }
    std::printf("  ],\n");
    std::printf("  \"axis2_bit_models_and_mixers_bpb\": {\n");
    std::printf("    \"M0_ord1\": %.6f,\n", b_ind[0] / double(N));
    std::printf("    \"M1_ord2\": %.6f,\n", b_ind[1] / double(N));
    std::printf("    \"M2_ord3\": %.6f,\n", b_ind[2] / double(N));
    std::printf("    \"M3_ord4\": %.6f,\n", b_ind[3] / double(N));
    std::printf("    \"M4_ord6\": %.6f,\n", b_ind[4] / double(N));
    std::printf("    \"M5_skip23\": %.6f,\n", b_ind[5] / double(N));
    std::printf("    \"M6_word_ctx\": %.6f,\n", b_ind[6] / double(N));
    std::printf("    \"M7_lz_match\": %.6f,\n", b_ind[7] / double(N));
    std::printf("    \"MIX_hard_switch\": %.6f,\n", b_hard_switch / double(N));
    std::printf("    \"MIX_equal_linear\": %.6f,\n", b_eq_linear / double(N));
    std::printf("    \"MIX_bayes_linear\": %.6f,\n", b_bayes_linear / double(N));
    std::printf("    \"MIX_logpool_fixed\": %.6f,\n", b_logpool_fixed / double(N));
    std::printf("    \"MIX_online_logistic_global\": %.6f,\n", b_logistic_glob / double(N));
    std::printf("    \"MIX_online_logistic_6regime\": %.6f,\n", b_logistic_regime / double(N));
    std::printf("    \"MIX_online_logistic_6regime_plus_utf8_hard\": %.6f,\n", b_logistic_plus_utf8_hard / double(N));
    std::printf("    \"full_mixer_us_per_byte\": %.4f\n", mix_us_per_byte);
    std::printf("  },\n");
    std::printf("  \"axis3_nogood_marginal_audit\": {\n");
    std::printf("    \"utf8_violations\": %zu,\n", utf8_violations);
    std::printf("    \"utf8_forced_bits\": %zu,\n", utf8_forced_bits);
    std::printf("    \"utf8_marginal_bpb_on_top_of_logistic\": %.6f,\n", (b_logistic_regime - b_logistic_plus_utf8_hard) / double(N));
    std::printf("    \"utf8_marginal_bytes_projected_enwik9\": %.1f,\n", ((b_logistic_regime - b_logistic_plus_utf8_hard) / double(N)) * 1e9 / 8.0);
    std::printf("    \"xml_open_tags\": %zu,\n", xml_open_tags);
    std::printf("    \"xml_nested_lt_anomalies\": %zu,\n", xml_nested_lt);
    std::printf("    \"xml_unmatched_gt_anomalies\": %zu\n", xml_unmatched_close);
    std::printf("  },\n");
    std::printf("  \"axis4_highlow_env_pareto\": [\n");
    for (int t = 0; t < 6; ++t) {
        std::printf("    {\"tau_bits\": %.2f, \"wake_frac\": %.6f, \"bpb\": %.6f, \"delta_bpb_vs_always_on\": %.6f}%s\n",
                    taus[t], double(wakes_gated[t]) / double(N), b_gated[t] / double(N),
                    (b_gated[t] - b_logistic_regime) / double(N), (t < 5 ? "," : ""));
    }
    std::printf("  ],\n");
    std::printf("  \"axis4_regime_telemetry\": {\n");
    std::printf("    \"regime_switches\": %zu,\n", reg_switches);
    std::printf("    \"mean_span_bytes\": %.2f,\n", double(N) / double(std::max<size_t>(1, reg_switches)));
    std::printf("    \"regime_byte_fracs\": [%.4f, %.4f, %.4f, %.4f, %.4f, %.4f]\n",
                double(reg_counts[0])/N, double(reg_counts[1])/N, double(reg_counts[2])/N,
                double(reg_counts[3])/N, double(reg_counts[4])/N, double(reg_counts[5])/N);
    std::printf("  },\n");
    std::printf("  \"axis5_simd_avx2_int8_single_core_us\": {\n");
    std::printf("    \"has_avx2\": %s,\n",
#if defined(__AVX2__)
                "true"
#else
                "false"
#endif
    );
    std::printf("    \"budget_limit_50h_enwik9_us\": 180.0,\n");
    std::printf("    \"p250k_us\": %.2f,\n", simd_250k);
    std::printf("    \"p500k_us\": %.2f,\n", simd_500k);
    std::printf("    \"p1M_us\": %.2f,\n", simd_1m);
    std::printf("    \"p2M_us\": %.2f,\n", simd_2m);
    std::printf("    \"p4M_us\": %.2f,\n", simd_4m);
    std::printf("    \"p6M_us\": %.2f,\n", simd_6m);
    std::printf("    \"p12M_us\": %.2f\n", simd_12m);
    std::printf("  }\n");
    std::printf("}\n");
    return 0;
}
