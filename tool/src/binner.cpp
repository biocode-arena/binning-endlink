#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// Minimal zlib interface loaded dynamically via dlopen("libz.so.1", RTLD_LAZY)
struct z_stream_min {
    const unsigned char* next_in;
    unsigned int avail_in;
    unsigned long total_in;
    unsigned char* next_out;
    unsigned int avail_out;
    unsigned long total_out;
    const char* msg;
    void* state;
    void* zalloc;
    void* zfree;
    void* opaque;
    int data_type;
    unsigned long adler;
    unsigned long reserved;
};

using inflateInit2_fn = int (*)(z_stream_min*, int, const char*, int);
using inflate_fn = int (*)(z_stream_min*, int);
using inflateEnd_fn = int (*)(z_stream_min*);

struct ZlibApi {
    void* handle = nullptr;
    inflateInit2_fn init2 = nullptr;
    inflate_fn infl = nullptr;
    inflateEnd_fn end = nullptr;
    bool ok = false;

    ZlibApi() {
        const char* libs[] = {"libz.so.1", "/usr/lib/x86_64-linux-gnu/libz.so.1", "libz.so"};
        for (const char* name : libs) {
            handle = dlopen(name, RTLD_LAZY);
            if (handle) break;
        }
        if (handle) {
            init2 = reinterpret_cast<inflateInit2_fn>(dlsym(handle, "inflateInit2_"));
            infl = reinterpret_cast<inflate_fn>(dlsym(handle, "inflate"));
            end = reinterpret_cast<inflateEnd_fn>(dlsym(handle, "inflateEnd"));
            if (init2 && infl && end) ok = true;
        }
    }
    ~ZlibApi() {
        if (handle) dlclose(handle);
    }

    int decompress_raw_deflate(const unsigned char* src, size_t src_len, unsigned char* dst, size_t dst_cap) const {
        if (!ok) return -1;
        z_stream_min strm;
        std::memset(&strm, 0, sizeof(strm));
        strm.next_in = src;
        strm.avail_in = static_cast<unsigned int>(src_len);
        strm.next_out = dst;
        strm.avail_out = static_cast<unsigned int>(dst_cap);
        const char* ver[] = {"1.3.2", "1.3.1", "1.3", "1.2.13", "1.2.11"};
        int ret = -1;
        for (const char* v : ver) {
            ret = init2(&strm, -15, v, static_cast<int>(sizeof(z_stream_min)));
            if (ret == 0) break;
        }
        if (ret != 0) return -1;
        ret = infl(&strm, 4); // Z_FINISH = 4
        int out_bytes = static_cast<int>(strm.total_out);
        end(&strm);
        return (ret == 1 || ret == 0) ? out_bytes : -1;
    }
};

constexpr int N_K4 = 136;
constexpr int N_K5 = 512;
constexpr int EMB_4_DIM = 3 * N_K4; // 408
constexpr int EMB_DIM = EMB_4_DIM + N_K5; // 920

struct KmerTables {
    int k4_map[256];
    int k5_map[1024];
    int8_t base_map[256];
    char rc_char[256];

    KmerTables() {
        std::memset(base_map, -1, sizeof(base_map));
        std::memset(rc_char, 'N', sizeof(rc_char));
        base_map['A'] = base_map['a'] = 0;
        base_map['C'] = base_map['c'] = 1;
        base_map['G'] = base_map['g'] = 2;
        base_map['T'] = base_map['t'] = 3;
        rc_char['A'] = rc_char['a'] = 'T';
        rc_char['C'] = rc_char['c'] = 'G';
        rc_char['G'] = rc_char['g'] = 'C';
        rc_char['T'] = rc_char['t'] = 'A';

        auto build_canon = [](int k, int* table) {
            std::unordered_map<int, int> canon_to_idx;
            int next_idx = 0;
            int total = 1 << (2 * k);
            for (int x = 0; x < total; ++x) {
                int rc = 0;
                int tmp = x;
                for (int i = 0; i < k; ++i) {
                    int b = tmp & 3;
                    rc = (rc << 2) | (3 - b);
                    tmp >>= 2;
                }
                int c = std::min(x, rc);
                auto it = canon_to_idx.find(c);
                if (it == canon_to_idx.end()) {
                    canon_to_idx[c] = next_idx;
                    table[x] = next_idx++;
                } else {
                    table[x] = it->second;
                }
            }
        };
        build_canon(4, k4_map);
        build_canon(5, k5_map);
    }
};

inline float dot_emb4(const float* a, const float* b) {
    float sum = 0.0f;
    #pragma omp simd reduction(+:sum)
    for (int d = 0; d < EMB_4_DIM; ++d) {
        sum += a[d] * b[d];
    }
    return sum;
}

inline float dot_emb5(const float* a, const float* b) {
    float sum = 0.0f;
    #pragma omp simd reduction(+:sum)
    for (int d = EMB_4_DIM; d < EMB_DIM; ++d) {
        sum += a[d] * b[d];
    }
    return sum;
}

inline float dot_emb(const float* a, const float* b) {
    float sum = 0.0f;
    #pragma omp simd reduction(+:sum)
    for (int d = 0; d < EMB_DIM; ++d) {
        sum += a[d] * b[d];
    }
    return sum;
}

inline float comp_dist_from_emb(const float* a, const float* b) {
    float sim = dot_emb(a, b);
    float d2 = 2.0f - 2.0f * sim;
    return d2 > 0.0f ? std::sqrt(d2) : 0.0f;
}

struct GraphEdge {
    int to;
    float weight;
};

struct BaiRefIndex {
    uint64_t min_voff = 0;
    std::vector<uint64_t> intervals;
};

std::vector<BaiRefIndex> parse_bai_file(const std::string& path) {
    std::vector<BaiRefIndex> res;
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return res;
    char magic[4];
    if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "BAI\x01", 4) != 0) {
        std::fclose(fp);
        return res;
    }
    int32_t n_ref = 0;
    if (std::fread(&n_ref, 4, 1, fp) != 1 || n_ref <= 0) {
        std::fclose(fp);
        return res;
    }
    res.resize(n_ref);
    for (int32_t r = 0; r < n_ref; ++r) {
        int32_t n_bin = 0;
        if (std::fread(&n_bin, 4, 1, fp) != 1) break;
        uint64_t min_v = UINT64_MAX;
        for (int32_t b = 0; b < n_bin; ++b) {
            uint32_t bin_id = 0;
            int32_t n_chunk = 0;
            if (std::fread(&bin_id, 4, 1, fp) != 1) break;
            if (std::fread(&n_chunk, 4, 1, fp) != 1) break;
            if (bin_id == 37450) {
                std::fseek(fp, 16L * n_chunk, SEEK_CUR);
            } else {
                for (int32_t c = 0; c < n_chunk; ++c) {
                    uint64_t cbeg = 0, cend = 0;
                    if (std::fread(&cbeg, 8, 1, fp) != 1) break;
                    if (std::fread(&cend, 8, 1, fp) != 1) break;
                    if (cbeg < min_v) min_v = cbeg;
                }
            }
        }
        int32_t n_intv = 0;
        if (std::fread(&n_intv, 4, 1, fp) != 1) break;
        res[r].min_voff = (min_v == UINT64_MAX) ? 0 : min_v;
        if (n_intv > 0) {
            res[r].intervals.resize(n_intv);
            if (std::fread(res[r].intervals.data(), 8, n_intv, fp) != static_cast<size_t>(n_intv)) break;
        }
    }
    std::fclose(fp);
    return res;
}

uint64_t pack_pair(int a, int b) {
    if (a > b) std::swap(a, b);
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
}

void extract_bam_links_all(
    const std::vector<std::string>& bam_paths,
    const std::unordered_map<std::string, int>& name_to_idx,
    const ZlibApi& zlib_api,
    std::unordered_map<uint64_t, int>& out_links
) {
    if (!zlib_api.ok || bam_paths.empty()) return;
    constexpr int W = 1500;
    constexpr int MAX_BLOCKS_PER_WIN = 6;

    int n_bams = static_cast<int>(bam_paths.size());
    std::vector<std::unordered_map<uint64_t, int>> local_links(n_bams);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int b_idx = 0; b_idx < n_bams; ++b_idx) {
        const std::string& bam_path = bam_paths[b_idx];
        std::string bai_path = bam_path + ".bai";
        std::vector<BaiRefIndex> ref_intvs = parse_bai_file(bai_path);
        if (ref_intvs.empty() && bam_path.size() > 4) {
            bai_path = bam_path.substr(0, bam_path.size() - 4) + ".bai";
            ref_intvs = parse_bai_file(bai_path);
        }
        if (ref_intvs.empty()) continue;

        FILE* fp = std::fopen(bam_path.c_str(), "rb");
        if (!fp) continue;

        std::vector<unsigned char> cbuf(65536);
        std::vector<unsigned char> ubuf(65536);
        uint64_t cached_boff = UINT64_MAX;
        int cached_ulen = 0;
        uint64_t cached_next_boff = 0;

        auto read_bgzf_block = [&](uint64_t boff, std::vector<unsigned char>& dst, uint64_t& next_boff) -> int {
            if (boff == cached_boff && cached_ulen > 0) {
                dst.assign(ubuf.begin(), ubuf.begin() + cached_ulen);
                next_boff = cached_next_boff;
                return cached_ulen;
            }
            if (std::fseek(fp, static_cast<long>(boff), SEEK_SET) != 0) return 0;
            unsigned char hdr[18];
            if (std::fread(hdr, 1, 18, fp) != 18) return 0;
            uint16_t bsize = 0;
            std::memcpy(&bsize, hdr + 16, 2);
            if (bsize < 25) return 0;
            size_t clen = static_cast<size_t>(bsize) - 18 - 8 + 1;
            if (std::fread(cbuf.data(), 1, clen, fp) != clen) return 0;
            int ulen = zlib_api.decompress_raw_deflate(cbuf.data(), clen, ubuf.data(), ubuf.size());
            if (ulen <= 0) return 0;
            cached_boff = boff;
            cached_ulen = ulen;
            cached_next_boff = boff + bsize + 1;
            next_boff = cached_next_boff;
            dst.assign(ubuf.begin(), ubuf.begin() + ulen);
            return ulen;
        };

        // Read BAM header
        std::vector<unsigned char> stream_buf;
        std::vector<unsigned char> tmp_block;
        uint64_t cur_boff = 0;
        while (stream_buf.size() < 65536) {
            uint64_t next_boff = 0;
            int ulen = read_bgzf_block(cur_boff, tmp_block, next_boff);
            if (ulen <= 0) break;
            stream_buf.insert(stream_buf.end(), tmp_block.begin(), tmp_block.end());
            cur_boff = next_boff;
            if (stream_buf.size() >= 12) {
                uint32_t l_text = 0;
                std::memcpy(&l_text, stream_buf.data() + 4, 4);
                if (stream_buf.size() >= 12 + l_text) break;
            }
        }
        if (stream_buf.size() < 12) {
            std::fclose(fp);
            continue;
        }
        uint32_t l_text = 0;
        std::memcpy(&l_text, stream_buf.data() + 4, 4);
        while (stream_buf.size() < 12 + l_text) {
            uint64_t next_boff = 0;
            int ulen = read_bgzf_block(cur_boff, tmp_block, next_boff);
            if (ulen <= 0) break;
            stream_buf.insert(stream_buf.end(), tmp_block.begin(), tmp_block.end());
            cur_boff = next_boff;
        }
        if (stream_buf.size() < 12 + l_text) {
            std::fclose(fp);
            continue;
        }
        uint32_t n_ref = 0;
        std::memcpy(&n_ref, stream_buf.data() + 8 + l_text, 4);
        size_t pos = 12 + l_text;
        std::vector<std::pair<int, int32_t>> ref_info(n_ref, {-1, 0});
        for (uint32_t r = 0; r < n_ref; ++r) {
            while (pos + 8 > stream_buf.size()) {
                uint64_t next_boff = 0;
                int ulen = read_bgzf_block(cur_boff, tmp_block, next_boff);
                if (ulen <= 0) break;
                stream_buf.insert(stream_buf.end(), tmp_block.begin(), tmp_block.end());
                cur_boff = next_boff;
            }
            if (pos + 8 > stream_buf.size()) break;
            uint32_t l_name = 0;
            std::memcpy(&l_name, stream_buf.data() + pos, 4);
            while (pos + 8 + l_name > stream_buf.size()) {
                uint64_t next_boff = 0;
                int ulen = read_bgzf_block(cur_boff, tmp_block, next_boff);
                if (ulen <= 0) break;
                stream_buf.insert(stream_buf.end(), tmp_block.begin(), tmp_block.end());
                cur_boff = next_boff;
            }
            if (pos + 8 + l_name > stream_buf.size()) break;
            std::string rname(reinterpret_cast<const char*>(stream_buf.data() + pos + 4), l_name > 0 ? l_name - 1 : 0);
            int32_t l_ref = 0;
            std::memcpy(&l_ref, stream_buf.data() + pos + 4 + l_name, 4);
            auto it = name_to_idx.find(rname);
            ref_info[r] = {it != name_to_idx.end() ? it->second : -1, l_ref};
            pos += 8 + l_name;
        }

        // Scan start/end windows of each reference contig
        struct WinSpec {
            uint64_t voff;
            int32_t beg;
            int32_t end;
        };
        std::vector<unsigned char> local_buf;
        for (uint32_t r = 0; r < n_ref && r < ref_intvs.size(); ++r) {
            int c_idx = ref_info[r].first;
            int32_t l_ref = ref_info[r].second;
            if (c_idx < 0 || l_ref <= 0) continue;
            const auto& bi = ref_intvs[r];
            if (bi.intervals.empty() && bi.min_voff == 0) continue;

            WinSpec wins[2];
            int n_wins = 0;
            uint64_t v0 = 0;
            for (uint64_t v : bi.intervals) {
                if (v != 0) { v0 = v; break; }
            }
            if (v0 == 0) v0 = bi.min_voff;
            if (v0 != 0) {
                wins[n_wins++] = {v0, 0, std::min<int32_t>(l_ref, W)};
            }
            if (l_ref > W && !bi.intervals.empty()) {
                int idx = std::max(0, (l_ref - W) / 16384);
                uint64_t ve = 0;
                for (int k_i = std::min<int>(idx, static_cast<int>(bi.intervals.size()) - 1); k_i >= 0; --k_i) {
                    if (bi.intervals[k_i] != 0) {
                        ve = bi.intervals[k_i];
                        break;
                    }
                }
                if (ve != 0 && (n_wins == 0 || ve != wins[0].voff || l_ref > 2 * W)) {
                    wins[n_wins++] = {ve, std::max<int32_t>(0, l_ref - W), l_ref};
                }
            }

            for (int w_i = 0; w_i < n_wins; ++w_i) {
                uint64_t boff = wins[w_i].voff >> 16;
                uint32_t uoff = static_cast<uint32_t>(wins[w_i].voff & 0xFFFF);
                uint64_t next_boff = 0;
                int ulen = read_bgzf_block(boff, tmp_block, next_boff);
                if (ulen <= static_cast<int>(uoff)) continue;
                local_buf.assign(tmp_block.begin() + uoff, tmp_block.end());
                size_t lpos = 0;
                int blocks_read = 1;

                while (true) {
                    while (lpos + 4 > local_buf.size()) {
                        if (next_boff == 0 || blocks_read >= MAX_BLOCKS_PER_WIN) break;
                        int u2 = read_bgzf_block(next_boff, tmp_block, next_boff);
                        if (u2 <= 0) { next_boff = 0; break; }
                        blocks_read++;
                        local_buf.erase(local_buf.begin(), local_buf.begin() + lpos);
                        lpos = 0;
                        local_buf.insert(local_buf.end(), tmp_block.begin(), tmp_block.end());
                    }
                    if (lpos + 4 > local_buf.size()) break;
                    uint32_t block_size = 0;
                    std::memcpy(&block_size, local_buf.data() + lpos, 4);
                    if (block_size < 32 || block_size > 1000000) break;
                    while (lpos + 4 + block_size > local_buf.size()) {
                        if (next_boff == 0 || blocks_read >= MAX_BLOCKS_PER_WIN) break;
                        int u2 = read_bgzf_block(next_boff, tmp_block, next_boff);
                        if (u2 <= 0) { next_boff = 0; break; }
                        blocks_read++;
                        local_buf.erase(local_buf.begin(), local_buf.begin() + lpos);
                        lpos = 0;
                        local_buf.insert(local_buf.end(), tmp_block.begin(), tmp_block.end());
                    }
                    if (lpos + 4 + block_size > local_buf.size()) break;

                    const unsigned char* rec = local_buf.data() + lpos + 4;
                    lpos += 4 + block_size;

                    int32_t r_refID = 0, pos_0 = 0, next_refID = 0, next_pos = 0;
                    std::memcpy(&r_refID, rec + 0, 4);
                    std::memcpy(&pos_0, rec + 4, 4);
                    uint8_t mapq = rec[9];
                    uint16_t flag = 0;
                    std::memcpy(&flag, rec + 14, 2);
                    std::memcpy(&next_refID, rec + 20, 4);
                    std::memcpy(&next_pos, rec + 24, 4);

                    if (r_refID != static_cast<int32_t>(r)) {
                        if (r_refID > static_cast<int32_t>(r) || r_refID < 0) break;
                        continue;
                    }
                    if (pos_0 >= wins[w_i].end) break;
                    if (pos_0 < wins[w_i].beg) continue;

                    if (next_refID >= 0 && next_refID != r_refID &&
                        static_cast<uint32_t>(next_refID) < n_ref &&
                        (flag & 2304) == 0 && mapq >= 15) {
                        int c2_idx = ref_info[next_refID].first;
                        int32_t l2 = ref_info[next_refID].second;
                        if (c2_idx >= 0 && c2_idx != c_idx && (next_pos < W || next_pos > l2 - W)) {
                            local_links[b_idx][pack_pair(c_idx, c2_idx)] += 1;
                        }
                    }
                }
            }
        }
        std::fclose(fp);
    }

    for (const auto& m : local_links) {
        for (const auto& kv : m) {
            out_links[kv.first] += kv.second;
        }
    }
}

void extract_assembly_overlaps(
    const std::vector<std::string>& seqs,
    const KmerTables& tables,
    std::unordered_map<uint64_t, int>& out_overlaps
) {
    constexpr int K_SEED = 16;
    constexpr int MIN_OVL = 30;
    constexpr int MAX_OVL = 160;
    int N = static_cast<int>(seqs.size());

    std::vector<std::string> rc_seqs(N);
    #pragma omp parallel for schedule(dynamic, 256)
    for (int i = 0; i < N; ++i) {
        const std::string& s = seqs[i];
        std::string rc(s.size(), 'N');
        for (size_t p = 0; p < s.size(); ++p) {
            rc[s.size() - 1 - p] = tables.rc_char[static_cast<unsigned char>(s[p])];
        }
        rc_seqs[i] = std::move(rc);
    }

    auto encode16 = [&](const char* ptr, uint32_t& out_val) -> bool {
        uint32_t v = 0;
        for (int k = 0; k < K_SEED; ++k) {
            int8_t b = tables.base_map[static_cast<unsigned char>(ptr[k])];
            if (b < 0) return false;
            v = (v << 2) | static_cast<uint32_t>(b);
        }
        out_val = v;
        return true;
    };

    std::unordered_map<uint32_t, std::vector<uint32_t>> prefix_map;
    prefix_map.reserve(N * 2);
    for (int i = 0; i < N; ++i) {
        if (static_cast<int>(seqs[i].size()) < MIN_OVL) continue;
        uint32_t h0 = 0, h1 = 0;
        if (encode16(seqs[i].data(), h0)) {
            prefix_map[h0].push_back(static_cast<uint32_t>(i << 1));
        }
        if (encode16(rc_seqs[i].data(), h1)) {
            prefix_map[h1].push_back(static_cast<uint32_t>((i << 1) | 1));
        }
    }

    int n_threads = omp_get_max_threads();
    std::vector<std::unordered_map<uint64_t, int>> thread_ovls(n_threads);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        auto& local_map = thread_ovls[tid];

        #pragma omp for schedule(dynamic, 128)
        for (int i = 0; i < N; ++i) {
            int L = static_cast<int>(seqs[i].size());
            if (L < MIN_OVL) continue;
            for (int strand_i = 0; strand_i < 2; ++strand_i) {
                const std::string& si = (strand_i == 0) ? seqs[i] : rc_seqs[i];
                int max_k = std::min(L, MAX_OVL);
                for (int k = MIN_OVL; k <= max_k; ++k) {
                    uint32_t seed = 0;
                    if (!encode16(si.data() + (L - k), seed)) continue;
                    auto it = prefix_map.find(seed);
                    if (it == prefix_map.end()) continue;
                    // Skip ultra-repetitive 16-mer seeds (> 64 hits) to avoid quadratic blowup on poly-A/repeats
                    if (it->second.size() > 64) continue;
                    const char* suf = si.data() + (L - k);
                    for (uint32_t packed_j : it->second) {
                        int j = static_cast<int>(packed_j >> 1);
                        if (i == j) continue;
                        int strand_j = static_cast<int>(packed_j & 1);
                        const std::string& sj = (strand_j == 0) ? seqs[j] : rc_seqs[j];
                        if (static_cast<int>(sj.size()) >= k &&
                            std::memcmp(sj.data(), suf, k) == 0) {
                            uint64_t key = pack_pair(i, j);
                            int& cur = local_map[key];
                            if (k > cur) cur = k;
                        }
                    }
                }
            }
        }
    }

    for (const auto& m : thread_ovls) {
        for (const auto& kv : m) {
            int& cur = out_overlaps[kv.first];
            if (kv.second > cur) cur = kv.second;
        }
    }
}

struct ClusterStats {
    std::vector<float> emb;
    std::vector<float> log_depth;
    std::vector<float> log_shape;
    std::vector<float> l1_prof;
    std::vector<float> mean_depth;
    std::vector<float> se_depth;
    float tot_depth = 0.0f;
    float gc = 0.5f;
    double total_bp = 0.0;
};

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <contigs.fna> <depth.tsv> <bams_manifest|-> <out.tsv> [threads]\n", argv[0]);
        return 1;
    }
    std::string contigs_path = argv[1];
    std::string depth_path = argv[2];
    std::string bams_manifest = argv[3];
    std::string out_path = argv[4];
    int num_threads = (argc >= 6) ? std::max(1, std::atoi(argv[5])) : 8;
    omp_set_num_threads(num_threads);

    KmerTables ktables;
    ZlibApi zlib_api;

    // 1. Parse depth.tsv first to establish canonical contig order and sample depths
    std::vector<std::string> names;
    std::unordered_map<std::string, int> name_to_idx;
    std::vector<float> depth_flat;
    std::vector<float> var_flat;
    int M = 0;

    {
        std::ifstream df(depth_path);
        if (!df) {
            std::fprintf(stderr, "Error opening depth file: %s\n", depth_path.c_str());
            return 1;
        }
        std::string line;
        if (std::getline(df, line)) {
            // Count columns from header: contigName, contigLen, totalAvgDepth, then 2 cols per sample
            int n_tabs = 0;
            for (char c : line) if (c == '\t') n_tabs++;
            int n_cols = n_tabs + 1;
            M = std::max(0, (n_cols - 3) / 2);
        }
        while (std::getline(df, line)) {
            if (line.empty()) continue;
            const char* p = line.c_str();
            const char* end = p + line.size();
            // col 0: contigName
            const char* t1 = static_cast<const char*>(std::memchr(p, '\t', end - p));
            if (!t1) continue;
            std::string cname(p, t1 - p);
            int idx = static_cast<int>(names.size());
            names.push_back(cname);
            name_to_idx[cname] = idx;

            // Skip col 1 (contigLen) and col 2 (totalAvgDepth)
            p = t1 + 1;
            for (int skip = 0; skip < 2 && p < end; ++skip) {
                const char* tn = static_cast<const char*>(std::memchr(p, '\t', end - p));
                p = tn ? (tn + 1) : end;
            }
            for (int s = 0; s < M; ++s) {
                char* next_p = nullptr;
                float d_val = (p < end) ? std::strtof(p, &next_p) : 0.0f;
                p = (next_p && next_p < end) ? (next_p + 1) : end;
                float v_val = (p < end) ? std::strtof(p, &next_p) : 0.0f;
                p = (next_p && next_p < end) ? (next_p + 1) : end;
                depth_flat.push_back(std::max(0.0f, d_val));
                var_flat.push_back(std::max(0.0f, v_val));
            }
        }
    }

    int N = static_cast<int>(names.size());
    if (N == 0) {
        FILE* out_fp = std::fopen(out_path.c_str(), "w");
        if (out_fp) std::fclose(out_fp);
        return 0;
    }

    // 2. Parse contigs.fna
    std::vector<std::string> seqs(N);
    {
        std::ifstream cf(contigs_path);
        if (!cf) {
            std::fprintf(stderr, "Error opening contigs file: %s\n", contigs_path.c_str());
            return 1;
        }
        std::string line;
        int cur_idx = -1;
        while (std::getline(cf, line)) {
            if (line.empty()) continue;
            if (line.back() == '\r') line.pop_back();
            if (line[0] == '>') {
                size_t sp = 1;
                while (sp < line.size() && line[sp] != ' ' && line[sp] != '\t') ++sp;
                std::string cname = line.substr(1, sp - 1);
                auto it = name_to_idx.find(cname);
                if (it != name_to_idx.end()) {
                    cur_idx = it->second;
                } else {
                    cur_idx = -1;
                }
            } else if (cur_idx >= 0) {
                seqs[cur_idx] += line;
            }
        }
    }

    std::vector<double> lens(N, 0.0);
    for (int i = 0; i < N; ++i) {
        lens[i] = static_cast<double>(seqs[i].size());
    }

    // 3. Parse bams manifest
    std::vector<std::string> bam_paths;
    if (bams_manifest != "-") {
        std::ifstream bf(bams_manifest);
        if (bf) {
            std::string m_dir = ".";
            size_t slash = bams_manifest.find_last_of('/');
            if (slash != std::string::npos) {
                m_dir = bams_manifest.substr(0, slash);
            }
            std::string line;
            while (std::getline(bf, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty() || line == "-") continue;
                if (line[0] == '/') {
                    bam_paths.push_back(line);
                } else {
                    bam_paths.push_back(m_dir + "/" + line);
                }
            }
        }
    }

    // 4. Extract composition features in parallel (raw centered 4-mer, CLR 4-mer, Z-scored CLR 4-mer, CLR 5-mer, GC)
    std::vector<float> u4_all(static_cast<size_t>(N) * N_K4, 0.0f);
    std::vector<float> clr4_all(static_cast<size_t>(N) * N_K4, 0.0f);
    std::vector<float> clr5_all(static_cast<size_t>(N) * N_K5, 0.0f);
    std::vector<float> gc_all(N, 0.5f);

    #pragma omp parallel for schedule(dynamic, 128)
    for (int i = 0; i < N; ++i) {
        const std::string& s = seqs[i];
        int L = static_cast<int>(s.size());
        int c4[N_K4] = {0};
        int c5[N_K5] = {0};
        int gc_cnt = 0;
        int valid_bases = 0;
        int run_len = 0;
        int kmer = 0;

        for (int p = 0; p < L; ++p) {
            int8_t b = ktables.base_map[static_cast<unsigned char>(s[p])];
            if (b >= 0) {
                valid_bases++;
                if (b == 1 || b == 2) gc_cnt++;
                kmer = ((kmer << 2) | b) & 1023;
                run_len++;
                if (run_len >= 4) {
                    c4[ktables.k4_map[kmer & 255]]++;
                }
                if (run_len >= 5) {
                    c5[ktables.k5_map[kmer]]++;
                }
            } else {
                run_len = 0;
                kmer = 0;
            }
        }
        if (valid_bases > 0) {
            gc_all[i] = static_cast<float>(gc_cnt) / static_cast<float>(valid_bases);
        }

        // 4-mer raw centered + CLR
        float sum4 = 0.5f * N_K4;
        for (int d = 0; d < N_K4; ++d) sum4 += static_cast<float>(c4[d]);
        float inv_sum4 = 1.0f / sum4;
        float* u4_row = &u4_all[static_cast<size_t>(i) * N_K4];
        float* clr4_row = &clr4_all[static_cast<size_t>(i) * N_K4];
        float log_mean4 = 0.0f;
        float u4_norm2 = 0.0f;
        for (int d = 0; d < N_K4; ++d) {
            float f = (static_cast<float>(c4[d]) + 0.5f) * inv_sum4;
            float u = f - (1.0f / N_K4);
            u4_row[d] = u;
            u4_norm2 += u * u;
            float lf = std::log(f);
            clr4_row[d] = lf;
            log_mean4 += lf;
        }
        log_mean4 /= static_cast<float>(N_K4);
        float inv_u4_norm = 1.0f / (std::sqrt(u4_norm2) + 1e-12f);
        for (int d = 0; d < N_K4; ++d) {
            u4_row[d] *= inv_u4_norm;
            clr4_row[d] -= log_mean4;
        }

        // 5-mer CLR
        float sum5 = 0.25f * N_K5;
        for (int d = 0; d < N_K5; ++d) sum5 += static_cast<float>(c5[d]);
        float inv_sum5 = 1.0f / sum5;
        float* clr5_row = &clr5_all[static_cast<size_t>(i) * N_K5];
        float log_mean5 = 0.0f;
        for (int d = 0; d < N_K5; ++d) {
            float f = (static_cast<float>(c5[d]) + 0.25f) * inv_sum5;
            float lf = std::log(f);
            clr5_row[d] = lf;
            log_mean5 += lf;
        }
        log_mean5 /= static_cast<float>(N_K5);
        float clr5_norm2 = 0.0f;
        for (int d = 0; d < N_K5; ++d) {
            clr5_row[d] -= log_mean5;
            clr5_norm2 += clr5_row[d] * clr5_row[d];
        }
        float inv_clr5_norm = 1.0f / (std::sqrt(clr5_norm2) + 1e-12f);
        for (int d = 0; d < N_K5; ++d) {
            clr5_row[d] *= inv_clr5_norm;
        }
    }

    // Compute length-weighted mean and std of clr4 across dataset
    double w_sum = 0.0;
    std::vector<double> mean_clr4(N_K4, 0.0);
    for (int i = 0; i < N; ++i) {
        double w = std::min(lens[i], 25000.0);
        w_sum += w;
        const float* clr4_row = &clr4_all[static_cast<size_t>(i) * N_K4];
        for (int d = 0; d < N_K4; ++d) {
            mean_clr4[d] += w * clr4_row[d];
        }
    }
    if (w_sum > 0.0) {
        for (int d = 0; d < N_K4; ++d) mean_clr4[d] /= w_sum;
    }
    std::vector<double> var_clr4(N_K4, 0.0);
    for (int i = 0; i < N; ++i) {
        double w = std::min(lens[i], 25000.0);
        const float* clr4_row = &clr4_all[static_cast<size_t>(i) * N_K4];
        for (int d = 0; d < N_K4; ++d) {
            double diff = clr4_row[d] - mean_clr4[d];
            var_clr4[d] += w * diff * diff;
        }
    }
    std::vector<float> inv_std_clr4(N_K4, 1.0f);
    if (w_sum > 0.0) {
        for (int d = 0; d < N_K4; ++d) {
            inv_std_clr4[d] = static_cast<float>(1.0 / std::sqrt(var_clr4[d] / w_sum + 1e-4));
        }
    }

    // Assemble combined 920-dim composition embedding
    std::vector<float> comp_emb(static_cast<size_t>(N) * EMB_DIM, 0.0f);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        const float* u4_row = &u4_all[static_cast<size_t>(i) * N_K4];
        const float* clr4_row = &clr4_all[static_cast<size_t>(i) * N_K4];
        const float* clr5_row = &clr5_all[static_cast<size_t>(i) * N_K5];
        float* emb_row = &comp_emb[static_cast<size_t>(i) * EMB_DIM];

        float clr4_norm2 = 0.0f;
        float z_norm2 = 0.0f;
        float z_buf[N_K4];
        for (int d = 0; d < N_K4; ++d) {
            clr4_norm2 += clr4_row[d] * clr4_row[d];
            float z = (clr4_row[d] - static_cast<float>(mean_clr4[d])) * inv_std_clr4[d];
            z_buf[d] = z;
            z_norm2 += z * z;
        }
        float inv_clr4 = 1.0f / (std::sqrt(clr4_norm2) + 1e-12f);
        float inv_z = 1.0f / (std::sqrt(z_norm2) + 1e-12f);

        for (int d = 0; d < N_K4; ++d) {
            emb_row[d] = 0.8f * u4_row[d];
            emb_row[N_K4 + d] = 1.0f * (clr4_row[d] * inv_clr4);
            emb_row[2 * N_K4 + d] = 1.0f * (z_buf[d] * inv_z);
        }
        for (int d = 0; d < N_K5; ++d) {
            emb_row[3 * N_K4 + d] = 0.7f * clr5_row[d];
        }
        float tot_norm2 = 0.0f;
        for (int d = 0; d < EMB_DIM; ++d) tot_norm2 += emb_row[d] * emb_row[d];
        float inv_tot = 1.0f / (std::sqrt(tot_norm2) + 1e-12f);
        for (int d = 0; d < EMB_DIM; ++d) emb_row[d] *= inv_tot;
    }

    // Free intermediate k-mer buffers
    u4_all.clear(); u4_all.shrink_to_fit();
    clr4_all.clear(); clr4_all.shrink_to_fit();
    clr5_all.clear(); clr5_all.shrink_to_fit();

    // 5. Extract assembly overlaps & BAM links
    std::unordered_map<uint64_t, int> ovls;
    extract_assembly_overlaps(seqs, ktables, ovls);

    // Free raw sequences now that k-mers and overlaps are extracted
    seqs.clear(); seqs.shrink_to_fit();

    std::unordered_map<uint64_t, int> bam_links;
    if (!bam_paths.empty()) {
        extract_bam_links_all(bam_paths, name_to_idx, zlib_api, bam_links);
    }

    std::vector<std::vector<GraphEdge>> graph_adj(N);
    auto add_graph_edge = [&](int u, int v, float w) {
        auto update_one = [](std::vector<GraphEdge>& adj, int target, float weight) {
            for (auto& e : adj) {
                if (e.to == target) {
                    if (weight > e.weight) e.weight = weight;
                    return;
                }
            }
            adj.push_back({target, weight});
        };
        update_one(graph_adj[u], v, w);
        update_one(graph_adj[v], u, w);
    };

    for (const auto& kv : ovls) {
        int u = static_cast<int>(kv.first >> 32);
        int v = static_cast<int>(kv.first & 0xFFFFFFFFULL);
        int k = kv.second;
        if (k >= 50) {
            add_graph_edge(u, v, 1.0f);
        } else if (k >= 30) {
            add_graph_edge(u, v, 0.6f);
        }
    }
    for (const auto& kv : bam_links) {
        if (kv.second >= 2) {
            int u = static_cast<int>(kv.first >> 32);
            int v = static_cast<int>(kv.first & 0xFFFFFFFFULL);
            float w_b = std::min(1.0f, 0.4f + 0.1f * static_cast<float>(kv.second));
            add_graph_edge(u, v, w_b);
        }
    }

    // 6. Compute abundance features per contig
    int M_eff = std::max(1, M);
    std::vector<float> tot_depth(N, 0.0f);
    std::vector<float> log_depth(static_cast<size_t>(N) * M_eff, 0.0f);
    std::vector<float> log_shape(static_cast<size_t>(N) * M_eff, 0.0f);
    std::vector<float> l1_prof(static_cast<size_t>(N) * M_eff, 0.0f);

    for (int i = 0; i < N; ++i) {
        if (M == 0) {
            tot_depth[i] = 0.0f;
            log_depth[i] = std::log(0.3f);
            log_shape[i] = 0.0f;
            l1_prof[i] = 1.0f;
            continue;
        }
        const float* d_row = &depth_flat[static_cast<size_t>(i) * M];
        float* ld_row = &log_depth[static_cast<size_t>(i) * M];
        float* ls_row = &log_shape[static_cast<size_t>(i) * M];
        float* lp_row = &l1_prof[static_cast<size_t>(i) * M];
        float td = 0.0f;
        float lm = 0.0f;
        for (int s = 0; s < M; ++s) {
            td += d_row[s];
            float ld = std::log(d_row[s] + 0.3f);
            ld_row[s] = ld;
            lm += ld;
        }
        tot_depth[i] = td;
        lm /= static_cast<float>(M);
        float inv_l1 = 1.0f / (td + 0.05f * M);
        for (int s = 0; s < M; ++s) {
            ls_row[s] = ld_row[s] - lm;
            lp_row[s] = (d_row[s] + 0.05f) * inv_l1;
        }
    }

    auto compute_abund_metrics = [&](
        const float* ld_a, const float* ls_a, const float* lp_a, float td_a,
        const float* ld_b, const float* ls_b, const float* lp_b, float td_b,
        float& out_abs_log_diff, float& out_prof_diff, float& out_abund_dist
    ) {
        float al = 0.0f;
        for (int s = 0; s < M_eff; ++s) {
            al += std::fabs(ld_a[s] - ld_b[s]);
        }
        al /= static_cast<float>(M_eff);
        out_abs_log_diff = al;

        if (M >= 2) {
            float sl2 = 0.0f;
            float sp1 = 0.0f;
            for (int s = 0; s < M; ++s) {
                float d_ls = ls_a[s] - ls_b[s];
                sl2 += d_ls * d_ls;
                sp1 += std::fabs(lp_a[s] - lp_b[s]);
            }
            float sl_diff = std::sqrt(sl2 / static_cast<float>(M));
            float sp_diff = 0.5f * sp1;
            out_prof_diff = 0.6f * sl_diff + 0.4f * sp_diff;
        } else {
            out_prof_diff = al;
        }

        bool both_zero = (td_a < 0.5f) && (td_b < 0.5f);
        if (M >= 2) {
            out_abund_dist = both_zero ? 0.25f : (0.55f * out_abs_log_diff + 1.25f * out_prof_diff);
        } else {
            out_abund_dist = both_zero ? 0.14f : (0.90f * out_abs_log_diff);
        }
    };

    // 7. Select core contigs (L >= 2500 bp, fallback >= 1000 bp) and sort by GC for fast range lookup
    std::vector<int> core_idx;
    for (int i = 0; i < N; ++i) {
        if (lens[i] >= 2500.0) core_idx.push_back(i);
    }
    if (core_idx.size() < 10) {
        core_idx.clear();
        for (int i = 0; i < N; ++i) {
            if (lens[i] >= 1000.0) core_idx.push_back(i);
        }
    }
    if (core_idx.empty()) {
        for (int i = 0; i < N; ++i) core_idx.push_back(i);
    }
    std::sort(core_idx.begin(), core_idx.end(), [&](int a, int b) {
        return gc_all[a] < gc_all[b];
    });
    int n_core = static_cast<int>(core_idx.size());
    std::vector<float> core_gc(n_core);
    std::vector<int> contig_to_core(N, -1);
    for (int p = 0; p < n_core; ++p) {
        contig_to_core[core_idx[p]] = p;
        core_gc[p] = gc_all[core_idx[p]];
    }

    // Build 1-hop and 2-hop (via degree-2 short contigs) graph on core contigs
    std::vector<std::vector<GraphEdge>> core_graph_adj(n_core);
    auto add_core_graph_edge = [&](int p_u, int p_v, float w) {
        if (p_u < 0 || p_v < 0 || p_u == p_v) return;
        auto upd = [](std::vector<GraphEdge>& adj, int t, float wt) {
            for (auto& e : adj) {
                if (e.to == t) {
                    if (wt > e.weight) e.weight = wt;
                    return;
                }
            }
            adj.push_back({t, wt});
        };
        upd(core_graph_adj[p_u], p_v, w);
        upd(core_graph_adj[p_v], p_u, w);
    };
    for (int p_u = 0; p_u < n_core; ++p_u) {
        int u = core_idx[p_u];
        if (graph_adj[u].size() > 3) continue;
        for (const auto& ge : graph_adj[u]) {
            int v = ge.to;
            int p_v = contig_to_core[v];
            if (p_v > p_u && graph_adj[v].size() <= 3) {
                add_core_graph_edge(p_u, p_v, ge.weight);
            }
        }
    }
    for (int x = 0; x < N; ++x) {
        if (contig_to_core[x] >= 0) continue;
        if (graph_adj[x].size() == 2) {
            int u = graph_adj[x][0].to;
            int v = graph_adj[x][1].to;
            int p_u = contig_to_core[u];
            int p_v = contig_to_core[v];
            if (p_u >= 0 && p_v >= 0 && p_u != p_v && graph_adj[u].size() <= 3 && graph_adj[v].size() <= 3) {
                float w = 0.85f * std::min(graph_adj[x][0].weight, graph_adj[x][1].weight);
                add_core_graph_edge(p_u, p_v, w);
            }
        }
    }

    // Build sparse k-NN similarity graph on core contigs using GC-sorted canopy + 4-mer early exit
    float edge_thresh = (M >= 2) ? 0.72f : 0.62f;
    float abund_weight = (M >= 2) ? 1.8f : 1.55f;
    constexpr int TOP_K = 25;

    std::vector<std::vector<GraphEdge>> adj_core(n_core);
    std::vector<std::vector<std::pair<int, float>>> topk_per_node(n_core);

    #pragma omp parallel for schedule(dynamic, 64)
    for (int p_i = 0; p_i < n_core; ++p_i) {
        int c_i = core_idx[p_i];
        const float* emb_i = &comp_emb[static_cast<size_t>(c_i) * EMB_DIM];
        const float* ld_i = &log_depth[static_cast<size_t>(c_i) * M_eff];
        const float* ls_i = &log_shape[static_cast<size_t>(c_i) * M_eff];
        const float* lp_i = &l1_prof[static_cast<size_t>(c_i) * M_eff];
        float td_i = tot_depth[c_i];
        float gc_i = core_gc[p_i];
        const auto& core_gnbrs = core_graph_adj[p_i];

        std::vector<std::pair<float, int>> cand;
        cand.reserve(64);

        int p_beg = 0;
        int p_end = n_core;
        if (n_core > 2000) {
            p_beg = static_cast<int>(std::lower_bound(core_gc.begin(), core_gc.end(), gc_i - 0.16f) - core_gc.begin());
            p_end = static_cast<int>(std::upper_bound(core_gc.begin(), core_gc.end(), gc_i + 0.16f) - core_gc.begin());
        }

        auto eval_pair = [&](int p_j, float graph_w) {
            int c_j = core_idx[p_j];
            if (n_core > 2000 && graph_w <= 0.0f) {
                const float* ld_j_chk = &log_depth[static_cast<size_t>(c_j) * M_eff];
                float al_chk = 0.0f;
                for (int s = 0; s < M_eff; ++s) al_chk += std::fabs(ld_i[s] - ld_j_chk[s]);
                if (al_chk > 0.90f * M_eff) return;
            }

            const float* ld_j = &log_depth[static_cast<size_t>(c_j) * M_eff];
            const float* ls_j = &log_shape[static_cast<size_t>(c_j) * M_eff];
            const float* lp_j = &l1_prof[static_cast<size_t>(c_j) * M_eff];
            float td_j = tot_depth[c_j];

            float al_diff = 0.0f, p_diff = 0.0f, ab_dist = 0.0f;
            compute_abund_metrics(ld_i, ls_i, lp_i, td_i, ld_j, ls_j, lp_j, td_j, al_diff, p_diff, ab_dist);
            float max_d = (graph_w > 0.0f && al_diff < 0.35f && p_diff < 0.15f)
                          ? (edge_thresh / (1.0f - 0.38f * graph_w))
                          : edge_thresh;
            float rem_d = max_d - abund_weight * ab_dist;
            if (rem_d <= 0.0f) return;

            const float* emb_j = &comp_emb[static_cast<size_t>(c_j) * EMB_DIM];
            // Two-stage SIMD dot product: check 408-dim 4-mer block before 512-dim 5-mer block
            float s4 = dot_emb4(emb_i, emb_j);
            float max_possible_sim = s4 + 0.1566f;
            if (2.0f - 2.0f * max_possible_sim >= rem_d * rem_d) return;

            float sim = s4 + dot_emb5(emb_i, emb_j);
            float c_dist = (2.0f - 2.0f * sim > 0.0f) ? std::sqrt(2.0f - 2.0f * sim) : 0.0f;
            float d = c_dist + abund_weight * ab_dist;
            if (graph_w > 0.0f && al_diff < 0.35f && p_diff < 0.15f) {
                d *= (1.0f - 0.38f * graph_w);
            }
            if (d < edge_thresh) {
                cand.push_back({d, p_j});
            }
        };

        for (int p_j = p_beg; p_j < p_end; ++p_j) {
            if (p_i == p_j) continue;
            float gw = 0.0f;
            for (const auto& cg : core_gnbrs) {
                if (cg.to == p_j) {
                    gw = cg.weight;
                    break;
                }
            }
            eval_pair(p_j, gw);
        }
        // Also evaluate any core_graph_adj neighbors outside [p_beg, p_end)
        for (const auto& cg : core_gnbrs) {
            if (cg.to < p_beg || cg.to >= p_end) {
                eval_pair(cg.to, cg.weight);
            }
        }

        if (static_cast<int>(cand.size()) > TOP_K) {
            std::nth_element(cand.begin(), cand.begin() + TOP_K, cand.end());
            cand.resize(TOP_K);
        }
        std::sort(cand.begin(), cand.end());
        topk_per_node[p_i].reserve(cand.size());
        for (const auto& pr : cand) {
            float w_ij = std::exp(-(pr.first / 0.35f) * (pr.first / 0.35f));
            topk_per_node[p_i].push_back({pr.second, w_ij});
        }
    }

    // Symmetrize core adjacency list
    for (int p_i = 0; p_i < n_core; ++p_i) {
        for (const auto& nw : topk_per_node[p_i]) {
            int p_j = nw.first;
            float w = nw.second;
            auto add_sym = [](std::vector<GraphEdge>& adj, int t, float wt) {
                for (auto& e : adj) {
                    if (e.to == t) {
                        if (wt > e.weight) e.weight = wt;
                        return;
                    }
                }
                adj.push_back({t, wt});
            };
            add_sym(adj_core[p_i], p_j, w);
            add_sym(adj_core[p_j], p_i, w);
        }
    }
    topk_per_node.clear(); topk_per_node.shrink_to_fit();

    // 8. Community detection on core contigs with composition + depth centroid compatibility guard
    std::vector<int> labels_core(n_core);
    std::iota(labels_core.begin(), labels_core.end(), 0);

    std::vector<int> order(n_core);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return lens[core_idx[a]] > lens[core_idx[b]];
    });

    // Running weighted sums per community for centroid guard (GC, log_depth, and 4-mer composition)
    std::vector<double> comm_w_sum(n_core, 0.0);
    std::vector<float> comm_ld_sum(static_cast<size_t>(n_core) * M_eff, 0.0f);
    std::vector<float> comm_gc_sum(n_core, 0.0f);
    std::vector<float> comm_emb4_sum(static_cast<size_t>(n_core) * EMB_4_DIM, 0.0f);
    for (int p = 0; p < n_core; ++p) {
        int c = core_idx[p];
        double w = lens[c];
        float wf = static_cast<float>(w);
        comm_w_sum[p] = w;
        comm_gc_sum[p] = wf * gc_all[c];
        for (int s = 0; s < M_eff; ++s) {
            comm_ld_sum[static_cast<size_t>(p) * M_eff + s] = wf * log_depth[static_cast<size_t>(c) * M_eff + s];
        }
        const float* e_c = &comp_emb[static_cast<size_t>(c) * EMB_DIM];
        float* ce4 = &comm_emb4_sum[static_cast<size_t>(p) * EMB_4_DIM];
        for (int d = 0; d < EMB_4_DIM; ++d) {
            ce4[d] = wf * e_c[d];
        }
    }

    float max_comm_al_diff = (M >= 2) ? 0.30f : 0.14f;
    float max_comm_cdist4 = (M >= 2) ? 0.56f : 0.45f;

    for (int iter = 0; iter < 15; ++iter) {
        bool changed = false;
        for (int p_i : order) {
            if (adj_core[p_i].empty()) continue;
            int cur_c = labels_core[p_i];
            int c_i = core_idx[p_i];
            float w_node = static_cast<float>(lens[c_i]);
            const float* emb_i = &comp_emb[static_cast<size_t>(c_i) * EMB_DIM];

            // Accumulate weights to neighbor communities
            std::vector<std::pair<int, float>> comm_weights;
            for (const auto& e : adj_core[p_i]) {
                int c_nbr = labels_core[e.to];
                bool found = false;
                for (auto& cw : comm_weights) {
                    if (cw.first == c_nbr) {
                        cw.second += e.weight;
                        found = true;
                        break;
                    }
                }
                if (!found) comm_weights.push_back({c_nbr, e.weight});
            }

            float best_w = 0.0f;
            for (const auto& cw : comm_weights) {
                if (cw.first == cur_c) {
                    best_w = cw.second;
                    break;
                }
            }
            int best_c = cur_c;
            for (const auto& cw : comm_weights) {
                int cand_c = cw.first;
                float w_c = cw.second;
                if (w_c > best_w * 1.001f && comm_w_sum[cand_c] > 0.0) {
                    float inv_cw = static_cast<float>(1.0 / comm_w_sum[cand_c]);
                    float cand_gc = comm_gc_sum[cand_c] * inv_cw;
                    if (std::fabs(gc_all[c_i] - cand_gc) > 0.085f) continue;

                    float al_diff = 0.0f;
                    const float* ld_i = &log_depth[static_cast<size_t>(c_i) * M_eff];
                    const float* cld = &comm_ld_sum[static_cast<size_t>(cand_c) * M_eff];
                    for (int s = 0; s < M_eff; ++s) {
                        al_diff += std::fabs(ld_i[s] - cld[s] * inv_cw);
                    }
                    al_diff /= static_cast<float>(M_eff);
                    if (al_diff > max_comm_al_diff) continue;

                    // Check 4-mer composition compatibility with community centroid
                    const float* ce4 = &comm_emb4_sum[static_cast<size_t>(cand_c) * EMB_4_DIM];
                    float dot4 = 0.0f, norm4_c = 0.0f;
                    #pragma omp simd reduction(+:dot4, norm4_c)
                    for (int d = 0; d < EMB_4_DIM; ++d) {
                        dot4 += emb_i[d] * ce4[d];
                        norm4_c += ce4[d] * ce4[d];
                    }
                    // emb_i[0..407] has norm sqrt(2.64 / 3.13) = 0.918398f
                    float cos4 = dot4 / (0.918398f * std::sqrt(norm4_c) + 1e-12f);
                    float cdist4 = (2.0f - 2.0f * cos4 > 0.0f) ? std::sqrt(2.0f - 2.0f * cos4) : 0.0f;
                    if (cdist4 > max_comm_cdist4) continue;

                    best_c = cand_c;
                    best_w = w_c;
                }
            }
            if (best_c != cur_c) {
                comm_w_sum[cur_c] -= w_node;
                comm_gc_sum[cur_c] -= w_node * gc_all[c_i];
                comm_w_sum[best_c] += w_node;
                comm_gc_sum[best_c] += w_node * gc_all[c_i];
                const float* ld_i = &log_depth[static_cast<size_t>(c_i) * M_eff];
                for (int s = 0; s < M_eff; ++s) {
                    comm_ld_sum[static_cast<size_t>(cur_c) * M_eff + s] -= w_node * ld_i[s];
                    comm_ld_sum[static_cast<size_t>(best_c) * M_eff + s] += w_node * ld_i[s];
                }
                float* ce4_cur = &comm_emb4_sum[static_cast<size_t>(cur_c) * EMB_4_DIM];
                float* ce4_best = &comm_emb4_sum[static_cast<size_t>(best_c) * EMB_4_DIM];
                #pragma omp simd
                for (int d = 0; d < EMB_4_DIM; ++d) {
                    float val = w_node * emb_i[d];
                    ce4_cur[d] -= val;
                    ce4_best[d] += val;
                }
                labels_core[p_i] = best_c;
                changed = true;
            }
        }
        if (!changed) break;
    }
    comm_emb4_sum.clear(); comm_emb4_sum.shrink_to_fit();

    // Group core contigs by community label
    std::unordered_map<int, std::vector<int>> clusters_map;
    for (int p_i = 0; p_i < n_core; ++p_i) {
        clusters_map[labels_core[p_i]].push_back(core_idx[p_i]);
    }
    std::vector<std::vector<int>> cluster_lists;
    cluster_lists.reserve(clusters_map.size());
    for (auto& kv : clusters_map) {
        cluster_lists.push_back(std::move(kv.second));
    }
    auto cluster_bp = [&](const std::vector<int>& cl) {
        double s = 0.0;
        for (int i : cl) s += lens[i];
        return s;
    };
    std::sort(cluster_lists.begin(), cluster_lists.end(), [&](const std::vector<int>& a, const std::vector<int>& b) {
        return cluster_bp(a) > cluster_bp(b);
    });

    auto get_cluster_stats = [&](const std::vector<int>& c_list) -> ClusterStats {
        ClusterStats st;
        st.emb.assign(EMB_DIM, 0.0f);
        st.log_depth.assign(M_eff, 0.0f);
        st.log_shape.assign(M_eff, 0.0f);
        st.l1_prof.assign(M_eff, 0.0f);
        st.mean_depth.assign(M_eff, 0.0f);
        st.se_depth.assign(M_eff, 0.1f);
        std::vector<double> mean_var(M_eff, 0.0);
        double w_tot = 0.0;
        double w2_tot = 0.0;
        double td_sum = 0.0;
        double gc_sum = 0.0;
        for (int i : c_list) {
            double w = lens[i];
            w_tot += w;
            w2_tot += w * w;
            float wf = static_cast<float>(w);
            td_sum += w * tot_depth[i];
            gc_sum += w * gc_all[i];
            const float* e_i = &comp_emb[static_cast<size_t>(i) * EMB_DIM];
            for (int d = 0; d < EMB_DIM; ++d) st.emb[d] += wf * e_i[d];
            const float* ld_i = &log_depth[static_cast<size_t>(i) * M_eff];
            const float* ls_i = &log_shape[static_cast<size_t>(i) * M_eff];
            const float* lp_i = &l1_prof[static_cast<size_t>(i) * M_eff];
            for (int s = 0; s < M_eff; ++s) {
                st.log_depth[s] += wf * ld_i[s];
                st.log_shape[s] += wf * ls_i[s];
                st.l1_prof[s] += wf * lp_i[s];
                if (M > 0) {
                    st.mean_depth[s] += wf * depth_flat[static_cast<size_t>(i) * M + s];
                    mean_var[s] += w * var_flat[static_cast<size_t>(i) * M + s];
                }
            }
        }
        st.total_bp = w_tot;
        if (w_tot > 0.0) {
            float inv_w = static_cast<float>(1.0 / w_tot);
            st.tot_depth = static_cast<float>(td_sum / w_tot);
            st.gc = static_cast<float>(gc_sum / w_tot);
            for (int s = 0; s < M_eff; ++s) {
                st.log_depth[s] *= inv_w;
                st.log_shape[s] *= inv_w;
                st.l1_prof[s] *= inv_w;
                st.mean_depth[s] *= inv_w;
                mean_var[s] /= w_tot;
            }
            if (M > 0) {
                double n_eff = (w2_tot > 0.0) ? (w_tot * w_tot / w2_tot) : 1.0;
                std::vector<double> var_between(M, 0.0);
                for (int i : c_list) {
                    double w = lens[i];
                    for (int s = 0; s < M; ++s) {
                        double diff = depth_flat[static_cast<size_t>(i) * M + s] - st.mean_depth[s];
                        var_between[s] += w * diff * diff;
                    }
                }
                for (int s = 0; s < M; ++s) {
                    var_between[s] /= w_tot;
                    double md = st.mean_depth[s];
                    double se2_bet = (n_eff > 1.2) ? (var_between[s] / (n_eff - 1.0)) : (0.03 * md * md);
                    double se2_wit = mean_var[s] / std::max(1.0, w_tot / 400.0);
                    double floor_sd = 0.015 * md + 0.05;
                    st.se_depth[s] = static_cast<float>(std::sqrt(std::max(se2_bet, se2_wit) + floor_sd * floor_sd));
                }
            }
            float norm2 = 0.0f;
            for (int d = 0; d < EMB_DIM; ++d) {
                st.emb[d] *= inv_w;
                norm2 += st.emb[d] * st.emb[d];
            }
            float inv_norm = 1.0f / (std::sqrt(norm2) + 1e-12f);
            for (int d = 0; d < EMB_DIM; ++d) st.emb[d] *= inv_norm;
        }
        return st;
    };

    auto compute_cluster_depth_z = [&](const ClusterStats& sa, const ClusterStats& sb) -> float {
        if (M == 0) return 0.0f;
        float z_sum = 0.0f;
        for (int s = 0; s < M; ++s) {
            float diff = std::fabs(sa.mean_depth[s] - sb.mean_depth[s]);
            float se = std::sqrt(sa.se_depth[s] * sa.se_depth[s] + sb.se_depth[s] * sb.se_depth[s] + 1e-6f);
            z_sum += diff / se;
        }
        return z_sum / static_cast<float>(M);
    };

    // 9. Conservative iterative merging of fragmented clusters from the same genome
    std::vector<ClusterStats> stats(cluster_lists.size());
    for (size_t k = 0; k < cluster_lists.size(); ++k) {
        stats[k] = get_cluster_stats(cluster_lists[k]);
    }
    for (int pass = 0; pass < 6; ++pass) {
        bool any_merged = false;
        int K = static_cast<int>(cluster_lists.size());
        std::vector<int> core_to_cl(n_core, -1);
        for (int k = 0; k < K; ++k) {
            for (int c : cluster_lists[k]) {
                int p = contig_to_core[c];
                if (p >= 0) core_to_cl[p] = k;
            }
        }

        for (int a = 0; a < K; ++a) {
            if (cluster_lists[a].empty()) continue;
            // Accumulate core_graph_adj link weights from cluster a to other clusters
            std::unordered_map<int, float> g_links_map;
            for (int c_u : cluster_lists[a]) {
                int p_u = contig_to_core[c_u];
                if (p_u < 0) continue;
                for (const auto& ge : core_graph_adj[p_u]) {
                    int cl_v = core_to_cl[ge.to];
                    if (cl_v >= 0 && cl_v != a) {
                        g_links_map[cl_v] += ge.weight;
                    }
                }
            }

            for (int b = a + 1; b < K; ++b) {
                if (cluster_lists[b].empty()) continue;
                const auto& sa = stats[a];
                const auto& sb = stats[b];
                float gc_diff = std::fabs(sa.gc - sb.gc);
                if (gc_diff > 0.08f) continue;

                float al_diff = 0.0f, p_diff = 0.0f, ab_dist = 0.0f;
                compute_abund_metrics(
                    sa.log_depth.data(), sa.log_shape.data(), sa.l1_prof.data(), sa.tot_depth,
                    sb.log_depth.data(), sb.log_shape.data(), sb.l1_prof.data(), sb.tot_depth,
                    al_diff, p_diff, ab_dist
                );
                if (al_diff > 0.16f) continue;

                float c_dist = comp_dist_from_emb(sa.emb.data(), sb.emb.data());
                float z_depth = compute_cluster_depth_z(sa, sb);
                float g_links = 0.0f;
                auto git = g_links_map.find(b);
                if (git != g_links_map.end()) g_links = git->second;

                bool bz = (sa.tot_depth < 0.5f) && (sb.tot_depth < 0.5f);
                bool do_merge = false;
                if (M >= 2 && !bz) {
                    if (c_dist < 0.43f && al_diff < 0.15f && p_diff < 0.058f && z_depth < 3.0f) {
                        do_merge = true;
                    } else if (c_dist < 0.52f && gc_diff < 0.035f && al_diff < 0.055f && p_diff < 0.032f && z_depth < 1.75f) {
                        do_merge = true;
                    } else if (g_links >= 0.8f && c_dist < 0.56f && al_diff < 0.14f && p_diff < 0.06f && z_depth < 2.8f) {
                        do_merge = true;
                    }
                } else {
                    if (bz) {
                        if (c_dist < 0.34f || (g_links >= 0.8f && c_dist < 0.44f)) do_merge = true;
                    } else {
                        if (c_dist < 0.36f && al_diff < 0.09f && z_depth < 1.85f) {
                            do_merge = true;
                        } else if (g_links >= 0.8f && c_dist < 0.46f && al_diff < 0.11f && z_depth < 2.2f) {
                            do_merge = true;
                        }
                    }
                }
                if (do_merge) {
                    for (int c_v : cluster_lists[b]) {
                        int p_v = contig_to_core[c_v];
                        if (p_v >= 0) {
                            core_to_cl[p_v] = a;
                            for (const auto& ge : core_graph_adj[p_v]) {
                                int cl_w = core_to_cl[ge.to];
                                if (cl_w >= 0 && cl_w != a) {
                                    g_links_map[cl_w] += ge.weight;
                                }
                            }
                        }
                    }
                    cluster_lists[a].insert(cluster_lists[a].end(), cluster_lists[b].begin(), cluster_lists[b].end());
                    cluster_lists[b].clear();
                    stats[a] = get_cluster_stats(cluster_lists[a]);
                    any_merged = true;
                }
            }
        }
        // Compact non-empty clusters
        std::vector<std::vector<int>> next_lists;
        std::vector<ClusterStats> next_stats;
        next_lists.reserve(cluster_lists.size());
        next_stats.reserve(stats.size());
        for (int k = 0; k < K; ++k) {
            if (!cluster_lists[k].empty()) {
                next_lists.push_back(std::move(cluster_lists[k]));
                next_stats.push_back(std::move(stats[k]));
            }
        }
        cluster_lists = std::move(next_lists);
        stats = std::move(next_stats);
        if (!any_merged) break;
    }

    // Keep valid core bins >= 50 kb
    std::vector<std::vector<int>> valid_bins;
    for (const auto& cl : cluster_lists) {
        if (cluster_bp(cl) >= 50000.0) {
            valid_bins.push_back(cl);
        }
    }
    if (valid_bins.empty()) {
        for (size_t k = 0; k < std::min<size_t>(10, cluster_lists.size()); ++k) {
            valid_bins.push_back(cluster_lists[k]);
        }
    }

    std::vector<int> contig_to_bin(N, -1);
    for (size_t b_id = 0; b_id < valid_bins.size(); ++b_id) {
        for (int i : valid_bins[b_id]) {
            contig_to_bin[i] = static_cast<int>(b_id);
        }
    }

    int K_bins = static_cast<int>(valid_bins.size());
    std::vector<ClusterStats> bin_stats(K_bins);
    for (int b_id = 0; b_id < K_bins; ++b_id) {
        bin_stats[b_id] = get_cluster_stats(valid_bins[b_id]);
    }

    // 10. First recruitment pass: Graph-guided recruitment of short contigs & multi-copy repeats/rRNAs
    for (int pass = 0; pass < 3; ++pass) {
        int newly_assigned = 0;
        for (int i = 0; i < N; ++i) {
            if (contig_to_bin[i] >= 0) continue;
            if (graph_adj[i].empty()) continue;

            std::vector<std::pair<int, float>> nbr_bins;
            for (const auto& ge : graph_adj[i]) {
                int b_j = contig_to_bin[ge.to];
                if (b_j >= 0) {
                    bool found = false;
                    for (auto& nb : nbr_bins) {
                        if (nb.first == b_j) {
                            nb.second += ge.weight;
                            found = true;
                            break;
                        }
                    }
                    if (!found) nbr_bins.push_back({b_j, ge.weight});
                }
            }
            if (nbr_bins.empty()) continue;

            const float* ld_i = &log_depth[static_cast<size_t>(i) * M_eff];
            const float* ls_i = &log_shape[static_cast<size_t>(i) * M_eff];
            const float* lp_i = &l1_prof[static_cast<size_t>(i) * M_eff];
            float td_i = tot_depth[i];
            const float* emb_i = &comp_emb[static_cast<size_t>(i) * EMB_DIM];

            if (nbr_bins.size() == 1) {
                int b_id = nbr_bins[0].first;
                const auto& sb = bin_stats[b_id];
                if (M >= 2 && td_i >= 0.5f && sb.tot_depth >= 0.5f) {
                    float al_diff = 0.0f, p_diff = 0.0f, ab_dist = 0.0f;
                    compute_abund_metrics(
                        ld_i, ls_i, lp_i, td_i,
                        sb.log_depth.data(), sb.log_shape.data(), sb.l1_prof.data(), sb.tot_depth,
                        al_diff, p_diff, ab_dist
                    );
                    if (p_diff < 0.22f) {
                        contig_to_bin[i] = b_id;
                        valid_bins[b_id].push_back(i);
                        newly_assigned++;
                    }
                } else {
                    contig_to_bin[i] = b_id;
                    valid_bins[b_id].push_back(i);
                    newly_assigned++;
                }
            } else {
                int best_b = -1;
                float best_score = 1e9f;
                for (const auto& nb : nbr_bins) {
                    int b_id = nb.first;
                    float w_g = nb.second;
                    const auto& sb = bin_stats[b_id];
                    float c_dist = comp_dist_from_emb(emb_i, sb.emb.data());
                    float al_diff = 0.0f, p_diff = 0.0f, ab_dist = 0.0f;
                    compute_abund_metrics(
                        ld_i, ls_i, lp_i, td_i,
                        sb.log_depth.data(), sb.log_shape.data(), sb.l1_prof.data(), sb.tot_depth,
                        al_diff, p_diff, ab_dist
                    );
                    float prof_term = (M >= 2) ? p_diff : al_diff;
                    float sc = c_dist + 2.0f * prof_term - 0.1f * w_g;
                    if (sc < best_score) {
                        best_score = sc;
                        best_b = b_id;
                    }
                }
                if (best_b >= 0 && best_score < 0.85f) {
                    contig_to_bin[i] = best_b;
                    valid_bins[best_b].push_back(i);
                    newly_assigned++;
                }
            }
        }
        if (newly_assigned == 0) break;
    }

    // 11. Second recruitment pass: Composition + Abundance recruitment for remaining contigs
    #pragma omp parallel for schedule(dynamic, 128)
    for (int i = 0; i < N; ++i) {
        if (contig_to_bin[i] >= 0) continue;
        const float* ld_i = &log_depth[static_cast<size_t>(i) * M_eff];
        const float* ls_i = &log_shape[static_cast<size_t>(i) * M_eff];
        const float* lp_i = &l1_prof[static_cast<size_t>(i) * M_eff];
        float td_i = tot_depth[i];
        const float* emb_i = &comp_emb[static_cast<size_t>(i) * EMB_DIM];

        int best_b = -1;
        float best_d = 1e9f;
        float second_best_d = 1e9f;
        float best_al_diff = 1e9f;
        float best_p_diff = 1e9f;
        bool best_bz = false;
        for (int b_id = 0; b_id < K_bins; ++b_id) {
            const auto& sb = bin_stats[b_id];
            float al_diff = 0.0f, p_diff = 0.0f, ab_dist = 0.0f;
            compute_abund_metrics(
                ld_i, ls_i, lp_i, td_i,
                sb.log_depth.data(), sb.log_shape.data(), sb.l1_prof.data(), sb.tot_depth,
                al_diff, p_diff, ab_dist
            );
            bool bz = (td_i < 0.5f) && (sb.tot_depth < 0.5f);
            float abund_term = 0.0f;
            if (M >= 2 && !bz) {
                // Multi-copy repeat contigs have elevated depth across all samples but identical relative profile
                float al_wt = (td_i > 1.6f * sb.tot_depth && p_diff < 0.068f) ? 0.08f : 0.35f;
                abund_term = 1.8f * p_diff + al_wt * std::min(al_diff, 0.8f);
            } else {
                abund_term = bz ? 0.22f : (1.1f * al_diff);
            }
            if (abund_term >= second_best_d) continue;

            float c_dist = comp_dist_from_emb(emb_i, sb.emb.data());
            float d = c_dist + abund_term;
            if (d < best_d) {
                second_best_d = best_d;
                best_d = d;
                best_b = b_id;
                best_al_diff = al_diff;
                best_p_diff = p_diff;
                best_bz = bz;
            } else if (d < second_best_d) {
                second_best_d = d;
            }
        }
        if (best_b >= 0) {
            if (best_d < 0.90f) {
                contig_to_bin[i] = best_b;
            } else if (M >= 2 && !best_bz && best_d < 1.08f && best_al_diff < 0.14f && best_p_diff < 0.075f && (second_best_d - best_d) > 0.06f) {
                contig_to_bin[i] = best_b;
            } else if (M == 1 && !best_bz && best_d < 1.03f && best_al_diff < 0.10f && (second_best_d - best_d) > 0.05f) {
                contig_to_bin[i] = best_b;
            } else if (best_bz && best_d < 0.98f && (second_best_d - best_d) > 0.05f) {
                contig_to_bin[i] = best_b;
            }
        }
    }

    // 12. Write output TSV
    FILE* out_fp = std::fopen(out_path.c_str(), "w");
    if (!out_fp) {
        std::fprintf(stderr, "Error opening output file: %s\n", out_path.c_str());
        return 1;
    }
    for (int i = 0; i < N; ++i) {
        if (contig_to_bin[i] >= 0) {
            std::fprintf(out_fp, "%s\tbin_%d\n", names[i].c_str(), contig_to_bin[i] + 1);
        }
    }
    std::fclose(out_fp);
    return 0;
}
