// ==================================================================
// IVFRN() involves pre-processing steps (e.g., packing the
// quantization codes into a batch) in the index phase.

// search() is the main function of the query phase.
// ==================================================================
#pragma once
#define RANDOM_QUERY_QUANTIZATION
#include <queue>
#include <vector>
#include <algorithm>
#include <map>
#include "matrix.h"
#include "utils.h"
#include "space.h"
#include "fast_scan.h"

template <uint32_t D, uint32_t B>
class IVFRN{
private:
public:
    struct Factor{
        float sqr_x;
        float error;
        float factor_ppc;
        float factor_ip;
    };

    Factor * fac;
    static constexpr float fac_norm = const_sqrt(1.0 * B);
    static constexpr float max_x1 = 1.9 / const_sqrt(1.0 * B-1.0);
    
    static Space<D,B> space;

    uint32_t N;                       // the number of data vectors 
    uint32_t C;                       // the number of clusters

    uint32_t* start;                  // the start point of a cluster
    uint32_t* packed_start;           // the start point of a cluster (packed with batch of 32)
    uint32_t* len;                    // the length of a cluster
    uint32_t* id;                     // N of size_t the ids of the objects in a cluster
    float * dist_to_c;                // N of floats distance to the centroids (not the squared distance)
    float * u;                        // B of floats random numbers sampled from the uniform distribution [0,1]

    uint64_t * binary_code;           // (B / 64) * N of 64-bit uint64_t
    uint8_t * packed_code;            // packed code with the batch size of 32 vectors

    
    float * x0;                       // N of floats in the Random Net algorithm
    float * centroid;                 // N * B floats (not N * D), note that the centroids should be randomized
    float * data;                     // N * D floats, note that the datas are not randomized    

    IVFRN();
    IVFRN(const Matrix<float> &X, const Matrix<float> &_centroids, const Matrix<float> &dist_to_centroid,
            const Matrix<float> &_x0, const Matrix<uint32_t> &cluster_id, const Matrix<uint64_t> &binary);
    ~IVFRN();

    ResultHeap search(float* query, float* rd_query, uint32_t k, uint32_t nprobe, float distK = std::numeric_limits<float>::max()) const;
    
    static void scan(ResultHeap &KNNs, float &distK, uint32_t k, \
                        uint64_t *quant_query, uint64_t *ptr_binary_code,  uint32_t len, Factor *ptr_fac, \
                        const float  sqr_y, const float vl, const float  width, const float sumq,\
                        float *query, float *data, uint32_t *id);

    static void fast_scan(ResultHeap &KNNs, float &distK, uint32_t k, \
                        uint8_t *LUT, uint8_t *packed_code, uint32_t len, Factor *ptr_fac, \
                        const float  sqr_y, const float vl, const float  width, const float sumq,\
                        float *query, float *data, uint32_t *id);

    void save(char* filename);
    void load(char* filename);
};

// scan impl
template <uint32_t D, uint32_t B>
void IVFRN<D, B>::scan(ResultHeap &KNNs, float &distK, uint32_t k, \
                        uint64_t *quant_query, uint64_t *ptr_binary_code,  uint32_t len, Factor *ptr_fac, \
                        const float sqr_y, const float vl, const float width, const float sumq, \
                        float *query, float *data, uint32_t *id){
                            
    constexpr int SIZE = 32;
    float y = std::sqrt(sqr_y);
    float res[SIZE];
    float *ptr_res = &res[0];
    int it = len / SIZE;

    for(int i=0;i<it;i++){   
        ptr_res = &res[0];
        for(int j=0;j<SIZE;j++){
            float tmp_dist = (ptr_fac -> sqr_x) + sqr_y + ptr_fac -> factor_ppc * vl + (space.ip_byte_bin(quant_query, ptr_binary_code) * 2 -sumq) * (ptr_fac -> factor_ip) * width;
            float error_bound = y * (ptr_fac -> error);
            *ptr_res = tmp_dist - error_bound;
            ptr_binary_code += B / 64;
            ptr_fac ++;
            ptr_res ++;
        }
        
        ptr_res = &res[0];
        for(int j=0;j<SIZE;j++){
            if(*ptr_res < distK){
                
                float gt_dist = sqr_dist<D>(query, data);
                if(gt_dist < distK){
                    KNNs.emplace(gt_dist, *id);
                    if(KNNs.size() > k) KNNs.pop();
                    if(KNNs.size() == k)distK = KNNs.top().first;
                }
            }
            data += D;
            ptr_res++;
            id++;
        }
    }
    
    ptr_res = &res[0];
    for(int i=it * SIZE;i<len;i++){
        float tmp_dist = (ptr_fac -> sqr_x) + sqr_y + ptr_fac -> factor_ppc * vl + (space.ip_byte_bin(quant_query, ptr_binary_code) * 2 -sumq) * (ptr_fac -> factor_ip) * width;
        float error_bound = y * (ptr_fac -> error);
        *ptr_res = tmp_dist - error_bound;
        ptr_binary_code += B / 64;
        ptr_fac ++;
        ptr_res ++;
    }
    
    ptr_res = &res[0];
    for(int i=it * SIZE;i<len;i++){
        if(*ptr_res < distK){
            float gt_dist = sqr_dist<D>(query, data);
            if(gt_dist < distK){
                KNNs.emplace(gt_dist, *id);
                if(KNNs.size() > k) KNNs.pop();
                if(KNNs.size() == k)distK = KNNs.top().first;
            }
        }
        data += D;
        ptr_res++;
        id++;
    }
}

template <uint32_t D, uint32_t B>
void IVFRN<D, B>::fast_scan(ResultHeap &KNNs, float &distK, uint32_t k, \
                        uint8_t *LUT, uint8_t *packed_code,  uint32_t len, Factor *ptr_fac, \
                        const float sqr_y, const float vl, const float width, const float sumq, \
                        float *query, float *data, uint32_t *id){
    
    for(int i=0;i<B/4*16;i++)LUT[i] *= 2;

    float y = std::sqrt(sqr_y);

    constexpr uint32_t SIZE = 32;
    uint32_t it = len / SIZE;
    uint32_t remain = len - it * SIZE;

    const __m256 v_sqr_y = _mm256_set1_ps(sqr_y);
    const __m256 v_vl    = _mm256_set1_ps(vl);
    const __m256 v_width = _mm256_set1_ps(width);
    const __m256 v_sumq  = _mm256_set1_ps(sumq);
    const __m256 v_y     = _mm256_set1_ps(y);
    __m256 v_distK       = _mm256_set1_ps(distK);

    auto eval_and_prune_8 = [&](__m256 v_res, const Factor *fac8, float *data8, uint32_t *id8) {
        const float *f = reinterpret_cast<const float *>(fac8);
        __m256 a0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(f + 0)),  _mm_loadu_ps(f + 16), 1);
        __m256 a1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(f + 4)),  _mm_loadu_ps(f + 20), 1);
        __m256 a2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(f + 8)),  _mm_loadu_ps(f + 24), 1);
        __m256 a3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(f + 12)), _mm_loadu_ps(f + 28), 1);

        __m256 t0 = _mm256_unpacklo_ps(a0, a1);
        __m256 t1 = _mm256_unpackhi_ps(a0, a1);
        __m256 t2 = _mm256_unpacklo_ps(a2, a3);
        __m256 t3 = _mm256_unpackhi_ps(a2, a3);

        __m256 v_sqr_x = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
        __m256 v_error = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
        __m256 v_ppc   = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
        __m256 v_ip    = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));

        __m256 t_base = _mm256_add_ps(_mm256_add_ps(v_sqr_x, v_sqr_y), _mm256_mul_ps(v_ppc, v_vl));
        __m256 t_ip   = _mm256_mul_ps(_mm256_mul_ps(_mm256_sub_ps(v_res, v_sumq), v_ip), v_width);
        __m256 v_low  = _mm256_sub_ps(_mm256_add_ps(t_base, t_ip), _mm256_mul_ps(v_y, v_error));

        int mask = _mm256_movemask_ps(_mm256_cmp_ps(v_low, v_distK, _CMP_LT_OQ));
        if (__builtin_expect(mask != 0, 0)) {
            float PORTABLE_ALIGN32 low8[8];
            _mm256_store_ps(low8, v_low);
            do {
                int lane = __builtin_ctz(static_cast<unsigned>(mask));
                mask &= mask - 1;
                if (low8[lane] < distK) {
                    float gt_dist = sqr_dist<D>(query, data8 + static_cast<size_t>(lane) * D);
                    if (gt_dist < distK) {
                        KNNs.emplace(gt_dist, id8[lane]);
                        if (KNNs.size() > k) KNNs.pop();
                        if (KNNs.size() == k) {
                            distK = KNNs.top().first;
                            v_distK = _mm256_set1_ps(distK);
                        }
                    }
                }
            } while (mask);
        }
    };
    
    while(it --){
        __m256i dis0, dis1;
        accumulate_one_block_regs<B>(packed_code, LUT, dis0, dis1);
        packed_code += SIZE * B / 8;

        __m256 r0 = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(dis0)));
        __m256 r1 = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(dis0, 1)));
        __m256 r2 = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(dis1)));
        __m256 r3 = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(dis1, 1)));

        eval_and_prune_8(r0, ptr_fac + 0,  data + 0 * D,  id + 0);
        eval_and_prune_8(r1, ptr_fac + 8,  data + 8 * D,  id + 8);
        eval_and_prune_8(r2, ptr_fac + 16, data + 16 * D, id + 16);
        eval_and_prune_8(r3, ptr_fac + 24, data + 24 * D, id + 24);

        ptr_fac += SIZE;
        data += SIZE * D;
        id += SIZE;
    }
    
    if(remain > 0){
        __m256i dis0, dis1;
        accumulate_one_block_regs<B>(packed_code, LUT, dis0, dis1);

        uint32_t offset = 0;
        if(remain >= 8){
            __m256 r0 = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(dis0)));
            eval_and_prune_8(r0, ptr_fac, data, id);
            ptr_fac += 8;
            data += 8 * D;
            id += 8;
            offset = 8;
        }
        if(remain >= 16){
            __m256 r1 = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(dis0, 1)));
            eval_and_prune_8(r1, ptr_fac, data, id);
            ptr_fac += 8;
            data += 8 * D;
            id += 8;
            offset = 16;
        }
        if(remain >= 24){
            __m256 r2 = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(dis1)));
            eval_and_prune_8(r2, ptr_fac, data, id);
            ptr_fac += 8;
            data += 8 * D;
            id += 8;
            offset = 24;
        }
        if(offset < remain){
            uint16_t PORTABLE_ALIGN32 result[SIZE];
            _mm256_store_si256(reinterpret_cast<__m256i*>(result + 0), dis0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(result + 16), dis1);
            for(uint32_t i=offset;i<remain;i++){
                float tmp_dist = (ptr_fac -> sqr_x) + sqr_y + ptr_fac -> factor_ppc * vl + (result[i] - sumq) * ptr_fac -> factor_ip * width;
                float error_bound = y * (ptr_fac -> error);
                float low_dist = tmp_dist - error_bound;
                if(low_dist < distK){
                    float gt_dist = sqr_dist<D>(query, data);
                    if(gt_dist < distK){
                        KNNs.emplace(gt_dist, *id);
                        if(KNNs.size() > k) KNNs.pop();
                        if(KNNs.size() == k) distK = KNNs.top().first;
                    }
                }
                ptr_fac ++;
                data += D;
                id++;
            }
        }
    }
}

// search impl
template <uint32_t D, uint32_t B>
ResultHeap IVFRN<D, B>::search(float* query, float* rd_query, uint32_t k, uint32_t nprobe, float distK) const{
    // The default value of distK is +inf 
    ResultHeap KNNs;
    // ===========================================================================================================
    // Find out the nearest N_{probe} centroids to the query vector.
    Result centroid_dist[numC];
    float * ptr_c = centroid;
    for(int i=0;i<C;i++){
        centroid_dist[i].first = sqr_dist<B>(rd_query, ptr_c);
        centroid_dist[i].second = i;
        ptr_c += B;
    }
    // For small nprobe (<= numC / 32), heap-based partial_sort rejects most centroids
    // in a single comparison; for larger nprobe, nth_element + sort avoids O(C log nprobe)
    // heap sifts while producing the identical sorted prefix (cluster IDs are unique).
    if(nprobe <= numC / 32){
        std::partial_sort(centroid_dist, centroid_dist + nprobe, centroid_dist + numC);
    } else {
        if(nprobe < numC){
            std::nth_element(centroid_dist, centroid_dist + nprobe, centroid_dist + numC);
        }
        std::sort(centroid_dist, centroid_dist + nprobe);
    }

    // ===========================================================================================================
    // Scan the first nprobe clusters.
    Result *ptr_centroid_dist = (&centroid_dist[0]);
    uint8_t  PORTABLE_ALIGN64 byte_query[B];   
    
    for(int pb=0;pb<nprobe;pb++){ 
        uint32_t c = ptr_centroid_dist -> second;
        float sqr_y = ptr_centroid_dist -> first;
        ptr_centroid_dist ++;
        
        // =======================================================================================================
        // Preprocess the residual query and the quantized query
        float vl, vr;
        space.range(rd_query, centroid + c * B, vl, vr);
        float width = (vr - vl) / ((1 << B_QUERY) - 1);
        uint32_t sum_q = 0;
        space.quantize(byte_query, rd_query, centroid + c * B, u, vl, width, sum_q);
        
#if defined(SCAN)               // Binary String Representation 
        uint64_t PORTABLE_ALIGN32 quant_query[B_QUERY * B / 64];
        memset(quant_query, 0, sizeof(quant_query));
        space.transpose_bin(byte_query, quant_query);
#elif defined(FAST_SCAN)        // Look-Up-Table Representation 
        uint8_t PORTABLE_ALIGN32 LUT[B / 4 * 16];
        pack_LUT<B>(byte_query, LUT);
#endif
        
#if defined(SCAN)        
        scan(KNNs, distK, k,\
                quant_query, binary_code + 1ull * start[c] * (B / 64), len[c], fac + start[c], \
                sqr_y, vl, width, sum_q,\
                query, data + 1ull * start[c] * D, id + start[c]);
#elif defined(FAST_SCAN)
        fast_scan(KNNs, distK, k, \
                LUT, packed_code + packed_start[c], len[c], fac + start[c], \
                sqr_y, vl, width, sum_q,\
                query, data + start[c] * D, id + start[c]);
#endif
    }
    return KNNs;
}




// ==============================================================================================================================
// Save and Load Functions
template <uint32_t D, uint32_t B>
void IVFRN<D, B>::save(char * filename){
    std::ofstream output(filename, std::ios::binary);

    uint32_t d = D;
    uint32_t b = B;
    output.write((char *) &N, sizeof(uint32_t));
    output.write((char *) &d, sizeof(uint32_t));
    output.write((char *) &C, sizeof(uint32_t));
    output.write((char *) &b, sizeof(uint32_t));

    output.write((char *) start     , C * sizeof(uint32_t));
    output.write((char *) len       , C * sizeof(uint32_t));
    output.write((char *) id        , N * sizeof(uint32_t));
    output.write((char *) dist_to_c , N * sizeof(float));
    output.write((char *) x0        , N * sizeof(float));

    output.write((char *) centroid, C * B * sizeof(float));
    output.write((char *) data, 1ull * N * D * sizeof(float));
    output.write((char *) binary_code, 1ull * N * B / 64 * sizeof(uint64_t));
    
    output.close();
    std::cerr << "Saved!" << std::endl;
}

// load impl
template <uint32_t D, uint32_t B>
void IVFRN<D, B>::load(char * filename){
    std::ifstream input(filename, std::ios::binary);
    //std::cerr << filename << std::endl;

    if (!input.is_open())
        throw std::runtime_error("Cannot open file");

    uint32_t d;
    uint32_t b;
    input.read((char *) &N, sizeof(uint32_t));
    input.read((char *) &d, sizeof(uint32_t));
    input.read((char *) &C, sizeof(uint32_t));
    input.read((char *) &b, sizeof(uint32_t));

    std::cerr << d << std::endl;
    assert(d == D);
    assert(b == B);

    u = new float [B];
#if defined(RANDOM_QUERY_QUANTIZATION)
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<> uniform(0.0, 1.0);
    for(int i=0;i<B;i++)u[i] = uniform(gen);
#else 
    for(int i=0;i<B;i++)u[i] = 0.5;
#endif 

    centroid     = new float [C * B];
    data         = new float [N * D];

    binary_code  = static_cast<uint64_t*>(aligned_alloc(256, N * B / 64 * sizeof(uint64_t)));

    start        = new uint32_t [C];
    len          = new uint32_t [C];
    id           = new uint32_t [N];
    dist_to_c    = new float [N];
    x0           = new float [N];

    fac          = new Factor[N];

    input.read((char *) start      , C * sizeof(uint32_t));
    input.read((char *) len        , C * sizeof(uint32_t));
    input.read((char *) id         , N * sizeof(uint32_t));
    input.read((char *) dist_to_c  , N * sizeof(float));
    input.read((char *) x0         , N * sizeof(float));
    
    input.read((char *) centroid   , C * B * sizeof(float));
    input.read((char *) data, 1ull * N * D * sizeof(float));
    input.read((char *) binary_code, 1ull * N * B / 64 * sizeof(uint64_t));

#if defined(FAST_SCAN)
    packed_start = new uint32_t [C];
    int cur = 0;
    for(int i=0;i<C;i++){
        packed_start[i] = cur;
        cur += (len[i] + 31) / 32 * 32 * B / 8;
    }
    packed_code = static_cast<uint8_t*>(aligned_alloc(32, cur * sizeof(uint8_t)));
    for(int i=0;i<C;i++){
        pack_codes<B>(binary_code + 1ull * start[i] * (B / 64), len[i], packed_code + 1ull * packed_start[i]);
    }
#else 
    packed_start = NULL;
    packed_code  = NULL;
#endif
    for(int i=0;i<N;i++){
        long double x_x0 = (long double) dist_to_c[i] / x0[i];
        fac[i].sqr_x = dist_to_c[i] * dist_to_c[i];
        fac[i].error = 2 * max_x1 * std::sqrt(x_x0 * x_x0 - dist_to_c[i] * dist_to_c[i]);
        fac[i].factor_ppc = -2 / fac_norm * x_x0  * ((float)space.popcount(binary_code + i * B / 64) * 2 - B);
        fac[i].factor_ip = -2 / fac_norm * x_x0;
    }
    input.close();
}


// ==============================================================================================================================
// Construction and Deconstruction Functions
template <uint32_t D, uint32_t B>
IVFRN<D, B>::IVFRN(){
    N = C = 0;
    start = len = id = NULL;
    x0 = dist_to_c = centroid = data = NULL;
    binary_code = NULL;
    fac = NULL;
    u = NULL;
}

template <uint32_t D, uint32_t B>
IVFRN<D, B>::IVFRN(const Matrix<float> &X, const Matrix<float> &_centroids, const Matrix<float> &dist_to_centroid, 
            const Matrix<float> &_x0, const Matrix<uint32_t> &cluster_id, const Matrix<uint64_t> &binary){
    fac=NULL;
    u = NULL;

    N = X.n;
    C = _centroids.n;
    
    // check uint64_t
    assert(B % 64 == 0);
    assert(B >= D);

    start = new uint32_t [C];
    len   = new uint32_t [C];
    id    = new uint32_t [N];
    dist_to_c = new float [N];
    x0 = new float [N];

    memset(len, 0, C * sizeof(uint32_t));
    for(int i=0;i<N;i++)len[cluster_id.data[i]] ++;
    int sum = 0;
    for(int i=0;i<C;i++){
        start[i] = sum;
        sum += len[i];
    }
    for(int i=0;i<N;i++){
        id[start[cluster_id.data[i]]] = i;
        dist_to_c[start[cluster_id.data[i]]] = dist_to_centroid.data[i];
        x0[start[cluster_id.data[i]]] = _x0.data[i];
        start[cluster_id.data[i]]++;
    }
    for(int i=0;i<C;i++){
        start[i] -= len[i];
    }

    centroid        = new float [C * B];
    data            = new float [1ull * N * D];
    binary_code     = new uint64_t [1ull * N * B / 64];

    std::memcpy(centroid, _centroids.data, C * B * sizeof(float));
    float * data_ptr = data;
    uint64_t * binary_code_ptr = binary_code;

    for(int i=0;i<N;i++){
        int x = id[i];
        std::memcpy(data_ptr, X.data + 1ull * x * D, D * sizeof(float));
        std::memcpy(binary_code_ptr, binary.data + 1ull * x * (B / 64), (B / 64) * sizeof(uint64_t));
        data_ptr += D;
        binary_code_ptr += B / 64;
    }
}

template <uint32_t D, uint32_t B>
IVFRN<D, B>::~IVFRN(){
    if(id != NULL)          delete [] id;
    if(dist_to_c != NULL)   delete [] dist_to_c;
    if(len != NULL)         delete [] len;
    if(start != NULL)       delete [] start;
    if(x0 != NULL)          delete [] x0;
    if(data != NULL)        delete [] data;
    if(fac != NULL)         delete [] fac;
    if(u  != NULL)          delete [] u;
    if(binary_code != NULL) std::free(binary_code);
    // if(pack_codes  != NULL) std::free(pack_codes);
    if(centroid != NULL)    std::free(centroid);
}
