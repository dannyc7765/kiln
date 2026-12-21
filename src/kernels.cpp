#include "kernels.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define KILN_AVX2 1
#endif

namespace kiln {

static inline float bf16_to_f32(uint16_t v) { return std::bit_cast<float>(uint32_t(v) << 16); }
static inline float widen(float v) { return v; }
static inline float widen(uint16_t v) { return bf16_to_f32(v); }

// Element k of a quantized row.
static inline float dequantize(const uint8_t* row, DType t, size_t k) {
  const uint8_t* group = row + k / kGroup * group_bytes(t);
  float scale;
  std::memcpy(&scale, group, 4);
  const size_t i = k % kGroup;
  const int q = t == DType::Q8 ? int8_t(group[4 + i])
                               : int8_t(uint8_t(group[4 + i / 2] >> (i % 2 * 4) << 4)) >> 4;
  return scale * float(q);
}

void quantize_row(const float* x, size_t cols, DType to, void* out) {
  const int bits = to == DType::Q8 ? 8 : 4, lo = -(1 << (bits - 1)), hi = -lo - 1;
  uint8_t* group = static_cast<uint8_t*>(out);
  for (size_t g = 0; g < cols; g += kGroup, group += group_bytes(to)) {
    // Map the largest-magnitude weight to the extra negative code, so all 2^bits levels are
    // used. The scale is negative when that weight is positive. Searching for a scale with
    // lower squared error did not improve perplexity (BENCHMARKS.md).
    float extreme = 0;
    for (size_t i = 0; i < kGroup; ++i)
      if (std::fabs(x[g + i]) > std::fabs(extreme)) extreme = x[g + i];
    const float scale = extreme / float(lo);
    std::memset(group, 0, group_bytes(to));
    std::memcpy(group, &scale, 4);
    for (size_t i = 0; i < kGroup && scale != 0; ++i) {
      const int q = std::clamp(int(std::lround(x[g + i] / scale)), lo, hi);
      if (to == DType::Q8) group[4 + i] = uint8_t(q);
      else group[4 + i / 2] |= uint8_t((q & 15) << (i % 2 * 4));
    }
  }
}

const char* simd_name() {
#ifdef KILN_AVX2
  return "avx2+fma";
#else
  return "scalar";
#endif
}

#ifdef KILN_AVX2

static inline __m256 load8(const float* p) { return _mm256_loadu_ps(p); }
static inline __m256 load8(const uint16_t* p) {
  __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16));
}

static inline float hsum(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

// e^x, Cephes-style: x = n ln2 + r, polynomial in r. About 1 ulp over the clamped range.
static inline __m256 exp8(__m256 x) {
  x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3f)), _mm256_set1_ps(88.0f));
  __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                             _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
  r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
  __m256 p = _mm256_set1_ps(1.9875691500e-4f);
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
  __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

// MR weight rows against NR input vectors. One accumulator per output keeps the
// operation order independent of MR and NR. 4x3 uses all 16 ymm registers:
// 12 accumulators, 3 inputs, 1 weight.
template <int MR, int NR, class W>
static void tile(const W* w, size_t ldw, const float* x, size_t ldx, size_t cols, float* y,
                 size_t ldy) {
  __m256 acc[MR][NR];
  for (auto& row : acc)
    for (auto& a : row) a = _mm256_setzero_ps();
  size_t k = 0;
  for (; k + 8 <= cols; k += 8) {
    __m256 xv[NR];
    for (int j = 0; j < NR; ++j) xv[j] = load8(x + j * ldx + k);
    for (int i = 0; i < MR; ++i) {
      __m256 wv = load8(w + i * ldw + k);
      for (int j = 0; j < NR; ++j) acc[i][j] = _mm256_fmadd_ps(wv, xv[j], acc[i][j]);
    }
  }
  for (int i = 0; i < MR; ++i)
    for (int j = 0; j < NR; ++j) {
      float s = hsum(acc[i][j]);
      for (size_t t = k; t < cols; ++t) s += widen(w[i * ldw + t]) * x[j * ldx + t];
      y[j * ldy + i] = s;
    }
}

// Eight quantized weights, starting at element k of a group, as unscaled floats.
template <DType T>
static inline __m256 load_q8(const uint8_t* q, size_t k) {
  if constexpr (T == DType::Q8) {
    __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + k));
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
  } else {
    // Eight nibbles fit one 32-bit word: broadcast it, shift each to the top of its lane,
    // then sign-extend back down.
    int32_t word;
    std::memcpy(&word, q + k / 2, 4);
    __m256i v = _mm256_sllv_epi32(_mm256_set1_epi32(word),
                                  _mm256_setr_epi32(28, 24, 20, 16, 12, 8, 4, 0));
    return _mm256_cvtepi32_ps(_mm256_srai_epi32(v, 28));
  }
}

static void unpack_row(const uint8_t* row, DType t, size_t cols, float* out) {
  auto run = [&]<DType T>() {
    for (size_t g = 0; g < cols; g += kGroup, row += group_bytes(T))
      for (size_t k = 0; k < kGroup; k += 8)
        _mm256_storeu_ps(out + g + k,
                         _mm256_mul_ps(load_q8<T>(row + 4, k),
                                       _mm256_broadcast_ss(reinterpret_cast<const float*>(row))));
  };
  if (t == DType::Q8) run.template operator()<DType::Q8>();
  else run.template operator()<DType::Q4>();
}

// The same tile for quantized rows. The scale is applied to the weights rather than to a
// per-group sum, which keeps one accumulator per output and costs one multiply per row,
// shared by all NR inputs.
template <int MR, int NR, DType T>
static void tile_q(const uint8_t* w, size_t ldw, const float* x, size_t ldx, size_t cols,
                   float* y, size_t ldy) {
  constexpr size_t gb = group_bytes(T);
  __m256 acc[MR][NR];
  for (auto& row : acc)
    for (auto& a : row) a = _mm256_setzero_ps();
  for (size_t g = 0; g < cols / kGroup; ++g) {
    for (size_t k = 0; k < kGroup; k += 8) {
      for (int i = 0; i < MR; ++i) {
        const uint8_t* group = w + i * ldw + g * gb;
        __m256 wv = _mm256_mul_ps(load_q8<T>(group + 4, k),
                                  _mm256_broadcast_ss(reinterpret_cast<const float*>(group)));
        for (int j = 0; j < NR; ++j)
          acc[i][j] = _mm256_fmadd_ps(wv, load8(x + j * ldx + g * kGroup + k), acc[i][j]);
      }
    }
    // Each row is a separate stream of 20 or 36 byte groups; fetch well ahead.
    for (int i = 0; i < MR; ++i)
      _mm_prefetch(reinterpret_cast<const char*>(w + i * ldw + g * gb + 512), _MM_HINT_T0);
  }
  for (int i = 0; i < MR; ++i)
    for (int j = 0; j < NR; ++j) y[j * ldy + i] = hsum(acc[i][j]);
}

float dot(const float* a, const float* b, size_t n) {
  float out;
  tile<1, 1>(a, n, b, n, n, &out, 1);
  return out;
}

void axpy(float a, const float* x, float* y, size_t n) {
  __m256 av = _mm256_set1_ps(a);
  size_t i = 0;
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(y + i, _mm256_fmadd_ps(av, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
  for (; i < n; ++i) y[i] += a * x[i];
}

void softmax(float* x, size_t n) {
  __m256 mv = _mm256_set1_ps(-INFINITY);
  size_t i = 0;
  for (; i + 8 <= n; i += 8) mv = _mm256_max_ps(mv, _mm256_loadu_ps(x + i));
  alignas(32) float tmp[8];
  _mm256_store_ps(tmp, mv);
  float mx = *std::max_element(tmp, tmp + 8);
  for (; i < n; ++i) mx = std::max(mx, x[i]);

  mv = _mm256_set1_ps(mx);
  __m256 sum = _mm256_setzero_ps();
  for (i = 0; i + 8 <= n; i += 8) {
    __m256 e = exp8(_mm256_sub_ps(_mm256_loadu_ps(x + i), mv));
    _mm256_storeu_ps(x + i, e);
    sum = _mm256_add_ps(sum, e);
  }
  float total = hsum(sum);
  if (i < n) {
    std::fill(tmp, tmp + 8, 0.0f);
    std::memcpy(tmp, x + i, (n - i) * sizeof(float));
    _mm256_store_ps(tmp, exp8(_mm256_sub_ps(_mm256_load_ps(tmp), mv)));
    for (size_t j = i; j < n; ++j) total += x[j] = tmp[j - i];
  }
  const float inv = 1.0f / total;
  __m256 iv = _mm256_set1_ps(inv);
  for (i = 0; i + 8 <= n; i += 8)
    _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), iv));
  for (; i < n; ++i) x[i] *= inv;
}

static void exp_inplace(float* x, size_t n) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, exp8(_mm256_loadu_ps(x + i)));
  if (i < n) {
    alignas(32) float t[8] = {};
    std::memcpy(t, x + i, (n - i) * sizeof(float));
    _mm256_store_ps(t, exp8(_mm256_load_ps(t)));
    std::memcpy(x + i, t, (n - i) * sizeof(float));
  }
}

// out[d] += sum over s of p[s] * v[s][d], in order of s, holding 32 outputs in registers.
static void accumulate(const float* p, const float* v, size_t n, size_t dim, float* out) {
  size_t d = 0;
  for (; d + 32 <= dim; d += 32) {
    __m256 o0 = _mm256_loadu_ps(out + d), o1 = _mm256_loadu_ps(out + d + 8),
           o2 = _mm256_loadu_ps(out + d + 16), o3 = _mm256_loadu_ps(out + d + 24);
    for (size_t s = 0; s < n; ++s) {
      const __m256 ps = _mm256_set1_ps(p[s]);
      const float* row = v + s * dim + d;
      o0 = _mm256_fmadd_ps(ps, _mm256_loadu_ps(row), o0);
      o1 = _mm256_fmadd_ps(ps, _mm256_loadu_ps(row + 8), o1);
      o2 = _mm256_fmadd_ps(ps, _mm256_loadu_ps(row + 16), o2);
      o3 = _mm256_fmadd_ps(ps, _mm256_loadu_ps(row + 24), o3);
    }
    _mm256_storeu_ps(out + d, o0);
    _mm256_storeu_ps(out + d + 8, o1);
    _mm256_storeu_ps(out + d + 16, o2);
    _mm256_storeu_ps(out + d + 24, o3);
  }
  for (; d < dim; ++d)
    for (size_t s = 0; s < n; ++s) out[d] += p[s] * v[s * dim + d];
}

static inline __m256 silu_mul8(__m256 g, __m256 u) {
  const __m256 one = _mm256_set1_ps(1.0f);
  __m256 neg = _mm256_xor_ps(g, _mm256_set1_ps(-0.0f));
  __m256 s = _mm256_div_ps(g, _mm256_add_ps(one, exp8(neg)));
  return _mm256_mul_ps(s, u);
}

void silu_mul(const float* gate, const float* up, size_t n, float* out) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(out + i, silu_mul8(_mm256_loadu_ps(gate + i), _mm256_loadu_ps(up + i)));
  if (i < n) {
    alignas(32) float g[8] = {}, u[8] = {};
    std::memcpy(g, gate + i, (n - i) * sizeof(float));
    std::memcpy(u, up + i, (n - i) * sizeof(float));
    _mm256_store_ps(g, silu_mul8(_mm256_load_ps(g), _mm256_load_ps(u)));
    std::memcpy(out + i, g, (n - i) * sizeof(float));
  }
}

#else  // scalar fallback

static void unpack_row(const uint8_t* row, DType t, size_t cols, float* out) {
  for (size_t k = 0; k < cols; ++k) out[k] = dequantize(row, t, k);
}

template <int MR, int NR, class W>
static void tile(const W* w, size_t ldw, const float* x, size_t ldx, size_t cols, float* y,
                 size_t ldy) {
  for (int i = 0; i < MR; ++i)
    for (int j = 0; j < NR; ++j) {
      float s = 0;
      for (size_t k = 0; k < cols; ++k) s += widen(w[i * ldw + k]) * x[j * ldx + k];
      y[j * ldy + i] = s;
    }
}

template <int MR, int NR, DType T>
static void tile_q(const uint8_t* w, size_t ldw, const float* x, size_t ldx, size_t cols,
                   float* y, size_t ldy) {
  for (int i = 0; i < MR; ++i)
    for (int j = 0; j < NR; ++j) {
      float s = 0;
      for (size_t k = 0; k < cols; ++k) s += dequantize(w + i * ldw, T, k) * x[j * ldx + k];
      y[j * ldy + i] = s;
    }
}

float dot(const float* a, const float* b, size_t n) {
  float s = 0;
  for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}

void axpy(float a, const float* x, float* y, size_t n) {
  for (size_t i = 0; i < n; ++i) y[i] += a * x[i];
}

void softmax(float* x, size_t n) {
  const float mx = *std::max_element(x, x + n);
  float sum = 0;
  for (size_t i = 0; i < n; ++i) sum += x[i] = std::exp(x[i] - mx);
  for (size_t i = 0; i < n; ++i) x[i] /= sum;
}

static void exp_inplace(float* x, size_t n) {
  for (size_t i = 0; i < n; ++i) x[i] = std::exp(x[i]);
}

static void accumulate(const float* p, const float* v, size_t n, size_t dim, float* out) {
  for (size_t d = 0; d < dim; ++d)
    for (size_t s = 0; s < n; ++s) out[d] += p[s] * v[s * dim + d];
}

void silu_mul(const float* gate, const float* up, size_t n, float* out) {
  for (size_t i = 0; i < n; ++i) out[i] = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
}

#endif

void rms_norm(const float* x, const float* weight, float eps, size_t n, float* out) {
  const float scale = 1.0f / std::sqrt(dot(x, x, n) / float(n) + eps);
  for (size_t i = 0; i < n; ++i) out[i] = x[i] * scale * weight[i];
}

// Rows [r0, r1) for all n tokens. Tokens are the outer loop so a group of three inputs
// stays in L1 while the weight rows stream past; the caller keeps r1 - r0 small enough
// for those rows to stay in L2 across token groups.
template <DType T>
static void linear_rows(const void* data, size_t rows, size_t cols, const float* x, size_t n,
                        float* y, size_t r0, size_t r1) {
  auto call = [&]<int MR, int NR>(size_t r, size_t t) {
    const float* xt = x + t * cols;
    float* yt = y + t * rows + r;
    const uint8_t* w = static_cast<const uint8_t*>(data) + r * row_bytes(T, cols);
    if constexpr (T == DType::BF16)
      tile<MR, NR>(reinterpret_cast<const uint16_t*>(w), cols, xt, cols, cols, yt, rows);
    else if constexpr (T == DType::F32)
      tile<MR, NR>(reinterpret_cast<const float*>(w), cols, xt, cols, cols, yt, rows);
    else
      tile_q<MR, NR, T>(w, row_bytes(T, cols), xt, cols, cols, yt, rows);
  };
  auto columns = [&]<int NR>(size_t t) {
    size_t r = r0;
    for (; r + 4 <= r1; r += 4) call.template operator()<4, NR>(r, t);
    for (; r < r1; ++r) call.template operator()<1, NR>(r, t);
  };
  size_t t = 0;
  for (; t + 3 <= n; t += 3) columns.template operator()<3>(t);
  if (n - t == 2) columns.template operator()<2>(t);
  if (n - t == 1) columns.template operator()<1>(t);
}

// Prefill path for quantized weights. Unpacking costs more than the multiply-add it feeds, so
// unpack four rows once and reuse them for every token. The products and their order are
// those of tile_q, so the results are the same bits.
static void linear_rows_unpacked(const Matrix& w, const float* x, size_t n, float* y, size_t r0,
                                 size_t r1) {
  thread_local std::vector<float> buf;
  if (buf.size() < 4 * w.cols) buf.resize(4 * w.cols);
  const size_t stride = row_bytes(w.dtype, w.cols);
  for (size_t r = r0; r < r1; r += 4) {
    const size_t m = std::min<size_t>(4, r1 - r);
    for (size_t i = 0; i < m; ++i)
      unpack_row(static_cast<const uint8_t*>(w.data) + (r + i) * stride, w.dtype, w.cols,
                 &buf[i * w.cols]);
    linear_rows<DType::F32>(buf.data(), w.rows, w.cols, x, n, y + r, 0, m);
  }
}

void linear(ThreadPool& pool, const Matrix& w, const float* bias, const float* x, size_t n,
            float* y) {
  // About 128 KiB of weights per chunk: a quarter of a Zen 3 L2.
  const size_t grain =
      std::max<size_t>(4, ((128u << 10) / row_bytes(w.dtype, w.cols)) & ~size_t(3));
  const auto rows = w.dtype == DType::BF16 ? linear_rows<DType::BF16>
                    : w.dtype == DType::Q8 ? linear_rows<DType::Q8>
                    : w.dtype == DType::Q4 ? linear_rows<DType::Q4> : linear_rows<DType::F32>;
  pool.parallel_for(w.rows, grain, [&](size_t r0, size_t r1) {
    if (is_quantized(w.dtype) && n > 3) linear_rows_unpacked(w, x, n, y, r0, r1);
    else rows(w.data, w.rows, w.cols, x, n, y, r0, r1);
    if (bias)
      for (size_t t = 0; t < n; ++t)
        for (size_t r = r0; r < r1; ++r) y[t * w.rows + r] += bias[r];
  });
}

void attend_unfused(const float* q, size_t heads, size_t dim, const KVRun* runs, size_t len,
                    float scale, float* out) {
  thread_local std::vector<float> score;
  if (score.size() < len) score.resize(len);
  for (size_t h = 0; h < heads; ++h) {
    const float* qh = q + h * dim;
    float* o = out + h * dim;
    size_t s = 0;
    for (const KVRun* r = runs; s < len; ++r)
      for (size_t i = 0; i < r->n && s < len; ++i, ++s) score[s] = dot(qh, r->k + i * dim, dim) * scale;
    softmax(score.data(), len);
    std::fill_n(o, dim, 0.0f);
    s = 0;
    for (const KVRun* r = runs; s < len; ++r)
      for (size_t i = 0; i < r->n && s < len; ++i, ++s) axpy(score[s], r->v + i * dim, o, dim);
  }
}

void attend(const float* q, size_t heads, size_t dim, const KVRun* runs, size_t len, float scale,
            float* out) {
  constexpr size_t kChunk = 16;
  constexpr size_t kMaxHeads = 32;
  if (heads > kMaxHeads) return attend_unfused(q, heads, dim, runs, len, scale, out);
  float m[kMaxHeads], l[kMaxHeads];  // running max and running sum of exponentials, per head
  alignas(32) float scores[kMaxHeads * kChunk];
  std::fill_n(m, heads, -INFINITY);
  std::fill_n(l, heads, 0.0f);
  std::fill_n(out, heads * dim, 0.0f);

  size_t pos = 0;
  for (const KVRun* r = runs; pos < len; ++r) {
    for (size_t i = 0; i < r->n && pos < len;) {
      const size_t n = std::min({kChunk - pos % kChunk, r->n - i, len - pos});
      const float *k = r->k + i * dim, *v = r->v + i * dim;
      // Scores for n keys and all heads. Every head reuses the key rows while they are in L1.
      // The keys play the weight rows of a tiny matmul, so the register-blocked tile kernel
      // computes the scores. Its per-element arithmetic is that of dot().
      linear_rows<DType::F32>(k, n, dim, q, heads, scores, 0, n);
      for (size_t h = 0; h < heads; ++h) {
        float* ph = scores + h * n;
        for (size_t s = 0; s < n; ++s) ph[s] *= scale;
        const float mx = std::max(m[h], *std::max_element(ph, ph + n));
        // Rescale what has been accumulated so far to the new maximum.
        const float correction = std::exp(m[h] - mx);
        m[h] = mx;
        for (size_t s = 0; s < n; ++s) ph[s] -= mx;
        exp_inplace(ph, n);
        float sum = 0;
        for (size_t s = 0; s < n; ++s) sum += ph[s];
        l[h] = l[h] * correction + sum;
        float* o = out + h * dim;
        if (correction != 1.0f)
          for (size_t d = 0; d < dim; ++d) o[d] *= correction;
        accumulate(ph, v, n, dim, o);
      }
      i += n;
      pos += n;
    }
  }
  for (size_t h = 0; h < heads; ++h) {
    const float inv = 1.0f / l[h];
    for (size_t d = 0; d < dim; ++d) out[h * dim + d] *= inv;
  }
}

void copy_row(const Matrix& w, size_t row, float* out) {
  if (w.dtype == DType::F32) {
    std::memcpy(out, static_cast<const float*>(w.data) + row * w.cols, w.cols * sizeof(float));
  } else if (is_quantized(w.dtype)) {
    const uint8_t* src = static_cast<const uint8_t*>(w.data) + row * row_bytes(w.dtype, w.cols);
    for (size_t i = 0; i < w.cols; ++i) out[i] = dequantize(src, w.dtype, i);
  } else {
    const uint16_t* src = static_cast<const uint16_t*>(w.data) + row * w.cols;
    for (size_t i = 0; i < w.cols; ++i) out[i] = bf16_to_f32(src[i]);
  }
}

}  // namespace kiln
