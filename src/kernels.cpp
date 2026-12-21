#include "kernels.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define KILN_AVX2 1
#endif

namespace kiln {

static inline float bf16_to_f32(uint16_t v) { return std::bit_cast<float>(uint32_t(v) << 16); }
static inline float widen(float v) { return v; }
static inline float widen(uint16_t v) { return bf16_to_f32(v); }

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
template <class W>
static void linear_rows(const W* w, size_t rows, size_t cols, const float* x, size_t n, float* y,
                        size_t r0, size_t r1) {
  auto columns = [&]<int NR>(size_t t) {
    size_t r = r0;
    for (; r + 4 <= r1; r += 4)
      tile<4, NR>(w + r * cols, cols, x + t * cols, cols, cols, y + t * rows + r, rows);
    for (; r < r1; ++r)
      tile<1, NR>(w + r * cols, cols, x + t * cols, cols, cols, y + t * rows + r, rows);
  };
  size_t t = 0;
  for (; t + 3 <= n; t += 3) columns.template operator()<3>(t);
  if (n - t == 2) columns.template operator()<2>(t);
  if (n - t == 1) columns.template operator()<1>(t);
}

void linear(ThreadPool& pool, const Matrix& w, const float* bias, const float* x, size_t n,
            float* y) {
  // About 128 KiB of weights per chunk: a quarter of a Zen 3 L2.
  const size_t row_bytes = w.cols * dtype_size(w.dtype);
  const size_t grain = std::max<size_t>(4, ((128u << 10) / row_bytes) & ~size_t(3));
  pool.parallel_for(w.rows, grain, [&](size_t r0, size_t r1) {
    if (w.dtype == DType::BF16)
      linear_rows(static_cast<const uint16_t*>(w.data), w.rows, w.cols, x, n, y, r0, r1);
    else
      linear_rows(static_cast<const float*>(w.data), w.rows, w.cols, x, n, y, r0, r1);
    if (bias)
      for (size_t t = 0; t < n; ++t)
        for (size_t r = r0; r < r1; ++r) y[t * w.rows + r] += bias[r];
  });
}

void copy_row(const Matrix& w, size_t row, float* out) {
  if (w.dtype == DType::F32) {
    std::memcpy(out, static_cast<const float*>(w.data) + row * w.cols, w.cols * sizeof(float));
  } else {
    const uint16_t* src = static_cast<const uint16_t*>(w.data) + row * w.cols;
    for (size_t i = 0; i < w.cols; ++i) out[i] = bf16_to_f32(src[i]);
  }
}

}  // namespace kiln
