// Numeric kernels. AVX2/FMA with a scalar fallback.
//
// Invariant: every output element is produced by the same sequence of floating-point
// operations no matter how many rows or tokens are processed together, or how many
// threads run. A token therefore gets bit-identical results alone, inside a prompt,
// or inside a batch, which lets the tests compare execution strategies with ==.
#pragma once
#include <cstddef>
#include <cstdint>

#include "safetensors.h"
#include "threadpool.h"

namespace kiln {

// Row-major [rows, cols] weight matrix, as stored by Hugging Face: y = W x.
struct Matrix {
  DType dtype = DType::F32;
  size_t rows = 0, cols = 0;
  const void* data = nullptr;
};

// y[t, r] = dot(W[r], x[t]) + bias[r] for t < n. x is [n, cols], y is [n, rows].
void linear(ThreadPool& pool, const Matrix& w, const float* bias, const float* x, size_t n,
            float* y);

float dot(const float* a, const float* b, size_t n);
void axpy(float a, const float* x, float* y, size_t n);     // y += a * x
void softmax(float* x, size_t n);                           // in place
void rms_norm(const float* x, const float* weight, float eps, size_t n, float* out);
void silu_mul(const float* gate, const float* up, size_t n, float* out);  // silu(gate) * up
void copy_row(const Matrix& w, size_t row, float* out);     // converts to f32
// Symmetric quantization with one scale per group: q = round(x / scale). cols must be a
// multiple of kGroup; out holds row_bytes(to, cols) bytes.
void quantize_row(const float* x, size_t cols, DType to, void* out);

const char* simd_name();

}  // namespace kiln
