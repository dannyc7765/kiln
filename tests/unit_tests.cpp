// Model-free tests: kernels against scalar references, parser edge cases, thread pool.
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "json.h"
#include "kernels.h"
#include "kv_cache.h"
#include "safetensors.h"
#include "threadpool.h"
#include "unicode.h"

using namespace kiln;

static int failures = 0;
#define CHECK(cond)                                                      \
  do {                                                                   \
    if (!(cond)) {                                                       \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
      ++failures;                                                        \
    }                                                                    \
  } while (0)

static bool throws(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

static std::vector<float> randn(size_t n, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> d;
  std::vector<float> v(n);
  for (float& x : v) x = d(rng);
  return v;
}

static void test_linear() {
  ThreadPool one(1), many(4);
  for (size_t cols : {8, 13, 64}) {
    const size_t rows = 23, n = 8;
    std::vector<float> w = randn(rows * cols, 1), x = randn(n * cols, 2), bias = randn(rows, 3);
    std::vector<uint16_t> wb(w.size());
    for (size_t i = 0; i < w.size(); ++i) {  // truncate, so both dtypes hold equal values
      uint32_t bits;
      std::memcpy(&bits, &w[i], 4);
      wb[i] = uint16_t(bits >> 16);
      bits &= 0xFFFF0000u;
      std::memcpy(&w[i], &bits, 4);
    }
    const Matrix f32{DType::F32, rows, cols, w.data()}, bf16{DType::BF16, rows, cols, wb.data()};
    std::vector<float> a(n * rows), b(n * rows), c(n * rows);
    linear(one, f32, bias.data(), x.data(), n, a.data());
    linear(many, bf16, bias.data(), x.data(), n, b.data());
    for (size_t t = 0; t < n; ++t)
      linear(one, bf16, bias.data(), &x[t * cols], 1, &c[t * rows]);
    CHECK(a == b);  // dtype and thread count change nothing
    CHECK(a == c);  // nor does batching: bit-identical
    for (size_t t = 0; t < n; ++t)
      for (size_t r = 0; r < rows; ++r) {
        double ref = bias[r];
        for (size_t k = 0; k < cols; ++k) ref += double(w[r * cols + k]) * x[t * cols + k];
        CHECK(std::fabs(ref - a[t * rows + r]) < 1e-4);
      }
  }
}

static void test_quantized_linear() {
  ThreadPool one(1), many(4);
  const size_t rows = 11, cols = 96, n = 5;
  std::vector<float> w = randn(rows * cols, 6), x = randn(n * cols, 7);
  std::fill_n(&w[kGroup], kGroup, 0.0f);  // an all-zero group must not divide by zero
  for (DType t : {DType::Q8, DType::Q4}) {
    const size_t stride = row_bytes(t, cols);
    std::vector<uint8_t> q(rows * stride);
    for (size_t r = 0; r < rows; ++r) quantize_row(&w[r * cols], cols, t, &q[r * stride]);
    const Matrix m{t, rows, cols, q.data()};
    std::vector<float> back(rows * cols), a(n * rows), b(n * rows);
    for (size_t r = 0; r < rows; ++r) copy_row(m, r, &back[r * cols]);
    for (size_t g = 0; g < w.size(); g += kGroup) {
      float big = 0;
      for (size_t i = 0; i < kGroup; ++i) big = std::max(big, std::fabs(w[g + i]));
      const float step = big / (t == DType::Q8 ? 128 : 8);
      float worst = 0, square = 0;
      for (size_t i = 0; i < kGroup; ++i) {
        const float e = std::fabs(back[g + i] - w[g + i]);
        worst = std::max(worst, e);
        square += e * e;
      }
      // Half a step, or a full one for the largest positive code, which is clamped.
      CHECK(worst <= step * 1.001f);
      CHECK(square <= float(kGroup) * step * step / 4);
    }
    linear(many, m, nullptr, x.data(), n, a.data());
    for (size_t i = 0; i < n; ++i) linear(one, m, nullptr, &x[i * cols], 1, &b[i * rows]);
    CHECK(a == b);
    for (size_t i = 0; i < n; ++i)
      for (size_t r = 0; r < rows; ++r) {
        double ref = 0;
        for (size_t k = 0; k < cols; ++k) ref += double(back[r * cols + k]) * x[i * cols + k];
        CHECK(std::fabs(ref - a[i * rows + r]) < 1e-4);
      }
  }
}

static void test_attention() {
  const size_t heads = 7, dim = 64, len = 203;
  std::vector<float> q = randn(heads * dim, 8), k = randn(len * dim, 9), v = randn(len * dim, 10);
  for (float& x : k) x *= 3;  // peaky scores exercise the running-max correction
  // The same rows split into runs two ways: one contiguous run, and blocks of 16.
  std::vector<KVRun> whole = {{k.data(), v.data(), len}}, paged;
  for (size_t s = 0; s < len; s += 16) paged.push_back({&k[s * dim], &v[s * dim], 16});
  const float scale = 0.125f;
  std::vector<float> a(heads * dim), b(heads * dim), c(heads * dim);
  attend(q.data(), heads, dim, whole.data(), len, scale, a.data());
  attend(q.data(), heads, dim, paged.data(), len, scale, b.data());
  attend_unfused(q.data(), heads, dim, paged.data(), len, scale, c.data());
  CHECK(a == b);  // run layout does not change a bit
  for (size_t h = 0; h < heads; ++h) {
    std::vector<double> w(len);
    double mx = -1e300, sum = 0;
    for (size_t s = 0; s < len; ++s) {
      for (size_t d = 0; d < dim; ++d) w[s] += double(q[h * dim + d]) * k[s * dim + d];
      mx = std::max(mx, w[s] *= scale);
    }
    for (double& x : w) sum += x = std::exp(x - mx);
    for (size_t d = 0; d < dim; ++d) {
      double want = 0;
      for (size_t s = 0; s < len; ++s) want += w[s] / sum * v[s * dim + d];
      CHECK(std::fabs(a[h * dim + d] - want) < 1e-5);
      CHECK(std::fabs(c[h * dim + d] - want) < 1e-5);
    }
  }
}

static void test_vector_ops() {
  for (size_t n : {1, 7, 8, 9, 31, 100}) {
    std::vector<float> x = randn(n, 4), p = x;
    for (float& v : p) v *= 20;
    std::vector<double> ref(p.begin(), p.end());
    double mx = -1e30, sum = 0;
    for (double v : ref) mx = std::max(mx, v);
    for (double& v : ref) sum += v = std::exp(v - mx);
    softmax(p.data(), n);
    for (size_t i = 0; i < n; ++i) CHECK(std::fabs(p[i] - ref[i] / sum) < 1e-6);

    std::vector<float> g = randn(n, 5), out(n);
    for (float& v : g) v *= 10;
    silu_mul(g.data(), x.data(), n, out.data());
    for (size_t i = 0; i < n; ++i) {
      double want = double(g[i]) / (1 + std::exp(-double(g[i]))) * x[i];
      CHECK(std::fabs(out[i] - want) < 1e-5 * (1 + std::fabs(want)));
    }
  }
  std::vector<float> extreme = {-1e9f, 0.0f, -200.0f};
  softmax(extreme.data(), 3);
  CHECK(extreme[1] == 1.0f && extreme[0] < 1e-30f);
}

static void test_threadpool() {
  ThreadPool pool(4);
  for (int round = 0; round < 2000; ++round) {
    const size_t n = size_t(round % 97);
    std::vector<std::atomic<int>> hits(n);
    pool.parallel_for(n, 1 + round % 5, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) ++hits[i];
    });
    bool once = true;
    for (auto& h : hits) once &= h == 1;
    CHECK(once);
  }
}

static void test_json() {
  Json j = Json::parse(R"( {"a":[1,-2.5e1,true,null],"s":"\u00e9\ud83d\ude00\n","e":{}} )");
  CHECK(j.at("a").array()[1].number() == -25);
  CHECK(j.at("s").str() == "\xC3\xA9\xF0\x9F\x98\x80\n");
  CHECK(j.get("missing") == nullptr);
  CHECK(Json::parse(Json::quote("a\"\\\n\x01")).str() == "a\"\\\n\x01");
  for (const char* bad : {"", "{", "[1,]", "{\"a\"}", "nul", "\"\\x\"", "1 2", "[1", "inf", "\"a"})
    CHECK(throws([&] { Json::parse(bad); }));
  CHECK(throws([] { Json::parse(std::string(100000, '[')); }));  // no stack overflow
}

static void test_safetensors_rejects_bad_files() {
  const std::string path = "unit_test.safetensors";
  auto load = [&](const std::string& header, size_t data) {
    std::ofstream f(path, std::ios::binary);
    uint64_t len = header.size();
    f.write(reinterpret_cast<const char*>(&len), 8);
    f << header << std::string(data, '\0');
    f.close();
    SafeTensors st(path);
    st.get("t", {2, 2});
  };
  CHECK(!throws([&] { load(R"({"t":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}})", 16); }));
  CHECK(throws([&] { load(R"({"t":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}})", 8); }));
  CHECK(throws([&] { load(R"({"t":{"dtype":"F32","shape":[2,2],"data_offsets":[4,16]}})", 16); }));
  CHECK(throws([&] { load(R"({"t":{"dtype":"F32","shape":[4,1],"data_offsets":[0,16]}})", 16); }));
  CHECK(throws([&] { load(R"({"t":{"dtype":"I8","shape":[2,2],"data_offsets":[0,4]}})", 16); }));
  std::remove(path.c_str());
}

static void test_unicode() {
  CHECK(is_letter(0xE9) && is_letter(0x4E2D) && !is_letter('1') && is_number(0xBD));
  CHECK((nfc({'e', 0x301}) == std::vector<uint32_t>{0xE9}));
  CHECK((nfc({0x1112, 0x1161, 0x11AB}) == std::vector<uint32_t>{0xD55C}));
  CHECK((decode_utf8("\xFF\xC3") == std::vector<uint32_t>{0xFFFD, 0xFFFD}));
  CHECK(complete_utf8_prefix("a\xF0\x9F\x98") == 1);
  CHECK(complete_utf8_prefix("a\xC3\xA9") == 3);
}

static ModelConfig tiny_config() {
  ModelConfig c{};
  c.layers = 2;
  c.kv_heads = 3;
  c.head_dim = 4;
  return c;
}

static void write_token(PagedCache& kv, float tag) {
  for (size_t l = 0; l < 2; ++l)
    for (size_t h = 0; h < 3; ++h)
      for (size_t d = 0; d < 4; ++d) {
        kv.key(l, h, kv.size())[d] = tag + float(l * 100 + h * 10 + d);
        kv.value(l, h, kv.size())[d] = -tag - float(l * 100 + h * 10 + d);
      }
  kv.advance(1);
}

static bool holds(PagedCache& kv, size_t pos, float tag) {
  bool ok = true;
  for (size_t l = 0; l < 2; ++l)
    for (size_t h = 0; h < 3; ++h)
      for (size_t d = 0; d < 4; ++d)
        ok &= kv.key(l, h, pos)[d] == tag + float(l * 100 + h * 10 + d) &&
              kv.value(l, h, pos)[d] == -tag - float(l * 100 + h * 10 + d);
  return ok;
}

static void test_paged_cache() {
  BlockPool pool(tiny_config(), 4, 4);
  CHECK(pool.block_bytes() == 4 * BlockPool::bytes_per_token(tiny_config()));
  {
    PagedCache a(pool);
    CHECK(a.reserve(6) && a.blocks() == 2 && a.capacity() == 8 && pool.available() == 2);
    for (int i = 0; i < 6; ++i) write_token(a, float(i * 1000));
    CHECK(a.run(0) == 4 && a.run(5) == 3);

    PagedCache b = a.fork();  // shares both blocks
    CHECK(b.size() == 6 && pool.available() == 2);
    CHECK(b.reserve(1) && pool.available() == 1);  // copies the shared tail only
    write_token(b, 70000);
    CHECK(a.reserve(1) && pool.available() == 1);  // the tail is a's alone now
    write_token(a, 60000);
    for (int i = 0; i < 6; ++i) CHECK(holds(a, i, float(i * 1000)) && holds(b, i, float(i * 1000)));
    CHECK(holds(a, 6, 60000) && holds(b, 6, 70000));

    CHECK(!b.reserve(6) && b.blocks() == 2 && pool.available() == 1);  // all or nothing
    b.truncate(4);  // back to the block it shares with a
    CHECK(b.blocks() == 1 && pool.available() == 2);
    a.clear();
    CHECK(pool.available() == 3 && holds(b, 3, 3000));  // b keeps the shared block alive
    PagedCache c = std::move(b);
    CHECK(c.size() == 4 && b.size() == 0 && b.blocks() == 0);
  }
  CHECK(pool.available() == pool.total());  // nothing leaked
}

int main() {
  test_paged_cache();
  test_linear();
  test_quantized_linear();
  test_attention();
  test_vector_ops();
  test_threadpool();
  test_json();
  test_safetensors_rejects_bad_files();
  test_unicode();
  std::printf(failures ? "%d checks failed\n" : "all unit tests passed\n", failures);
  return failures != 0;
}
