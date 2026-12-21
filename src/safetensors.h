// Memory-mapped safetensors reader. Weights are used in place: nothing is copied,
// pages are faulted in on first touch and stay evictable by the OS.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace kiln {

class MappedFile {
 public:
  explicit MappedFile(const std::string& path);
  ~MappedFile();
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  const uint8_t* data() const { return data_; }
  size_t size() const { return size_; }

 private:
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
};

// Q8 and Q4 are this project's extension to the format: each row is split into groups of
// kGroup weights, stored as an f32 scale followed by the group's signed integers.
enum class DType { F32, BF16, Q8, Q4 };
inline constexpr size_t kGroup = 32;
inline constexpr size_t group_bytes(DType t) {
  return t == DType::F32 ? kGroup * 4 : t == DType::BF16 ? kGroup * 2
         : t == DType::Q8 ? 4 + kGroup : 4 + kGroup / 2;
}
inline bool is_quantized(DType t) { return t == DType::Q8 || t == DType::Q4; }
// Quantized rows must be a whole number of groups.
inline size_t row_bytes(DType t, size_t cols) {
  return is_quantized(t) ? cols / kGroup * group_bytes(t) : cols * (t == DType::F32 ? 4 : 2);
}
const char* dtype_name(DType t);

struct TensorView {
  DType dtype;
  std::vector<int64_t> shape;
  const void* data;
};

class SafeTensors {
 public:
  explicit SafeTensors(const std::string& path);
  bool has(const std::string& name) const { return tensors_.count(name) != 0; }
  // Throws if the tensor is absent or its shape differs from `shape`.
  const TensorView& get(const std::string& name, const std::vector<int64_t>& shape) const;
  const std::unordered_map<std::string, TensorView>& all() const { return tensors_; }
  size_t file_size() const { return file_.size(); }

 private:
  MappedFile file_;
  std::unordered_map<std::string, TensorView> tensors_;
};

// Writes tensors whose data is produced one at a time, to keep memory use low.
struct TensorOut {
  std::string name;
  DType dtype;
  std::vector<int64_t> shape;
  std::function<const void*()> data;  // valid until the next call
};
void write_safetensors(const std::string& path, const std::vector<TensorOut>& tensors);

std::string read_file(const std::string& path);

}  // namespace kiln
