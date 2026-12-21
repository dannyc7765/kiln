// Memory-mapped safetensors reader. Weights are used in place: nothing is copied,
// pages are faulted in on first touch and stay evictable by the OS.
#pragma once
#include <cstddef>
#include <cstdint>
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

enum class DType { F32, BF16 };
inline size_t dtype_size(DType t) { return t == DType::F32 ? 4 : 2; }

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
  size_t file_size() const { return file_.size(); }

 private:
  MappedFile file_;
  std::unordered_map<std::string, TensorView> tensors_;
};

std::string read_file(const std::string& path);

}  // namespace kiln
