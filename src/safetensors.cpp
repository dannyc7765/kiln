#include "safetensors.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string_view>

#include "json.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace kiln {

#ifdef _WIN32
MappedFile::MappedFile(const std::string& path) {
  HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL, nullptr);
  if (f == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path);
  LARGE_INTEGER size;
  HANDLE map = nullptr;
  if (GetFileSizeEx(f, &size) && size.QuadPart > 0)
    map = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (map) {
    data_ = static_cast<const uint8_t*>(MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0));
    size_ = size_t(size.QuadPart);
    CloseHandle(map);  // the view keeps the mapping alive
  }
  CloseHandle(f);
  if (!data_) throw std::runtime_error("cannot map " + path);
}
MappedFile::~MappedFile() { UnmapViewOfFile(data_); }
#else
MappedFile::MappedFile(const std::string& path) {
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("cannot open " + path);
  struct stat st;
  void* p = MAP_FAILED;
  if (fstat(fd, &st) == 0 && st.st_size > 0) {
    size_ = size_t(st.st_size);
    p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
  }
  close(fd);
  if (p == MAP_FAILED) throw std::runtime_error("cannot map " + path);
  data_ = static_cast<const uint8_t*>(p);
}
MappedFile::~MappedFile() { munmap(const_cast<uint8_t*>(data_), size_); }
#endif

// Layout: u64 little-endian header length, JSON header, raw tensor data.
SafeTensors::SafeTensors(const std::string& path) : file_(path) {
  uint64_t header_len = 0;
  if (file_.size() < 8) throw std::runtime_error("safetensors: file too small: " + path);
  std::memcpy(&header_len, file_.data(), 8);
  if (header_len > file_.size() - 8) throw std::runtime_error("safetensors: truncated header");
  const uint8_t* base = file_.data() + 8 + header_len;
  const uint64_t data_len = file_.size() - 8 - header_len;

  Json header =
      Json::parse({reinterpret_cast<const char*>(file_.data()) + 8, size_t(header_len)});
  for (const auto& [name, info] : header.object()) {
    if (name == "__metadata__") continue;
    const std::string& dt = info.at("dtype").str();
    TensorView t;
    if (dt == "F32") t.dtype = DType::F32;
    else if (dt == "BF16") t.dtype = DType::BF16;
    else if (dt == "KILN_Q8") t.dtype = DType::Q8;
    else if (dt == "KILN_Q4") t.dtype = DType::Q4;
    else throw std::runtime_error("safetensors: unsupported dtype " + dt + " for " + name);

    // Offsets come from the file, so check them before anything dereferences them.
    uint64_t elements = 1;
    for (const Json& d : info.at("shape").array()) {
      int64_t dim = d.integer();
      if (dim < 0 || (dim > 0 && elements > 4 * data_len / uint64_t(dim)))
        throw std::runtime_error("safetensors: bad shape for " + name);
      elements *= uint64_t(dim);
      t.shape.push_back(dim);
    }
    if (is_quantized(t.dtype) && (t.shape.empty() || t.shape.back() % int64_t(kGroup) != 0))
      throw std::runtime_error("safetensors: bad shape for " + name);
    const uint64_t bytes = row_bytes(t.dtype, elements);
    const auto& off = info.at("data_offsets").array();
    if (off.size() != 2) throw std::runtime_error("safetensors: bad offsets for " + name);
    int64_t b = off[0].integer(), e = off[1].integer();
    if (b < 0 || e < b || uint64_t(e) > data_len || uint64_t(e - b) != bytes)
      throw std::runtime_error("safetensors: bad offsets for " + name);
    t.data = base + b;
    tensors_.emplace(name, std::move(t));
  }
}

const TensorView& SafeTensors::get(const std::string& name,
                                   const std::vector<int64_t>& shape) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) throw std::runtime_error("safetensors: missing tensor " + name);
  if (it->second.shape != shape)
    throw std::runtime_error("safetensors: unexpected shape for " + name);
  return it->second;
}

const char* dtype_name(DType t) {
  switch (t) {
    case DType::F32: return "F32";
    case DType::BF16: return "BF16";
    case DType::Q8: return "KILN_Q8";
    case DType::Q4: return "KILN_Q4";
  }
  return "";
}

static size_t tensor_bytes(const TensorOut& t) {
  size_t elements = 1;
  for (int64_t d : t.shape) elements *= size_t(d);
  return row_bytes(t.dtype, elements);
}

void write_safetensors(const std::string& path, const std::vector<TensorOut>& tensors) {
  std::string header = "{";
  size_t offset = 0;
  for (const TensorOut& t : tensors) {
    if (offset) header += ",";
    header += Json::quote(t.name) + ":{\"dtype\":\"" + dtype_name(t.dtype) + "\",\"shape\":[";
    for (size_t i = 0; i < t.shape.size(); ++i)
      header += (i ? "," : "") + std::to_string(t.shape[i]);
    header += "],\"data_offsets\":[" + std::to_string(offset) + ",";
    offset += tensor_bytes(t);
    header += std::to_string(offset) + "]}";
  }
  header += "}";
  header.resize((header.size() + 7) / 8 * 8, ' ');

  // Written under a temporary name, so an interrupted run never leaves a truncated model.
  const std::string part = path + ".part";
  {
    std::ofstream f(part, std::ios::binary);
    const uint64_t len = header.size();
    f.write(reinterpret_cast<const char*>(&len), 8);
    f << header;
    for (const TensorOut& t : tensors)
      f.write(static_cast<const char*>(t.data()), std::streamsize(tensor_bytes(t)));
    if (!f.flush()) throw std::runtime_error("cannot write " + part);
  }
  std::filesystem::rename(part, path);
}

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return std::move(ss).str();
}

}  // namespace kiln
