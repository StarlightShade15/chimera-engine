#include "chimera/checkpoint/checkpoint.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <vector>

namespace chimera::checkpoint {
namespace {

constexpr char kMagic[8] = {'C', 'H', 'M', 'K', 'P', 'K', 'T', '1'};
constexpr std::uint32_t kMinVersion = 1;
constexpr std::uint32_t kVersion = 2;
constexpr std::uint64_t kMaxTokenizerBytes = 64ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
constexpr std::uint64_t kMaxTensorCount = 1'000'000ULL;
constexpr std::uint64_t kMaxRank = 8ULL;
constexpr std::uint64_t kMaxJsonBytes = 4ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxNameBytes = 4096ULL;

std::uint64_t checksum_update(std::uint64_t state, const void* data, std::size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i) {
        state ^= bytes[i];
        state *= kFnvPrime;
    }
    return state;
}

std::uint64_t checked_product(const std::vector<std::uint64_t>& dimensions,
                              std::uint64_t declared) {
    std::uint64_t product = 1;
    for (const auto dimension : dimensions) {
        if (dimension != 0 && product > std::numeric_limits<std::uint64_t>::max() / dimension) {
            throw std::invalid_argument("checkpoint tensor shape overflows");
        }
        product *= dimension;
    }
    if (product != declared) {
        throw std::invalid_argument("checkpoint tensor element count does not match its shape");
    }
    return product;
}

class Writer {
public:
    explicit Writer(const std::string& path)
        : output_(path, std::ios::binary | std::ios::trunc) {
        if (!output_) throw std::runtime_error("cannot open checkpoint for writing: " + path);
    }

    template <class T>
    void pod(const T& value) {
        static_assert(std::is_trivially_copyable_v<T>, "checkpoint fields must be trivially copyable");
        write(&value, sizeof(value));
    }

    void write(const void* data, std::size_t size) {
        if (size != 0) {
            output_.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
            if (!output_) throw std::runtime_error("checkpoint write failed");
            checksum_ = checksum_update(checksum_, data, size);
        }
    }

    void write_unchecked(const void* data, std::size_t size) {
        if (size != 0) {
            output_.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
            if (!output_) throw std::runtime_error("checkpoint write failed");
        }
    }

    void finish() {
        output_.flush();
        if (!output_) throw std::runtime_error("checkpoint flush failed");
        output_.close();
        if (!output_) throw std::runtime_error("checkpoint close failed");
    }

    [[nodiscard]] std::uint64_t checksum() const noexcept { return checksum_; }

private:
    std::ofstream output_;
    std::uint64_t checksum_ = kFnvOffset;
};

class Reader {
public:
    explicit Reader(const std::string& path) : input_(path, std::ios::binary) {
        if (!input_) throw std::runtime_error("cannot open checkpoint for reading: " + path);
        std::error_code error;
        size_ = static_cast<std::size_t>(std::filesystem::file_size(path, error));
        if (error) throw std::runtime_error("cannot determine checkpoint size: " + error.message());
    }

    template <class T>
    T pod() {
        static_assert(std::is_trivially_copyable_v<T>, "checkpoint fields must be trivially copyable");
        T value{};
        read(&value, sizeof(value));
        return value;
    }

    void read(void* data, std::size_t size) {
        if (size > remaining()) throw std::invalid_argument("checkpoint is truncated");
        if (size != 0) {
            input_.read(static_cast<char*>(data), static_cast<std::streamsize>(size));
            if (!input_) throw std::invalid_argument("checkpoint read failed");
            consumed_ += size;
            checksum_ = checksum_update(checksum_, data, size);
        }
    }

    template <class T>
    T pod_unchecked() {
        static_assert(std::is_trivially_copyable_v<T>, "checkpoint fields must be trivially copyable");
        T value{};
        read_unchecked(&value, sizeof(value));
        return value;
    }

    void read_unchecked(void* data, std::size_t size) {
        if (size > remaining()) throw std::invalid_argument("checkpoint is truncated");
        if (size != 0) {
            input_.read(static_cast<char*>(data), static_cast<std::streamsize>(size));
            if (!input_) throw std::invalid_argument("checkpoint read failed");
            consumed_ += size;
        }
    }

    [[nodiscard]] std::size_t remaining() const noexcept { return size_ - consumed_; }
    [[nodiscard]] std::uint64_t checksum() const noexcept { return checksum_; }

private:
    std::ifstream input_;
    std::size_t size_ = 0;
    std::size_t consumed_ = 0;
    std::uint64_t checksum_ = kFnvOffset;
};

void validate_records(const Checkpoint& checkpoint) {
    if (checkpoint.parameters.empty()) {
        throw std::invalid_argument("checkpoint must contain at least one parameter");
    }
    std::unordered_set<std::string> names;
    for (const auto& record : checkpoint.parameters) {
        if (record.name.empty()) throw std::invalid_argument("checkpoint tensor names must not be empty");
        if (!names.insert(record.name).second) {
            throw std::invalid_argument("checkpoint contains duplicate tensor name: " + record.name);
        }
        if (!record.tensor.is_contiguous()) {
            throw std::invalid_argument("checkpoint tensors must be contiguous: " + record.name);
        }
    }
    if (checkpoint.optimizer_first_moment.size() != checkpoint.optimizer_second_moment.size()) {
        throw std::invalid_argument("optimizer moment arrays must have equal length");
    }
    if (!checkpoint.optimizer_first_moment.empty() &&
        checkpoint.optimizer_first_moment.size() != checkpoint.parameters.size()) {
        throw std::invalid_argument("optimizer moments must cover every parameter");
    }
}

} // namespace

static void write_checkpoint(const std::string& path, const Checkpoint& checkpoint,
                             const TensorSource* source) {
    const auto count = source ? source->count : checkpoint.parameters.size();
    if (!count || count > kMaxTensorCount) throw std::invalid_argument("invalid parameter count");
    std::vector<std::size_t> sizes;
    std::unordered_set<std::string> names;
    const auto temporary = path + ".tmp";
    const auto backup = path + ".bak";
    {
        Writer writer(temporary);
        writer.write(kMagic, sizeof(kMagic));
        writer.pod(kVersion);
        writer.pod(static_cast<std::uint64_t>(checkpoint.model_json.size()));
        writer.write(checkpoint.model_json.data(), checkpoint.model_json.size());
        writer.pod(checkpoint.step);
        writer.pod(checkpoint.data_position);
        writer.pod(checkpoint.seed);
        writer.pod(checkpoint.tokens_seen);
        writer.pod(checkpoint.skipped_steps);
        writer.pod(static_cast<std::uint64_t>(checkpoint.tokenizer.size()));
        writer.write(checkpoint.tokenizer.data(), checkpoint.tokenizer.size());
        writer.pod(static_cast<std::uint64_t>(count));
        for (std::size_t i = 0; i < count; ++i) {
            TensorRecord fetched;
            if (source) fetched = source->parameter(i);
            const auto& record = source ? fetched : checkpoint.parameters[i];
            if (source && (record.name.empty() || !names.insert(record.name).second ||
                           !record.tensor.is_contiguous()))
                throw std::invalid_argument("invalid streamed parameter");
            sizes.push_back(record.tensor.numel());
            const auto& tensor = record.tensor;
            writer.pod(static_cast<std::uint64_t>(record.name.size()));
            writer.write(record.name.data(), record.name.size());
            writer.pod(static_cast<std::uint8_t>(0)); // dtype: float32
            writer.pod(static_cast<std::uint64_t>(tensor.rank()));
            for (const auto dimension : tensor.shape()) {
                writer.pod(static_cast<std::uint64_t>(dimension));
            }
            writer.pod(static_cast<std::uint64_t>(tensor.numel()));
            const auto values = tensor.data();
            writer.write(values.data(), values.size() * sizeof(float));
        }
        writer.pod(checkpoint.optimizer_step);
        const auto moment_count = source ? count : checkpoint.optimizer_first_moment.size();
        writer.pod(static_cast<std::uint64_t>(moment_count));
        for (std::size_t i = 0; i < moment_count; ++i) {
            writer.pod(static_cast<std::uint64_t>(sizes[i]));
            for (bool second : {false, true}) {
                std::vector<float> fetched;
                if (source) fetched = source->moment(i, second);
                const auto& values = source ? fetched : (second ? checkpoint.optimizer_second_moment[i]
                                                                 : checkpoint.optimizer_first_moment[i]);
                if (values.size() != sizes[i]) throw std::invalid_argument("optimizer size mismatch");
                writer.write(values.data(), values.size() * sizeof(float));
            }
        }
        const auto checksum = writer.checksum();
        writer.write_unchecked(&checksum, sizeof(checksum));
        writer.write_unchecked(kMagic, sizeof(kMagic));
        writer.finish();
    }

    std::error_code error;
    if (std::filesystem::exists(path, error)) {
        std::filesystem::remove(backup, error);
        error.clear();
        std::filesystem::rename(path, backup, error);
        if (error) {
            throw std::runtime_error("cannot move the previous checkpoint aside: " + error.message());
        }
    }
    error.clear();
    std::filesystem::rename(temporary, path, error);
    if (error) {
        throw std::runtime_error("cannot publish the new checkpoint: " + error.message());
    }
    error.clear();
    std::filesystem::remove(backup, error);
}

void save(const std::string& path, const Checkpoint& checkpoint) {
    validate_records(checkpoint);
    write_checkpoint(path, checkpoint, nullptr);
}

void save_streamed(const std::string& path, const Checkpoint& metadata, const TensorSource& source) {
    write_checkpoint(path, metadata, &source);
}

std::uint64_t stored_step(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open checkpoint for reading: " + path);
    char magic[sizeof(kMagic)]{};
    input.read(magic, sizeof(magic));
    if (!input || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
        throw std::invalid_argument("not a Chimera checkpoint file: " + path);
    }
    std::uint32_t version = 0;
    std::uint64_t json_bytes = 0;
    input.read(reinterpret_cast<char*>(&version), sizeof(version));
    input.read(reinterpret_cast<char*>(&json_bytes), sizeof(json_bytes));
    if (!input) throw std::invalid_argument("checkpoint header is truncated: " + path);
    if (version < kMinVersion || version > kVersion || json_bytes == 0 ||
        json_bytes > kMaxJsonBytes) {
        throw std::invalid_argument("checkpoint header is invalid: " + path);
    }
    input.seekg(static_cast<std::streamoff>(json_bytes), std::ios::cur);
    std::uint64_t step = 0;
    input.read(reinterpret_cast<char*>(&step), sizeof(step));
    if (!input) throw std::invalid_argument("checkpoint header is truncated: " + path);
    return step;
}

static Checkpoint read_checkpoint(const std::string& path, const TensorSink* sink) {
    Reader reader(path);
    char magic[sizeof(kMagic)]{};
    reader.read(magic, sizeof(magic));
    if (std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
        throw std::invalid_argument("not a Chimera checkpoint file: " + path);
    }
    const auto version = reader.pod<std::uint32_t>();
    if (version < kMinVersion || version > kVersion) {
        throw std::invalid_argument("unsupported checkpoint version: " + std::to_string(version));
    }
    const auto json_bytes = reader.pod<std::uint64_t>();
    if (json_bytes == 0 || json_bytes > kMaxJsonBytes) {
        throw std::invalid_argument("checkpoint model configuration length is invalid");
    }
    Checkpoint checkpoint;
    checkpoint.model_json.resize(static_cast<std::size_t>(json_bytes));
    reader.read(checkpoint.model_json.data(), checkpoint.model_json.size());
    checkpoint.step = reader.pod<std::uint64_t>();
    checkpoint.data_position = reader.pod<std::uint64_t>();
    checkpoint.seed = reader.pod<std::uint64_t>();
    if (version >= 2) {
        checkpoint.tokens_seen = reader.pod<std::uint64_t>();
        checkpoint.skipped_steps = reader.pod<std::uint64_t>();
        const auto tokenizer_bytes = reader.pod<std::uint64_t>();
        if (tokenizer_bytes > kMaxTokenizerBytes) {
            throw std::invalid_argument("checkpoint tokenizer blob length is invalid");
        }
        if (tokenizer_bytes > reader.remaining()) {
            throw std::invalid_argument("checkpoint tokenizer blob is truncated");
        }
        checkpoint.tokenizer.resize(static_cast<std::size_t>(tokenizer_bytes));
        reader.read(checkpoint.tokenizer.data(), checkpoint.tokenizer.size());
    }
    const auto tensor_count = reader.pod<std::uint64_t>();
    if (tensor_count == 0 || tensor_count > kMaxTensorCount) {
        throw std::invalid_argument("checkpoint tensor count is invalid");
    }
    if (sink && sink->count != tensor_count) throw std::invalid_argument("parameter count mismatch");
    std::vector<std::uint64_t> sizes;
    std::unordered_set<std::string> names;
    for (std::uint64_t index = 0; index < tensor_count; ++index) {
        const auto name_bytes = reader.pod<std::uint64_t>();
        if (name_bytes == 0 || name_bytes > kMaxNameBytes) {
            throw std::invalid_argument("checkpoint tensor name length is invalid");
        }
        TensorRecord record;
        record.name.resize(static_cast<std::size_t>(name_bytes));
        reader.read(record.name.data(), record.name.size());
        if (!names.insert(record.name).second) {
            throw std::invalid_argument("checkpoint contains duplicate tensor name: " + record.name);
        }
        const auto dtype = reader.pod<std::uint8_t>();
        if (dtype != 0) {
            throw std::invalid_argument("unsupported checkpoint tensor dtype: " + std::to_string(dtype));
        }
        const auto rank = reader.pod<std::uint64_t>();
        if (rank > kMaxRank) throw std::invalid_argument("checkpoint tensor rank is too large");
        std::vector<std::uint64_t> dimensions(static_cast<std::size_t>(rank));
        for (auto& dimension : dimensions) dimension = reader.pod<std::uint64_t>();
        const auto element_count = reader.pod<std::uint64_t>();
        checked_product(dimensions, element_count);
        if (element_count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
            throw std::invalid_argument("checkpoint tensor is too large for this platform");
        }
        const auto byte_count = static_cast<std::size_t>(element_count) * sizeof(float);
        const std::size_t trailer = sizeof(std::uint64_t) + sizeof(kMagic);
        if (byte_count > reader.remaining() || reader.remaining() - byte_count < trailer) {
            throw std::invalid_argument("checkpoint tensor data is truncated");
        }
        std::vector<float> values(static_cast<std::size_t>(element_count));
        reader.read(values.data(), byte_count);
        tensor::Shape shape;
        shape.reserve(dimensions.size());
        for (const auto dimension : dimensions) {
            shape.push_back(static_cast<std::size_t>(dimension));
        }
        record.tensor = tensor::Tensor::from_vector(std::move(shape), std::move(values));
        sizes.push_back(element_count);
        if (sink) sink->parameter(index, record);
        else checkpoint.parameters.push_back(std::move(record));
    }
    checkpoint.optimizer_step = reader.pod<std::uint64_t>();
    const auto moment_count = reader.pod<std::uint64_t>();
    if ((sink || moment_count != 0) && moment_count != tensor_count) {
        throw std::invalid_argument("checkpoint optimizer moments do not cover every parameter");
    }
    for (std::uint64_t index = 0; index < moment_count; ++index) {
        const auto count = reader.pod<std::uint64_t>();
        if (count != sizes[index]) {
            throw std::invalid_argument("checkpoint optimizer moment size does not match its parameter");
        }
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
            throw std::invalid_argument("checkpoint optimizer state is too large for this platform");
        }
        const auto byte_count = static_cast<std::size_t>(count) * sizeof(float);
        if (byte_count > reader.remaining() ||
            reader.remaining() - byte_count < sizeof(std::uint64_t) + sizeof(kMagic)) {
            throw std::invalid_argument("checkpoint optimizer state is truncated");
        }
        for (bool second : {false, true}) {
            std::vector<float> values(static_cast<std::size_t>(count));
            reader.read(values.data(), byte_count);
            if (sink) sink->moment(index, second, values);
            else if (second) checkpoint.optimizer_second_moment.push_back(std::move(values));
            else checkpoint.optimizer_first_moment.push_back(std::move(values));
        }
    }
    // The stored checksum is excluded from its own digest, so it is read unchecked.
    const auto stored_checksum = reader.pod_unchecked<std::uint64_t>();
    char trailer[sizeof(kMagic)]{};
    reader.read_unchecked(trailer, sizeof(trailer));
    if (std::memcmp(trailer, kMagic, sizeof(kMagic)) != 0) {
        throw std::invalid_argument("checkpoint trailer is missing; the file is truncated");
    }
    if (reader.remaining() != 0) {
        throw std::invalid_argument("checkpoint contains trailing bytes");
    }
    if (reader.checksum() != stored_checksum) {
        throw std::invalid_argument("checkpoint checksum mismatch; the file is corrupt");
    }
    return checkpoint;
}

Checkpoint load(const std::string& path) { return read_checkpoint(path, nullptr); }

Checkpoint load_streamed(const std::string& path, const TensorSink& sink) {
    return read_checkpoint(path, &sink);
}

} // namespace chimera::checkpoint
