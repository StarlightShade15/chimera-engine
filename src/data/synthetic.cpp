#include "chimera/data/synthetic.hpp"

#include <stdexcept>

namespace chimera::data {
namespace {

std::uint64_t splitmix(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

} // namespace

SyntheticCorpus::SyntheticCorpus(SyntheticConfig config) : config_(config) {
    if (config_.vocabulary == 0) throw std::invalid_argument("synthetic vocabulary must be positive");
    if (config_.alphabet < 2) throw std::invalid_argument("synthetic alphabet must have at least two symbols");
    if (config_.alphabet > config_.vocabulary) {
        throw std::invalid_argument("synthetic alphabet must fit inside the vocabulary");
    }
}

std::vector<std::uint32_t> SyntheticCorpus::tokens(std::size_t example,
                                                   std::size_t length) const {
    std::vector<std::uint32_t> result(length + 1);
    const auto seed = splitmix(config_.seed ^
        (static_cast<std::uint64_t>(example) * 0x9e3779b97f4a7c15ULL));
    auto state = static_cast<std::uint32_t>(seed % config_.alphabet);
    for (std::size_t index = 0; index <= length; ++index) {
        result[index] = state;
        state = static_cast<std::uint32_t>(
            (5ULL * static_cast<std::uint64_t>(state) + 3ULL) % config_.alphabet);
    }
    return result;
}

train::Batch next_batch(const SyntheticCorpus& corpus, BatchCursor& cursor,
                        std::size_t batch_size, std::size_t length) {
    if (batch_size == 0) throw std::invalid_argument("synthetic batch size must be positive");
    if (length == 0) throw std::invalid_argument("synthetic sequence length must be positive");
    train::Batch batch;
    batch.inputs.reserve(batch_size);
    batch.targets.reserve(batch_size);
    for (std::size_t row = 0; row < batch_size; ++row) {
        const auto stream = corpus.tokens(cursor.example + row, length);
        std::vector<std::uint32_t> inputs(stream.begin(), stream.end() - 1);
        std::vector<std::int64_t> targets;
        targets.reserve(length);
        for (std::size_t position = 1; position < stream.size(); ++position) {
            targets.push_back(static_cast<std::int64_t>(stream[position]));
        }
        batch.inputs.push_back(std::move(inputs));
        batch.targets.push_back(std::move(targets));
    }
    cursor.example += batch_size;
    return batch;
}

} // namespace chimera::data
