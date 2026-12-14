#include "chimera/autograd/tape.hpp"
#include "chimera/backend/cpu.hpp"
#include "chimera/checkpoint/checkpoint.hpp"
#include "chimera/core/thread_pool.hpp"
#include "chimera/data/dataset.hpp"
#include "chimera/data/bytegram.hpp"
#include "chimera/data/chat.hpp"
#include "chimera/data/text.hpp"
#include "chimera/model/model.hpp"
#include "chimera/quantization/quantize.hpp"
#include "chimera/tensor/dtype.hpp"
#include "chimera/tensor/tensor.hpp"
#include "chimera/train/trainer.hpp"
#include "chimera/training/optimizer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;
int checks = 0;

void check(bool condition, const std::string& message) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

void near(float actual, float expected, float tolerance, const std::string& message) {
    check(std::isfinite(actual) && std::abs(actual - expected) <= tolerance,
          message + " (actual=" + std::to_string(actual) + ", expected=" + std::to_string(expected) + ")");
}

template <class Function>
void throws(Function&& function, const std::string& message) {
    bool did_throw = false;
    try {
        function();
    } catch (const std::exception&) {
        did_throw = true;
    }
    check(did_throw, message);
}

void test_tensor_storage_and_views() {
    using chimera::tensor::Tensor;
    auto base = Tensor::from_vector({2, 3}, {1, 2, 3, 4, 5, 6});
    auto transposed = base.transpose(0, 1);
    check(transposed.shape() == std::vector<std::size_t>({3, 2}), "transpose shape");
    check(!transposed.is_contiguous(), "transpose is non-contiguous");
    check(transposed.to_vector() == std::vector<float>({1, 4, 2, 5, 3, 6}), "transpose logical ordering");
    transposed.set2(1, 0, 20.0F);
    near(base.at2(0, 1), 20.0F, 0.0F, "transpose aliases original storage");

    auto sliced = base.slice(1, 0, 3, 2);
    check(sliced.shape() == std::vector<std::size_t>({2, 2}), "strided slice shape");
    check(sliced.to_vector() == std::vector<float>({1, 3, 4, 6}), "strided slice values");

    auto reshaped = sliced.contiguous().reshape({4});
    check(reshaped.to_vector() == std::vector<float>({1, 3, 4, 6}), "contiguous then reshape");
    throws([&] { (void)sliced.reshape({4}); }, "reshape rejects non-contiguous view");
    throws([&] { (void)base.slice(0, 0, 2, 0); }, "slice rejects zero step");
    throws([&] { (void)base.at2(2, 0); }, "out-of-range index rejected");

    auto expanded = Tensor::from_vector({1, 2}, {3, 7}).broadcast_to({4, 2});
    check(expanded.to_vector() == std::vector<float>({3, 7, 3, 7, 3, 7, 3, 7}), "broadcast view values");
    throws([&] { expanded.set2(1, 0, 9.0F); }, "broadcast view is read-only");
}

void test_elementwise_and_reductions() {
    using namespace chimera::tensor;
    const auto a = Tensor::from_vector({2, 1, 3}, {1, 2, 3, 4, 5, 6});
    const auto b = Tensor::from_vector({1, 4, 1}, {10, 20, 30, 40});
    const auto result = add(a, b);
    check(result.shape() == Shape({2, 4, 3}), "broadcast addition output shape");
    const auto values = result.to_vector();
    near(values[0], 11, 0, "broadcast add first value");
    near(values[5], 23, 0, "broadcast add first batch, last broadcast slice");
    near(values[6], 31, 0, "broadcast add third broadcast slice");
    near(values[12], 14, 0, "broadcast add second batch start");
    near(multiply(Tensor::from_vector({2}, {2, 3}), Tensor::scalar(4)).value_linear(1),
         12, 0, "scalar broadcast multiply");

    const auto reduced = sum(Tensor::from_vector({2, 3}, {1, 2, 3, 4, 5, 6}), 1);
    check(reduced.shape() == Shape({2}), "sum removes reduced axis");
    check(reduced.to_vector() == std::vector<float>({6, 15}), "sum values");
    const auto kept = sum(Tensor::from_vector({2, 3}, {1, 2, 3, 4, 5, 6}), 0, true);
    check(kept.shape() == Shape({1, 3}), "sum keepdims shape");
    check(kept.to_vector() == std::vector<float>({5, 7, 9}), "sum keepdims values");
    throws([&] { (void)add(Tensor::zeros({2, 3}), Tensor::zeros({4, 3})); }, "invalid broadcast rejected");
}

void test_softmax() {
    using namespace chimera::tensor;
    const auto input = Tensor::from_vector({2, 3}, {1000, 1001, 999, -1000, -999, -1001});
    const auto output = softmax(input, 1);
    for (std::size_t row = 0; row < 2; ++row) {
        float total = 0.0F;
        for (std::size_t column = 0; column < 3; ++column) {
            const float value = output.at2(row, column);
            check(std::isfinite(value) && value >= 0.0F, "softmax probability finite/nonnegative");
            total += value;
        }
        near(total, 1.0F, 1.0e-6F, "softmax row sums to one");
    }
    near(output.at2(0, 1), output.at2(1, 1), 1.0e-6F, "softmax shift invariance");
    throws([&] { (void)softmax(input, 2); }, "softmax invalid axis rejected");
    const auto masked = softmax(Tensor::from_vector({1, 3}, {
        -INFINITY, -INFINITY, -INFINITY}), 1);
    check(masked.to_vector() == std::vector<float>({0, 0, 0}), "fully masked softmax row returns zeros");
    const auto tied = softmax(Tensor::from_vector({1, 3}, {INFINITY, 0, INFINITY}), 1);
    near(tied.value_linear(0), 0.5F, 0, "softmax splits positive-infinity ties");
    near(tied.value_linear(1), 0.0F, 0, "softmax excludes finite values under positive infinity");
    const auto nan_row = softmax(Tensor::from_vector({1, 2}, {NAN, 0.0F}), 1);
    check(std::isnan(nan_row.value_linear(0)) && std::isnan(nan_row.value_linear(1)),
          "softmax propagates NaN rows");
}

void test_rms_norm() {
    using namespace chimera::tensor;
    const auto input = Tensor::from_vector({2, 2}, {3, 4, 0, 2});
    const auto weight = Tensor::from_vector({2}, {2, 0.5F});
    const auto output = rms_norm(input, weight, 1.0e-5F);
    const float scale0 = 1.0F / std::sqrt(12.5F + 1.0e-5F);
    near(output.at2(0, 0), 3 * scale0 * 2, 1.0e-6F, "RMSNorm first coordinate");
    near(output.at2(0, 1), 4 * scale0 * 0.5F, 1.0e-6F, "RMSNorm weighted coordinate");
    near(output.at2(1, 0), 0.0F, 1.0e-7F, "RMSNorm zero coordinate");
    near(output.at2(1, 1), 2.0F / std::sqrt(2.0F + 1.0e-5F) * 0.5F,
         1.0e-6F, "RMSNorm second row");
}

void test_matrix_multiplication() {
    using namespace chimera;
    const auto a = tensor::Tensor::from_vector({2, 3}, {1, 2, 3, 4, 5, 6});
    const auto b = tensor::Tensor::from_vector({3, 2}, {7, 8, 9, 10, 11, 12});
    const auto expected = std::vector<float>({58, 64, 139, 154});
    const auto scalar = backend::cpu::matmul(a, b);
    check(scalar.to_vector() == expected, "scalar CPU matmul reference result");

    core::ThreadPool pool(2);
    const auto parallel = backend::cpu::matmul(a, b, &pool);
    check(parallel.to_vector() == expected, "parallel CPU matmul result");
    const auto view_result = backend::cpu::matmul(a.transpose(0, 1), b.transpose(0, 1));
    check(view_result.shape() == std::vector<std::size_t>({3, 3}), "matmul supports non-contiguous operands");
    check(view_result.to_vector() == std::vector<float>({39, 49, 59, 54, 68, 82, 69, 87, 105}),
          "non-contiguous matmul values");
    throws([&] { (void)backend::cpu::matmul(a, a); }, "matmul rejects mismatched inner dimensions");
    throws([&] { (void)backend::cpu::matmul(tensor::Tensor::zeros({2, 2, 2}), b); },
           "matmul rejects rank other than two");

    // The single-row path slices columns across a team, and it is the whole cost of
    // generating a token. Every column is an independent dot product, so the sliced
    // result must equal the plain one exactly, not approximately.
    {
        constexpr std::size_t reduction = 384;
        constexpr std::size_t columns = 640;
        std::vector<float> row(reduction);
        std::vector<float> matrix(reduction * columns);
        for (std::size_t i = 0; i < reduction; ++i) {
            row[i] = 0.001F * static_cast<float>((i * 17) % 41) - 0.02F;
        }
        for (std::size_t i = 0; i < matrix.size(); ++i) {
            matrix[i] = 0.0005F * static_cast<float>((i * 29) % 53) - 0.013F;
        }
        const auto left = tensor::Tensor::from_vector({1, reduction}, row);
        const auto right = tensor::Tensor::from_vector({reduction, columns}, matrix);
        const auto fast = backend::cpu::matmul(left, right);
        auto slow = std::vector<float>(columns, 0.0F);
        for (std::size_t j = 0; j < columns; ++j) {
            for (std::size_t k = 0; k < reduction; ++k) {
                slow[j] += row[k] * matrix[k * columns + j];
            }
        }
        check(fast.to_vector() == slow,
              "column-sliced row-vector matmul is exact against the plain dot products");
        const auto stacked = tensor::Tensor::from_vector({1, reduction}, row);
        const auto rows = backend::cpu::matmul(
            tensor::Tensor::from_vector({2, reduction}, [&] {
                std::vector<float> doubled(row);
                doubled.insert(doubled.end(), row.begin(), row.end());
                return doubled;
            }()),
            right);
        check(rows.to_vector().size() == 2 * columns, "multi-row matmul still returns every row");
        for (std::size_t j = 0; j < columns; ++j) {
            near(rows.value_linear(j), slow[j], 1.0e-6F, "multi-row matmul matches the dot products");
        }
    }
}

chimera::model::ChimeraConfig tiny_config() {
    chimera::model::ChimeraConfig config;
    config.hidden_size = 4;
    config.vocab_size = 8;
    config.ffn_intermediate_size = 6;
    config.context_length = 16;
    config.target_context_length = 16;
    config.delta_heads = 2;
    config.attention_heads = 2;
    config.kv_heads = 1;
    config.head_dim = 2;
    config.delta_kernel_size = 3;
    config.local_attention_window = 2;
    config.historical_block_size = 2;
    config.engram_bigram_rows = 3;
    config.engram_trigram_rows = 5;
    config.engram_factor_size = 2;
    config.layer_pattern = {chimera::model::LayerType::DeltaNet,
                            chimera::model::LayerType::GqaSparseAttention};
    config.historical_attention_blocks = {0};
    config.validate();
    return config;
}

void test_model_configuration_and_parameter_ledger() {
    using namespace chimera::model;
    const auto config = ChimeraConfig::chimera_600m();
    check(parameter_count_from_config(config) == 660329035ULL,
          "Chimera-600M config parameter ledger matches documented total");
    std::uint64_t grouped = 0;
    for (const auto& group : parameter_breakdown(config)) grouped += group.parameters;
    check(grouped == parameter_count_from_config(config),
          "per-component parameter ledger sums to the documented total");
    std::size_t deltanet_layers = 0;
    std::size_t attention_layers = 0;
    for (const auto layer : config.layer_pattern) {
        if (layer == LayerType::DeltaNet) ++deltanet_layers;
        else ++attention_layers;
    }
    check(deltanet_layers == 18 && attention_layers == 6,
          "Chimera-600M layer pattern is 18 DeltaNet + 6 sparse GQA");
    const auto round_trip = ChimeraConfig::from_json(config.to_json());
    check(round_trip.layer_pattern == config.layer_pattern &&
          round_trip.hidden_size == config.hidden_size &&
          round_trip.engram_trigram_seed == config.engram_trigram_seed,
          "model config JSON round trip preserves architecture fields");
    throws([] { (void)ChimeraConfig::from_json(R"({"hidden_size":4,"hidden_size":8})"); },
           "model config rejects duplicate JSON keys");
    auto invalid = tiny_config();
    invalid.head_dim = 3;
    throws([&] { invalid.validate(); }, "model config rejects odd RoPE dimensions");
    throws([] { ChimeraModel too_large(ChimeraConfig::chimera_600m()); },
           "large model allocation budget fails before parameter construction");
    const auto explicit_budget = parameter_count_from_config(config) * sizeof(float);
    throws([&] { ChimeraModel rejected(ChimeraConfig::chimera_600m(), 1, explicit_budget - 1); },
           "parameter budget one byte short is rejected before allocation");
}

void test_engram_lookup_reference() {
    using namespace chimera;
    auto config = tiny_config();
    config.hidden_size = 2;
    config.delta_heads = 1;
    config.attention_heads = 1;
    config.kv_heads = 1;
    config.head_dim = 2;
    config.engram_factor_size = 2;
    config.engram_bigram_rows = 3;
    config.engram_trigram_rows = 5;
    config.layer_pattern = {model::LayerType::DeltaNet};
    config.validate();
    model::ParameterStore store(43);
    model::EngramMemory memory(store, config);
    const auto bigram = store.find("engram.bigram_table");
    const auto trigram = store.find("engram.trigram_table");
    const auto projection = store.find("engram.projection");
    auto bigram_values = bigram->value.mutable_data();
    auto trigram_values = trigram->value.mutable_data();
    auto projection_values = projection->value.mutable_data();
    for (std::size_t row = 0; row < config.engram_bigram_rows; ++row) {
        bigram_values[row * 2] = static_cast<float>(row + 1);
        bigram_values[row * 2 + 1] = -static_cast<float>(row + 1);
    }
    for (std::size_t row = 0; row < config.engram_trigram_rows; ++row) {
        trigram_values[row * 2] = 0.25F * static_cast<float>(row + 1);
        trigram_values[row * 2 + 1] = 0.5F * static_cast<float>(row + 1);
    }
    std::fill(projection_values.begin(), projection_values.end(), 0.0F);
    projection_values[0] = 1.0F;
    projection_values[3] = 1.0F;
    const std::vector<std::vector<std::uint32_t>> tokens = {{2, 5, 1, 3}};
    const auto actual = memory.lookup(tokens);
    for (std::size_t pos = 0; pos < tokens[0].size(); ++pos) {
        const auto begin = pos >= 2 ? pos - 2 : 0;
        std::vector<std::uint32_t> bi;
        bi.push_back(pos >= 2 ? tokens[0][pos - 2] : 0xffffffffU);
        bi.push_back(pos >= 1 ? tokens[0][pos - 1] : 0xffffffffU);
        std::vector<std::uint32_t> tri = {
            pos >= 3 ? tokens[0][pos - 3] : 0xffffffffU,
            pos >= 2 ? tokens[0][pos - 2] : 0xffffffffU,
            pos >= 1 ? tokens[0][pos - 1] : 0xffffffffU};
        (void)begin;
        const auto bi_row = model::EngramMemory::hash_ngram(bi, config.engram_bigram_seed) % config.engram_bigram_rows;
        const auto tri_row = model::EngramMemory::hash_ngram(tri, config.engram_trigram_seed) % config.engram_trigram_rows;
        const float first = static_cast<float>(bi_row + 1) + 0.25F * static_cast<float>(tri_row + 1);
        const float second = -static_cast<float>(bi_row + 1) + 0.5F * static_cast<float>(tri_row + 1);
        near(actual.value_linear(pos * 2), first, 0.0F, "Engram output first coordinate matches hash/table reference");
        near(actual.value_linear(pos * 2 + 1), second, 0.0F, "Engram output second coordinate matches projection reference");
    }
}

void test_deltanet_streaming_state() {
    using namespace chimera;
    model::ParameterStore store(19);
    const auto config = tiny_config();
    model::DeltaNetLayer layer(store, "test.deltanet", config);
    const auto input = tensor::Tensor::from_vector({1, 4, 4}, {
        0.2F, -0.1F, 0.4F, 0.3F,
        0.1F, 0.5F, -0.2F, 0.7F,
        -0.4F, 0.6F, 0.2F, -0.3F,
        0.9F, -0.5F, 0.1F, 0.8F});
    model::DeltaNetState whole_state(1, config.delta_heads, config.head_dim,
                                     config.delta_kernel_size, config.hidden_size);
    const auto whole = layer.forward(input, whole_state);
    model::DeltaNetState chunk_state(1, config.delta_heads, config.head_dim,
                                     config.delta_kernel_size, config.hidden_size);
    const auto first = layer.forward(input.slice(1, 0, 2).contiguous().reshape({1, 2, 4}), chunk_state);
    const auto second = layer.forward(input.slice(1, 2, 4).contiguous().reshape({1, 2, 4}), chunk_state);
    const auto first_values = first.to_vector();
    const auto second_values = second.to_vector();
    for (std::size_t i = 0; i < first_values.size(); ++i) {
        near(first_values[i], whole.value_linear(i), 2.0e-6F,
             "DeltaNet chunked inference matches full-sequence prefix");
    }
    for (std::size_t i = 0; i < second_values.size(); ++i) {
        near(second_values[i], whole.value_linear(first_values.size() + i), 2.0e-6F,
             "DeltaNet chunked inference matches full-sequence suffix");
    }
    const auto encoded = chunk_state.serialize();
    const auto decoded = model::DeltaNetState::deserialize(encoded);
    check(decoded.recurrent == chunk_state.recurrent && decoded.q_history == chunk_state.q_history &&
          decoded.k_history == chunk_state.k_history && decoded.v_history == chunk_state.v_history,
          "DeltaNet state serialization round trips recurrent and convolution state");
    throws([&] { (void)model::DeltaNetState::deserialize(
        std::span<const std::byte>(encoded.data(), encoded.size() - 1)); },
        "DeltaNet state deserializer rejects truncated input");
}

void test_deltanet_against_scalar_reference() {
    using namespace chimera;
    auto config = tiny_config();
    config.hidden_size = 2;
    config.delta_heads = 1;
    config.attention_heads = 1;
    config.kv_heads = 1;
    config.head_dim = 2;
    config.delta_kernel_size = 2;
    config.layer_pattern = {model::LayerType::DeltaNet};
    config.engram_bigram_rows = 2;
    config.engram_trigram_rows = 2;
    config.engram_factor_size = 2;
    config.validate();
    model::ParameterStore store(7);
    model::DeltaNetLayer layer(store, "ref", config);
    const auto set_identity = [&](const std::string& name) {
        auto values = store.find(name)->value.mutable_data();
        std::fill(values.begin(), values.end(), 0.0F);
        values[0] = 1.0F;
        values[3] = 1.0F;
    };
    for (const auto* name : {"ref.q", "ref.k", "ref.v", "ref.z", "ref.o"}) set_identity(name);
    for (const auto* name : {"ref.beta", "ref.decay"}) {
        auto values = store.find(name)->value.mutable_data();
        std::fill(values.begin(), values.end(), 0.0F);
    }
    for (const auto* name : {"ref.q_conv", "ref.k_conv", "ref.v_conv"}) {
        auto values = store.find(name)->value.mutable_data();
        std::fill(values.begin(), values.end(), 0.0F);
        values[0] = 1.0F;
        values[2] = 1.0F;
    }
    const std::vector<float> inputs = {0.6F, -0.8F, -0.3F, 0.4F, 0.7F, 0.2F};
    const auto input = tensor::Tensor::from_vector({1, 3, 2}, inputs);
    model::DeltaNetState state(1, 1, 2, 2, 2);
    const auto actual = layer.forward(input, state);
    float recurrent[2][2]{};
    std::vector<float> expected(inputs.size(), 0.0F);
    for (std::size_t pos = 0; pos < 3; ++pos) {
        const float x0 = inputs[pos * 2];
        const float x1 = inputs[pos * 2 + 1];
        const float norm = std::max(std::sqrt(x0 * x0 + x1 * x1), 1.0e-6F);
        const float k[2] = {x0 / norm, x1 / norm};
        const float q[2] = {x0 / norm, x1 / norm};
        float prediction[2]{};
        for (std::size_t key = 0; key < 2; ++key) {
            for (std::size_t value = 0; value < 2; ++value) {
                prediction[value] += k[key] * recurrent[key][value];
            }
        }
        for (std::size_t key = 0; key < 2; ++key) {
            for (std::size_t value = 0; value < 2; ++value) {
                recurrent[key][value] = 0.5F * recurrent[key][value] +
                    0.5F * k[key] * (inputs[pos * 2 + value] - prediction[value]);
            }
        }
        for (std::size_t value = 0; value < 2; ++value) {
            float result = 0.0F;
            for (std::size_t key = 0; key < 2; ++key) result += q[key] * recurrent[key][value];
            const float sigmoid = 1.0F / (1.0F + std::exp(-inputs[pos * 2 + value]));
            expected[pos * 2 + value] = inputs[pos * 2 + value] * sigmoid * result;
        }
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
        near(actual.value_linear(i), expected[i], 2.0e-6F,
             "DeltaNet recurrence matches independent scalar delta-rule reference");
    }
}

void test_attention_causality_and_model_forward() {
    using namespace chimera;
    const auto config = tiny_config();
    model::ParameterStore reference_store(23);
    model::SparseGqaAttention reference_attention(reference_store, "reference", config);
    for (const auto* name : {"reference.q", "reference.k"}) {
        auto values = reference_store.find(name)->value.mutable_data();
        std::fill(values.begin(), values.end(), 0.0F);
    }
    {
        auto values = reference_store.find("reference.v")->value.mutable_data();
        std::fill(values.begin(), values.end(), 0.0F);
        values[0] = 1.0F;
        values[3] = 1.0F;
    }
    {
        auto values = reference_store.find("reference.o")->value.mutable_data();
        std::fill(values.begin(), values.end(), 0.0F);
        for (std::size_t i = 0; i < 4; ++i) values[i * 4 + i] = 1.0F;
    }
    const auto sparse_input = tensor::Tensor::from_vector({1, 4, 4}, {
        1.0F, 2.0F, 10.0F, 20.0F,
        3.0F, 4.0F, 30.0F, 40.0F,
        5.0F, 6.0F, 50.0F, 60.0F,
        7.0F, 8.0F, 70.0F, 80.0F});
    const auto sparse_output = reference_attention.forward(sparse_input);
    near(sparse_output.value_linear(12), 4.0F, 1.0e-6F,
         "GQA sparse mask averages historical and local keys in the first query head");
    near(sparse_output.value_linear(13), 5.0F, 1.0e-6F,
         "GQA sparse mask uses exact selected-key values");
    near(sparse_output.value_linear(14), 4.0F, 1.0e-6F,
         "GQA query heads map to shared grouped KV heads");
    near(sparse_output.value_linear(15), 5.0F, 1.0e-6F,
         "GQA repeated KV group yields the same reference output");
    model::ParameterStore attention_store(31);
    model::SparseGqaAttention attention(attention_store, "test.attention", config);
    const auto input_a = tensor::Tensor::from_vector({1, 4, 4}, {
        0.2F, -0.1F, 0.4F, 0.3F,
        0.1F, 0.5F, -0.2F, 0.7F,
        -0.4F, 0.6F, 0.2F, -0.3F,
        0.9F, -0.5F, 0.1F, 0.8F});
    auto changed_future = input_a.to_vector();
    changed_future[12] += 9.0F;
    changed_future[13] -= 4.0F;
    const auto input_b = tensor::Tensor::from_vector({1, 4, 4}, changed_future);
    const auto out_a = attention.forward(input_a);
    const auto out_b = attention.forward(input_b);
    for (std::size_t i = 0; i < 8; ++i) {
        near(out_a.value_linear(i), out_b.value_linear(i), 1.0e-6F,
             "sparse GQA does not leak future tokens into earlier outputs");
    }

    model::ChimeraModel model_a(config, 101);
    model::ChimeraModel model_b(config, 101);
    check(model_a.count_parameters() == model::parameter_count_from_config(config),
          "instantiated tiny model parameter count equals config formula");
    const auto output = model_a.forward({{1, 3, 4, 2}, {2, 1}});
    const auto same_seed_output = model_b.forward({{1, 3, 4, 2}, {2, 1}});
    check(output.shape() == std::vector<std::size_t>({2, 4, 4}), "tiny Chimera forward output shape");
    const auto values = output.to_vector();
    const auto same_seed = same_seed_output.to_vector();
    for (std::size_t i = 0; i < values.size(); ++i) {
        check(std::isfinite(values[i]), "tiny model forward output is finite");
        near(values[i], same_seed[i], 0.0F, "seeded model initialization is deterministic");
    }
    for (std::size_t i = 24; i < 32; ++i) {
        near(values[i], 0.0F, 0.0F, "padded model positions are zero");
    }
    const auto changed_tokens = model_a.forward({{1, 3, 4, 2}, {2, 1, 7}});
    for (std::size_t i = 16; i < 20; ++i) {
        near(values[i], changed_tokens.value_linear(i), 2.0e-6F,
             "full Chimera output at a position is independent of future tokens");
    }
    throws([&] { (void)model_a.forward({{8}}); }, "model forward rejects out-of-vocabulary IDs");
}

float cross_entropy_value(const std::vector<float>& values,
                          const std::vector<std::int64_t>& targets) {
    double total = 0.0;
    for (std::size_t row = 0; row < targets.size(); ++row) {
        const float a = values[row * 3];
        const float b = values[row * 3 + 1];
        const float c = values[row * 3 + 2];
        const float maximum = std::max({a, b, c});
        total += maximum + std::log(std::exp(a - maximum) + std::exp(b - maximum) + std::exp(c - maximum)) - values[row * 3 + static_cast<std::size_t>(targets[row])];
    }
    return static_cast<float>(total / static_cast<double>(targets.size()));
}

void test_autograd_finite_differences() {
    using namespace chimera;
    const auto logits_data = tensor::Tensor::from_vector({2, 3}, {
        0.2F, -0.4F, 0.8F,
        1.2F, 0.1F, -0.3F});
    const std::vector<std::int64_t> targets = {2, 0};
    autograd::Tape tape;
    const auto logits = tape.variable(logits_data);
    const auto loss = tape.cross_entropy(logits, targets);
    tape.backward(loss);
    const auto analytic = logits.grad().to_vector();
    auto perturbed = logits_data.to_vector();
    constexpr float step = 1.0e-3F;
    for (std::size_t i = 0; i < perturbed.size(); ++i) {
        const float original = perturbed[i];
        perturbed[i] = original + step;
        const float plus = cross_entropy_value(perturbed, targets);
        perturbed[i] = original - step;
        const float minus = cross_entropy_value(perturbed, targets);
        perturbed[i] = original;
        near(analytic[i], (plus - minus) / (2.0F * step), 2.0e-4F,
             "cross-entropy gradient agrees with finite differences");
    }

    const auto x_value = tensor::Tensor::from_vector({2, 3}, {0.3F, -0.7F, 1.1F, 0.2F, 0.4F, -0.6F});
    const std::vector<float> weight_data = {0.5F, -0.2F, 0.1F, 0.3F, -0.4F, 0.2F};
    const auto chain_scale = tensor::Tensor::from_vector({2, 2}, {0.2F, -0.4F, 0.6F, -0.1F});
    const auto chain_objective = [&](const std::vector<float>& weights) {
        autograd::Tape chain;
        const auto x = chain.constant(x_value);
        const auto w = chain.variable(tensor::Tensor::from_vector({3, 2}, weights));
        const auto product = chain.matmul(x, w);
        const auto activated = chain.silu(product);
        const auto scaled = chain.multiply(activated, chain.constant(chain_scale));
        return chain.sum(scaled).data().value_linear(0);
    };
    autograd::Tape chain;
    const auto chain_x = chain.constant(x_value);
    const auto chain_w = chain.variable(tensor::Tensor::from_vector({3, 2}, weight_data));
    const auto chain_product = chain.matmul(chain_x, chain_w);
    const auto chain_activated = chain.silu(chain_product);
    const auto chain_scaled = chain.multiply(chain_activated, chain.constant(chain_scale));
    const auto chain_loss = chain.sum(chain_scaled);
    chain.backward(chain_loss);
    const auto weight_gradient = chain_w.grad().to_vector();
    for (std::size_t i = 0; i < weight_data.size(); ++i) {
        auto plus_values = weight_data;
        plus_values[i] += step;
        auto minus_values = weight_data;
        minus_values[i] -= step;
        near(weight_gradient[i],
             (chain_objective(plus_values) - chain_objective(minus_values)) / (2.0F * step),
             3.0e-4F, "matmul/silu/multiply/sum gradient agrees with finite differences");
    }

    const std::vector<float> norm_x_data = {0.3F, -0.7F, 1.1F, 0.2F, 0.4F, -0.6F};
    const std::vector<float> norm_weight_data = {1.2F, 0.8F, -0.5F};
    const auto norm_scale = tensor::Tensor::from_vector({2, 3}, {
        0.2F, -0.4F, 0.6F, -0.1F, 0.3F, 0.5F});
    const auto norm_objective = [&](const std::vector<float>& x_values,
                                    const std::vector<float>& w_values) {
        autograd::Tape norm_tape;
        const auto x = norm_tape.variable(tensor::Tensor::from_vector({2, 3}, x_values));
        const auto w = norm_tape.variable(tensor::Tensor::from_vector({3}, w_values));
        const auto normalized = norm_tape.rms_norm(x, w, 1.0e-5F);
        const auto scaled = norm_tape.multiply(normalized, norm_tape.constant(norm_scale));
        return norm_tape.sum(scaled).data().value_linear(0);
    };
    autograd::Tape norm_tape;
    const auto norm_x = norm_tape.variable(tensor::Tensor::from_vector({2, 3}, norm_x_data));
    const auto norm_w = norm_tape.variable(tensor::Tensor::from_vector({3}, norm_weight_data));
    const auto normalized = norm_tape.rms_norm(norm_x, norm_w, 1.0e-5F);
    const auto norm_scaled = norm_tape.multiply(normalized, norm_tape.constant(norm_scale));
    const auto norm_loss = norm_tape.sum(norm_scaled);
    norm_tape.backward(norm_loss);
    const auto dx = norm_x.grad().to_vector();
    const auto dw = norm_w.grad().to_vector();
    for (std::size_t i = 0; i < norm_x_data.size(); ++i) {
        auto plus_values = norm_x_data;
        plus_values[i] += step;
        auto minus_values = norm_x_data;
        minus_values[i] -= step;
        near(dx[i], (norm_objective(plus_values, norm_weight_data) -
                     norm_objective(minus_values, norm_weight_data)) / (2.0F * step),
             3.0e-4F, "RMSNorm input gradient agrees with finite differences");
    }
    for (std::size_t i = 0; i < norm_weight_data.size(); ++i) {
        auto plus_values = norm_weight_data;
        plus_values[i] += step;
        auto minus_values = norm_weight_data;
        minus_values[i] -= step;
        near(dw[i], (norm_objective(norm_x_data, plus_values) -
                     norm_objective(norm_x_data, minus_values)) / (2.0F * step),
             3.0e-4F, "RMSNorm weight gradient agrees with finite differences");
    }
}

double trainable_loss(const chimera::train::TrainableChimera& model,
                      const std::vector<std::vector<std::uint32_t>>& inputs,
                      const std::vector<std::vector<std::int64_t>>& targets) {
    chimera::autograd::Tape tape;
    const auto forward = model.forward(tape, inputs, targets);
    return forward.loss.data().value_linear(0);
}

std::size_t parameter_index(const chimera::train::TrainableChimera& model,
                            const std::string& name) {
    const auto& parameters = model.parameters();
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        if (parameters[i]->name == name) return i;
    }
    throw std::runtime_error("trainable model has no parameter named " + name);
}

void test_trainable_forward_matches_inference() {
    using namespace chimera;
    const auto config = tiny_config();
    model::ChimeraModel reference(config, 77);
    train::TrainableChimera trainable(config, 77);
    check(trainable.count_parameters() == reference.count_parameters(),
          "trainable model shares the inference parameter count");
    const std::vector<std::vector<std::uint32_t>> inputs = {{1, 3, 4, 2}, {2, 1, 5, 7}};
    const std::vector<std::vector<std::int64_t>> targets = {{3, 4, 2, 5}, {1, 5, 7, 0}};
    autograd::Tape tape;
    const auto forward = trainable.forward(tape, inputs, targets);
    check(forward.logits.data().shape() ==
              std::vector<std::size_t>({8, config.vocab_size}),
          "trainable logits cover every row and vocabulary entry");
    const auto hidden = reference.forward(inputs);
    const auto embedding = trainable.parameter("token_embedding");
    const auto expected = backend::cpu::matmul(
        hidden.reshape({8, config.hidden_size}),
        embedding->value.transpose(0, 1).contiguous()).to_vector();
    const auto actual = forward.logits.data().to_vector();
    for (std::size_t i = 0; i < actual.size(); ++i) {
        near(actual[i], expected[i], 2.0e-5F,
             "trainable forward matches the inference forward and tied embedding head");
    }
}

void test_trainable_gradient_check() {
    using namespace chimera;
    const auto config = tiny_config();
    train::TrainableChimera model(config, 55);
    const std::vector<std::vector<std::uint32_t>> inputs = {{1, 3, 4, 2}};
    const std::vector<std::vector<std::int64_t>> targets = {{3, 4, 2, 5}};
    autograd::Tape tape;
    auto forward = model.forward(tape, inputs, targets);
    const auto loss = forward.loss.data().value_linear(0);
    check(std::isfinite(loss) && loss > 0.0F, "trainable loss is finite and positive");
    tape.backward(forward.loss);

    const auto bigram_row = static_cast<std::size_t>(model::EngramMemory::hash_ngram(
        std::vector<std::uint32_t>{1, 3}, config.engram_bigram_seed) % config.engram_bigram_rows);
    const auto trigram_row = static_cast<std::size_t>(model::EngramMemory::hash_ngram(
        std::vector<std::uint32_t>{0xffffffffU, 1, 3}, config.engram_trigram_seed) %
        config.engram_trigram_rows);
    struct Sample {
        std::string name;
        std::size_t entry;
    };
    const std::size_t hidden = config.hidden_size;
    const std::size_t factor = config.engram_factor_size;
    const std::vector<Sample> samples = {
        {"token_embedding", 1 * hidden},
        {"token_embedding", 4 * hidden + 1},
        {"final_norm", 0}, {"final_norm", 2},
        {"layers.0.norm1", 1}, {"layers.0.norm2", 3},
        {"layers.0.deltanet.q", 0}, {"layers.0.deltanet.k", 5},
        {"layers.0.deltanet.v", 2}, {"layers.0.deltanet.z", 6},
        {"layers.0.deltanet.o", 1}, {"layers.0.deltanet.beta", 0},
        {"layers.0.deltanet.decay", 1},
        {"layers.0.deltanet.q_conv", 0}, {"layers.0.deltanet.q_conv", 3},
        {"layers.0.deltanet.k_conv", 2}, {"layers.0.deltanet.v_conv", 1},
        {"layers.0.ffn.gate", 0}, {"layers.0.ffn.up", 3}, {"layers.0.ffn.down", 5},
        {"layers.1.attention.q", 2}, {"layers.1.attention.k", 0},
        {"layers.1.attention.v", 1}, {"layers.1.attention.o", 3},
        {"engram.projection", 0}, {"engram.projection", 5},
        {"engram.bigram_table", bigram_row * factor},
        {"engram.trigram_table", trigram_row * factor + 1},
        {"controller.scorer", 0}, {"controller.slopes", 0},
        {"controller.layer_logits", 1}};
    constexpr float step = 1.0e-3F;
    float worst = 0.0F;
    std::string worst_name;
    bool covered_non_trivial_gradient = false;
    for (const auto& sample : samples) {
        const auto index = parameter_index(model, sample.name);
        const auto parameter = model.parameter(sample.name);
        const auto label = sample.name + "[" + std::to_string(sample.entry) + "]";
        if (sample.entry >= parameter->value.numel()) {
            check(false, "gradient sample entry is out of range for " + label);
            continue;
        }
        const auto analytic = forward.parameters[index].grad().value_linear(sample.entry);
        const auto original = parameter->value.value_linear(sample.entry);
        parameter->value.set_linear(sample.entry, original + step);
        const auto plus = trainable_loss(model, inputs, targets);
        parameter->value.set_linear(sample.entry, original - step);
        const auto minus = trainable_loss(model, inputs, targets);
        parameter->value.set_linear(sample.entry, original);
        const auto numeric = static_cast<float>((plus - minus) / (2.0 * step));
        const auto deviation = std::abs(analytic - numeric);
        if (deviation > worst) {
            worst = deviation;
            worst_name = label;
        }
        if (std::abs(analytic) > 1.0e-4F) covered_non_trivial_gradient = true;
        near(analytic, numeric, 2.0e-3F,
             "trainable model gradient matches finite differences for " + label);
    }
    std::cout << "worst trainable gradient-check deviation: " << worst
              << " at " << worst_name << '\n';
    check(covered_non_trivial_gradient,
          "gradient check exercised non-trivial parameter gradients");
}

void test_prompt_loss_mask() {
    using namespace chimera;
    const auto config = tiny_config();
    const std::vector<std::vector<std::uint32_t>> inputs = {
        {1, 3, 4, 2, 5}, {2, 1, 5, 7, 3}};
    const std::vector<std::vector<std::int64_t>> targets = {
        {3, 4, 2, 5, 6}, {1, 5, 7, 3, 4}};
    const auto token_loss = [](const tensor::Tensor& logits, std::size_t row,
                               std::size_t target) {
        const auto classes = logits.shape()[1];
        float maximum = -std::numeric_limits<float>::infinity();
        for (std::size_t col = 0; col < classes; ++col) {
            maximum = std::max(maximum, logits.at2(row, col));
        }
        double denominator = 0.0;
        for (std::size_t col = 0; col < classes; ++col) {
            denominator += std::exp(static_cast<double>(logits.at2(row, col) - maximum));
        }
        return static_cast<double>(maximum) + std::log(denominator) -
               logits.at2(row, target);
    };

    // Same weights and batch, once unmasked and once with the first two targets of row
    // 0 (the user's question) excluded.
    train::TrainableChimera unmasked_model(config, 1234);
    autograd::Tape unmasked_tape;
    auto unmasked = unmasked_model.forward(unmasked_tape, inputs, targets);
    const auto unmasked_loss = unmasked.loss.data().value_linear(0);
    unmasked_tape.backward(unmasked.loss);

    const std::vector<std::vector<float>> mask = {{0, 0, 1, 1, 1}, {1, 1, 1, 1, 1}};
    train::TrainableChimera masked_model(config, 1234);
    autograd::Tape masked_tape;
    auto masked = masked_model.forward(masked_tape, inputs, targets, false, mask);
    const auto masked_loss = masked.loss.data().value_linear(0);
    masked_tape.backward(masked.loss);

    double manual = 0.0;
    std::size_t supervised = 0;
    for (std::size_t b = 0; b < inputs.size(); ++b) {
        for (std::size_t pos = 0; pos < inputs[b].size(); ++pos) {
            if (mask[b][pos] == 0.0F) continue;
            manual += token_loss(masked.logits.data(), b * inputs[b].size() + pos,
                                 static_cast<std::size_t>(targets[b][pos]));
            ++supervised;
        }
    }
    check(supervised == 8, "the fixture supervises eight of ten targets");
    near(masked_loss, static_cast<float>(manual / static_cast<double>(supervised)), 2.0e-5F,
         "masked loss is the mean over supervised targets only");
    check(std::abs(masked_loss - unmasked_loss) > 1.0e-5F,
          "masking the question tokens changes the reported loss");

    // A fully masked row must contribute neither loss nor gradient: compare against a
    // batch that contains only the surviving row.
    const std::vector<std::vector<float>> row_mask = {
        {0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}};
    train::TrainableChimera row_model(config, 1234);
    autograd::Tape row_tape;
    auto row_masked = row_model.forward(row_tape, inputs, targets, false, row_mask);
    const auto row_loss = row_masked.loss.data().value_linear(0);
    row_tape.backward(row_masked.loss);

    train::TrainableChimera subset_model(config, 1234);
    autograd::Tape subset_tape;
    auto subset = subset_model.forward(subset_tape, {inputs[1]}, {targets[1]});
    const auto subset_loss = subset.loss.data().value_linear(0);
    subset_tape.backward(subset.loss);

    near(row_loss, subset_loss, 2.0e-6F,
         "a fully masked row leaves the loss equal to the surviving row's");
    check(row_masked.parameters.size() == subset.parameters.size(),
          "masked and subset forwards expose the same parameter list");
    if (row_masked.parameters.size() == subset.parameters.size()) {
        double worst = 0.0;
        double scale = 0.0;
        for (std::size_t i = 0; i < subset.parameters.size(); ++i) {
            const auto masked_gradient = row_masked.parameters[i].grad().data();
            const auto subset_gradient = subset.parameters[i].grad().data();
            check(masked_gradient.size() == subset_gradient.size(),
                  "masked and subset gradients have the same size");
            for (std::size_t j = 0; j < subset_gradient.size(); ++j) {
                worst = std::max(worst, static_cast<double>(
                    std::abs(masked_gradient[j] - subset_gradient[j])));
                scale = std::max(scale, static_cast<double>(std::abs(subset_gradient[j])));
            }
        }
        check(scale > 0.0 && worst <= 2.0e-5,
              "a fully masked row contributes no gradient to any parameter");
    }

    // The unmasked run must differ: otherwise the previous checks would pass even if the
    // mask were ignored. The loss normaliser differs too, so compare per-parameter.
    double difference = 0.0;
    for (std::size_t i = 0; i < row_masked.parameters.size(); ++i) {
        const auto unmasked_gradient = unmasked.parameters[i].grad().data();
        const auto masked_gradient = row_masked.parameters[i].grad().data();
        for (std::size_t j = 0; j < masked_gradient.size(); ++j) {
            difference = std::max(difference, static_cast<double>(
                std::abs(unmasked_gradient[j] - masked_gradient[j])));
        }
    }
    check(difference > 1.0e-6, "dropping a row changes at least one parameter gradient");

    // All-zero mask: zero loss, finite zero gradients, and a Trainer step that leaves
    // every parameter untouched instead of producing NaN.
    train::TrainableChimera zero_model(config, 77);
    autograd::Tape zero_tape;
    const std::vector<std::vector<float>> zero_mask(2, std::vector<float>(5, 0.0F));
    auto zero = zero_model.forward(zero_tape, inputs, targets, false, zero_mask);
    check(zero.loss.data().value_linear(0) == 0.0F,
          "an all-zero mask produces an exactly zero loss");
    zero_tape.backward(zero.loss);
    bool finite = true;
    bool zero_gradient = true;
    for (const auto& value : zero.parameters) {
        for (const auto entry : value.grad().data()) {
            finite = finite && std::isfinite(entry);
            zero_gradient = zero_gradient && entry == 0.0F;
        }
    }
    check(finite && zero_gradient,
          "an all-zero mask produces finite zero gradients, not NaN");

    train::TrainableChimera driver_model(config, 99);
    train::TrainingConfig training;
    training.learning_rate = 1.0e-3F;
    training.weight_decay = 0.0F;
    training.gradient_accumulation = 2;
    train::Trainer trainer(driver_model, training);
    std::vector<std::vector<float>> before;
    for (const auto& parameter : driver_model.parameters()) {
        before.push_back(parameter->value.to_vector());
    }
    const train::Batch empty_batch{inputs, targets, zero_mask};
    const auto first = trainer.accumulate(empty_batch);
    check(!first.updated && first.loss == 0.0 && !first.skipped_nonfinite,
          "a zero-mask microbatch is finite and waits for its accumulation group");
    const auto second = trainer.accumulate(empty_batch);
    check(second.updated && second.gradient_norm == 0.0,
          "a full group of zero-mask microbatches performs a zero-gradient update");
    bool unchanged = true;
    bool all_finite = true;
    for (std::size_t i = 0; i < driver_model.parameters().size(); ++i) {
        const auto now = driver_model.parameters()[i]->value.to_vector();
        for (std::size_t j = 0; j < now.size(); ++j) {
            unchanged = unchanged && now[j] == before[i][j];
            all_finite = all_finite && std::isfinite(now[j]);
        }
    }
    check(unchanged && all_finite,
          "an all-zero mask cannot move a parameter or produce NaN");
}

void test_learning_rate_schedule_endpoints() {
    using namespace chimera::train;
    const LearningRateSchedule linear({ScheduleType::Linear, 1.0, 0.2, 0, 5});
    near(static_cast<float>(linear.at(0)), 1.0F, 1.0e-7F,
         "linear schedule starts at its peak on update zero");
    near(static_cast<float>(linear.at(2)), 0.6F, 1.0e-7F,
         "linear schedule interpolates across inclusive endpoints");
    near(static_cast<float>(linear.at(4)), 0.2F, 1.0e-7F,
         "linear schedule reaches its minimum on the final configured update");
    near(static_cast<float>(linear.at(20)), 0.2F, 1.0e-7F,
         "linear schedule stays at its minimum past the configured horizon");

    const LearningRateSchedule cosine({ScheduleType::Cosine, 1.0, 0.2, 0, 5});
    near(static_cast<float>(cosine.at(0)), 1.0F, 1.0e-7F,
         "cosine schedule starts at its peak");
    near(static_cast<float>(cosine.at(2)), 0.6F, 1.0e-6F,
         "cosine schedule reaches its midpoint at half progress");
    near(static_cast<float>(cosine.at(4)), 0.2F, 1.0e-7F,
         "cosine schedule reaches its minimum on the final configured update");

    const LearningRateSchedule warmup({ScheduleType::Linear, 1.0, 0.1, 2, 6});
    near(static_cast<float>(warmup.at(0)), 0.5F, 1.0e-7F,
         "linear warmup scales the first update");
    near(static_cast<float>(warmup.at(1)), 1.0F, 1.0e-7F,
         "linear warmup reaches peak on its final warmup update");
    near(static_cast<float>(warmup.at(5)), 0.1F, 1.0e-7F,
         "warmup schedule reaches its minimum on the configured final update");
    throws([] {
        (void)LearningRateSchedule({ScheduleType::Cosine, 1.0, 0.1, 4, 4});
    }, "learning-rate schedule rejects warmup that consumes the full horizon");

    // A fine-tune resumed at step 1000 with a 100-update cosine and origin 1000: the
    // first update is the peak, the last is the floor, and steps before the origin do
    // not wrap around. Without the origin this schedule sits at the floor throughout.
    const LearningRateSchedule naive({ScheduleType::Cosine, 1.0, 0.1, 0, 100});
    near(static_cast<float>(naive.at(1000)), 0.1F, 1.0e-7F,
         "a step-0 schedule is already at the floor at step 1000");
    const LearningRateSchedule resumed({ScheduleType::Cosine, 1.0, 0.1, 0, 100, 1000});
    near(static_cast<float>(resumed.at(0)), 1.0F, 1.0e-7F,
         "origin schedule clamps to its first value before the origin");
    near(static_cast<float>(resumed.at(999)), 1.0F, 1.0e-7F,
         "origin schedule holds its first value immediately before the origin");
    near(static_cast<float>(resumed.at(1000)), 1.0F, 1.0e-7F,
         "origin schedule starts at the peak on the resume step");
    near(static_cast<float>(resumed.at(1099)), 0.1F, 1.0e-7F,
         "origin schedule reaches the floor on its final update");

    // Warmup counts from the origin too, so the ramp is not skipped by the resume.
    const LearningRateSchedule resumed_warmup({ScheduleType::Cosine, 1.0, 0.1, 10, 100, 1000});
    near(static_cast<float>(resumed_warmup.at(1000)), 0.1F, 1.0e-7F,
         "origin schedule's warmup starts at peak/warmup on the resume step");
    near(static_cast<float>(resumed_warmup.at(1009)), 1.0F, 1.0e-7F,
         "origin schedule's warmup reaches the peak ten updates later");
    near(static_cast<float>(resumed_warmup.at(1099)), 0.1F, 1.0e-7F,
         "warmup plus decay still ends at the floor at the horizon");
}

void test_nonfinite_training_batch_discards_accumulation_group() {
    using namespace chimera;
    const auto config = tiny_config();
    train::TrainingConfig training;
    training.learning_rate = 1.0e-2F;
    training.weight_decay = 0.0F;
    training.gradient_accumulation = 2;

    train::TrainableChimera interrupted_model(config, 91);
    train::Trainer interrupted(interrupted_model, training);
    train::TrainableChimera reference_model(config, 91);
    train::Trainer reference(reference_model, training);
    const train::Batch batch{
        {{1, 3, 5, 7}, {2, 4, 6, 0}},
        {{3, 5, 7, 1}, {4, 6, 0, 2}}};

    (void)interrupted.accumulate(batch);
    check(interrupted.pending_microbatches() == 1,
          "finite first microbatch remains pending until the accumulation group is full");
    const auto pending_checkpoint = std::filesystem::path("chimera_test_pending.ckpt");
    throws([&] { interrupted.save(pending_checkpoint.string()); },
           "checkpoint save rejects an incomplete gradient-accumulation group");
    std::filesystem::remove(pending_checkpoint);

    auto& poisoned = interrupted_model.parameter("final_norm")->value;
    const auto original = poisoned.value_linear(0);
    poisoned.set_linear(0, std::numeric_limits<float>::quiet_NaN());
    const auto skipped = interrupted.accumulate(batch);
    poisoned.set_linear(0, original);
    check(skipped.skipped_nonfinite && !skipped.updated,
          "non-finite loss is reported without applying an optimizer update");
    check(interrupted.pending_microbatches() == 0,
          "non-finite loss discards the previous pending microbatches");

    (void)interrupted.accumulate(batch);
    const auto interrupted_update = interrupted.accumulate(batch);
    (void)reference.accumulate(batch);
    const auto reference_update = reference.accumulate(batch);
    check(interrupted_update.updated && reference_update.updated,
          "both trainers update after receiving a clean accumulation group");
    const auto& actual = interrupted_model.parameters();
    const auto& expected = reference_model.parameters();
    bool identical = actual.size() == expected.size();
    for (std::size_t i = 0; identical && i < actual.size(); ++i) {
        identical = actual[i]->value.to_vector() == expected[i]->value.to_vector();
    }
    check(identical,
          "post-skip update uses only the new clean accumulation group");
    check(interrupted.skipped_steps() == 1,
          "trainer counts the skipped non-finite microbatch once");
}

void test_training_overfits_tiny_batch() {
    using namespace chimera;
    const auto config = tiny_config();
    train::TrainableChimera model(config, 21);
    train::TrainingConfig training;
    training.learning_rate = 5.0e-3F;
    training.weight_decay = 0.0F;
    training.gradient_accumulation = 1;
    training.seed = 21;
    train::Trainer trainer(model, training);
    const train::Batch batch{
        {{1, 3, 5, 7, 2, 4, 6, 0}, {3, 5, 7, 1, 4, 6, 0, 2}},
        {{3, 5, 7, 1, 2, 0, 4, 6}, {5, 7, 1, 3, 6, 0, 2, 4}}};
    const auto initial_loss = trainable_loss(model, batch.inputs, batch.targets);
    std::cout << "tiny overfit initial loss: " << initial_loss << '\n';
    for (int step = 0; step < 150; ++step) {
        const auto report = trainer.accumulate(batch);
        check(!report.skipped_nonfinite, "tiny training step produced finite gradients");
    }
    const auto final_loss = trainable_loss(model, batch.inputs, batch.targets);
    std::cout << "tiny overfit final loss: " << final_loss << '\n';
    check(final_loss < initial_loss * 0.5F,
          "AdamW training halves the tiny overfit loss (initial=" +
          std::to_string(initial_loss) + ", final=" + std::to_string(final_loss) + ")");
    check(trainer.steps() == 150, "trainer counts one optimizer step per accumulate batch");
}

void test_checkpoint_roundtrip_and_resume() {
    using namespace chimera;
    const auto config = tiny_config();
    train::TrainableChimera model(config, 31);
    train::TrainingConfig training;
    training.learning_rate = 1.0e-2F;
    training.weight_decay = 0.0F;
    training.gradient_accumulation = 2;
    training.seed = 31;
    train::Trainer trainer(model, training);
    const train::Batch batch{
        {{1, 3, 5, 7}, {2, 4, 6, 0}},
        {{3, 5, 7, 1}, {4, 6, 0, 2}}};
    for (int micro = 0; micro < 4; ++micro) (void)trainer.accumulate(batch);
    check(trainer.steps() == 2, "checkpoint test completed two optimizer steps");
    const auto loss_before = trainable_loss(model, batch.inputs, batch.targets);
    const auto path = std::filesystem::path("chimera_test_checkpoint.ckpt");
    trainer.save(path.string());
    check(std::filesystem::exists(path), "checkpoint file exists after save");

    train::TrainableChimera restored_model(config, 999);
    train::Trainer restored(restored_model, training);
    restored.load(path.string());
    check(restored.steps() == trainer.steps(), "checkpoint restores the training step counter");
    check(restored.optimizer().steps() == trainer.optimizer().steps(),
          "checkpoint restores the optimizer step counter");
    const auto& expected = model.parameters();
    const auto& actual = restored_model.parameters();
    bool identical = expected.size() == actual.size();
    for (std::size_t i = 0; identical && i < expected.size(); ++i) {
        identical = expected[i]->name == actual[i]->name &&
                    expected[i]->value.to_vector() == actual[i]->value.to_vector();
    }
    check(identical, "checkpoint restores every parameter exactly");
    near(static_cast<float>(trainable_loss(restored_model, batch.inputs, batch.targets)),
         static_cast<float>(loss_before), 0.0F,
         "restored model reproduces the pre-save training loss");
    const auto continued_original = trainer.accumulate(batch);
    const auto continued_restored = restored.accumulate(batch);
    near(static_cast<float>(continued_restored.loss),
         static_cast<float>(continued_original.loss), 1.0e-6F,
         "resumed training reproduces the next microbatch loss");
    near(static_cast<float>(continued_restored.accumulated_loss),
         static_cast<float>(continued_original.accumulated_loss), 1.0e-6F,
         "resumed gradient accumulation matches the original run");
    check(checkpoint::stored_step(path.string()) == restored.steps(),
          "header step read matches the checkpoint's own counter without deserialising");

    std::ifstream input(path, std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(input)),
                                  std::istreambuf_iterator<char>());
    input.close();
    check(bytes.size() > 32, "checkpoint payload is non-trivial");
    const auto truncated_path = std::filesystem::path("chimera_test_checkpoint_truncated.ckpt");
    {
        std::ofstream output(truncated_path, std::ios::binary);
        output.write(bytes.data(), static_cast<std::streamsize>(bytes.size() - 8));
    }
    throws([&] { (void)checkpoint::load(truncated_path.string()); },
           "checkpoint loader rejects truncated files");
    auto corrupt = bytes;
    corrupt[corrupt.size() / 2] = static_cast<char>(corrupt[corrupt.size() / 2] ^ 0x5a);
    const auto corrupt_path = std::filesystem::path("chimera_test_checkpoint_corrupt.ckpt");
    {
        std::ofstream output(corrupt_path, std::ios::binary);
        output.write(corrupt.data(), static_cast<std::streamsize>(corrupt.size()));
    }
    throws([&] { (void)checkpoint::load(corrupt_path.string()); },
           "checkpoint loader rejects a checksum mismatch");
    std::filesystem::remove(truncated_path);
    std::filesystem::remove(corrupt_path);
    std::filesystem::remove(path);
}

void test_adamw_update_algebra() {
    // The GPU kernel precomputes 1/bias and does the bias correction in fp32 because a
    // double divide costs 32 issue slots on Pascal. That is only sound if the two
    // spellings agree, so this pins the algebra.
    constexpr float beta1 = 0.9F;
    constexpr float beta2 = 0.999F;
    constexpr float epsilon = 1.0e-8F;
    constexpr float learning_rate = 3.0e-4F;
    constexpr float weight_decay = 0.01F;
    for (int step = 1; step <= 40; ++step) {
        const double bias1 = 1.0 - std::pow(static_cast<double>(beta1), step);
        const double bias2 = 1.0 - std::pow(static_cast<double>(beta2), step);
        const float inverse_bias1 = static_cast<float>(1.0 / bias1);
        const float inverse_bias2 = static_cast<float>(1.0 / bias2);
        for (int trial = 0; trial < 16; ++trial) {
            const float g = 0.01F * static_cast<float>((trial * 37 + step) % 29) - 0.14F;
            const float value = 0.5F - 0.01F * static_cast<float>(trial);
            const float first = 0.3F * g;
            const float second = 0.7F * g * g + 1.0e-6F;

            const double m_hat = static_cast<double>(first) / bias1;
            const double v_hat = static_cast<double>(second) / bias2;
            const float reference =
                value - learning_rate *
                            (static_cast<float>(m_hat / (std::sqrt(v_hat) + epsilon)) +
                             weight_decay * value);

            const float update =
                first * inverse_bias1 / (std::sqrt(second * inverse_bias2) + epsilon);
            const float fast = value - learning_rate * (update + weight_decay * value);

            const double scale = std::max(1.0e-6, std::fabs(static_cast<double>(reference)));
            check(std::fabs(static_cast<double>(fast) - reference) / scale < 2.0e-6,
                  "precomputed inverse-bias AdamW matches the double reference");
        }
    }
}

void test_autograd_and_adamw_training() {
    using namespace chimera;
    const auto features = tensor::Tensor::from_vector({4, 2}, {
        2.0F, 0.0F, 1.0F, 0.2F,
        0.0F, 2.0F, 0.2F, 1.0F});
    const std::vector<std::int64_t> targets = {0, 0, 1, 1};
    auto weights = tensor::Tensor::zeros({2, 2});
    auto gradient = tensor::Tensor::zeros({2, 2});
    training::AdamW optimizer(0.08F, 0.9F, 0.999F, 1.0e-8F, 0.0F);
    std::vector<float> losses;
    for (int iteration = 0; iteration < 100; ++iteration) {
        autograd::Tape tape;
        const auto x = tape.constant(features);
        const auto w = tape.variable(weights);
        const auto logits = tape.matmul(x, w);
        const auto loss = tape.cross_entropy(logits, targets);
        losses.push_back(loss.data().value_linear(0));
        tape.backward(loss);
        gradient = w.grad();
        const std::vector<training::ParameterGradient> parameters = {{&weights, &gradient}};
        optimizer.step(parameters);
    }
    check(losses.back() < losses.front() * 0.1F,
          "autograd plus AdamW learns a tiny separable classification task");
    check(optimizer.steps() == 100, "AdamW tracks optimizer steps");

    auto grad = tensor::Tensor::from_vector({2}, {3.0F, 4.0F});
    auto parameter = tensor::Tensor::zeros({2});
    const std::vector<training::ParameterGradient> clip_parameters = {{&parameter, &grad}};
    near(static_cast<float>(training::clip_grad_norm(clip_parameters, 1.0)), 5.0F, 1.0e-6F,
         "global gradient norm is computed before clipping");
    near(grad.value_linear(0), 0.6F, 1.0e-6F, "gradient clipping scales first coordinate");
    near(grad.value_linear(1), 0.8F, 1.0e-6F, "gradient clipping scales second coordinate");
}

void test_attention_selection_and_kv_cache() {
    using namespace chimera;
    const auto config = tiny_config();
    std::vector<std::size_t> positions;
    model::attention_key_positions(config, 5, positions);
    check(positions == std::vector<std::size_t>({0, 1, 4, 5}),
          "sparse policy keeps the local window plus the selected historical block");
    model::attention_key_positions(config, 0, positions);
    check(positions == std::vector<std::size_t>({0}), "first position attends to itself only");

    model::KvCache cache(1, 1, 2, 4);
    for (std::size_t position = 0; position < 8; ++position) {
        const std::array<float, 2> key = {static_cast<float>(position), 1.0F};
        const std::array<float, 2> value = {-static_cast<float>(position), 2.0F};
        cache.append(0, position, key, value);
    }
    check(!cache.contains(0, 3) && cache.contains(0, 7),
          "ring cache retains only the newest positions");
    check(cache.evictions() == 4, "ring cache counts one eviction per overwritten slot");
    check(cache.retained(0) == 4, "ring cache reports retained slots");
    const auto encoded = cache.serialize();
    const auto decoded = model::KvCache::deserialize(encoded);
    check(decoded.contains(0, 6) && !decoded.contains(0, 2) && decoded.key(0, 6)[0] == 6.0F,
          "KV cache serialization round trips retained positions");
    throws([&] {
        cache.append(0, 7, std::array<float, 2>{0.0F, 0.0F}, std::array<float, 2>{0.0F, 0.0F});
    }, "KV cache rejects re-appending a retained position");
    throws([&] { (void)cache.key(0, 0); }, "KV cache rejects lookup of an evicted position");
    throws([&] {
        (void)model::KvCache::deserialize(
            std::span<const std::byte>(encoded.data(), encoded.size() - 1));
    }, "KV cache deserializer rejects truncated state");
}

void test_cached_decode_matches_full_forward() {
    using namespace chimera;
    auto config = tiny_config();
    config.context_length = 16;
    config.target_context_length = 16;
    model::ChimeraModel model(config, 77);
    const std::vector<std::uint32_t> ids = {1, 3, 0, 5, 2, 6};
    const auto full = model.forward({ids});
    const auto full_logits =
        model.project_logits(full.reshape({ids.size(), config.hidden_size}));
    auto state = model.make_decode_state(1, 0);
    for (std::size_t pos = 0; pos < ids.size(); ++pos) {
        const auto hidden = model.forward_step({ids[pos]}, state);
        check(hidden.shape() == tensor::Shape({1, config.hidden_size}),
              "decode step returns one row of final hidden state");
        const auto logits = model.project_logits(hidden);
        for (std::size_t word = 0; word < config.vocab_size; ++word) {
            near(logits.value_linear(word),
                 full_logits.value_linear(pos * config.vocab_size + word), 2.0e-5F,
                 "cached decode logits match the full forward pass");
        }
        check(state.position[0] == pos + 1, "decode state advances one position per token");
    }
    check(state.steps == ids.size(), "decode state counts completed steps");
    throws([&] {
        (void)model.forward_step({static_cast<std::uint32_t>(config.vocab_size)}, state);
    }, "decode rejects an out-of-vocabulary token");

    // A bigger KV cache than the trained context must keep decoding: the cache is a ring
    // and the attention layer drops evicted positions instead of reading stale slots.
    auto long_state = model.make_decode_state(1, 40);
    bool ran_past_context = true;
    for (int position = 0; position < 36; ++position) {
        try {
            (void)model.forward_step({static_cast<std::uint32_t>(position % 8)}, long_state);
        } catch (const std::exception&) {
            ran_past_context = false;
            break;
        }
    }
    check(ran_past_context && long_state.position[0] == 36,
          "decode runs past the trained context when the KV cache is larger");

    auto batch_state = model.make_decode_state(2, 0);
    const std::vector<std::vector<std::uint32_t>> batch_ids = {{1, 4, 2}, {6, 0, 3}};
    const auto batch_full = model.forward(batch_ids);
    for (std::size_t pos = 0; pos < 3; ++pos) {
        const auto hidden = model.forward_step({batch_ids[0][pos], batch_ids[1][pos]}, batch_state);
        const auto logits = model.project_logits(hidden);
        for (std::size_t row = 0; row < 2; ++row) {
            for (std::size_t word = 0; word < config.vocab_size; ++word) {
                near(logits.value_linear(row * config.vocab_size + word),
                     model.project_logits(batch_full.reshape({2 * 3, config.hidden_size}))
                         .value_linear((row * 3 + pos) * config.vocab_size + word),
                     2.0e-5F, "batched cached decode matches the full forward pass");
            }
        }
    }
}

void test_byte_tokenizer_and_text_corpus() {
    using namespace chimera;
    const data::ByteTokenizer tokenizer;
    std::string all_bytes;
    for (std::size_t byte = 0; byte < 256; ++byte) all_bytes.push_back(static_cast<char>(byte));
    const auto encoded = tokenizer.encode(all_bytes);
    check(encoded.size() == 256 && tokenizer.decode(encoded) == all_bytes,
          "byte tokenizer round trips every byte value");
    throws([&] { (void)tokenizer.decode(std::vector<std::uint32_t>{256}); },
           "byte tokenizer rejects ids above 255");

    const auto path = std::filesystem::path("chimera_test_corpus.txt");
    {
        std::ofstream output(path, std::ios::binary);
        output << "the quick brown fox jumps over the lazy dog";
    }
    const auto corpus = data::TextCorpus::from_file(path.string(), 8);
    check(corpus.size() == 43, "text corpus token count matches the file size");
    check(corpus.examples(16) > 1, "text corpus exposes multiple windows");
    data::BatchCursor cursor;
    const auto batch = data::next_batch(corpus, cursor, 2, 16);
    check(batch.inputs.size() == 2 && batch.inputs[0].size() == 16 &&
              batch.targets[0].size() == 16,
          "text batch has the requested shape");
    check(batch.targets[0][0] == static_cast<std::int64_t>(batch.inputs[0][1]),
          "text batch targets are the next token of the same window");
    check(batch.inputs[0][3] == corpus.window(0, 16)[3], "text batch uses the corpus window");
    check(cursor.example == 2, "text batch advances the data cursor");
    std::filesystem::remove(path);
}

void test_chat_loss_mask_rendering() {
    using namespace chimera;
    using namespace chimera::data;
    // The exact template chimera_sft_build emits, including the blank line between
    // records and a trailing newline.
    const std::string text =
        "User: Hi?\nAssistant: Hello.\n\nUser: Bye?\nAssistant: Bye.\n";
    const auto masked = encode_chat(text);
    check(masked.tokens.size() == text.size() &&
              masked.loss_mask.size() == masked.tokens.size(),
          "byte chat encoding keeps one mask value per token");
    const auto all = [&](std::size_t begin, std::size_t end, std::uint8_t value) {
        return std::all_of(masked.loss_mask.begin() + static_cast<std::ptrdiff_t>(begin),
                           masked.loss_mask.begin() + static_cast<std::ptrdiff_t>(end),
                           [value](std::uint8_t actual) { return actual == value; });
    };
    const auto line_end = [&](std::size_t start) { return text.find('\n', start); };
    const auto user1 = text.find("User: Hi?");
    check(all(user1, line_end(user1) + 1, 0),
          "a user question and its newline are prompt tokens");
    const auto answer1 = text.find("Assistant: Hello.");
    check(all(answer1, line_end(answer1) + 1, 1),
          "an assistant answer and its newline are supervised");
    const auto user2 = text.find("User: Bye?");
    check(all(user2, line_end(user2) + 1, 0), "the second user question is a prompt");
    const auto answer2 = text.find("Assistant: Bye.");
    check(all(answer2, line_end(answer2) + 1, 1),
          "the second assistant answer is supervised");
    check(masked.loss_mask[line_end(answer1) + 1] == 1,
          "the blank separator newline after an answer is supervised");
    check(!masked.loss_mask.empty() &&
              std::all_of(masked.loss_mask.begin(), masked.loss_mask.end(),
                          [](std::uint8_t value) { return value <= 1; }),
          "the chat mask contains only 0 and 1");
}

void test_chat_corpus_mask_batching() {
    using namespace chimera;
    using namespace chimera::data;
    const std::string text =
        "User: Hi?\nAssistant: Hello.\n\nUser: Bye?\nAssistant: Bye.\n";
    auto masked = encode_chat(text);
    TextCorpus corpus(std::move(masked.tokens), 0, ByteTokenizer::vocabulary_size,
                      std::move(masked.loss_mask));
    check(corpus.loss_mask().size() == corpus.size(),
          "a chat corpus retains a loss mask for every token");
    BatchCursor cursor;
    bool aligned = true;
    bool users_masked = true;
    bool answers_supervised = true;
    std::size_t inspected = 0;
    for (int step = 0; step < 16; ++step) {
        const auto batch = next_batch(corpus, cursor, 2, 8);
        for (std::size_t b = 0; b < batch.targets.size(); ++b) {
            aligned = aligned && batch.loss_mask.size() == batch.targets.size() &&
                      batch.loss_mask[b].size() == batch.targets[b].size();
            for (std::size_t pos = 0; pos < batch.targets[b].size(); ++pos) {
                const auto target = static_cast<std::uint32_t>(batch.targets[b][pos]);
                if (target == static_cast<std::uint32_t>('U')) {
                    users_masked = users_masked && batch.loss_mask[b][pos] == 0.0F;
                }
                if (target == static_cast<std::uint32_t>('A')) {
                    answers_supervised = answers_supervised && batch.loss_mask[b][pos] == 1.0F;
                }
                ++inspected;
            }
        }
    }
    check(aligned, "the batched loss mask is aligned with the targets row by row");
    check(inspected > 0 && users_masked,
          "every User-prefix target in a batched window carries mask 0");
    check(answers_supervised,
          "every Assistant-prefix target in a batched window carries mask 1");
}

void test_bytegram_tokenizer() {
    using namespace chimera::data;
    std::string raw = "ABC <unk> @-@ \xe2\x80\x93\nABC abc\n";
    for (int i = 0; i < 256; ++i) raw.push_back(static_cast<char>(i));
    const auto tokenizer = ByteGramTokenizer::train(raw, 4096);
    auto restored = LearnedTokenizer::from_blob(tokenizer.to_blob());
    const auto ids = tokenizer.encode(raw);
    check(restored->name() == "ByteGram" && restored->encode(raw) == ids &&
          restored->decode(ids) == raw && !restored->tokens_avoid('\n'),
          "ByteGram preserves case, markers, newlines and arbitrary bytes across reload");
    throws([&] { (void)encode_chat("User: x\nAssistant: y\n", *restored); },
           "chat masking rejects a tokenizer whose pieces can span a newline");
    check(ids.size() == (raw.size() + 5) / 6 && tokenizer.encode("").empty(),
          "ByteGram uses longest matches, including at the end of input");
    check(tokenizer.to_blob() == ByteGramTokenizer::train(raw, 4096).to_blob(),
          "ByteGram tie breaking is deterministic");
    const auto small = ByteGramTokenizer::train("abcdefabcdefabcdefabcdef", 258);
    check(small.vocabulary_size() == 258 && small.encode("abcdef!") ==
          std::vector<std::uint32_t>{256, 33}, "realized savings select a six-byte match");
    std::string english;
    for (int i = 0; i < 200; ++i) english += "The quick brown fox jumps over the lazy dog. ";
    const auto learned = ByteGramTokenizer::train(english, 512);
    const auto learned_ids = learned.encode(english);
    // 4,500 ids would mean half a byte per id more than the realized pieces can
    // deliver; a broken candidate pool keeps 9,000 (raw bytes, no piece ever wins).
    check(learned_ids.size() * 2 <= english.size() &&
              learned.decode(learned_ids) == english,
          "ByteGram keeps pieces it realizes on repeated English");
    check(TextCorpus::from_text(raw, *restored).size() == ids.size(),
          "text corpus uses the selected algorithm");
    throws([] { (void)ByteGramTokenizer::train("x", 65537); }, "reject oversized vocabulary");
    throws([] { (void)ByteGramTokenizer::train("", 300); }, "reject empty training data");
    throws([&] { (void)small.decode(std::vector<std::uint32_t>{258}); }, "reject unknown id");
    for (auto bad : {"chimera-bytegram 1\n2\n65536\n65536", "chimera-bytegram 1\n1\n",
                     "chimera-bytegram 1\n1\n512", "chimera-bytegram 3\n0",
                     "chimera-bytegram 2\n1\n123", "chimera-bytegram 2\n1\nabzz",
                     "chimera-bytegram 2\n2\nabcd\nabcd", "chimera-bytegram 2\n1\nff",
                     "chimera-bytegram 1\n0\nextra"}) {
        throws([&] { (void)LearnedTokenizer::from_blob(bad); }, "reject malformed ByteGram blob");
    }
    const std::string words = " butterflies, butterflies! butterflies? butterfly.\n" + raw;
    const auto word = ByteGramTokenizer::train_words(words, 320);
    auto loaded = LearnedTokenizer::from_blob(word.to_blob());
    check(word.vocabulary_size() == 320 && word.encode(" butterflies").size() == 1,
          "ByteGram Word pools counts across punctuation for long words");
    check(loaded->to_blob() == word.to_blob() && loaded->encode(words) == word.encode(words) &&
          loaded->decode(loaded->encode(words)) == words && loaded->tokens_avoid('\n'),
          "ByteGram Word preserves original bytes and token IDs across reload");
    check(word.to_blob() == ByteGramTokenizer::train_words(words, 320).to_blob(),
          "ByteGram Word training is deterministic");
    check(ByteGramTokenizer::train_words("\t \n", 4096).vocabulary_size() == 256,
          "ByteGram Word stops when there are no more candidates");
    auto overlap = LearnedTokenizer::from_blob("chimera-bytegram 2\n2\n0001\n00010203\n");
    check(overlap->encode(std::string_view("\0\1\2\3\0\1\2", 7)) ==
              std::vector<std::uint32_t>{257, 256, 2},
          "ByteGram selects the longest complete prefix with embedded zeros");
    throws([] { (void)ByteGramTokenizer::train_words("", 4096); }, "reject empty Word input");
}

void test_bpe_tokenizer() {
    using namespace chimera;
    std::string text;
    for (int line = 0; line < 40; ++line) {
        text += "record " + std::to_string((line * 7919) % 1000) +
                ": the quick brown fox jumps over the lazy dog. ";
    }
    const auto tokenizer = data::BpeTokenizer::train(text, 320);
    check(tokenizer.vocabulary_size() > 256 && tokenizer.vocabulary_size() <= 320,
          "BPE training grows the vocabulary up to the requested target");
    check(tokenizer.merge_count() == tokenizer.vocabulary_size() - 256,
          "BPE merge count and vocabulary agree");
    const auto ids = tokenizer.encode(text);
    check(ids.size() < text.size() / 2, "BPE compresses repetitive text");
    check(tokenizer.decode(ids) == text, "BPE round trips the training text");

    std::string all_bytes;
    for (std::size_t byte = 0; byte < 256; ++byte) all_bytes.push_back(static_cast<char>(byte));
    const auto byte_ids = tokenizer.encode(all_bytes);
    check(tokenizer.decode(byte_ids) == all_bytes, "BPE round trips every byte value");
    const std::string utf8 = "caf\xc3\xa9 \xe2\x80\x94 na\xc3\xafve \xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e";
    check(tokenizer.decode(tokenizer.encode(utf8)) == utf8, "BPE round trips multi-byte UTF-8 text");

    throws([&] { (void)data::BpeTokenizer::train(text, 256); },
           "BPE rejects a target at or below the byte vocabulary");
    throws([&] { (void)data::BpeTokenizer::train("", 300); },
           "BPE rejects empty training text");
    throws([&] {
        (void)tokenizer.decode(
            std::vector<std::uint32_t>{static_cast<std::uint32_t>(tokenizer.vocabulary_size())});
    }, "BPE rejects ids above its vocabulary");

    const auto again = data::BpeTokenizer::train(text, 320);
    check(again.to_blob() == tokenizer.to_blob(), "BPE training is deterministic");

    const auto word_trained = data::BpeTokenizer::train_words(text, 320);
    check(word_trained.vocabulary_size() > 256,
          "word-frequency BPE grows the vocabulary");
    check(word_trained.decode(word_trained.encode(text)) == text,
          "word-frequency BPE round trips the training text");
    check(word_trained.to_blob() == data::BpeTokenizer::train_words(text, 320).to_blob(),
          "word-frequency BPE training is deterministic");
    bool leading_space_only = true;
    for (std::uint32_t id = 256; id < word_trained.vocabulary_size(); ++id) {
        const std::string piece = word_trained.decode(std::vector<std::uint32_t>{id});
        const auto space = piece.find(' ');
        if (space != std::string::npos && space != 0) leading_space_only = false;
    }
    check(leading_space_only, "word-frequency merges never span a space");

    const std::string spaced = "  hello   world\n\nnext\tline  ";
    const auto spaced_tokenizer = data::BpeTokenizer::train_words(spaced, 300);
    check(spaced_tokenizer.decode(spaced_tokenizer.encode(spaced)) == spaced,
          "word-frequency BPE round trips leading, repeated and trailing whitespace");

    check(word_trained.tokens_avoid('\n'),
          "word-frequency tokens never span a newline");
    std::vector<std::uint32_t> pieces;
    for (std::size_t start = 0; start < text.size();) {
        const auto newline = text.find('\n', start);
        const auto stop = newline == std::string::npos ? text.size() : newline + 1;
        const auto piece = word_trained.encode(std::string_view(text).substr(start, stop - start));
        pieces.insert(pieces.end(), piece.begin(), piece.end());
        start = stop;
    }
    check(pieces == word_trained.encode(text),
          "newline cuts do not change the encoding, so corpus encoding can run in parallel");
    const std::string chat =
        "User: the quick brown fox\nAssistant: jumps over the lazy dog\n";
    const auto chat_tokens = data::encode_chat(chat, word_trained);
    check(chat_tokens.tokens == word_trained.encode(chat) &&
              chat_tokens.loss_mask.size() == chat_tokens.tokens.size(),
          "chat encoding matches whole-text tokenization for newline-safe pieces");
    const auto assistant_start = chat.find("Assistant:");
    const auto assistant_token = word_trained.encode(chat.substr(0, assistant_start)).size();
    check(std::all_of(chat_tokens.loss_mask.begin(),
                      chat_tokens.loss_mask.begin() +
                          static_cast<std::ptrdiff_t>(assistant_token),
                      [](std::uint8_t value) { return value == 0; }) &&
              std::all_of(chat_tokens.loss_mask.begin() +
                              static_cast<std::ptrdiff_t>(assistant_token),
                          chat_tokens.loss_mask.end(),
                          [](std::uint8_t value) { return value == 1; }),
          "learned-tokenizer chat mask covers the user turn with 0 and the answer with 1");
    const auto restored = data::BpeTokenizer::from_blob(tokenizer.to_blob());
    check(restored.vocabulary_size() == tokenizer.vocabulary_size() &&
              restored.encode(text) == ids,
          "BPE blob round trip preserves the merges");
    throws([&] { (void)data::BpeTokenizer::from_blob("not a tokenizer"); },
           "BPE loader rejects foreign data");
    auto truncated = tokenizer.to_blob();
    const auto last_newline = truncated.find_last_of('\n');
    truncated.resize(truncated.find_last_of('\n', last_newline - 1) + 1);
    throws([&] { (void)data::BpeTokenizer::from_blob(truncated); },
           "BPE loader rejects a truncated merge list");

    const auto corpus = data::TextCorpus::from_text(text, tokenizer, 16);
    check(corpus.size() == ids.size() && corpus.vocabulary() == tokenizer.vocabulary_size(),
          "BPE text corpus records its vocabulary");
    check(corpus.size() > 64, "BPE corpus keeps enough tokens for full-width windows");
    data::BatchCursor cursor;
    const auto batch = data::next_batch(corpus, cursor, 2, 16);
    check(batch.inputs.size() == 2 && batch.inputs[0].size() == 16 &&
              batch.inputs[1].size() == 16,
          "BPE text batch has the requested shape");
    check(batch.targets[0][0] == static_cast<std::int64_t>(batch.inputs[0][1]),
          "BPE text batch targets the next token of the same window");
    throws([&] {
        (void)data::TextCorpus(
            std::vector<std::uint32_t>{static_cast<std::uint32_t>(tokenizer.vocabulary_size())},
            0, tokenizer.vocabulary_size());
    }, "text corpus rejects ids outside its vocabulary");

    const auto directory = std::filesystem::temp_directory_path();
    const auto corpus_path = directory / "chimera_tokens_cache_test.txt";
    const auto cache_path = directory / "chimera_tokens_cache_test.bin";
    {
        std::ofstream out(corpus_path);
        out << text << text << text;
    }
    std::filesystem::remove(cache_path);
    const auto encoded = data::TextCorpus::from_file_cached(corpus_path.string(), tokenizer, 0,
                                                            cache_path.string());
    check(std::filesystem::exists(cache_path), "token cache is written next to the corpus");
    const auto reloaded = data::TextCorpus::from_file_cached(corpus_path.string(), tokenizer, 0,
                                                             cache_path.string());
    check(reloaded.size() == encoded.size(),
          "token cache reload matches the freshly encoded corpus");
    {
        std::ofstream out(cache_path, std::ios::binary | std::ios::trunc);
        out << "corrupt";
    }
    const auto repaired = data::TextCorpus::from_file_cached(corpus_path.string(), tokenizer, 0,
                                                             cache_path.string());
    check(repaired.size() == encoded.size(),
          "a corrupt token cache is re-encoded instead of trusted");
    std::filesystem::remove(cache_path);
    std::filesystem::remove(corpus_path);
}

void test_checkpoint_counters_and_tokenizer() {
    using namespace chimera;
    const auto config = tiny_config();
    std::string text;
    for (int line = 0; line < 8; ++line) text += "abc abc abc ";
    const auto tokenizer = data::BpeTokenizer::train(text, 260);
    train::TrainableChimera model(config, 7);
    train::TrainingConfig training;
    training.learning_rate = 1.0e-2F;
    training.gradient_accumulation = 2;
    training.seed = 7;
    train::Trainer trainer(model, training);
    trainer.set_tokenizer(tokenizer.to_blob());
    const train::Batch batch{
        {{1, 3, 5, 7}, {2, 4, 6, 0}},
        {{3, 5, 7, 1}, {4, 6, 0, 2}}};
    for (int micro = 0; micro < 4; ++micro) (void)trainer.accumulate(batch);
    check(trainer.tokens_seen() == 32, "trainer counts input tokens across microbatches");
    const auto path = std::filesystem::path("chimera_test_counters.ckpt");
    trainer.save(path.string());

    train::TrainableChimera other(config, 8);
    train::Trainer restored(other, training);
    restored.load(path.string());
    check(restored.tokens_seen() == trainer.tokens_seen(),
          "checkpoint restores the cumulative token counter");
    check(restored.skipped_steps() == trainer.skipped_steps(),
          "checkpoint restores the skipped step counter");
    check(restored.tokenizer() == tokenizer.to_blob(),
          "checkpoint restores the tokenizer blob");
    check(restored.microbatches() == trainer.microbatches(),
          "checkpoint restores the data cursor");

    train::Trainer anonymous(other, training);
    anonymous.load(path.string());
    check(anonymous.tokens_seen() == 32,
          "a fresh trainer resumes the token counter instead of restarting it");

    std::filesystem::remove(path);
}

void test_thread_pool() {
    chimera::core::ThreadPool pool(4);
    std::vector<int> counts(100, 0);
    pool.parallel_for(0, counts.size(), 3, [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) counts[i] += 1;
    });
    for (const auto value : counts) check(value == 1, "parallel_for covers each index once");
    throws([&] {
        pool.parallel_for(0, 10, 1, [](std::size_t begin, std::size_t) {
            if (begin == 0) throw std::runtime_error("worker exception");
        });
    }, "parallel_for propagates worker exceptions");
    throws([&] { pool.parallel_for(0, 1, 0, [](std::size_t, std::size_t) {}); },
           "parallel_for rejects zero grain");
}

void test_token_dataset() {
    using namespace chimera::data;

    const std::size_t token_total = 1000;
    std::vector<std::uint32_t> values(token_total);
    for (std::size_t i = 0; i < token_total; ++i) {
        values[i] = static_cast<std::uint32_t>(i % 97);
    }
    const std::string path_a = "chimera-test-shard-a.ctok";
    const std::string path_b = "chimera-test-shard-b.ctok";
    TokenShard::write(path_a, values, 128);
    TokenShard::write(path_b, values, 128);

    // Scoped so every memory mapping is released before the files are deleted.
    {
    const auto shard = TokenShard::open(path_a);
    check(shard.size() == token_total, "shard token count");
    check(shard.at(123) == 123U % 97U, "shard token value");
    check(shard.vocabulary() == 128, "shard vocabulary");
    throws([&] { (void)shard.at(token_total); }, "shard rejects an out-of-range index");
    throws([&] { TokenShard::write("chimera-test-bad.ctok", values, 10); },
           "shard write rejects out-of-vocabulary ids");

    TokenDataset::Config config;
    config.sources = {{path_a, 1.0}, {path_b, 1.0}};
    config.sequence_length = 64;
    config.batch_size = 2;
    config.validation_fraction = 0.25;
    config.shuffle = true;
    config.seed = 7;
    TokenDataset dataset(config);

    const std::size_t per_shard = (token_total - 1) / 64; // 15
    check(dataset.vocabulary() == 128, "dataset vocabulary is the shard maximum");
    check(dataset.token_count() == 2 * token_total, "dataset token count");
    check(dataset.examples() == 2 * per_shard, "dataset example count");
    check(dataset.train_examples() + dataset.validation_examples() == dataset.examples(),
          "train/validation split partitions the examples");
    check(dataset.validation_examples() > 0, "validation split is populated");
    check(dataset.train_examples() >= 22 && dataset.train_examples() <= 23,
          "train split is three quarters of the examples");

    std::uint64_t position = 0;
    const auto batch = dataset.next_batch(position);
    check(batch.inputs.size() == 2 && batch.targets.size() == 2, "batch row count");
    check(batch.inputs[0].size() == 64 && batch.targets[0].size() == 64, "batch sequence length");
    check(position == 2, "the cursor advances once per example");

    bool consecutive = true;
    for (std::size_t i = 0; i + 1 < batch.inputs[0].size(); ++i) {
        if (batch.inputs[0][i + 1] != (batch.inputs[0][i] + 1) % 97) consecutive = false;
    }
    check(consecutive, "a window holds consecutive tokens from one shard");
    check(batch.targets[0].back() ==
              static_cast<std::int64_t>((batch.inputs[0].back() + 1) % 97),
          "the target is the next token");

    std::uint64_t first = 0;
    std::uint64_t second = 0;
    const auto first_batch = dataset.next_batch(first);
    const auto second_batch = dataset.next_batch(second);
    check(first_batch.inputs == second_batch.inputs, "the same position yields the same batch");

    std::uint64_t resumed = 0;
    for (int i = 0; i < 3; ++i) (void)dataset.next_batch(resumed);
    std::uint64_t replayed = 0;
    for (int i = 0; i < 3; ++i) (void)dataset.next_batch(replayed);
    const auto after_resume = dataset.next_batch(resumed);
    const auto after_replay = dataset.next_batch(replayed);
    check(after_resume.inputs == after_replay.inputs, "a resumed cursor reproduces the stream");
    check(resumed == replayed, "a resumed cursor lands on the same position");

    auto excluded = config;
    excluded.sources = {{path_a, 1.0}, {path_b, 0.0}};
    TokenDataset only_a(excluded);
    check(only_a.examples() == per_shard, "zero weight excludes a source");

    auto doubled = config;
    doubled.sources = {{path_a, 2.0}};
    doubled.validation_fraction = 0.0;
    TokenDataset oversampled(doubled);
    check(oversampled.examples() == 2 * per_shard, "weight 2 oversamples a source");

    std::uint64_t validation_position = 0;
    const auto validation = dataset.next_batch(validation_position, false);
    check(!validation.inputs.empty() && validation.inputs[0].size() == 64,
          "the validation split produces batches");

    auto broken = config;
    broken.sequence_length = 0;
    throws([&] { TokenDataset bad(broken); }, "dataset rejects a zero sequence length");
    auto empty_weights = config;
    empty_weights.sources = {{path_a, 0.0}};
    throws([&] { TokenDataset bad(empty_weights); }, "dataset rejects all-zero weights");
    auto long_windows = config;
    long_windows.sequence_length = 4096;
    throws([&] { TokenDataset bad(long_windows); }, "dataset rejects windows longer than the data");
    }

    std::filesystem::remove(path_a);
    std::filesystem::remove(path_b);
    std::filesystem::remove("chimera-test-bad.ctok");
}

void test_dtype_encoding() {
    using namespace chimera::tensor;
    check(float_to_bfloat16(1.0F) == 0x3F80U, "bfloat16 encodes 1.0");
    near(bfloat16_to_float(0x3F80U), 1.0F, 0.0F, "bfloat16 decodes 1.0");
    check(float_to_bfloat16(-2.0F) == 0xC000U, "bfloat16 encodes -2.0");
    check(float_to_half(1.0F) == 0x3C00U, "fp16 encodes 1.0");
    check(float_to_half(-2.0F) == 0xC000U, "fp16 encodes -2.0");
    check(float_to_half(0.5F) == 0x3800U, "fp16 encodes 0.5");
    check(float_to_half(65504.0F) == 0x7BFFU, "fp16 encodes the largest finite value");
    check(float_to_half(1.0e30F) == 0x7C00U, "fp16 overflow saturates to infinity");
    check(float_to_half(5.9604645e-8F) == 0x0001U, "fp16 encodes the smallest subnormal");
    near(half_to_float(0x3C00U), 1.0F, 0.0F, "fp16 decodes 1.0");
    near(half_to_float(0x0001U), 5.9604645e-8F, 1.0e-15F, "fp16 decodes the smallest subnormal");
    near(half_to_float(0x3555U), 0.33325195F, 1.0e-6F, "fp16 decodes 1/3");
    check(std::isinf(half_to_float(0x7C00U)), "fp16 decodes infinity");
    check(std::isnan(half_to_float(0x7E00U)), "fp16 decodes NaN");

    for (float value : {0.1F, 1.5F, -3.25F, 1024.0F, 0.0009765625F}) {
        near(bfloat16_to_float(float_to_bfloat16(value)), value, std::abs(value) * 0.004F,
             "bfloat16 round trip");
        near(half_to_float(float_to_half(value)), value, std::abs(value) * 0.0006F,
             "fp16 round trip");
    }

    const std::vector<std::int8_t> quad_values = {-8, -1, 0, 7};
    check(unpack_int4(pack_int4(quad_values), 4) == quad_values, "int4 pack round trip");
    const std::vector<std::int8_t> pair_values = {-2, -1, 0, 1, -2};
    check(unpack_int2(pack_int2(pair_values), 5) == pair_values, "int2 pack round trip");

    const std::vector<float> values = {0.0F, 1.0F, -2.0F, 3.5F};
    const auto encoded = encode_storage(DType::BFloat16, values);
    check(encoded.size() == 8, "bfloat16 storage size");
    const auto decoded = decode_storage(DType::BFloat16, encoded, 4);
    near(decoded[2], -2.0F, 0.0F, "bfloat16 storage round trip");
    check(dtype_storage_bytes(DType::Int4, 5) == 3, "int4 packed byte count");
    check(dtype_storage_bytes(DType::Int2, 5) == 2, "int2 packed byte count");
}

void test_quantization() {
    using namespace chimera::quantization;
    using chimera::tensor::DType;
    using chimera::tensor::Tensor;

    const std::size_t rows = 8;
    const std::size_t columns = 24;
    std::vector<float> raw(rows * columns);
    std::uint64_t state = 12345;
    for (auto& value : raw) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        value = static_cast<float>(static_cast<std::int32_t>((state >> 40) % 2001U)) / 1000.0F - 1.0F;
    }
    const auto weight = Tensor::from_vector({rows, columns}, raw);

    const auto int8_channel = quantize(weight, DType::Int8, Grouping::PerChannel);
    check(relative_error(weight, dequantize(int8_channel)) < 0.01,
          "int8 per-channel relative error below 1%");
    check(int8_channel.storage_bytes() == rows * columns, "int8 stores one byte per weight");
    check(int8_channel.scales.size() == rows, "per-channel keeps one scale per row");

    const auto int4_tensor = quantize(weight, DType::Int4, Grouping::PerTensor);
    const auto int4_group = quantize(weight, DType::Int4, Grouping::PerGroup, 8);
    const auto int4_tensor_error = relative_error(weight, dequantize(int4_tensor));
    const auto int4_group_error = relative_error(weight, dequantize(int4_group));
    check(int4_group_error < int4_tensor_error, "int4 per-group beats per-tensor");
    check(int4_group_error < 0.06, "int4 per-group relative error below 6%");
    check(int4_group.storage_bytes() < int8_channel.storage_bytes(),
          "int4 uses fewer bytes than int8");

    const auto asymmetric =
        quantize(weight, DType::Int8, Grouping::PerGroup, 8, Scheme::Asymmetric);
    check(!asymmetric.zero_points.empty(), "asymmetric quantization stores zero points");
    check(relative_error(weight, dequantize(asymmetric)) < 0.01,
          "int8 asymmetric relative error below 1%");
    check(asymmetric.scales.size() == rows * 3, "per-group scale count matches groups");

    const auto int2 = quantize(weight, DType::Int2, Grouping::PerGroup, 8);
    const auto int2_error = relative_error(weight, dequantize(int2));
    // Measured on this weight distribution: int8 per-channel 0.0036, int4 per-group-8
    // 0.0526, int2 per-group-8 0.4075. Two bits leave only {-1, 0, 1} per group, so int2
    // is a storage-size trade, not a quality-preserving format.
    check(int2_error > int4_group_error && int2_error < 0.45,
          "int2 is coarser than int4 but still bounded");

    std::vector<float> activation_values(2 * rows);
    for (std::size_t i = 0; i < activation_values.size(); ++i) {
        activation_values[i] = 0.5F - 0.125F * static_cast<float>(i);
    }
    const auto activations = Tensor::from_vector({2, rows}, activation_values);
    const auto reference = chimera::backend::cpu::matmul(activations, weight);
    const auto fast = matmul(activations, int8_channel);
    const auto fused = matmul_fused(activations, int8_channel);
    check(fast.shape() == reference.shape(), "quantized matmul output shape");
    check(relative_error(reference, fast) < 0.03, "int8 matmul within 3% of fp32");
    check(relative_error(fast, fused) < 1.0e-5, "fused and dequantized matmul agree");

    const std::vector<float> vector_values = {0.25F, -0.5F, 0.75F, -1.0F};
    const auto quantized = quantize_vector(vector_values, DType::Int8);
    const auto restored = dequantize_vector(quantized);
    check(restored.size() == vector_values.size(), "quantized vector length preserved");
    const float half_step = quantized.scale * 0.5F + 1.0e-7F;
    for (std::size_t i = 0; i < restored.size(); ++i) {
        near(restored[i], vector_values[i], half_step, "quantized vector within half a step");
    }

    throws([&] { (void)quantize(weight, DType::Float16, Grouping::PerChannel); },
           "quantize rejects float storage");
    throws([&] { (void)quantize(weight, DType::Int4, Grouping::PerGroup, 0); },
           "per-group quantization requires a group size");
    throws([&] { (void)matmul(Tensor::zeros({2, 3}), int8_channel); },
           "quantized matmul rejects a width mismatch");
}

} // namespace

int main() {
    test_tensor_storage_and_views();
    test_elementwise_and_reductions();
    test_softmax();
    test_matrix_multiplication();
    test_model_configuration_and_parameter_ledger();
    test_engram_lookup_reference();
    test_deltanet_streaming_state();
    test_deltanet_against_scalar_reference();
    test_attention_causality_and_model_forward();
    test_attention_selection_and_kv_cache();
    test_cached_decode_matches_full_forward();
    test_byte_tokenizer_and_text_corpus();
    test_chat_loss_mask_rendering();
    test_chat_corpus_mask_batching();
    test_bytegram_tokenizer();
    test_bpe_tokenizer();
    test_token_dataset();
    test_dtype_encoding();
    test_quantization();
    test_thread_pool();
    test_autograd_finite_differences();
    test_adamw_update_algebra();
    test_autograd_and_adamw_training();
    test_trainable_forward_matches_inference();
    test_trainable_gradient_check();
    test_prompt_loss_mask();
    test_learning_rate_schedule_endpoints();
    test_nonfinite_training_batch_discards_accumulation_group();
    test_training_overfits_tiny_batch();
    test_checkpoint_roundtrip_and_resume();
    test_checkpoint_counters_and_tokenizer();
    // RMSNorm coverage uses explicit expectations; malformed parameter shape is checked separately.
    throws([] {
        (void)chimera::tensor::rms_norm(chimera::tensor::Tensor::zeros({2, 3}),
                                        chimera::tensor::Tensor::zeros({2}));
    }, "RMSNorm rejects mismatched weight shape");

    std::cout << "Checks: " << checks << ", failures: " << failures << '\n';
    return failures == 0 ? 0 : 1;
}
