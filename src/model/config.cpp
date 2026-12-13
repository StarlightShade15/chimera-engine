#include "chimera/model/config.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <variant>

namespace chimera::model {
namespace {

struct JsonValue {
    using Array = std::vector<JsonValue>;
    using Object = std::map<std::string, JsonValue>;
    std::variant<std::nullptr_t, bool, double, std::string, Array, Object> value;
};

class JsonParser {
public:
    explicit JsonParser(std::string_view input) : input_(input) {}

    JsonValue parse() {
        auto result = parse_value();
        skip_space();
        if (position_ != input_.size()) fail("trailing characters");
        return result;
    }

private:
    [[noreturn]] void fail(const char* message) const {
        throw std::invalid_argument(std::string("invalid JSON at byte ") +
                                    std::to_string(position_) + ": " + message);
    }
    void skip_space() {
        while (position_ < input_.size() &&
               (input_[position_] == ' ' || input_[position_] == '\n' ||
                input_[position_] == '\r' || input_[position_] == '\t')) ++position_;
    }
    bool consume(char expected) {
        skip_space();
        if (position_ < input_.size() && input_[position_] == expected) {
            ++position_;
            return true;
        }
        return false;
    }
    void expect(char expected) {
        if (!consume(expected)) fail("unexpected token");
    }
    JsonValue parse_value() {
        skip_space();
        if (position_ >= input_.size()) fail("expected a value");
        switch (input_[position_]) {
        case '{': return parse_object();
        case '[': return parse_array();
        case '"': return JsonValue{parse_string()};
        case 't': parse_literal("true"); return JsonValue{true};
        case 'f': parse_literal("false"); return JsonValue{false};
        case 'n': parse_literal("null"); return JsonValue{nullptr};
        default: return JsonValue{parse_number()};
        }
    }
    void parse_literal(std::string_view literal) {
        if (input_.substr(position_, literal.size()) != literal) fail("invalid literal");
        position_ += literal.size();
    }
    JsonValue parse_object() {
        expect('{');
        JsonValue::Object result;
        if (consume('}')) return JsonValue{std::move(result)};
        for (;;) {
            skip_space();
            if (position_ >= input_.size() || input_[position_] != '"') fail("expected object key");
            auto key = parse_string();
            expect(':');
            auto parsed_value = parse_value();
            auto [it, inserted] = result.emplace(std::move(key), std::move(parsed_value));
            (void)it;
            if (!inserted) fail("duplicate object key");
            if (consume('}')) break;
            expect(',');
        }
        return JsonValue{std::move(result)};
    }
    JsonValue parse_array() {
        expect('[');
        JsonValue::Array result;
        if (consume(']')) return JsonValue{std::move(result)};
        for (;;) {
            result.push_back(parse_value());
            if (consume(']')) break;
            expect(',');
        }
        return JsonValue{std::move(result)};
    }
    std::string parse_string() {
        expect('"');
        std::string result;
        while (position_ < input_.size()) {
            const char c = input_[position_++];
            if (c == '"') return result;
            if (static_cast<unsigned char>(c) < 0x20) fail("control byte in string");
            if (c != '\\') {
                result.push_back(c);
                continue;
            }
            if (position_ >= input_.size()) fail("incomplete escape");
            const char escaped = input_[position_++];
            switch (escaped) {
            case '"': result.push_back('"'); break;
            case '\\': result.push_back('\\'); break;
            case '/': result.push_back('/'); break;
            case 'b': result.push_back('\b'); break;
            case 'f': result.push_back('\f'); break;
            case 'n': result.push_back('\n'); break;
            case 'r': result.push_back('\r'); break;
            case 't': result.push_back('\t'); break;
            case 'u': {
                if (position_ + 4 > input_.size()) fail("incomplete unicode escape");
                unsigned code = 0;
                for (int i = 0; i < 4; ++i) {
                    const char digit = input_[position_++];
                    code <<= 4;
                    if (digit >= '0' && digit <= '9') code += static_cast<unsigned>(digit - '0');
                    else if (digit >= 'a' && digit <= 'f') code += static_cast<unsigned>(digit - 'a' + 10);
                    else if (digit >= 'A' && digit <= 'F') code += static_cast<unsigned>(digit - 'A' + 10);
                    else fail("invalid unicode escape");
                }
                if (code <= 0x7f) result.push_back(static_cast<char>(code));
                else if (code <= 0x7ff) {
                    result.push_back(static_cast<char>(0xc0 | (code >> 6)));
                    result.push_back(static_cast<char>(0x80 | (code & 0x3f)));
                } else {
                    result.push_back(static_cast<char>(0xe0 | (code >> 12)));
                    result.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3f)));
                    result.push_back(static_cast<char>(0x80 | (code & 0x3f)));
                }
                break;
            }
            default: fail("unknown escape");
            }
        }
        fail("unterminated string");
    }
    double parse_number() {
        skip_space();
        const auto start = position_;
        if (position_ < input_.size() && input_[position_] == '-') ++position_;
        if (position_ >= input_.size()) fail("incomplete number");
        if (input_[position_] == '0') ++position_;
        else {
            if (input_[position_] < '1' || input_[position_] > '9') fail("invalid number");
            while (position_ < input_.size() && input_[position_] >= '0' && input_[position_] <= '9') ++position_;
        }
        if (position_ < input_.size() && input_[position_] == '.') {
            ++position_;
            const auto digits = position_;
            while (position_ < input_.size() && input_[position_] >= '0' && input_[position_] <= '9') ++position_;
            if (digits == position_) fail("invalid fraction");
        }
        if (position_ < input_.size() && (input_[position_] == 'e' || input_[position_] == 'E')) {
            ++position_;
            if (position_ < input_.size() && (input_[position_] == '+' || input_[position_] == '-')) ++position_;
            const auto digits = position_;
            while (position_ < input_.size() && input_[position_] >= '0' && input_[position_] <= '9') ++position_;
            if (digits == position_) fail("invalid exponent");
        }
        double value = 0;
        const auto token = input_.substr(start, position_ - start);
        try {
            value = std::stod(std::string(token));
        } catch (...) {
            fail("number out of range");
        }
        if (!std::isfinite(value)) fail("non-finite number");
        return value;
    }

    std::string_view input_;
    std::size_t position_ = 0;
};

const JsonValue::Object& object_of(const JsonValue& value) {
    const auto* object = std::get_if<JsonValue::Object>(&value.value);
    if (object == nullptr) throw std::invalid_argument("configuration root must be a JSON object");
    return *object;
}

const JsonValue* find(const JsonValue::Object& object, const char* key) {
    const auto it = object.find(key);
    return it == object.end() ? nullptr : &it->second;
}

std::size_t as_size(const JsonValue& value, const char* key) {
    const auto* number = std::get_if<double>(&value.value);
    if (number == nullptr || *number < 0 || std::floor(*number) != *number ||
        *number > 9007199254740991.0 ||
        *number > static_cast<double>(std::numeric_limits<std::size_t>::max())) {
        throw std::invalid_argument(std::string("configuration field '") + key + "' must be a nonnegative integer");
    }
    return static_cast<std::size_t>(*number);
}

std::uint64_t as_u64(const JsonValue& value, const char* key) {
    const auto* number = std::get_if<double>(&value.value);
    if (number == nullptr || *number < 0 || std::floor(*number) != *number ||
        *number > 9007199254740991.0) {
        throw std::invalid_argument(std::string("configuration field '") + key + "' must be an exact nonnegative JSON integer");
    }
    return static_cast<std::uint64_t>(*number);
}

double as_double(const JsonValue& value, const char* key) {
    const auto* number = std::get_if<double>(&value.value);
    if (number == nullptr || !std::isfinite(*number)) {
        throw std::invalid_argument(std::string("configuration field '") + key + "' must be a finite number");
    }
    return *number;
}

bool as_bool(const JsonValue& value, const char* key) {
    const auto* boolean = std::get_if<bool>(&value.value);
    if (boolean == nullptr) throw std::invalid_argument(std::string("configuration field '") + key + "' must be boolean");
    return *boolean;
}

std::string as_string(const JsonValue& value, const char* key) {
    const auto* string = std::get_if<std::string>(&value.value);
    if (string == nullptr) throw std::invalid_argument(std::string("configuration field '") + key + "' must be a string");
    return *string;
}

void write_string(std::ostringstream& output, const std::string& value) {
    output << '"';
    for (const unsigned char c : value) {
        switch (c) {
        case '"': output << "\\\""; break;
        case '\\': output << "\\\\"; break;
        case '\b': output << "\\b"; break;
        case '\f': output << "\\f"; break;
        case '\n': output << "\\n"; break;
        case '\r': output << "\\r"; break;
        case '\t': output << "\\t"; break;
        default:
            if (c < 0x20) {
                constexpr char hex[] = "0123456789abcdef";
                output << "\\u00" << hex[c >> 4] << hex[c & 0x0f];
            } else output << static_cast<char>(c);
        }
    }
    output << '"';
}

template <class T>
void read_if(const JsonValue::Object& object, const char* key, T& field,
             T (*convert)(const JsonValue&, const char*)) {
    if (const auto* value = find(object, key)) field = convert(*value, key);
}

} // namespace

const char* to_string(LayerType type) noexcept {
    switch (type) {
    case LayerType::DeltaNet: return "deltanet";
    case LayerType::GqaSparseAttention: return "gqa_sparse_attention";
    }
    return "unknown";
}

LayerType layer_type_from_string(const std::string& value) {
    if (value == "deltanet") return LayerType::DeltaNet;
    if (value == "gqa_sparse_attention") return LayerType::GqaSparseAttention;
    throw std::invalid_argument("unknown Chimera layer type: " + value);
}

ChimeraConfig ChimeraConfig::chimera_600m() {
    ChimeraConfig config;
    config.layer_pattern.reserve(24);
    for (int group = 0; group < 6; ++group) {
        config.layer_pattern.push_back(LayerType::DeltaNet);
        config.layer_pattern.push_back(LayerType::DeltaNet);
        config.layer_pattern.push_back(LayerType::DeltaNet);
        config.layer_pattern.push_back(LayerType::GqaSparseAttention);
    }
    // Historical blocks older than the 512-token local window are an explicit selection
    // policy, not an implicit property of sparse attention. These are the four fixed
    // anchors used by the shipped configs/chimera-600m.json.
    config.historical_attention_blocks = {0, 16, 32, 48};
    config.validate();
    return config;
}

void ChimeraConfig::validate() const {
    const auto positive = [](std::size_t value, const char* name) {
        if (value == 0) throw std::invalid_argument(std::string(name) + " must be positive");
    };
    positive(hidden_size, "hidden_size");
    positive(vocab_size, "vocab_size");
    positive(ffn_intermediate_size, "ffn_intermediate_size");
    positive(context_length, "context_length");
    positive(target_context_length, "target_context_length");
    positive(delta_heads, "delta_heads");
    positive(attention_heads, "attention_heads");
    positive(kv_heads, "kv_heads");
    positive(head_dim, "head_dim");
    positive(delta_kernel_size, "delta_kernel_size");
    positive(local_attention_window, "local_attention_window");
    positive(historical_block_size, "historical_block_size");
    positive(engram_bigram_rows, "engram_bigram_rows");
    positive(engram_trigram_rows, "engram_trigram_rows");
    positive(engram_factor_size, "engram_factor_size");
    if (delta_heads > std::numeric_limits<std::size_t>::max() / head_dim ||
        attention_heads > std::numeric_limits<std::size_t>::max() / head_dim ||
        hidden_size != delta_heads * head_dim || hidden_size != attention_heads * head_dim) {
        throw std::invalid_argument("hidden_size must equal delta_heads*head_dim and attention_heads*head_dim without overflow");
    }
    if (attention_heads % kv_heads != 0) throw std::invalid_argument("attention_heads must be divisible by kv_heads");
    if (!tie_word_embeddings) throw std::invalid_argument("untied output embeddings are not supported by the current model implementation");
    if (head_dim % 2 != 0) throw std::invalid_argument("head_dim must be even for adjacent-pair RoPE");
    if (delta_kernel_size < 2) throw std::invalid_argument("delta_kernel_size must be at least two to maintain causal history");
    if (!(rope_theta > 0.0) || !std::isfinite(rope_theta)) throw std::invalid_argument("rope_theta must be finite and positive");
    if (!(rms_epsilon > 0.0F) || !std::isfinite(rms_epsilon)) throw std::invalid_argument("rms_epsilon must be finite and positive");
    if (layer_pattern.empty()) throw std::invalid_argument("layer_pattern must not be empty");
    if (target_context_length > std::numeric_limits<std::size_t>::max() - historical_block_size + 1) {
        throw std::invalid_argument("target context and historical block dimensions overflow");
    }
    for (const auto block : historical_attention_blocks) {
        if (block >= (target_context_length + historical_block_size - 1) / historical_block_size) {
            throw std::invalid_argument("historical attention block lies outside target context");
        }
    }
}

std::string ChimeraConfig::to_json() const {
    validate();
    std::ostringstream output;
    output << std::setprecision(17)
           << "{\"hidden_size\":" << hidden_size
           << ",\"vocab_size\":" << vocab_size
           << ",\"ffn_intermediate_size\":" << ffn_intermediate_size
           << ",\"context_length\":" << context_length
           << ",\"target_context_length\":" << target_context_length
           << ",\"delta_heads\":" << delta_heads
           << ",\"attention_heads\":" << attention_heads
           << ",\"kv_heads\":" << kv_heads
           << ",\"head_dim\":" << head_dim
           << ",\"delta_kernel_size\":" << delta_kernel_size
           << ",\"local_attention_window\":" << local_attention_window
           << ",\"historical_block_size\":" << historical_block_size
           << ",\"engram_bigram_rows\":" << engram_bigram_rows
           << ",\"engram_trigram_rows\":" << engram_trigram_rows
           << ",\"engram_factor_size\":" << engram_factor_size
           << ",\"engram_bigram_seed\":" << engram_bigram_seed
           << ",\"engram_trigram_seed\":" << engram_trigram_seed
           << ",\"tie_word_embeddings\":" << (tie_word_embeddings ? "true" : "false")
           << ",\"rope_theta\":" << rope_theta
           << ",\"rms_epsilon\":" << rms_epsilon
           << ",\"layer_pattern\":[";
    for (std::size_t i = 0; i < layer_pattern.size(); ++i) {
        if (i) output << ',';
        write_string(output, to_string(layer_pattern[i]));
    }
    output << "],\"historical_attention_blocks\":[";
    for (std::size_t i = 0; i < historical_attention_blocks.size(); ++i) {
        if (i) output << ',';
        output << historical_attention_blocks[i];
    }
    output << "]}";
    return output.str();
}

ChimeraConfig ChimeraConfig::from_json(const std::string& json) {
    ChimeraConfig config = chimera_600m();
    const auto root = JsonParser(json).parse();
    const auto& object = object_of(root);
    const auto set_size = [&](const char* key, std::size_t& field) {
        if (const auto* value = find(object, key)) field = as_size(*value, key);
    };
    set_size("hidden_size", config.hidden_size);
    set_size("vocab_size", config.vocab_size);
    set_size("ffn_intermediate_size", config.ffn_intermediate_size);
    set_size("context_length", config.context_length);
    set_size("target_context_length", config.target_context_length);
    set_size("delta_heads", config.delta_heads);
    set_size("attention_heads", config.attention_heads);
    set_size("kv_heads", config.kv_heads);
    set_size("head_dim", config.head_dim);
    set_size("delta_kernel_size", config.delta_kernel_size);
    set_size("local_attention_window", config.local_attention_window);
    set_size("historical_block_size", config.historical_block_size);
    set_size("engram_bigram_rows", config.engram_bigram_rows);
    set_size("engram_trigram_rows", config.engram_trigram_rows);
    set_size("engram_factor_size", config.engram_factor_size);
    if (const auto* value = find(object, "engram_bigram_seed")) config.engram_bigram_seed = as_u64(*value, "engram_bigram_seed");
    if (const auto* value = find(object, "engram_trigram_seed")) config.engram_trigram_seed = as_u64(*value, "engram_trigram_seed");
    if (const auto* value = find(object, "tie_word_embeddings")) config.tie_word_embeddings = as_bool(*value, "tie_word_embeddings");
    read_if(object, "rope_theta", config.rope_theta, as_double);
    if (const auto* value = find(object, "rms_epsilon")) config.rms_epsilon = static_cast<float>(as_double(*value, "rms_epsilon"));
    if (const auto* value = find(object, "layer_pattern")) {
        const auto* array = std::get_if<JsonValue::Array>(&value->value);
        if (array == nullptr) throw std::invalid_argument("layer_pattern must be an array");
        config.layer_pattern.clear();
        for (const auto& item : *array) config.layer_pattern.push_back(layer_type_from_string(as_string(item, "layer_pattern item")));
    }
    if (const auto* value = find(object, "historical_attention_blocks")) {
        const auto* array = std::get_if<JsonValue::Array>(&value->value);
        if (array == nullptr) throw std::invalid_argument("historical_attention_blocks must be an array");
        config.historical_attention_blocks.clear();
        for (const auto& item : *array) config.historical_attention_blocks.push_back(as_size(item, "historical_attention_blocks item"));
    }
    config.validate();
    return config;
}

} // namespace chimera::model
