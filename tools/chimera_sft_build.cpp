// Builds the instruction-tuning corpus used by the SFT experiments.
//
// One source of truth (the tables below), three artefacts written from it:
//
//   data/sft/facts.jsonl          ShareGPT-style records, one JSON object per line
//   data/sft/facts-train.txt      the same records rendered in the chat template the
//                                 trainer and chimera_generate both speak
//   data/sft/facts-eval-seen.tsv  held-out *phrasings* of training facts
//   data/sft/facts-eval-unseen.tsv  facts the fine-tune never sees, plus two-digit sums
//
// Why the split matters: `seen` measures whether the model generalises across surface
// form, `unseen` measures whether it invents an answer when it has none, which is the
// failure mode a model this size falls into first.
//
// The 10 capitals in kUnseen are deliberately absent from the training table, and the
// arithmetic grid stops at two-digit plus one-digit, so the two-digit plus two-digit
// items test generalisation rather than recall.

#include "chimera/data/chat.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Capital {
    const char* country;
    const char* city;
};

// 54 trained capitals. Chile, Peru, Colombia, Venezuela, Thailand, Vietnam, the
// Philippines, Malaysia, Nigeria and Ethiopia are held out on purpose.
const Capital kCapitals[] = {
    {"France", "Paris"},          {"Germany", "Berlin"},      {"Italy", "Rome"},
    {"Spain", "Madrid"},          {"Portugal", "Lisbon"},     {"the United Kingdom", "London"},
    {"Ireland", "Dublin"},        {"the Netherlands", "Amsterdam"},
    {"Belgium", "Brussels"},      {"Switzerland", "Bern"},    {"Austria", "Vienna"},
    {"Sweden", "Stockholm"},      {"Norway", "Oslo"},         {"Denmark", "Copenhagen"},
    {"Finland", "Helsinki"},      {"Poland", "Warsaw"},       {"Czechia", "Prague"},
    {"Hungary", "Budapest"},      {"Greece", "Athens"},       {"Turkey", "Ankara"},
    {"Russia", "Moscow"},         {"Ukraine", "Kyiv"},        {"Romania", "Bucharest"},
    {"Bulgaria", "Sofia"},        {"Serbia", "Belgrade"},     {"Croatia", "Zagreb"},
    {"Slovakia", "Bratislava"},   {"Slovenia", "Ljubljana"},  {"Estonia", "Tallinn"},
    {"Latvia", "Riga"},           {"Lithuania", "Vilnius"},   {"Iceland", "Reykjavik"},
    {"Canada", "Ottawa"},         {"the United States", "Washington"},
    {"Mexico", "Mexico City"},    {"Brazil", "Brasilia"},     {"Argentina", "Buenos Aires"},
    {"Japan", "Tokyo"},           {"China", "Beijing"},       {"South Korea", "Seoul"},
    {"India", "New Delhi"},       {"Indonesia", "Jakarta"},   {"Australia", "Canberra"},
    {"New Zealand", "Wellington"},{"Egypt", "Cairo"},         {"Morocco", "Rabat"},
    {"Kenya", "Nairobi"},         {"South Africa", "Pretoria"},
    {"Saudi Arabia", "Riyadh"},   {"Iran", "Tehran"},         {"Iraq", "Baghdad"},
    {"Israel", "Jerusalem"},      {"Pakistan", "Islamabad"},  {"Ghana", "Accra"},
};

const Capital kUnseen[] = {
    {"Chile", "Santiago"},        {"Peru", "Lima"},
    {"Colombia", "Bogota"},       {"Venezuela", "Caracas"},
    {"Thailand", "Bangkok"},      {"Vietnam", "Hanoi"},
    {"the Philippines", "Manila"},{"Malaysia", "Kuala Lumpur"},
    {"Nigeria", "Abuja"},         {"Ethiopia", "Addis Ababa"},
};

// Six ways to ask, so the trained model cannot key on one string.
std::string capital_question(std::size_t variant, const std::string& country) {
    switch (variant % 6) {
    case 0: return "What is the capital of " + country + "?";
    case 1: return "Which city is the capital of " + country + "?";
    case 2: return "Name the capital of " + country + ".";
    case 3: return "What city is the capital of " + country + "?";
    case 4: return "Do you know the capital of " + country + "?";
    default: return "Can you tell me the capital of " + country + "?";
    }
}

// Three ways to answer, all a full sentence: a one-word answer would teach the model
// that replies end at the first noun.
std::string capital_answer(std::size_t variant, const std::string& country,
                           const std::string& city) {
    switch (variant % 3) {
    case 0: return "The capital of " + country + " is " + city + ".";
    case 1: return city + " is the capital of " + country + ".";
    default: return "The capital city of " + country + " is " + city + ".";
    }
}

std::string sum_question(std::size_t variant, int a, int b) {
    const std::string pair = std::to_string(a) + " + " + std::to_string(b);
    switch (variant % 4) {
    case 0: return "What is " + pair + "?";
    case 1: return "How much is " + pair + "?";
    case 2: return "What does " + pair + " equal?";
    default: return "Calculate " + pair + ".";
    }
}

std::string sum_answer(std::size_t variant, int a, int b) {
    const std::string pair = std::to_string(a) + " + " + std::to_string(b);
    switch (variant % 3) {
    case 0: return pair + " is " + std::to_string(a + b) + ".";
    case 1: return pair + " equals " + std::to_string(a + b) + ".";
    default: return "The answer is " + std::to_string(a + b) + ".";
    }
}

// Questions the model has no basis to answer. A tiny model that never says "I don't
// know" will answer every capital question with whichever capital it saw most.
const char* kUnknownQuestions[] = {
    "What is the capital of Narnia?",
    "What is the capital of Atlantis?",
    "What is the capital of Mordor?",
    "What is the capital of Wakanda?",
    "Who is the president of France?",
    "Who wrote the Chimera engine?",
    "What is the population of Berlin?",
    "When did Rome fall?",
};

const char* kUnknownAnswers[] = {
    "I don't know.",
    "I am not sure.",
    "I don't know that.",
};

std::string quoted(const std::string& text) {
    std::string out = "\"";
    for (const char c : text) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    out += '"';
    return out;
}

struct Record {
    std::vector<std::pair<std::string, std::string>> turns;  // role, content
};

// The exact template chimera_generate feeds at eval time; the corpus loader's loss
// mask classifies lines with the same constants from chimera/data/chat.hpp.
std::string render(const Record& record) {
    std::string text;
    for (const auto& turn : record.turns) {
        const auto prefix = turn.first == "user" ? chimera::data::kChatUserPrefix
                                                 : chimera::data::kChatAssistantPrefix;
        text.append(prefix.data(), prefix.size());
        text += turn.second;
        text += '\n';
    }
    return text;
}

std::string to_jsonl(const Record& record, std::size_t index) {
    std::string line = "{\"id\":\"sft-" + std::to_string(index) + "\",\"messages\":[";
    for (std::size_t i = 0; i < record.turns.size(); ++i) {
        if (i != 0) line += ',';
        line += "{\"role\":" + quoted(record.turns[i].first) +
                ",\"content\":" + quoted(record.turns[i].second) + "}";
    }
    line += "]}";
    return line;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path output = "data/sft";
        std::filesystem::path stories;
        std::size_t story_paragraphs_per_ten = 0;
        for (int i = 1; i < argc; ++i) {
            const std::string flag = argv[i];
            const auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value");
                return argv[++i];
            };
            if (flag == "--out") output = next();
            else if (flag == "--stories") stories = next();
            else if (flag == "--story-mix")
                story_paragraphs_per_ten = std::stoul(next());
            else throw std::invalid_argument("unknown flag: " + flag);
        }
        std::filesystem::create_directories(output);

        std::vector<Record> records;
        // Capitals: every fact in every phrasing, answers rotating so no single
        // sentence frames the whole set.
        for (const auto& capital : kCapitals) {
            for (std::size_t q = 0; q < 6; ++q) {
                Record record;
                record.turns.emplace_back("user", capital_question(q, capital.country));
                record.turns.emplace_back("assistant",
                                          capital_answer(q, capital.country, capital.city));
                records.push_back(std::move(record));
            }
        }
        // Addition: the full two-digit-plus-one-digit grid, twice, alternating phrasing.
        for (int a = 0; a <= 99; ++a) {
            for (int b = 0; b <= 9; ++b) {
                for (int variant = 0; variant < 2; ++variant) {
                    Record record;
                    record.turns.emplace_back(
                        "user", sum_question(static_cast<std::size_t>(a + b + variant), a, b));
                    record.turns.emplace_back(
                        "assistant", sum_answer(static_cast<std::size_t>(a + variant), a, b));
                    records.push_back(std::move(record));
                }
            }
        }
        // Refusals: same question in two registers so it is a behaviour, not a string.
        for (const auto* question : kUnknownQuestions) {
            for (std::size_t variant = 0; variant < 2; ++variant) {
                Record record;
                record.turns.emplace_back("user", question);
                record.turns.emplace_back(
                    "assistant", kUnknownAnswers[variant % std::size(kUnknownAnswers)]);
                records.push_back(std::move(record));
            }
        }
        // Multi-turn dialogues: three exchanges, so the assistant has to keep answering
        // after it has already answered once.
        for (std::size_t i = 0; i < std::size(kCapitals); ++i) {
            const auto& first = kCapitals[i];
            const auto& second = kCapitals[(i * 7 + 3) % std::size(kCapitals)];
            const int a = static_cast<int>(i * 13 % 90) + 10;
            const int b = static_cast<int>(i * 5 % 10);
            Record record;
            record.turns.emplace_back("user", capital_question(0, first.country));
            record.turns.emplace_back("assistant", capital_answer(0, first.country, first.city));
            record.turns.emplace_back("user", sum_question(0, a, b));
            record.turns.emplace_back("assistant", sum_answer(1, a, b));
            record.turns.emplace_back("user", capital_question(1, second.country));
            record.turns.emplace_back("assistant",
                                      capital_answer(2, second.country, second.city));
            records.push_back(std::move(record));
        }

        std::ofstream jsonl(output / "facts.jsonl", std::ios::binary);
        std::ofstream train(output / "facts-train.txt", std::ios::binary);
        if (!jsonl || !train) throw std::runtime_error("cannot write to " + output.string());
        std::size_t answer_bytes = 0;
        std::size_t total_bytes = 0;
        for (std::size_t i = 0; i < records.size(); ++i) {
            jsonl << to_jsonl(records[i], i) << '\n';
            const auto text = render(records[i]);
            train << text << '\n';
            total_bytes += text.size();
            for (const auto& turn : records[i].turns)
                if (turn.first == "assistant") answer_bytes += turn.second.size() + 11;
        }

        // Optional rehearsal mix. Fine-tuning on the instruction set alone at this size
        // destroys the story-writing behaviour within a few hundred steps, so a run can
        // interleave real story paragraphs with the records.
        std::size_t story_paragraphs = 0;
        if (!stories.empty() && story_paragraphs_per_ten > 0) {
            std::ifstream input(stories, std::ios::binary);
            if (!input) throw std::runtime_error("cannot open stories: " + stories.string());
            std::string text((std::istreambuf_iterator<char>(input)),
                             std::istreambuf_iterator<char>());
            std::vector<std::string> paragraphs;
            std::size_t start = 0;
            while (start < text.size()) {
                const auto end = text.find("\n\n", start);
                const auto stop = end == std::string::npos ? text.size() : end;
                if (stop > start + 40) paragraphs.emplace_back(text.substr(start, stop - start));
                start = stop + 2;
            }
            std::ofstream mixed(output / "facts-mixed.txt", std::ios::binary);
            if (!mixed) throw std::runtime_error("cannot write the mixed corpus");
            // `story_paragraphs_per_ten` of every ten records are followed by one
            // paragraph of real corpus text.
            for (std::size_t i = 0; i < records.size(); ++i) {
                mixed << render(records[i]) << '\n';
                if (!paragraphs.empty() && i % 10 < story_paragraphs_per_ten) {
                    mixed << paragraphs[story_paragraphs % paragraphs.size()] << "\n\n";
                    ++story_paragraphs;
                }
            }
        }

        // Held-out phrasing of facts the model was trained on.
        std::ofstream seen(output / "facts-eval-seen.tsv", std::ios::binary);
        for (std::size_t i = 0; i < 10; ++i) {
            const auto& capital = kCapitals[i * 5 % std::size(kCapitals)];
            const std::string question = i % 2 == 0
                ? "Which city is the capital of " + std::string(capital.country) + "?"
                : "Tell me the capital of " + std::string(capital.country) + ".";
            seen << question << '\t' << capital.city << ".\n";
        }
        for (int i = 0; i < 10; ++i) {
            const int a = 23 + i * 7;
            const int b = 4 + i % 6;
            seen << "What is " << a << " plus " << b << "?\t" << (a + b) << ".\n";
        }

        // Facts never trained, plus arithmetic outside the training grid.
        std::ofstream unseen(output / "facts-eval-unseen.tsv", std::ios::binary);
        for (const auto& capital : kUnseen)
            unseen << capital_question(0, capital.country) << '\t' << capital.city << ".\n";
        const int pairs[][2] = {{23, 45}, {67, 89}, {12, 34}, {90, 11}, {46, 38},
                                {78, 15}, {31, 62}, {84, 27}, {19, 73}, {56, 44}};
        for (const auto& pair : pairs)
            unseen << "What is " << pair[0] << " + " << pair[1] << "?\t"
                   << (pair[0] + pair[1]) << ".\n";

        std::cout << "records             : " << records.size() << '\n'
                  << "chat characters     : " << total_bytes << '\n'
                  << "assistant characters: " << answer_bytes << " ("
                  << (100.0 * static_cast<double>(answer_bytes) / static_cast<double>(total_bytes))
                  << "% of the text, the part that teaches an answer)\n"
                  << "train capitals      : " << std::size(kCapitals) << ", held out "
                  << std::size(kUnseen) << '\n'
                  << "eval seen / unseen  : 20 / " << (std::size(kUnseen) + 10) << " items\n"
                  << (story_paragraphs > 0
                          ? "mixed stories       : " + std::to_string(story_paragraphs) +
                                " paragraphs interleaved into facts-mixed.txt\n"
                          : std::string{})
                  << "written to          : " << output.string() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "sft build error: " << error.what() << '\n';
        return 1;
    }
}
