#include "catalog.h"
#include "composition.h"
#include "history.h"
#include "lexicon.h"
#include "model.h"
#include "worker.h"

#include <algorithm>
#include <cmath>
#include <fcitx-utils/event.h>
#include <filesystem>
#include <fstream>
#include <ggml-cpp.h>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <sys/stat.h>

using namespace nuiro;

namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

void testSpelling(const std::string &base, const std::string &extra) {
    auto lookup = [](const Lexicon &dict, const Spelling &spelling, bool domain = false) {
        std::vector<Match> result;
        dict.lookup(spelling, 0, domain, [&](std::span<const Segment> path, const Match &m) {
            check(path.size() == charCount(m.text), "dictionary alignment");
            result.push_back(m);
        });
        return result;
    };
    Lexicon dictionary(base, extra, {});
    auto exact = dictionary.split("nihao");
    check(exact.best.size() == 2, "full spelling");
    check(exact.best[0].end == 2, "boundary");
    auto result = lookup(dictionary, exact);
    check(result.size() == 4 && result[0].text == "你" && result[0].frequency == 1000,
          "order and duplicate");
    check(result.back().text == "你好", "base lookup");
    for (auto code : {"nihao", "ni'hao", "ni'hao'", "nh", "nhao", "nih", "niha"}) {
        auto graph = dictionary.split(code);
        check(!graph.empty(), code);
        auto words = lookup(dictionary, graph, true);
        check(std::ranges::any_of(words, [](auto w) { return w.domain && w.text == "泥豪"; }),
              code);
    }
    auto ambiguous = dictionary.split("xian", 1);
    check(ambiguous.best.size() == 1, "prefer whole syllable");
    auto words = lookup(dictionary, ambiguous);
    check(std::ranges::count(words, "西安", &Match::text) == 1 &&
              std::ranges::count(words, "先", &Match::text) == 1,
          "alternative segmentation");
    std::string repeated;
    while (repeated.size() + 4 <= maxInput)
        repeated += "xian";
    auto chain = dictionary.split(repeated, 1);
    for (size_t i = 0; i < repeated.size(); i += 4)
        check(chain.arcs[i].size() == 2, "retain independent ambiguities");
    check(dictionary.split("xi'an", 1).arcs.front().size() == 1 &&
              dictionary.split("xi'an").best.size() == 2,
          "explicit boundary");
    check(dictionary.split("ni'hao").best[0].end == 3, "separator consumption");
    check(dictionary.split("").empty() && dictionary.split("q!a").empty(), "invalid spelling");
    check(dictionary.split(std::string(maxInput + 1, 'n')).empty(), "input limit");
    check(!dictionary.split("lue").empty() && !dictionary.split("zhognguo").empty(), "aliases");
    check(std::ranges::count(lookup(dictionary, dictionary.split("zohngguo")), "中国",
                             &Match::text) == 1,
          "adjacent transposition");
    auto rare = lookup(dictionary, dictionary.split("ji"));
    check(rare.front().text == "𠮷", "supplementary character");

    SpellingOptions options;
    options.retroflex = true;
    options.nl = true;
    options.abbreviate = options.completion = options.typo = false;
    Lexicon fuzzy(base, "", options);
    check(!fuzzy.split("zongguo").empty() && !fuzzy.split("lihao").empty(), "fuzzy pinyin");
    check(fuzzy.split("nh").empty() && fuzzy.split("zhognguo").empty(), "strict spelling");

    for (auto layout : {Layout::Ziranma, Layout::Xiaohe}) {
        Lexicon shuangpin(base, "", {.layout = layout});
        for (auto code : {layout == Layout::Xiaohe ? "nihc" : "nihk", "vsgo", "xian", "xi'an"}) {
            auto graph = shuangpin.split(code);
            check(graph.best.size() == 2 && graph.arcs.front().size() == 1, "fixed pairs");
            auto matches = lookup(shuangpin, graph);
            check(charCount(matches.back().text) == 2, "shuangpin dictionary");
        }
        auto partial = shuangpin.split("nih");
        check(!partial.empty() && partial.best.back().partial, "shuangpin partial");
        check(shuangpin.split("aj").empty(), "an only takes the direct zero-initial code");
        auto zero = shuangpin.split("aa");
        check(zero.best.size() == 1, "zero initial");
    }
}

void testEditing() {
    Composition c;
    c.raw = "nihaoma";
    c.cursor = c.raw.size();
    c.boundaries = {2, 5, 7};
    check(c.preedit() == std::pair<std::string, size_t>{"ni hao ma", 9}, "pinyin preedit");
    c.moveDisplayCursor(3);
    check(c.cursor == 2 && c.query() == "ni", "preedit click");
    check(c.previous() == 0 && c.next() == 5, "syllable cursor");
    c.select({"你", 2}, true);
    c.boundaries = {3, 5};
    check(c.preedit() == std::pair<std::string, size_t>{"你hao ma", 9}, "converted prefix");
    c.select({"好", 3}, false);
    check(c.prefix() == "你好" && c.code() == "nihaoma", "selection stack");
    c.undo();
    check(c.raw == "haoma" && c.cursor == 5, "undo selection");
    c.moveDisplayCursor(0);
    check(c.raw == "nihaoma" && c.cursor == 0, "click on converted prefix");
    check(charCount("你𠮷a") == 3 && tail("你𠮷a", 2) == "𠮷a", "UTF-8 offsets");
}

// A tiny tied Llama with four query heads and two KV heads. Nonzero
// weights exercise rotation, grouped attention and both SwiGLU projections.
void makeModel(const std::filesystem::path &file, unsigned kvHeads = 2, float base = 5000.f) {
    gguf_context_ptr model(gguf_init_empty());
    ggml_context_ptr tensors(ggml_init({1 << 20, nullptr, false}));
    constexpr int width = 128;
    const char *tokens[] = {"我", "你", "好", "[UNK]", "[CLS]", "[SEP]", "[PAD]"};
    auto *meta = model.get();
    gguf_set_val_str(meta, "general.architecture", "llama");
    gguf_set_val_u32(meta, "llama.block_count", 1);
    gguf_set_val_u32(meta, "llama.context_length", 64);
    gguf_set_val_u32(meta, "llama.embedding_length", width);
    gguf_set_val_u32(meta, "llama.feed_forward_length", width * 2);
    gguf_set_val_u32(meta, "llama.attention.head_count", 4);
    gguf_set_val_u32(meta, "llama.attention.head_count_kv", kvHeads);
    gguf_set_val_f32(meta, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(meta, "llama.rope.dimension_count", 32);
    gguf_set_val_f32(meta, "llama.rope.freq_base", base);
    gguf_set_val_str(meta, "tokenizer.ggml.model", "bert");
    gguf_set_arr_str(meta, "tokenizer.ggml.tokens", tokens, std::size(tokens));
    gguf_set_val_u32(meta, "tokenizer.ggml.unknown_token_id", 3);
    gguf_set_val_u32(meta, "tokenizer.ggml.bos_token_id", 4);
    gguf_set_val_u32(meta, "tokenizer.ggml.eos_token_id", 5);
    gguf_set_val_u32(meta, "tokenizer.ggml.padding_token_id", 6);
    uint32_t seed = 73;
    auto tensor = [&](const char *name, int in, int out = 1) {
        auto *value = ggml_new_tensor_2d(tensors.get(), GGML_TYPE_F32, in, out);
        ggml_set_name(value, name);
        for (int i = 0; i < in * out; ++i) {
            seed = seed * 1664525 + 1013904223;
            static_cast<float *>(value->data)[i] = (int((seed >> 24) % 17) - 8) / 64.f + (out == 1);
        }
        gguf_add_tensor(meta, value);
    };
    tensor("token_embd.weight", width, std::size(tokens));
    tensor("output_norm.weight", width);
    tensor("blk.0.attn_norm.weight", width);
    tensor("blk.0.attn_q.weight", width, width);
    tensor("blk.0.attn_k.weight", width, width / 2);
    tensor("blk.0.attn_v.weight", width, width / 2);
    tensor("blk.0.attn_output.weight", width, width);
    tensor("blk.0.ffn_norm.weight", width);
    tensor("blk.0.ffn_gate.weight", width, width * 2);
    tensor("blk.0.ffn_up.weight", width, width * 2);
    tensor("blk.0.ffn_down.weight", width * 2, width);
    check(gguf_write_to_file(meta, file.c_str(), false), "create test model");
}

void testInference(Model &model) {
    check(model.vocabularySize() == 7 && model.layers() == 1 && model.contextLength() == 23,
          "dimensions from metadata");
    auto me = model.token("我"), you = model.token("你"), good = model.token("好");
    check(me == 0 && you == 1 && good == 2 && model.token("𠮷") == -1, "character lookup");
    // Reference log probabilities from a dense, double-precision forward pass.
    // Allow for the half-precision KV cache and attention kernel.
    auto expect = [&](int state, int token, float score) {
        check(std::abs(model.logProbability(state, token) - score) < 0.003f,
              "Llama log probability");
    };
    int root = model.begin("我", 8);
    expect(root, you, -2.033013f);
    int a = model.append(root, you), b = model.append(root, good);
    model.evaluate();
    expect(a, good, -2.133397f);
    expect(b, you, -2.632643f);
    int c = model.append(b, you), d = model.append(a, good);
    model.evaluate();
    expect(c, you, -0.868094f);
    expect(d, good, -1.296387f);
    check(model.evaluated() == 6 && model.begin("我你好", 1) == d, "reuse selected branch");
    expect(model.begin("", 1), me, -1.221198f);
    check(model.evaluated() == 6, "project previously hidden prefix");
    int unknown = model.append(root, model.token("𠮷"));
    check(unknown == model.append(root, model.token("[UNK]")), "unknown character fallback");
    model.evaluate();
    expect(unknown, me, -2.441758f);
    model.clear();
    expect(model.begin("我你好", 1), good, -1.296387f);
}

void testDiscovery(const std::filesystem::path &dir, const std::string &base) {
    std::array dirs{dir / "home", dir / "system"};
    auto home = dirs[0] / "nuiro/models";
    auto system = dirs[1] / "nuiro/models";
    std::filesystem::create_directories(home);
    std::filesystem::create_directories(system);
    makeModel(home / "local.gguf");
    makeModel(home / "invalid-group.gguf", 3);
    makeModel(home / "wrong-kv-shape.gguf", 1);
    makeModel(home / "invalid-rope.gguf", 2, 0);
    std::ofstream(home / "local.conf") << "Name=Local model\nContextLength=23\n";
    std::ofstream(home / "not-a-model.gguf") << "invalid";
    std::ofstream(home / "custom.gguf") << "GGUF";
    auto copy = [&](const std::filesystem::path &path) {
        std::filesystem::copy_file(home / "local.gguf", path,
                                   std::filesystem::copy_options::overwrite_existing);
    };
    copy(system / "local.gguf");
    copy(system / "custom.gguf");
    copy(system / "custom.txt");
    copy(home / "truncated.gguf");
    std::filesystem::resize_file(home / "truncated.gguf", 4096);
    auto found = discover(dirs);
    check(found.size() == 2 && found[0].path == home / "local.gguf", "directory order");
    check(found[0].name == "Local model" && found[0].contextLength == 23, "sidecar");
    check(found[1].name == "custom" && found[1].id == "custom", "metadata fallback");
    check(found[1].path == system / "custom.gguf", "unusable files cannot shadow valid weights");
    Model model(found[0], 1);
    testInference(model);
    Lexicon dictionary(base, "", {});
    Decoder decoder(dictionary, model);
    auto sentence = decoder.decode("ni'hao", "我");
    check(sentence.boundaries == std::vector<size_t>{3, 6} && !sentence.candidates.empty() &&
              sentence.candidates.front().text == "你好" &&
              sentence.candidates.front().consumed == 6,
          "full spelling through the model and dictionary");
    auto evaluated = model.evaluated();
    auto repeated = decoder.decode("nihao", "我");
    check(!repeated.candidates.empty() && repeated.candidates.front().text == "你好" &&
              model.evaluated() == evaluated,
          "reuse the same character prefix across spelling edits");

    // On "w" the single-character cutoff leaves 我 only in 我和 and 和我.
    // Include a neighboring 你 so only the beam can produce the full sentence.
    auto has = [](const Result &result, std::string_view text) {
        return std::ranges::count(result.candidates, text, &Candidate::text) != 0;
    };
    auto first = decoder.decode("whni", "");
    check(has(first, "我和你") && !has(first, "我好你"), "cannot abandon a word after its start");
    auto last = decoder.decode("nihw", "");
    check(has(last, "你和我") && !has(last, "你好我"), "cannot detach a word's last character");
    check(has(decoder.decode("nihwo", ""), "你好我"), "full spelling permits a rare single");
    std::filesystem::remove_all(dir);
}

void testHistory(const std::filesystem::path &path) {
    std::filesystem::remove(path);
    {
        History history(path);
        history.remember("ni", "泥", true);
        history.remember("ni", "你");
        history.remember("nihao", "泥号");
        history.remember("invalid", "secret");
        history.remember("abc", "坏\t词");
        check(history.save(), "save");
    }
    struct stat st{};
    check(stat(path.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600, "history permissions");
    History history(path);
    check(history.contains("ni", "泥") && !history.contains("ni", "你"), "pin");
    check(!history.contains("invalid", "secret") && !history.contains("abc", "坏\t词"),
          "reject malformed");
    std::vector<Candidate> list{{"你好", 5}, {"你", 2}, {"泥", 2}};
    history.promote("nihao", list);
    check(list.size() == 4 && list[0].text == "泥号" && list[1].text == "泥", "learn and rank");
    history.forget("ni", "泥");
    check(history.save() && !History(path).contains("ni", "泥"), "forget");
    std::filesystem::remove(path);
}

void testWorker() {
    fcitx::EventLoop loop;
    Worker worker(loop);
    std::promise<void> started, release;
    auto first = worker.submit(
        [&] {
            started.set_value();
            release.get_future().wait();
            return Result{};
        },
        {});
    started.get_future().wait();
    auto compute = [] { return Result{{{"新", 1}}, {1}}; };
    auto skipped = worker.submit(compute, {});
    auto last = worker.submit(compute, {});
    release.set_value();
    first.get();
    check(skipped.get().candidates.empty() && last.get().candidates.size() == 1,
          "latest task wins");
}
} // namespace

int main(int argc, char **argv) try {
    check(argc == 4, "test arguments");
    testSpelling(argv[1], argv[2]);
    testEditing();
    testWorker();
    testDiscovery(std::string(argv[3]) + ".models", argv[1]);
    testHistory(argv[3]);
    std::ofstream(argv[3]) << "not a dictionary";
    try {
        Lexicon bad(argv[3], "", {});
        return 1;
    } catch (const std::runtime_error &) {
        std::filesystem::remove(argv[3]);
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
