#include "model.h"
#include "mapping.h"
#include "text.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ggml-cpp.h>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace nuiro {
namespace {
struct Affine {
    ggml_tensor *weight;
    ggml_tensor *bias;
    ggml_tensor *linear(ggml_context *g, ggml_tensor *x) const {
        return ggml_add(g, ggml_mul_mat(g, weight, x), bias);
    }
    ggml_tensor *norm(ggml_context *g, ggml_tensor *x, float epsilon) const {
        return ggml_add(g, ggml_mul(g, ggml_norm(g, x, epsilon), weight), bias);
    }
};

struct Block {
    Affine attnNorm, qkv, attnOut, ffnNorm, up, down;
    ggml_tensor *keys = nullptr;
    ggml_tensor *values = nullptr;
};

struct State {
    int parent;
    int token;
    int position;
    std::vector<float> scores;
    std::vector<float> hidden;
};

ggml_backend_ptr createCpu(int threads) {
    static std::once_flag loaded;
    std::call_once(loaded, [] {
        if (!ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
#ifdef NUIRO_BACKEND_DIR
            ggml_backend_load_all_from_path(NUIRO_BACKEND_DIR);
#else
            ggml_backend_load_all();
#endif
        }
    });
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!cpu) throw std::runtime_error("ggml CPU backend unavailable");
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu.get()));
    auto setThreads = reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
    if (setThreads) setThreads(cpu.get(), std::clamp(threads, 1, 16));
    return cpu;
}

// Discovery and inference use the same validation. Mapping a weight file
// reads its header and tensor metadata without allocating a KV cache.
struct Weights {
    Mapping file;
    ggml_context_ptr weights;
    ggml_backend_buffer_ptr mapped;
    struct Hash {
        using is_transparent = void;
        size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
    };
    std::unordered_map<std::string, int, Hash, std::equal_to<>> ids;
    ggml_tensor *embedding, *positions, *projection;
    Affine output;
    std::vector<Block> blocks;
    int bos, unknown;
    int width, heads, headSize, vocabulary;
    float epsilon;
    size_t capacity, history;

    explicit Weights(const ModelFile &info) : file(info.path) {
        auto invalid = [&] {
            throw std::runtime_error("Invalid or unsupported GPT-2 GGUF: " + info.path.string());
        };
        if (file.size() < 24 || std::memcmp(file.data(), GGUF_MAGIC, 4)) invalid();
        ggml_context *meta = nullptr;
        gguf_context_ptr gguf(gguf_init_from_buffer(file.data(), file.size(), {true, &meta}));
        weights.reset(meta);
        if (!gguf || !meta) invalid();
        auto key = [&](const char *name, gguf_type type) {
            auto k = gguf_find_key(gguf.get(), name);
            if (k < 0 || gguf_get_kv_type(gguf.get(), k) != type) invalid();
            return k;
        };
        auto number = [&](const char *name) {
            return gguf_get_val_u32(gguf.get(), key(name, GGUF_TYPE_UINT32));
        };
        auto dimension = [&](const char *name, unsigned limit) {
            auto value = number(name);
            if (!value || value > limit) invalid();
            return int(value);
        };
        auto *arch = gguf_get_val_str(gguf.get(), key("general.architecture", GGUF_TYPE_STRING));
        if (std::string_view(arch) != "gpt2") invalid();
        const int layers = dimension("gpt2.block_count", 128);
        const int positionsCount = dimension("gpt2.context_length", 1u << 20);
        width = dimension("gpt2.embedding_length", 8192);
        const int hidden = dimension("gpt2.feed_forward_length", 65536);
        heads = dimension("gpt2.attention.head_count", width);
        headSize = width / heads;
        if (width % heads || headSize % 8 || headSize > 256) invalid();
        epsilon = gguf_get_val_f32(gguf.get(), key("gpt2.attention.layer_norm_epsilon", GGUF_TYPE_FLOAT32));
        if (!std::isfinite(epsilon) || epsilon <= 0) invalid();
        auto tokens = key("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY);
        auto count = gguf_get_arr_n(gguf.get(), tokens);
        if (!count || count > INT32_MAX || gguf_get_arr_type(gguf.get(), tokens) != GGUF_TYPE_STRING)
            invalid();
        vocabulary = static_cast<int>(count);
        ids.reserve(count);
        for (int i = 0; i < vocabulary; ++i) {
            ids.emplace(gguf_get_arr_str(gguf.get(), tokens, i), i);
        }
        auto tokenId = [&](const char *name, const char *symbol) {
            if (gguf_find_key(gguf.get(), name) >= 0) {
                auto id = number(name);
                if (id >= count) invalid();
                return int(id);
            }
            auto it = ids.find(symbol);
            if (it == ids.end()) invalid();
            return it->second;
        };
        bos = tokenId("tokenizer.ggml.bos_token_id", "[CLS]");
        unknown = tokenId("tokenizer.ggml.unknown_token_id", "[UNK]");
        // Bound the prefix cache independently of a file's training window.
        capacity = std::min(positionsCount, 1024);
        if (capacity <= 1) invalid();
        history = std::min(info.contextLength, (capacity - 1) / 2);
        mapped.reset(ggml_backend_cpu_buffer_from_ptr(file.data(), file.size()));
        if (!mapped) invalid();
        auto tensor = [&](const std::string &name, int cols, int rows, ggml_type type) {
            auto *t = ggml_get_tensor(meta, name.c_str());
            auto index = gguf_find_tensor(gguf.get(), name.c_str());
            if (!t || index < 0 || t->type != type || t->ne[0] != cols || t->ne[1] != rows || t->ne[2] != 1 ||
                t->ne[3] != 1)
                invalid();
            const size_t start = gguf_get_data_offset(gguf.get());
            const size_t offset = gguf_get_tensor_offset(gguf.get(), index);
            if (start > file.size() || offset > file.size() - start ||
                ggml_nbytes(t) > file.size() - start - offset ||
                ggml_backend_tensor_alloc(mapped.get(), t, file.data() + start + offset) !=
                    GGML_STATUS_SUCCESS) {
                invalid();
            }
            return t;
        };
        auto matrix = [&](const std::string &name, int cols, int rows) {
            auto *weight = ggml_get_tensor(meta, name.c_str());
            if (!weight || (weight->type != GGML_TYPE_F32 && weight->type != GGML_TYPE_F16 &&
                            weight->type != GGML_TYPE_Q8_0))
                invalid();
            return tensor(name, cols, rows, weight->type);
        };
        auto affine = [&](const std::string &name, int in = 0, int out = 1) -> Affine {
            if (!in) in = width;
            return {out == 1 ? tensor(name + ".weight", in, out, GGML_TYPE_F32)
                             : matrix(name + ".weight", in, out),
                    tensor(name + ".bias", out == 1 ? in : out, 1, GGML_TYPE_F32)};
        };
        embedding = matrix("token_embd.weight", width, vocabulary);
        projection =
            ggml_get_tensor(meta, "output.weight") ? matrix("output.weight", width, vocabulary) : embedding;
        positions = tensor("position_embd.weight", width, positionsCount, GGML_TYPE_F32);
        output = affine("output_norm");
        for (int i = 0; i < layers; ++i) {
            auto prefix = "blk." + std::to_string(i) + ".";
            blocks.push_back({affine(prefix + "attn_norm"), affine(prefix + "attn_qkv", width, 3 * width),
                              affine(prefix + "attn_output", width, width), affine(prefix + "ffn_norm"),
                              affine(prefix + "ffn_up", width, hidden),
                              affine(prefix + "ffn_down", hidden, width)});
        }
    }
};
} // namespace

bool Model::supports(const ModelFile &file) {
    try {
        Weights checked(file);
        return true;
    } catch (const std::runtime_error &) {
        return false;
    }
}

struct Model::Impl : Weights {
    ggml_backend_ptr cpu;
    ggml_context_ptr cache;
    ggml_backend_buffer_ptr kv;
    ggml_gallocr_ptr allocator;
    size_t graphSize;
    std::vector<std::byte> scratch;
    std::vector<State> states;
    std::unordered_map<uint64_t, int> transitions;
    size_t computed = 0, total = 0;
    std::string previousContext;

    Impl(const ModelFile &info, int threads) : Weights(info), cpu(createCpu(threads)) {
        auto layers = blocks.size();
        cache.reset(ggml_init({(layers * 2 + 1) * ggml_tensor_overhead(), nullptr, true}));
        if (!cache) throw std::bad_alloc();
        for (auto &block : blocks) {
            block.keys = ggml_new_tensor_2d(cache.get(), GGML_TYPE_F16, width, capacity);
            block.values = ggml_new_tensor_2d(cache.get(), GGML_TYPE_F16, width, capacity);
        }
        kv.reset(ggml_backend_alloc_ctx_tensors(cache.get(), cpu.get()));
        allocator.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu.get())));
        if (!kv || !allocator) throw std::bad_alloc();
        graphSize = std::max<size_t>(2048, 128 + layers * 64);
        scratch.resize(ggml_graph_overhead_custom(graphSize, false) + graphSize * ggml_tensor_overhead());
        states.reserve(capacity);
    }

    void normalize(State &state, const float *values) const {
        auto &scores = state.scores;
        scores.assign(values, values + vocabulary);
        float peak = *std::ranges::max_element(scores);
        float sum = 0;
        for (float f : scores)
            sum += std::exp(f - peak);
        float normalizer = peak + std::log(sum);
        if (!std::isfinite(normalizer)) throw std::runtime_error("Invalid language model logits");
        for (auto &f : scores)
            f -= normalizer;
    }

    // A cursor move can make an internal context token the new root. Its
    // hidden vector is enough to recover the distribution without replay.
    void project(State &state) {
        if (state.hidden.empty()) throw std::logic_error("Uncomputed prefix");
        ggml_context_ptr ctx(ggml_init({scratch.size(), scratch.data(), true}));
        auto *g = ctx.get();
        auto *graph = ggml_new_graph(g);
        auto *x = ggml_new_tensor_1d(g, GGML_TYPE_F32, width);
        ggml_set_input(x);
        auto *logits = ggml_mul_mat(g, projection, x);
        ggml_set_output(logits);
        ggml_build_forward_expand(graph, logits);
        if (!ggml_gallocr_alloc_graph(allocator.get(), graph)) throw std::bad_alloc();
        std::ranges::copy(state.hidden, static_cast<float *>(x->data));
        if (ggml_backend_graph_compute(cpu.get(), graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("GGUF output projection failed");
        normalize(state, static_cast<const float *>(logits->data));
        state.hidden.clear();
    }

    void forward(bool prefill = false) {
        const auto n = states.size() - computed;
        if (!n) return;
        ggml_context_ptr ctx(ggml_init({scratch.size(), scratch.data(), true}));
        auto *g = ctx.get();
        auto *graph = ggml_new_graph_custom(g, graphSize, false);
        auto *tokens = ggml_new_tensor_1d(g, GGML_TYPE_I32, n);
        auto *position = ggml_new_tensor_1d(g, GGML_TYPE_I32, n);
        auto *mask = ggml_new_tensor_2d(g, GGML_TYPE_F16, states.size(), n);
        for (auto input : {tokens, position, mask})
            ggml_set_input(input);

        auto *x = ggml_add(g, ggml_get_rows(g, embedding, tokens), ggml_get_rows(g, positions, position));
        for (const auto &block : blocks) {
            auto *qkv = block.qkv.linear(g, block.attnNorm.norm(g, x, epsilon));
            auto *q = ggml_view_3d(g, qkv, headSize, heads, n, headSize * sizeof(float), qkv->nb[1], 0);
            auto store = [&](ggml_tensor *table, int part) {
                auto *src = ggml_view_2d(g, qkv, width, n, qkv->nb[1], part * width * sizeof(float));
                auto *dst = ggml_view_2d(g, table, width, n, table->nb[1], computed * table->nb[1]);
                ggml_build_forward_expand(graph, ggml_cpy(g, src, dst));
                return ggml_view_3d(g, table, headSize, states.size(), heads, table->nb[1],
                                    headSize * table->nb[0], 0);
            };
            auto *k = store(block.keys, 1);
            auto *v = store(block.values, 2);
            auto *attention = ggml_flash_attn_ext(g, ggml_permute(g, q, 0, 2, 1, 3), k, v, mask,
                                                  1.f / std::sqrt(float(headSize)), 0, 0);
            x = ggml_add(g, x, block.attnOut.linear(g, ggml_reshape_2d(g, attention, width, n)));
            auto *ff = block.up.linear(g, block.ffnNorm.norm(g, x, epsilon));
            x = ggml_add(g, x, block.down.linear(g, ggml_gelu(g, ff)));
        }
        // During prefill only the last row participates in the search.
        // The vocabulary projection is much larger than the hidden vectors.
        auto *encoded = output.norm(g, x, epsilon);
        auto skip = prefill ? n - 1 : 0;
        x = encoded;
        if (skip) {
            ggml_set_output(encoded);
            x = ggml_view_2d(g, encoded, width, 1, encoded->nb[1], skip * encoded->nb[1]);
        }
        auto *logits = ggml_mul_mat(g, projection, x);
        ggml_set_output(logits);
        ggml_build_forward_expand(graph, logits);
        if (!ggml_gallocr_alloc_graph(allocator.get(), graph)) throw std::bad_alloc();

        // Only ancestors are visible. An ordinary triangular causal mask would
        // leak one candidate's characters into every later beam in the batch.
        auto *matrix = static_cast<ggml_fp16_t *>(mask->data);
        std::fill_n(matrix, states.size() * n, ggml_fp32_to_fp16(-INFINITY));
        for (size_t row = 0; row < n; ++row) {
            auto index = computed + row;
            static_cast<int32_t *>(tokens->data)[row] = states[index].token;
            static_cast<int32_t *>(position->data)[row] = states[index].position;
            for (int p = index; p >= 0; p = states[p].parent) {
                matrix[row * states.size() + p] = 0;
            }
        }
        if (ggml_backend_graph_compute(cpu.get(), graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("GGUF inference failed");
        }
        for (size_t row = 0; row < skip; ++row) {
            auto *values = static_cast<const float *>(encoded->data) + row * width;
            states[computed + row].hidden.assign(values, values + width);
        }
        for (size_t row = skip; row < n; ++row) {
            auto *values = static_cast<const float *>(logits->data) + (row - skip) * vocabulary;
            normalize(states[computed + row], values);
        }
        computed = states.size();
        total += n;
    }
};

Model::Model(const std::string &path, int threads) : Model(describe(path), threads) {}
Model::Model(const ModelFile &file, int threads) : impl_(std::make_unique<Impl>(file, threads)) {}
size_t Model::vocabularySize() const { return impl_->vocabulary; }
size_t Model::contextLength() const { return impl_->history; }
size_t Model::searchCapacity() const { return impl_->capacity - impl_->history - 1; }
Model::~Model() = default;
int Model::layers() const { return impl_->blocks.size(); }
size_t Model::evaluated() const { return impl_->total; }

void Model::clear() {
    impl_->states.clear();
    impl_->transitions.clear();
    impl_->computed = 0;
    impl_->previousContext.clear();
}

int Model::begin(std::string_view context, size_t reserve) {
    context = tail(context, contextLength());
    if ((!context.starts_with(impl_->previousContext) && !impl_->previousContext.starts_with(context)) ||
        impl_->states.size() + reserve > searchCapacity())
        clear();
    impl_->previousContext = context;
    int state = append(-1, impl_->bos);
    while (!context.empty()) {
        state = append(state, token(popChar(context)));
    }
    impl_->forward(true);
    return state;
}

int Model::token(std::string_view character) const {
    auto it = impl_->ids.find(character);
    return it == impl_->ids.end() ? -1 : it->second;
}

int Model::append(int state, int token) {
    if (token < 0) token = impl_->unknown;
    auto key = (uint64_t(state + 1) << 32) | uint32_t(token);
    auto &index = impl_->transitions;
    if (auto it = index.find(key); it != index.end()) return it->second;
    auto &states = impl_->states;
    if (states.size() == impl_->capacity || token >= impl_->vocabulary)
        throw std::length_error("Language model state limit");
    int next = states.size();
    states.push_back({state, token, state < 0 ? 0 : states.at(state).position + 1, {}, {}});
    index.emplace(key, next);
    return next;
}

void Model::evaluate() { impl_->forward(); }

float Model::logProbability(int state, int token) const {
    if (token < 0) return -INFINITY;
    auto &prefix = impl_->states.at(state);
    if (prefix.scores.empty()) impl_->project(prefix);
    return prefix.scores.at(token);
}
} // namespace nuiro
