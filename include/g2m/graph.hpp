// Minimal Synapse GraphBuilder / Recipe wrapper used for MME descriptor capture, startup anchor, and verification.
#pragma once

#include "g2m/runtime.hpp"

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace g2m {

using TensorId = uint32_t;
inline constexpr TensorId kNoTensor = ~TensorId{0};

struct TensorDesc {
    std::string name;
    DType dtype = DType::F32;
    std::vector<uint64_t> shape;
    bool persistent = false;
    uint64_t elements() const;
    uint64_t bytes() const { return elements() * dtype_bytes(dtype); }
};

struct Binding {
    std::string name;
    const DeviceBuffer* buffer = nullptr;
    uint64_t offset = 0;
};

class Recipe {
public:
    ~Recipe();
    Recipe(const Recipe&) = delete;
    Recipe& operator=(const Recipe&) = delete;
    void enqueue(const Stream& stream, std::span<const Binding> bindings);
    std::span<const TensorDesc> tensors() const;
    const std::string& name() const;
    uint64_t workspace_bytes() const;
    bool from_cache() const;
    double compile_ms() const;
private:
    struct Impl;
    explicit Recipe(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
    friend class GraphBuilder;
};

class GraphBuilder {
public:
    explicit GraphBuilder(const Device& device);
    ~GraphBuilder();
    GraphBuilder(const GraphBuilder&) = delete;
    GraphBuilder& operator=(const GraphBuilder&) = delete;

    TensorId tensor(TensorDesc desc);
    TensorId input(std::string name, DType dtype, std::vector<uint64_t> shape) {
        return tensor({std::move(name), dtype, std::move(shape), true});
    }
    TensorId temp(std::string name, DType dtype, std::vector<uint64_t> shape) {
        return tensor({std::move(name), dtype, std::move(shape), false});
    }
    const TensorDesc& desc(TensorId id) const;
    void fp8_bias(TensorId id, uint32_t exponent_bias, double scale = 1.0);
    void op(const char* guid, std::span<const TensorId> inputs, std::span<const TensorId> outputs,
            const void* parameters = nullptr, uint32_t bytes = 0);
    void op(const char* guid, std::initializer_list<TensorId> inputs, std::initializer_list<TensorId> outputs,
            const void* parameters = nullptr, uint32_t bytes = 0) {
        op(guid, std::span(inputs.begin(), inputs.size()), std::span(outputs.begin(), outputs.size()),
           parameters, bytes);
    }
    void gemm(TensorId a, TensorId b, TensorId output, bool transpose_a = false, bool transpose_b = false);
    void batch_gemm(TensorId a, TensorId b, TensorId output, bool transpose_a = false, bool transpose_b = false);
    void reshape(TensorId input, TensorId output);
    std::unique_ptr<Recipe> compile(const std::string& name);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

void set_recipe_cache_dir(std::string directory);
const std::string& recipe_cache_dir();

// Run a minimal Synapse MME+TPC anchor recipe once before DirectRuntime executes MME/TPC plans.
void run_direct_anchor(const Device& dev, const Stream& st);

}  // namespace g2m
