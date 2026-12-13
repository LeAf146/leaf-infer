#include "quant_weights_cuda.h"

#include <array>
#include <type_traits>
#include <limits>
#include <stdexcept>
#include <string>

namespace leaf {
namespace {
void check(cudaError_t status, const char* op) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
}

struct Metadata {
    std::array<std::int64_t, 2> shape, scale_shape;
    Tensor scales{};
    QuantMeta quant{};
};

struct Upload {
    std::span<const std::byte> bytes;
    void** destination;
    std::size_t offset;
};
} // namespace

struct CudaQuantWeights::Impl {
    int device;
    Format format = Format::W8;
    void* storage = nullptr;
    std::size_t bytes = 0;
    DeviceQuantModel model;
    std::vector<Metadata> descriptors;

    template<class Model>
    Impl(const Model& host, int ordinal, cudaStream_t stream) : device(ordinal) {
        constexpr bool w4 = std::is_same_v<Model, W4ModelWeights>;
        if constexpr (w4) format = host.ls3 ? Format::W4LS3 : Format::W4;
        constexpr auto group = w4 ? quant::w4_group_size : quant::group_size;
        int current = -1;
        check(cudaGetDevice(&current), "query quantized weight device");
        if (current != device || host.layers.empty()) throw WeightError("invalid upload device or depth");
        const Device gpu{Backend::CUDA, device};
        // Size both vectors before taking any references into them.
        model.layers.resize(host.layers.size());
        descriptors.resize(checked_multiply(host.layers.size(), 7));
        std::vector<Upload> uploads;
        const auto add = [&](const safetensors::TensorView& t, void*& ptr, std::size_t alignment) {
            const auto size = tensor_byte_size(t.dtype, t.shape);
            if (!size || size != t.bytes.size()) throw WeightError("invalid quantized upload size");
            const auto pad = (alignment - bytes % alignment) % alignment;
            const auto remaining = std::numeric_limits<std::size_t>::max() - bytes;
            if (pad > remaining || size > remaining - pad) throw std::overflow_error("quantized allocation overflow");
            uploads.push_back({t.bytes, &ptr, bytes + pad});
            bytes += pad + size;
        };
        const auto floating = [&](const safetensors::TensorView& t, DeviceWeight& dst) {
            if (t.dtype != DType::BF16) throw WeightError("expected BF16 embedding and norm weights");
            dst.shape = t.shape;
            dst.dtype = t.dtype;
            add(t, dst.data, 2);
        };
        floating(host.embedding, model.embedding);
        floating(host.final_norm, model.final_norm);
        std::size_t index = 0;
        for (std::size_t i = 0; i < host.layers.size(); ++i) {
            const auto& src = host.layers[i];
            auto& dst = model.layers[i];
            floating(src.input_norm, dst.input_norm);
            floating(src.q_norm, dst.q_norm);
            floating(src.k_norm, dst.k_norm);
            floating(src.post_attention_norm, dst.post_attention_norm);
            const std::array matrices{src.q_proj, src.k_proj, src.v_proj, src.o_proj,
                                      src.gate_proj, src.up_proj, src.down_proj};
            const std::array targets{&dst.q_proj, &dst.k_proj, &dst.v_proj, &dst.o_proj,
                                     &dst.gate_proj, &dst.up_proj, &dst.down_proj};
            // Keep the code rows contiguous across projections. The scales
            // form a second run, in exactly the same order as the codes.
            for (std::size_t j = 0; j < matrices.size(); ++j) {
                const auto m = matrices[j];
                quant::validate(m);
                auto& d = descriptors[index + j];
                // The device descriptor has logical K, but add() copies only packed bytes.
                if constexpr (w4) d.shape = {m.codes.shape[0], m.columns};
                else d.shape = {m.codes.shape[0], m.codes.shape[1]};
                d.scale_shape = {m.scales.shape[0], m.scales.shape[1]};
                d.scales = {nullptr, DType::F32, d.scale_shape, gpu};
                d.quant = {m.codes.dtype, DType::BF16, static_cast<std::int32_t>(group), &d.scales};
                *targets[j] = {nullptr, DType::BF16, d.shape, gpu, &d.quant};
                add(m.codes, targets[j]->data, j == 0 ? 4 : 1);
            }
            for (const auto& m : matrices) add(m.scales, descriptors[index++].scales.data, alignof(float));
        }
        check(cudaMalloc(&storage, bytes), "allocate quantized weights");
        try {
            for (const auto& u : uploads) {
                auto* address = static_cast<std::byte*>(storage) + u.offset;
                check(cudaMemcpyAsync(address, u.bytes.data(), u.bytes.size(), cudaMemcpyHostToDevice, stream),
                      "upload quantized weights");
                *u.destination = address;
            }
            check(cudaStreamSynchronize(stream), "finish quantized upload");
        } catch (...) {
            cudaStreamSynchronize(stream);
            cudaFree(storage);
            throw;
        }
    }
    ~Impl() {
        int previous = -1;
        cudaGetDevice(&previous);
        cudaSetDevice(device);
        cudaFree(storage);
        if (previous >= 0 && previous != device) cudaSetDevice(previous);
    }
};

CudaQuantWeights::CudaQuantWeights(const W8ModelWeights& host, int device, cudaStream_t stream)
    : impl_(std::make_unique<Impl>(host, device, stream)) {}
CudaQuantWeights::CudaQuantWeights(const W4ModelWeights& host, int device, cudaStream_t stream)
    : impl_(std::make_unique<Impl>(host, device, stream)) {}
CudaQuantWeights::~CudaQuantWeights() = default;
const DeviceQuantModel& CudaQuantWeights::weights() const noexcept { return impl_->model; }
std::size_t CudaQuantWeights::bytes() const noexcept { return impl_->bytes; }
int CudaQuantWeights::device() const noexcept { return impl_->device; }
CudaQuantWeights::Format CudaQuantWeights::format() const noexcept { return impl_->format; }
} // namespace leaf
