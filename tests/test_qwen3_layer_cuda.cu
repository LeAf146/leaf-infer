#include "kv_cache_prefix_cuda.h"
#include "kv_cache_paged_cuda.h"
#include "qwen3_layer_cuda.h"
#include "ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
float bf16_round(float value) {
    return __bfloat162float(__float2bfloat16(value));
}
struct DeviceBuffer {
    void* data = nullptr;
    explicit DeviceBuffer(std::size_t bytes) { check(cudaMalloc(&data, bytes)); }
    ~DeviceBuffer() { if (data) cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};
struct WeightStore {
    std::vector<void*> allocations;
    ~WeightStore() { for (void* p : allocations) cudaFree(p); }
    std::vector<float> upload(leaf::DeviceWeight& destination,
                              std::vector<std::int64_t> shape,
                              std::vector<float> values, cudaStream_t stream) {
        std::vector<__nv_bfloat16> data(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) {
            data[i] = __float2bfloat16(values[i]);
            values[i] = __bfloat162float(data[i]);
        }
        void* device = nullptr;
        check(cudaMalloc(&device, data.size() * sizeof(data[0])));
        allocations.push_back(device);
        check(cudaMemcpyAsync(device, data.data(), data.size() * sizeof(data[0]), cudaMemcpyHostToDevice, stream));
        destination = {device, leaf::DType::BF16, std::move(shape)};
        return values;
    }
};
struct Weights {
    std::vector<float> input_norm, q, k, v, q_norm, k_norm, o, post, gate, up, down;
};

void round_bf16(std::vector<float>& values) {
    for (auto& value : values) value = bf16_round(value);
}
std::vector<float> cpu_matmul(const std::vector<float>& x, std::int64_t rows, std::int64_t inner,
                              const std::vector<float>& w, std::int64_t columns) {
    std::vector<float> output(static_cast<std::size_t>(rows * columns));
    const std::int64_t xs[]{rows, inner}, ws[]{columns, inner}, ys[]{rows, columns};
    const leaf::Tensor tx{const_cast<float*>(x.data()), leaf::DType::F32, xs, {}};
    const leaf::Tensor tw{const_cast<float*>(w.data()), leaf::DType::F32, ws, {}};
    leaf::Tensor ty{output.data(), leaf::DType::F32, ys, {}};
    leaf::cpu::matmul(tx, tw, ty);
    return output;
}
std::vector<float> cpu_rms(const std::vector<float>& x, std::span<const std::int64_t> shape,
                           const std::vector<float>& weights) {
    std::vector<float> output(x.size());
    const std::int64_t weight_shape[]{static_cast<std::int64_t>(weights.size())};
    const leaf::Tensor tx{const_cast<float*>(x.data()), leaf::DType::F32, shape, {}};
    const leaf::Tensor tw{const_cast<float*>(weights.data()), leaf::DType::F32, weight_shape, {}};
    leaf::Tensor ty{output.data(), leaf::DType::F32, shape, {}};
    leaf::cpu::rms_norm(tx, tw, 1e-6F, ty);
    round_bf16(output);
    return output;
}

std::vector<float> reference_layer(const std::vector<float>& input, std::size_t tokens, leaf::Pos position,
                                  const Weights& weights, std::vector<float>& history_k,
                                  std::vector<float>& history_v) {
    constexpr std::int64_t hidden = 4, query_width = 4, kv_width = 2, intermediate = 6;
    constexpr std::int64_t query_heads = 2, kv_heads = 1, head_dim = 2;
    const auto token_count = static_cast<std::int64_t>(tokens);
    const std::int64_t hidden_shape[]{token_count, hidden};
    const std::int64_t query_shape[]{token_count, query_heads, head_dim};
    const std::int64_t kv_shape[]{token_count, kv_heads, head_dim};

    auto normalized = cpu_rms(input, hidden_shape, weights.input_norm);
    auto q = cpu_matmul(normalized, token_count, hidden, weights.q, query_width);
    auto k = cpu_matmul(normalized, token_count, hidden, weights.k, kv_width);
    auto v = cpu_matmul(normalized, token_count, hidden, weights.v, kv_width);
    round_bf16(q); round_bf16(k); round_bf16(v);
    q = cpu_rms(q, query_shape, weights.q_norm);
    k = cpu_rms(k, kv_shape, weights.k_norm);

    std::vector<float> q_rotated(q.size()), k_rotated(k.size());
    const leaf::Tensor q_input{q.data(), leaf::DType::F32, query_shape, {}};
    const leaf::Tensor k_input{k.data(), leaf::DType::F32, kv_shape, {}};
    leaf::Tensor q_output{q_rotated.data(), leaf::DType::F32, query_shape, {}};
    leaf::Tensor k_output{k_rotated.data(), leaf::DType::F32, kv_shape, {}};
    leaf::cpu::rope(q_input, position, 10000.0F, q_output);
    leaf::cpu::rope(k_input, position, 10000.0F, k_output);
    round_bf16(q_rotated); round_bf16(k_rotated);
    history_k.insert(history_k.end(), k_rotated.begin(), k_rotated.end());
    history_v.insert(history_v.end(), v.begin(), v.end());

    const auto kv_length = static_cast<std::int64_t>(history_k.size() / kv_width);
    const std::int64_t history_shape[]{kv_length, kv_heads, head_dim};
    std::vector<float> attention(tokens * query_width);
    const leaf::Tensor tq{q_rotated.data(), leaf::DType::F32, query_shape, {}};
    const leaf::Tensor tk{history_k.data(), leaf::DType::F32, history_shape, {}};
    const leaf::Tensor tv{history_v.data(), leaf::DType::F32, history_shape, {}};
    leaf::Tensor ta{attention.data(), leaf::DType::F32, query_shape, {}};
    leaf::cpu::attention_naive(tq, tk, tv, 1.0F / std::sqrt(2.0F), true, ta);
    round_bf16(attention);
    auto projected = cpu_matmul(attention, token_count, query_width, weights.o, hidden);
    round_bf16(projected);
    std::vector<float> residual(input.size());
    for (std::size_t i = 0; i < residual.size(); ++i) residual[i] = bf16_round(input[i] + projected[i]);
    normalized = cpu_rms(residual, hidden_shape, weights.post);

    auto gate = cpu_matmul(normalized, token_count, hidden, weights.gate, intermediate);
    auto up = cpu_matmul(normalized, token_count, hidden, weights.up, intermediate);
    round_bf16(gate); round_bf16(up);
    const std::int64_t intermediate_shape[]{token_count, intermediate};
    const leaf::Tensor gate_input{gate.data(), leaf::DType::F32, intermediate_shape, {}};
    const leaf::Tensor up_input{up.data(), leaf::DType::F32, intermediate_shape, {}};
    leaf::Tensor gate_output{gate.data(), leaf::DType::F32, intermediate_shape, {}};
    leaf::cpu::swiglu(gate_input, up_input, gate_output);
    round_bf16(gate);
    auto down = cpu_matmul(gate, token_count, intermediate, weights.down, hidden);
    round_bf16(down);
    for (std::size_t i = 0; i < residual.size(); ++i) residual[i] = bf16_round(residual[i] + down[i]);
    return residual;
}
} // namespace

int main() {
    try {
        check(cudaSetDevice(0));
        cudaStream_t stream = nullptr;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        {
            using namespace leaf;
            const Qwen3Config config{4, 6, 1, 2, 1, 2, 8, 40960, 1e-6F, 10000.0F, DType::BF16, {7}};
            WeightStore store;
            DeviceModelWeights model;
            model.layers.resize(1);
            Weights weights;
            auto set = [&](DeviceWeight& destination, std::vector<std::int64_t> shape,
                           std::vector<float> values, std::vector<float>& reference) {
                reference = store.upload(destination, std::move(shape), std::move(values), stream);
            };
            auto& layer_weights = model.layers[0];
            set(layer_weights.input_norm, {4}, {1.0F,0.9F,1.1F,1.0F}, weights.input_norm);
            set(layer_weights.q_proj, {4,4}, {0.2F,0.1F,-0.3F,0.4F,-0.2F,0.3F,0.1F,0.2F,0.4F,-0.1F,0.2F,0.3F,0.1F,0.2F,0.3F,-0.2F}, weights.q);
            set(layer_weights.k_proj, {2,4}, {0.2F,-0.1F,0.3F,0.2F,-0.3F,0.4F,0.1F,-0.2F}, weights.k);
            set(layer_weights.v_proj, {2,4}, {0.3F,0.2F,-0.1F,0.4F,0.1F,-0.3F,0.2F,0.5F}, weights.v);
            set(layer_weights.q_norm, {2}, {1.0F,0.8F}, weights.q_norm);
            set(layer_weights.k_norm, {2}, {0.9F,1.1F}, weights.k_norm);
            set(layer_weights.o_proj, {4,4}, {0.2F,0.1F,0.0F,-0.2F,-0.1F,0.3F,0.2F,0.1F,0.4F,-0.2F,0.1F,0.2F,0.1F,0.1F,-0.3F,0.2F}, weights.o);
            set(layer_weights.post_attention_norm, {4}, {1.0F,1.0F,0.9F,1.1F}, weights.post);
            set(layer_weights.gate_proj, {6,4}, {0.1F,0.2F,-0.1F,0.3F,0.2F,-0.2F,0.3F,0.1F,-0.1F,0.1F,0.2F,0.2F,0.3F,0.0F,-0.2F,0.1F,0.1F,0.2F,0.1F,-0.3F,-0.2F,0.3F,0.2F,0.1F}, weights.gate);
            set(layer_weights.up_proj, {6,4}, {0.2F,-0.1F,0.3F,0.2F,0.1F,0.2F,-0.2F,0.3F,0.3F,0.1F,0.1F,-0.1F,-0.2F,0.2F,0.3F,0.1F,0.1F,-0.3F,0.2F,0.2F,0.2F,0.1F,-0.1F,0.4F}, weights.up);
            set(layer_weights.down_proj, {4,6}, {0.1F,0.2F,-0.1F,0.3F,0.2F,-0.2F,0.3F,-0.2F,0.1F,0.2F,-0.1F,0.1F,-0.1F,0.1F,0.2F,0.2F,0.3F,-0.2F,0.2F,0.1F,-0.3F,0.2F,0.1F,0.3F}, weights.down);
            check(cudaStreamSynchronize(stream));

            KVCacheCuda kv(1,1,2,1,8,DType::BF16,0,stream);
            kv.prepare_sequence(1,8);
            cuda::BlasContext blas(stream);
            CudaQwen3Layer layer(config,layer_weights,0,kv,blas,8);
            // Reject an unsupported FLASH dimension before allocating the layer
            // workspace or touching KV, rather than failing after append().
            auto oversized = config;
            oversized.head_dim = leaf::cuda::flash_max_head_dim + 2;
            KVCacheCuda wide_kv(1,1,oversized.head_dim,1,8,DType::BF16,0,stream);
            wide_kv.prepare_sequence(2,8);
            bool rejected = false;
            try { CudaQwen3FlashLayer invalid(oversized,layer_weights,0,wide_kv,blas,8); }
            catch (const std::invalid_argument& error) {
                if (std::string_view(error.what()).find("FLASH head dimension") == std::string_view::npos) throw;
                rejected = true;
            }
            if (!rejected || wide_kv.layer(0).num_blocks(2) != 0) return 1;
            wide_kv.release_sequence(2);
            bool incompatible = false;
            try { CudaQwen3FlashPagedLayer invalid(config,layer_weights,0,kv,blas,8); }
            catch (const std::invalid_argument&) { incompatible = true; }
            if (!incompatible || kv.layer(0).num_blocks(1) != 0) return 1;

            KVCachePagedWithPrefixCuda prefix(1,1,2,2,8,4,2,"mini-layer",DType::BF16,0,stream,2);
            prefix.prepare_sequence(2,8);
            CudaQwen3FlashPagedLayer direct(config,layer_weights,0,prefix,blas,8);
            KVCachePagedCuda plain_paged(1,1,2,1,8,4,DType::BF16,0,stream,2);
            for (KVCacheGroupCuda* layout : std::array<KVCacheGroupCuda*,2>{&plain_paged,&prefix}) {
                bool denied = false;
                try { CudaQwen3BorrowedFlashLayer invalid(config,layer_weights,0,*layout,blas,8); }
                catch (const std::invalid_argument&) { denied = true; }
                if (!denied) return 1;
            }
            KVCacheCuda borrowed_kv(1,1,2,1,8,DType::BF16,0,stream);
            borrowed_kv.prepare_sequence(4,8);
            CudaQwen3BorrowedFlashLayer borrowed(config,layer_weights,0,borrowed_kv,blas,8);
            std::vector<float> history_k, history_v;
            auto run = [&](std::vector<float> input, Pos position) {
                const auto tokens = static_cast<std::size_t>(input.size()/4);
                const std::int64_t shape[]{static_cast<std::int64_t>(tokens),4};
                round_bf16(input);
                const auto expected = reference_layer(input,tokens,position,weights,history_k,history_v);
                std::vector<__nv_bfloat16> host_input(input.size()), host_output(input.size());
                for(std::size_t i=0;i<input.size();++i) host_input[i]=__float2bfloat16(input[i]);
                DeviceBuffer device_input(input.size()*sizeof(__nv_bfloat16));
                DeviceBuffer device_output(input.size()*sizeof(__nv_bfloat16));
                check(cudaMemcpyAsync(device_input.data,host_input.data(),host_input.size()*sizeof(host_input[0]),cudaMemcpyHostToDevice,stream));
                const Tensor input_tensor{device_input.data,DType::BF16,shape,{Backend::CUDA,0}};
                Tensor output_tensor{device_output.data,DType::BF16,shape,{Backend::CUDA,0}};
                if (position == 0) {
                    cudaGraph_t graph{};
                    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
                    bool capture_rejected = false;
                    try { direct.forward(2,position,input_tensor,output_tensor); }
                    catch (const std::logic_error&) { capture_rejected = true; }
                    bool borrow_capture_rejected = false;
                    try { borrowed.forward(4,position,input_tensor,output_tensor); }
                    catch (const std::logic_error&) { borrow_capture_rejected = true; }
                    check(cudaStreamEndCapture(stream,&graph));
                    check(cudaGraphDestroy(graph));
                    if (!capture_rejected || !borrow_capture_rejected || prefix.layer(0).num_blocks(2) != 0 ||
                        borrowed_kv.layer(0).num_blocks(4) != 0) return false;
                }
                layer.forward(1,position,input_tensor,output_tensor);
                check(cudaMemcpyAsync(host_output.data(),device_output.data,host_output.size()*sizeof(host_output[0]),cudaMemcpyDeviceToHost,stream));
                check(cudaStreamSynchronize(stream));
                std::vector<__nv_bfloat16> paged_output(input.size());
                const auto bytes = input.size() * sizeof(__nv_bfloat16);
                check(cudaMemsetAsync(device_output.data,0xff,bytes,stream));
                direct.forward(position == 0 ? 2 : 3,position,input_tensor,output_tensor);
                check(cudaMemcpyAsync(paged_output.data(),device_output.data,bytes,cudaMemcpyDeviceToHost,stream));
                check(cudaStreamSynchronize(stream));
                if (std::memcmp(host_output.data(),paged_output.data(),bytes))
                    throw std::runtime_error("mini layer direct prefix output differs");
                check(cudaMemsetAsync(device_output.data,0xff,bytes,stream));
                borrowed.forward(4,position,input_tensor,output_tensor);
                check(cudaMemcpyAsync(paged_output.data(),device_output.data,bytes,cudaMemcpyDeviceToHost,stream));
                check(cudaStreamSynchronize(stream));
                if (std::memcmp(host_output.data(),paged_output.data(),bytes))
                    throw std::runtime_error("mini layer borrowed prefix output differs");
                if (position == 0) {
                    const std::array<TokenId,3> ids{1,2,3};
                    prefix.publish_prefix(2,std::span(ids).first(2),2);
                    const auto blocks = prefix.layer(0).find_cached_blocks(ids,2);
                    if (blocks.size() != 1) return false;
                    prefix.layer(0).retain_blocks(blocks);
                    prefix.prepare_sequence(3,8);
                    prefix.bind_prefix(3,blocks);
                    prefix.release_sequence(2);
                    prefix.evict_prefixes(0);
                }
                float max_error=0;
                for(std::size_t i=0;i<input.size();++i){
                    const auto actual=__bfloat162float(host_output[i]);
                    max_error=std::max(max_error,std::abs(actual-expected[i]));
                    if(!std::isfinite(actual)||std::abs(actual-expected[i])>0.03F+0.025F*std::abs(expected[i])){
                        std::cerr<<"layer mismatch pos="<<position<<" i="<<i<<" got="<<actual<<" ref="<<expected[i]<<'\n';
                        return false;
                    }
                }
                std::cout<<"mini layer pos="<<position<<" tokens="<<tokens<<" max_abs_error="<<max_error<<'\n';
                return true;
            };
            if(!run({0.2F,-0.3F,0.4F,0.1F,-0.1F,0.5F,0.3F,-0.2F},0) ||
               !run({0.6F,0.1F,-0.4F,0.2F},2)) return 1;
            prefix.release_sequence(3);
            borrowed_kv.release_sequence(4);
            std::cout << "FLASH_BORROWED: incompatible/capture rejected, eager output byte_equal\n";
            if (prefix.free_blocks()!=4 || prefix.cached_blocks()!=0) return 1;
            std::cout << "FLASH_PAGED: incompatible/capture rejected, prefix survived release and eviction\n";
        }
        check(cudaStreamDestroy(stream));
    } catch(const std::exception& error) {
        std::cerr<<error.what()<<'\n';
        return 1;
    }
}
