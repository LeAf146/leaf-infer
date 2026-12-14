#include "quant_gemm.h"
#include "quant_weights_cuda.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
using namespace leaf;
using Bits = std::uint16_t;
constexpr Device gpu{Backend::CUDA, 0};
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
struct Stream {
    cudaStream_t value{};
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    Stream(const Stream&) = delete;
    ~Stream() { cudaStreamDestroy(value); }
};
struct Buffer {
    void* ptr = nullptr;
    explicit Buffer(std::size_t size) { check(cudaMalloc(&ptr, size)); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(ptr); }
};
float unpack(Bits x) { return std::bit_cast<float>(static_cast<std::uint32_t>(x) << 16); }
Bits pack(float x) {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    return static_cast<Bits>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

// Direct decode uses FP32 dequantization. Prefill rounds each weight to
// BF16 before cuBLAS. Use FP64 dot products to isolate accumulation error.
template<bool W4, bool Decode = false>
void exercise(cuda::QuantBlasContext& blas, int m, int n, int k, bool offset = false) {
    constexpr auto project = W4 ? cuda::matmul_w4 : cuda::matmul_w8;
    constexpr int group = W4 ? 32 : 128, limit = W4 ? 7 : 127;
    const auto stream = blas.stream();
    const int groups = (k + group - 1) / group;
    std::vector<Bits> x(m * k), rounded(n * k), bf(m * n);
    std::vector<std::int8_t> q(n * k);
    std::vector<float> scales(n * groups), fp(m * n);
    for (int i = 0; i < m * k; ++i) x[i] = pack(static_cast<float>((i * 29) % 83 - 41) / 41);
    for (int i = 0; i < n * k; ++i) q[i] = static_cast<std::int8_t>((i * 37) % (2 * limit + 1) - limit);
    for (int i = 0; i < n * groups; ++i) scales[i] = static_cast<float>(i % 17 + 1) / (W4 ? 257 : 4093);
    // Compute the reference from q, not by decoding the same packed bytes as the kernel.
    const auto stride = W4 ? (k + 1) / 2 : k;
    std::vector<std::uint8_t> codes(n * stride);
    for (int r = 0; r < n; ++r) {
        for (int d = 0; d < k; ++d) {
            const auto bits = static_cast<std::uint8_t>(q[r * k + d]);
            if constexpr (W4) codes[r * stride + d / 2] |= (bits & 15U) << (4 * (d % 2));
            else codes[r * stride + d] = bits;
        }
    }
    Buffer dx(x.size() * 2 + 2), dq(codes.size() + 1), ds(scales.size() * 4);
    Buffer y(fp.size() * 4), z(bf.size() * 2), tmp(rounded.size() * 2);
    const std::int64_t xs[]{m, k}, ws[]{n, k}, ss[]{n, groups}, ys[]{m, n};
    Tensor table{ds.ptr, DType::F32, ss, gpu};
    QuantMeta meta{W4 ? DType::U8 : DType::I8, DType::BF16, group, &table};
    Tensor input{static_cast<Bits*>(dx.ptr) + offset, DType::BF16, xs, gpu};
    Tensor weight{static_cast<std::int8_t*>(dq.ptr) + offset, DType::BF16, ws, gpu, &meta};
    Tensor out{y.ptr, DType::F32, ys, gpu}, narrow{z.ptr, DType::BF16, ys, gpu};
    Tensor scratch{tmp.ptr, DType::BF16, ws, gpu};
    check(cudaMemcpyAsync(input.data, x.data(), x.size() * 2, cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(weight.data, codes.data(), codes.size(), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(table.data, scales.data(), scales.size() * 4, cudaMemcpyHostToDevice, stream));
    check(cudaMemsetAsync(out.data, 0xff, fp.size() * 4, stream));
    check(cudaMemsetAsync(narrow.data, 0xff, bf.size() * 2, stream));
    check(cudaMemsetAsync(scratch.data, 0xff, rounded.size() * 2, stream));
    const bool direct = Decode || m == 1;
    if constexpr (Decode) {
        constexpr auto decode = W4 ? cuda::decode_w4 : cuda::decode_w8;
        decode(blas, input, weight, out);
        decode(blas, input, weight, narrow);
    } else {
        project(blas, input, weight, out, m == 1 ? nullptr : &scratch);
        project(blas, input, weight, narrow, m == 1 ? nullptr : &scratch);
    }
    check(cudaMemcpyAsync(fp.data(), out.data, fp.size() * 4, cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(bf.data(), narrow.data, bf.size() * 2, cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(rounded.data(), scratch.data, rounded.size() * 2, cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if constexpr (Decode) {
        const std::int64_t xr[]{1, k}, yr[]{1, n};
        for (int r = 0; r < m; ++r) {
            const Tensor row{static_cast<Bits*>(input.data) + r * k, DType::BF16, xr, gpu};
            Tensor wide{static_cast<float*>(out.data) + r * n, DType::F32, yr, gpu};
            Tensor small{static_cast<Bits*>(narrow.data) + r * n, DType::BF16, yr, gpu};
            project(blas, row, weight, wide, nullptr);
            project(blas, row, weight, small, nullptr);
        }
        std::vector<float> serial(fp.size());
        std::vector<Bits> bits(bf.size());
        check(cudaMemcpyAsync(serial.data(), out.data, fp.size() * 4, cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(bits.data(), narrow.data, bf.size() * 2, cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        require(bits == bf && !std::memcmp(serial.data(), fp.data(), fp.size() * sizeof(float)),
                "batched decode differs from independent single-row GEMV");
    }
    for (int r = 0; r < m; ++r) {
        for (int col = 0; col < n; ++col) {
            double exact = 0, mass = 0;
            for (int d = 0; d < k; ++d) {
                const auto i = col * k + d;
                const auto value = q[i] * scales[col * groups + d / group];
                require(rounded[i] == (direct ? Bits{0xffff} : pack(value)), "incorrect weight expansion");
                const double term = static_cast<double>(unpack(x[r * k + d])) * (direct ? value : unpack(pack(value)));
                exact += term;
                mass += std::abs(term);
            }
            const auto i = r * n + col;
            const auto tol = 2e-6 + 3e-6 * mass;
            if (!(std::abs(fp[i] - exact) <= tol) ||
                !(std::abs(unpack(bf[i]) - exact) <= tol + 0.004 * std::abs(exact))) {
                std::cerr << "M=" << m << " N=" << n << " K=" << k << " offset=" << offset
                          << " row=" << r << " col=" << col << " exact=" << exact << " fp32=" << fp[i]
                          << " bf16=" << unpack(bf[i]) << " rounded_fp32=" << unpack(pack(fp[i]))
                          << " fp32_tol=" << tol << " bf16_tol=" << tol + 0.004 * std::abs(exact)
                          << " mass=" << mass << '\n';
                throw std::runtime_error(W4 ? "W4 dot product mismatch" : "W8 dot product mismatch");
            }
        }
    }
}

void packed_ranges(cuda::QuantBlasContext& blas) {
    // Four rows of 33 nibbles: 68 bytes, not ceil(4*33/2) or 4*33.
    Buffer pool(512);
    auto* p = static_cast<std::byte*>(pool.ptr);
    const std::int64_t xs[]{1, 33}, ws[]{4, 33}, ss[]{4, 2}, ys[]{1, 4};
    Tensor s{p + 96, DType::F32, ss, gpu};
    QuantMeta meta{DType::U8, DType::BF16, 32, &s};
    Tensor w{p, DType::BF16, ws, gpu, &meta}, x{p + 128, DType::BF16, xs, gpu};
    Tensor y{p + 68, DType::BF16, ys, gpu};
    std::array<std::byte, 512> host{};
    const float unit = 1;
    for (int i = 0; i < 8; ++i) std::memcpy(host.data() + 96 + 4 * i, &unit, 4);
    std::fill_n(host.data() + 68, 8, std::byte{0xff});
    check(cudaMemcpyAsync(p, host.data(), host.size(), cudaMemcpyHostToDevice, blas.stream()));
    const auto reject = [&](Tensor out, auto project) {
        try { project(blas, x, w, out, nullptr); }
        catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("invalid W4 range or format accepted");
    };
    reject(y, cuda::matmul_w8);
    auto bad = y; bad.data = p + 66; reject(bad, cuda::matmul_w4);
    bad.data = p + 94; reject(bad, cuda::matmul_w4);
    meta.group_size = 128; reject(y, cuda::matmul_w4); meta.group_size = 32;
    meta.storage_dtype = DType::I8; reject(y, cuda::matmul_w4); meta.storage_dtype = DType::U8;
    cuda::matmul_w4(blas, x, w, y);
    std::array<std::byte, 512> copy{};
    check(cudaMemcpyAsync(copy.data(), p, copy.size(), cudaMemcpyDeviceToHost, blas.stream()));
    check(cudaStreamSynchronize(blas.stream()));
    std::fill_n(host.data() + 68, 8, std::byte{});
    require(copy == host, "packed W4 projection damaged adjacent storage");
    // The second activation row starts at an unaligned BF16 vector address.
    const std::int64_t batch_x[]{2, 33}, batch_y[]{2, 4};
    x.shape = batch_x;
    y.shape = batch_y;
    std::fill_n(host.data() + 68, 16, std::byte{0xff});
    check(cudaMemcpyAsync(p, host.data(), host.size(), cudaMemcpyHostToDevice, blas.stream()));
    cuda::decode_w4(blas, x, w, y);
    check(cudaMemcpyAsync(copy.data(), p, copy.size(), cudaMemcpyDeviceToHost, blas.stream()));
    check(cudaStreamSynchronize(blas.stream()));
    std::fill_n(host.data() + 68, 16, std::byte{});
    require(copy == host, "packed W4 batch wrote outside the output");
}

template<bool W4>
void invalid(cuda::QuantBlasContext& blas) {
    constexpr auto project = W4 ? cuda::matmul_w4 : cuda::matmul_w8;
    constexpr int group = W4 ? 32 : 128;
    Buffer pool(4096);
    auto* base = static_cast<std::byte*>(pool.ptr);
    const std::int64_t xs[]{2, 128}, ws[]{4, 128}, ss[]{4, 128 / group}, ys[]{2, 4};
    Tensor scales{base + 1024, DType::F32, ss, gpu};
    QuantMeta meta{W4 ? DType::U8 : DType::I8, DType::BF16, group, &scales};
    Tensor w{base, DType::BF16, ws, gpu, &meta}, x{base + 512, DType::BF16, xs, gpu};
    Tensor y{base + 1280, DType::BF16, ys, gpu}, tmp{base + 1536, DType::BF16, ws, gpu};
    check(cudaMemsetAsync(base, 0x5a, 4096, blas.stream()));
    const auto reject = [&](Tensor input, Tensor weight, Tensor output, Tensor* workspace) {
        try { project(blas, input, weight, output, workspace); }
        catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("bad quantized input accepted");
    };
    reject(x, w, y, nullptr);
    {
        constexpr auto decode = W4 ? cuda::decode_w4 : cuda::decode_w8;
        const auto reject_decode = [&](Tensor input, Tensor output) {
            try { decode(blas, input, w, output); }
            catch (const std::invalid_argument&) { return; }
            throw std::runtime_error("bad quantized decode accepted");
        };
        for (int m : {1, 9}) {
            const std::int64_t xi[]{m, 128}, yi[]{m, 4};
            reject_decode({base + 1280, DType::BF16, xi, gpu}, {base + 3700, DType::BF16, yi, gpu});
        }
        for (auto* p : {w.data, x.data, scales.data}) reject_decode(x, {p, DType::BF16, ys, gpu});
        meta.group_size = W4 ? 128 : 32;
        reject_decode(x, y);
        meta.group_size = group;
    }
    Tensor bad = tmp; bad.data = w.data; reject(x, w, y, &bad);
    bad = tmp; bad.data = scales.data; reject(x, w, y, &bad);
    bad = tmp; bad.data = x.data; reject(x, w, y, &bad);
    bad = tmp; bad.data = y.data; reject(x, w, y, &bad);
    bad = tmp; bad.shape = xs; reject(x, w, y, &bad);
    for (auto* p : {w.data, x.data, scales.data}) {
        bad = y; bad.data = p; reject(x, w, bad, &tmp);
    }
    bad = w; bad.quant = nullptr; reject(x, bad, y, &tmp);
    bad = x; bad.data = base + 513; reject(bad, w, y, &tmp);
    bad = y; bad.device.index = 1; reject(x, w, bad, &tmp);
    bad = scales; bad.shape = ys; meta.scales = &bad; reject(x, w, y, &tmp);
    bad = scales; bad.data = base; reject(x, w, y, &tmp);
    meta.scales = nullptr; reject(x, w, y, &tmp); meta.scales = &scales;
    meta.group_size = 64; reject(x, w, y, &tmp); meta.group_size = group;
    meta.zero_points = &scales; reject(x, w, y, &tmp); meta.zero_points = nullptr;
    meta.storage_dtype = DType::I32; reject(x, w, y, &tmp);
    std::array<unsigned char, 4096> after{};
    check(cudaMemcpyAsync(after.data(), base, after.size(), cudaMemcpyDeviceToHost, blas.stream()));
    check(cudaStreamSynchronize(blas.stream()));
    require(std::ranges::all_of(after, [](auto b){return b == 0x5a;}), "rejected call modified buffers");
}

// Optional real checkpoint test. Release the original mapping before touching
// any borrowed device descriptors and compare against an independent mapping.
template<bool W4>
void checkpoint(const std::filesystem::path& dir, const std::filesystem::path& path, cudaStream_t stream) {
    using Host = std::conditional_t<W4, MappedW4ModelWeights, MappedW8ModelWeights>;
    const auto cfg = load_qwen3_config(dir);
    const auto device = [&]() {
        const Host input(path, cfg);
        return std::make_unique<CudaQuantWeights>(input.weights(), 0, stream);
    }();
    const Host check_file(path, cfg);
    const auto& src = check_file.weights();
    const auto& dst = device->weights();
    if constexpr (W4) {
        const auto format = src.ls3 ? CudaQuantWeights::Format::W4LS3 : CudaQuantWeights::Format::W4;
        require(dst.format == format && device->format() == format, "lost W4 calibration metadata");
    } else require(dst.format == CudaQuantWeights::Format::W8, "wrong W8 model format");
    require(device->device() == 0 && dst.layers.size() == src.layers.size() && &dst.lm_head() == &dst.embedding,
            "invalid quantized ownership or tied head");
    std::size_t total = 0, projections = 0;
    const auto match = [&](const safetensors::TensorView& t, const Tensor& actual) {
        require(actual.device == gpu && actual.dtype == t.dtype && std::ranges::equal(actual.shape, t.shape),
                "invalid uploaded descriptor");
        std::vector<std::byte> copy(t.bytes.size());
        check(cudaMemcpyAsync(copy.data(), actual.data, copy.size(), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        require(std::ranges::equal(copy, t.bytes), "uploaded bytes differ");
        total += copy.size();
    };
    const auto projection = [&](const auto& source, Tensor actual) {
        const auto* meta = actual.quant;
        require(actual.dtype == DType::BF16 && meta && meta->storage_dtype == (W4 ? DType::U8 : DType::I8) &&
                meta->compute_dtype == DType::BF16 && meta->group_size == (W4 ? 32 : 128) && meta->scales &&
                !meta->zero_points, "invalid projection metadata");
        match(source.scales, *meta->scales);
        if constexpr (W4) {
            require(actual.shape.size() == 2 && actual.shape[0] == source.codes.shape[0] &&
                    actual.shape[1] == source.columns, "W4 lost logical K");
            actual.shape = source.codes.shape;
        }
        actual.dtype = meta->storage_dtype;
        match(source.codes, actual);
        ++projections;
    };
    match(src.embedding, dst.embedding.tensor(0));
    match(src.final_norm, dst.final_norm.tensor(0));
    for (std::size_t i = 0; i < src.layers.size(); ++i) {
        const auto& a = src.layers[i];
        const auto& b = dst.layers[i];
        match(a.input_norm, b.input_norm.tensor(0));
        match(a.post_attention_norm, b.post_attention_norm.tensor(0));
        match(a.q_norm, b.q_norm.tensor(0));
        match(a.k_norm, b.k_norm.tensor(0));
        projection(a.q_proj, b.q_proj); projection(a.k_proj, b.k_proj); projection(a.v_proj, b.v_proj);
        projection(a.o_proj, b.o_proj); projection(a.gate_proj, b.gate_proj);
        projection(a.up_proj, b.up_proj); projection(a.down_proj, b.down_proj);
    }
    require(total == device->bytes(), "unexpected padding for Qwen3-0.6B");
    std::cout << (W4 ? "W4" : "W8") << " projection count=" << projections << " uploaded bytes=" << total << '\n';
}
} // namespace

int main(int argc, char** argv) {
    const bool w4 = argc == 4 && std::string_view(argv[3]) == "--w4";
    if (argc != 1 && argc != 3 && !w4) return 2;
    try {
        check(cudaSetDevice(0));
        Stream stream;
        cuda::QuantBlasContext blas(stream.value);
        for (const int k : {1, 2, 3, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 1024, 2048, 3072}) {
            for (int m : {1, 3}) {
                exercise<false>(blas, m, 17, k);
                exercise<true>(blas, m, 17, k);
            }
        }
        for (int m : {1, 2}) {
            exercise<false>(blas, m, 9, 256, true);
            exercise<true>(blas, m, 9, 256, true);
        }
        for (int m = 2; m <= 8; ++m) {
            for (int k : {1, 31, 127, 128, 129, 255, 256, 1024, 2048, 3072})
                exercise<false, true>(blas, m, 17, k);
            exercise<false, true>(blas, m, 9, 256, true);
            for (int k : {1, 2, 3, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 1024, 2048, 3072})
                exercise<true, true>(blas, m, 17, k);
            exercise<true, true>(blas, m, 9, 256, true);
        }
        std::cout << "W8 batched decode: 77 shapes exact vs serial FP32 and BF16\n";
        std::cout << "W4 batched decode: 126 shapes exact vs serial FP32 and BF16\n";
        invalid<false>(blas);
        invalid<true>(blas);
        packed_ranges(blas);
        if (w4) checkpoint<true>(argv[1], argv[2], stream.value);
        else if (argc == 3) checkpoint<false>(argv[1], argv[2], stream.value);
        std::cout << "W8 and W4 GEMV, prefill, tails and rejection checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
