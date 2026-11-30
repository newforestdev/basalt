// tests/kernels/nvfp4_planes_test.cpp - kernels::nvfp4p::from_blocks: every value's E2M1 code and UE4M3 scale of a random
// ggml NVFP4 matrix land where nvfp4_planes.hpp says, and dequantize to the same floats as artifact/dequant.hpp's blocks.
// Exit 77 without a GPU.
#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace p = basalt::kernels::nvfp4p;

// A compact destination must match the previous in-place conversion, including its matrix scale.
bool compact_q8(int64_t rows, int64_t cols) {
    const size_t q8_bytes = (size_t) rows * cols / 32 * 34, fp4_bytes = p::bytes(rows, cols);
    std::vector<uint8_t> src(q8_bytes);
    std::mt19937 rng(19);
    for (size_t i = 0; i < q8_bytes; i += 34) {
        src[i] = 0; src[i + 1] = 0x3c;  // fp16 scale 1
        for (size_t j = 2; j < 34; ++j) src[i + j] = (uint8_t) rng();
    }
    void *original = nullptr, *temporary = nullptr, *compact = nullptr, *old_scale = nullptr, *new_scale = nullptr;
    auto ck = [](cudaError_t e) { return e == cudaSuccess; };
    bool ok = ck(cudaMalloc(&original, q8_bytes)) && ck(cudaMalloc(&temporary, q8_bytes)) &&
              ck(cudaMalloc(&compact, fp4_bytes)) && ck(cudaMalloc(&old_scale, 16)) && ck(cudaMalloc(&new_scale, 16));
    std::vector<uint8_t> a(fp4_bytes), b(fp4_bytes);
    float sa = 0, sb = 0;
    if (ok) {
        ok = ck(cudaMemcpy(original, src.data(), q8_bytes, cudaMemcpyHostToDevice)) &&
             ck(cudaMemcpy(temporary, original, q8_bytes, cudaMemcpyDeviceToDevice));
        if (ok) {
            p::from_q8(temporary, rows, cols, original, (float*) old_scale, nullptr);
            p::from_q8(temporary, rows, cols, compact, (float*) new_scale, nullptr);
            ok = ck(cudaDeviceSynchronize()) && ck(cudaMemcpy(a.data(), original, fp4_bytes, cudaMemcpyDeviceToHost)) &&
                 ck(cudaMemcpy(b.data(), compact, fp4_bytes, cudaMemcpyDeviceToHost)) &&
                 ck(cudaMemcpy(&sa, old_scale, sizeof(sa), cudaMemcpyDeviceToHost)) &&
                 ck(cudaMemcpy(&sb, new_scale, sizeof(sb), cudaMemcpyDeviceToHost));
            ok = ok && a == b && std::memcmp(&sa, &sb, sizeof(sa)) == 0;
        }
    }
    if (original) cudaFree(original);
    if (temporary) cudaFree(temporary);
    if (compact) cudaFree(compact);
    if (old_scale) cudaFree(old_scale);
    if (new_scale) cudaFree(new_scale);
    std::printf("Q8 compact conversion %lld x %lld: %s\n", (long long) rows, (long long) cols, ok ? "bitwise" : "FAIL");
    return ok;
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    const int64_t rows = 256, K = 640;
    std::mt19937 rng(4);
    std::vector<uint8_t> blk(p::bytes(rows, K));
    for (auto& b : blk) b = (uint8_t) rng();
    for (size_t i = 0; i < blk.size(); i += 36)
        for (int s = 0; s < 4; ++s) blk[i + s] = (uint8_t) (rng() % 0x7F);
    void *d_b, *d_p;
    cudaMalloc(&d_b, blk.size());
    cudaMalloc(&d_p, blk.size());
    cudaMemcpy(d_b, blk.data(), blk.size(), cudaMemcpyHostToDevice);
    p::from_blocks(d_b, rows, K, d_p, nullptr);
    std::vector<uint8_t> pl(blk.size());
    cudaMemcpy(pl.data(), d_p, pl.size(), cudaMemcpyDeviceToHost);
    static const float e2m1[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};
    int bad = 0;
    std::vector<float> ref(64);
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t b = 0; b < K / 64; ++b) {
            basalt::dequantize_nvfp4(&blk[(size_t) (r * (K / 64) + b) * 36], ref.data());
            for (int v = 0; v < 64; ++v) {
                const int64_t k = b * 64 + v;
                const uint8_t byte = pl[(size_t) (r * (K / 2) + k / 2)];
                const int code = (k & 1) ? byte >> 4 : byte & 15;
                const uint8_t sc = pl[p::scale_offset(rows, K) + (size_t) p::scale_index(r, k / 16, K)];
                const float got = e2m1[code] * basalt::ue4m3_to_fp32_half(sc) * 2.0f;
                bad += got != ref[(size_t) v] && !(got == 0.0f && ref[(size_t) v] == 0.0f);
            }
        }
    // and back: the blocks bit for bit
    void* d_b2;
    cudaMalloc(&d_b2, blk.size());
    p::to_blocks(d_p, rows, K, d_b2, nullptr);
    std::vector<uint8_t> back(blk.size());
    cudaMemcpy(back.data(), d_b2, back.size(), cudaMemcpyDeviceToHost);
    const bool round = back == blk;
    const bool ok = bad == 0 && round && cudaGetLastError() == cudaSuccess;
    std::printf("nvfp4 planes from ggml blocks: %s (%d values differ); back to blocks: %s\n",
                bad == 0 ? "same values" : "WRONG  FAIL", bad, round ? "bitwise" : "DIFFER  FAIL");
    const bool compact_ok = compact_q8(128, 256) && compact_q8(17408, 5120);
    return ok && compact_ok ? 0 : 1;
}
