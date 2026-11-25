// Real-artifact Q5_0 or Q8_0 PLE rows against ggml's reference dequantizer.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/ggml/ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static void q4_reference(const uint8_t* row, float* out) {
    for (int b = 0; b < 5; ++b) {
        const uint8_t* block = row + b * 18;
        uint16_t bits;
        std::memcpy(&bits, block, 2);
        const int exp = (bits >> 10) & 31, mantissa = bits & 1023;
        const float sign = bits & 0x8000 ? -1.0f : 1.0f;
        const float d = sign * (exp ? std::ldexp((float)(1024 + mantissa), exp - 25) : std::ldexp((float)mantissa, -24));
        for (int j = 0; j < 16; ++j) {
            out[b*32+j] = d * ((block[2+j] & 15) - 8);
            out[b*32+j+16] = d * ((block[2+j] >> 4) - 8);
        }
    }
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: ple_q5_parity <gguf-containing-ple>\n");
        return 2;
    }
    basalt::GgufFile gguf(argv[1]);
    const auto* tensor = gguf.find("per_layer_token_embd.weight");
    if (!tensor || (tensor->type != 2 && tensor->type != 6 && tensor->type != 8) || tensor->shape.size() != 2 || tensor->shape[0] != 160) {
        std::fprintf(stderr, "expected Q4_0, Q5_0 or Q8_0 PLE [160, N]\n");
        return 2;
    }
    const bool q8 = tensor->type == 8;
    const bool q4 = tensor->type == 2;
    const size_t row_bytes = q8 ? 170 : q4 ? 90 : 110;
    basalt::kernels::PleIoOptions options;
    options.mode = basalt::kernels::PleIo::Mmap;
    basalt::kernels::PleTable table;
    std::string err;
    if (!table.open(argv[1], err, options)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    const auto* traits = q4 ? nullptr : ggml_get_type_traits(q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q5_0);
    const uint8_t* bytes = gguf.tensor_data(*tensor);
    const uint32_t probes[] = {0, 1, 12345, 20000003, (uint32_t) (table.rows() - 1)};
    double max_abs = 0.0;
    for (uint32_t row : probes) {
        float got[160], want[160];
        table.read_row(row, got);
        if (q4) q4_reference(bytes + (size_t) row * row_bytes, want);
        else traits->to_float(bytes + (size_t) row * row_bytes, want, 160);
        for (int i = 0; i < 160; ++i)
            max_abs = std::max(max_abs, (double) std::fabs(got[i] - want[i]));
    }
    uint32_t rows[16];
    for (int i = 0; i < 16; ++i) rows[i] = probes[i % 5];
    float batch[16 * 160];
    if (!table.issue(rows) || !table.collect(batch, err)) {
        std::fprintf(stderr, "collect: %s\n", err.c_str());
        return 1;
    }
    for (int h = 0; h < 16; ++h) {
        float want[160];
        if (q4) q4_reference(bytes + (size_t) rows[h] * row_bytes, want);
        else traits->to_float(bytes + (size_t) rows[h] * row_bytes, want, 160);
        for (int i = 0; i < 160; ++i)
            max_abs = std::max(max_abs, (double) std::fabs(batch[h * 160 + i] - want[i]));
    }
    std::printf("%s PLE: %zu rows, max_abs %.3e %s\n", q8 ? "Q8_0" : q4 ? "Q4_0" : "Q5_0", (size_t) table.rows(), max_abs,
                max_abs <= 1e-6 ? "PASS" : "FAIL");
    return max_abs <= 1e-6 ? 0 : 1;
}
