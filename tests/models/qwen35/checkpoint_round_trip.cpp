// tests/models/qwen35/checkpoint_round_trip.cpp - the dense session's running state through the shared checkpoint
// transfer: saved after a prompt and a few decoded tokens, changed by decoding on, written back, the same greedy tokens
// again and the same bytes when saved a second time. Needs a 27B pack (argument or BASALT_QWEN35_PACK) and its GPU;
// exits 77 without either. Runs once with the pack's drafter on (its waiting row or block context in the state) and once
// plain.  BASALT_QWEN35_CARDS=N splits the layers over CUDA 0..N-1, so every card's part of the state goes through too.
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "models/qwen35/adapter.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

// greedy tokens one window of one row at a time from `tok` at `pos`
std::vector<int32_t> greedy(model::ModelSession& s, int32_t tok, int64_t pos, int n) {
    std::vector<int32_t> out;
    for (int i = 0; i < n; ++i) {
        int32_t next = -1;
        model::DecodeRequest r;
        r.tokens = &tok;
        r.n_tokens = 1;
        r.pos = pos + i;
        r.next_token = &next;
        if (const model::Result e = s.decode_window(r); !e.ok()) {
            std::fprintf(stderr, "decode: %s\n", e.message.c_str());
            std::exit(1);
        }
        out.push_back(next);
        tok = next;
    }
    return out;
}

std::vector<uint8_t> save(model::ModelSession& s, int64_t pos) {
    core::RunningState rs;
    if (const model::Result e = s.running_state(pos, true, rs); !e.ok()) {
        std::fprintf(stderr, "running_state: %s\n", e.message.c_str());
        std::exit(1);
    }
    std::vector<uint8_t> bytes(rs.bytes());
    std::memcpy(bytes.data(), rs.head.data(), rs.head.size());
    std::string err;
    if (!core::running_copy_out(rs, bytes.data(), err)) {
        std::fprintf(stderr, "copy out: %s\n", err.c_str());
        std::exit(1);
    }
    return bytes;
}

bool restore(model::ModelSession& s, const std::vector<uint8_t>& bytes, int64_t pos) {
    core::RunningState rs;
    if (!s.running_state(pos, false, rs).ok() || rs.bytes() != bytes.size()) return false;
    std::string err;
    if (!core::running_copy_in(rs, bytes.data(), err)) return false;
    return s.running_restored(pos, bytes.data()).ok();
}

void round_trip(const model::ModelAdapter& a, const std::string& pack, bool draft, int cards, bool compact = false) {
    const std::string tag = std::string(draft ? " (drafter on" : " (plain") + (cards > 1 ? ", " + std::to_string(cards) + " cards)" : ")");
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 4096;
    req.draft = draft;
    req.spec = draft ? (compact ? 8 : 16) : 0;
    if (compact) {
        model::GpuCards::Card card;
        card.device = 0;
        card.index = 0;
        card.label = "GPU 0";
        req.gpus.cards.push_back(card);
        req.dense_prefill = 256;
        req.kv = "nvfp4";
    }
    if (cards > 1) {
        req.gpus.mode = program::GpuMode::Split;
        for (int d = 0; d < cards; ++d) {
            model::GpuCards::Card k;
            k.device = d;
            k.index = d;
            k.label = "GPU " + std::to_string(d);
            req.gpus.cards.push_back(k);
        }
    }
    model::Started started;
    if (const model::Result e = a.start(req, started); !e.ok()) {
        std::fprintf(stderr, "start: %s\n", e.message.c_str());
        std::exit(1);
    }
    std::unique_ptr<model::ModelSession>& s = started.sessions.front();
    if (const model::Result e = s->prepare(); !e.ok()) {
        std::fprintf(stderr, "session: %s\n", e.message.c_str());
        std::exit(1);
    }
    // a prompt of ordinary token ids, all but its last read as a prompt
    const int n = 777;
    std::vector<int32_t> prompt(n);
    for (int i = 0; i < n; ++i) prompt[(size_t) i] = 1000 + (int32_t) ((i * 7919) % 30000);
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = n - 1;
    p.total_tokens = n - 1;
    if (const model::Result e = s->prefill_chunk(p); !e.ok()) {
        std::fprintf(stderr, "prefill: %s\n", e.message.c_str());
        std::exit(1);
    }
    // a few decoded tokens first, so the save settles a pending window
    const std::vector<int32_t> lead = greedy(*s, prompt.back(), n - 1, 8);
    const int64_t at = n - 1 + 8;
    const std::vector<uint8_t> state = save(*s, at);
    check(state.size() == s->running_bytes(), "the saved state is running_bytes() long" + tag);
    if (compact) {
        int32_t tokens[8];
        int32_t window_picks[8], serial_picks[8];
        for (int i = 0; i < 8; ++i) tokens[i] = 1200 + i;
        model::DecodeRequest win;
        win.tokens = tokens;
        win.n_tokens = 8;
        win.pos = at;
        win.row_tokens = window_picks;
        check(s->decode_window(win).ok(), "eight-row speculative window");
        std::vector<float> logits((size_t) started.model->desc().n_vocab);
        std::vector<float> probabilities(1024);
        check(s->copy_logits(7, logits.data()).ok(), "last allocated logit row is readable");
        check(!s->copy_logits(8, logits.data()).ok(), "logit row past capacity is rejected");
        check(s->row_logprobs(7, 1, window_picks + 7, 0, probabilities.data()).ok(), "last allocated logit row supports logprobs");
        check(!s->row_logprobs(7, 2, window_picks, 0, probabilities.data()).ok(), "logprob range past capacity is rejected");
        check(restore(*s, state, at), "restore before serial comparison");
        for (int i = 0; i < 8; ++i) {
            model::DecodeRequest one;
            one.tokens = &tokens[i];
            one.n_tokens = 1;
            one.pos = at + i;
            one.next_token = &serial_picks[i];
            if (!s->decode_window(one).ok()) std::exit(1);
        }
        check(std::equal(window_picks, window_picks + 8, serial_picks), "eight-row picks match serial picks");
        check(restore(*s, state, at), "restore after serial comparison");
    }
    const std::vector<int32_t> first = greedy(*s, lead.back(), at, 24);
    check(restore(*s, state, at), "the state goes back" + tag);
    check(save(*s, at) == state, "saved again it has the same bytes" + tag);
    const std::vector<int32_t> again = greedy(*s, lead.back(), at, 24);
    check(again == first, "the same greedy tokens after the restore" + tag);
}
}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_QWEN35_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no 27B pack (argument or BASALT_QWEN35_PACK) or no GPU\n");
        return 77;
    }
    // the pack's GGUF view, as the program opens it
    core::ModelFile file;
    std::string err;
    if (!file.open(pack, err) || !file.load_meta(err) || !file.register_gguf_view(err)) {
        std::fprintf(stderr, "%s: %s\n", pack.c_str(), err.c_str());
        return 1;
    }
    const char* want = std::getenv("BASALT_QWEN35_CARDS");
    const int cards = std::clamp(want ? std::atoi(want) : 1, 1, devices);
    const std::unique_ptr<model::ModelAdapter> a = models::qwen35::make_adapter();
    if (std::getenv("BASALT_QWEN35_COMPACT_ONLY")) {
        round_trip(*a, pack, true, cards, true);
    } else {
        round_trip(*a, pack, false, cards);
        round_trip(*a, pack, true, cards);
        if (cards == 1) round_trip(*a, pack, true, cards, true);
    }
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
