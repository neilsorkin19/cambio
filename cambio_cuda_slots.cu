// Matched CUDA comparison of fixed reaction windows for Cambio.
#define CAMBIO_CUDA_LIBRARY
#include "cambio_cuda_study.cu"

#include <string>

__global__ void slot_games(Result *output, unsigned start, unsigned n, int policy,
                           unsigned seed, int lineup, int reaction_slots) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        output[i] = game(start + i, policy, seed, lineup, gpu_net, -1, reaction_slots);
}

static std::vector<int> parse_slots(const char *text) {
    std::vector<int> slots;
    const char *p = text;
    while (*p) {
        char *end = nullptr;
        const long value = std::strtol(p, &end, 10);
        if (end == p || value < 0 || value > 64) return {};
        slots.push_back(int(value));
        if (!*end) break;
        if (*end != ',') return {};
        p = end + 1;
        if (!*p) return {};
    }
    return slots;
}

int main(int argc, char **argv) {
    if (argc < 6 || argc > 7) {
        std::fprintf(stderr, "usage: cambio_cuda_slots fixtures seed weights.bin results.csv slots[,slots...] [lineup: 0 or 1]\n");
        return 1;
    }
    const unsigned n = std::strtoul(argv[1], nullptr, 10);
    const unsigned seed = std::strtoul(argv[2], nullptr, 10);
    const std::vector<int> slots = parse_slots(argv[5]);
    const int lineup = argc == 7 ? std::atoi(argv[6]) : 0;
    if (!n || n % 8 || slots.empty() || lineup < 0 || lineup > 1) return 1;

    Net net;
    FILE *weights = std::fopen(argv[3], "rb");
    if (!weights || std::fread(&net, sizeof(net), 1, weights) != 1) {
        std::fprintf(stderr, "Cannot read checkpoint weights.\n");
        if (weights) std::fclose(weights);
        return 1;
    }
    std::fclose(weights);
    check(cudaMemcpyToSymbol(gpu_net, &net, sizeof(net)));
    check(cudaDeviceSetLimit(cudaLimitStackSize, 4096));

    constexpr unsigned Batch = 8192;
    Result *device = nullptr;
    check(cudaMalloc(&device, Batch * sizeof(Result)));
    std::vector<Result> actual(n), baseline(n);
    FILE *report = std::fopen(argv[4], "w");
    if (!report) { check(cudaFree(device)); return 1; }
    std::fprintf(report, "slots,policy,fixture,seat,forgetting,win,score,margin,rounds,calls,failed_calls,"
                        "reaction_windows,reaction_grabs,reaction_ticks,empty_ticks,late4_grabs,late8_grabs,opportunity\n");

    const auto started = std::chrono::steady_clock::now();
    for (int slot_count : slots) {
        std::printf("Slots %d: ", slot_count);
        for (int policy = 0; policy < PolicyCount; ++policy) {
            auto &rows = policy == Rules ? baseline : actual;
            for (unsigned offset = 0; offset < n; offset += Batch) {
                const unsigned batch = std::min(Batch, n - offset);
                slot_games<<<(batch + 63) / 64, 64>>>(device, offset, batch, policy,
                                                       seed, lineup, slot_count);
                check(cudaGetLastError());
                check(cudaMemcpy(rows.data() + offset, device,
                                 batch * sizeof(Result), cudaMemcpyDeviceToHost));
            }

            int wins = 0, invalid = 0;
            for (unsigned i = 0; i < n; ++i) {
                const Result &row = rows[i], &ref = baseline[i];
                if (row.invalid || ref.invalid || row.open != ref.open) ++invalid;
                if (policy != Rules && policy != LearnedCall && !(ref.opportunity & (1 << policy)) &&
                    (row.win != ref.win || row.score != ref.score || row.margin != ref.margin))
                    ++invalid;
                if (i < 128) {
                    const Result cpu = game(i, policy, seed, lineup, net, -1, slot_count);
                    if (std::memcmp(&cpu, &row, sizeof(Result))) ++invalid;
                }
                wins += row.win;
            }
            if (invalid) {
                std::fprintf(stderr, "\n%s failed validation: %d rows at %d slots\n",
                             names[policy], invalid, slot_count);
                std::fclose(report);
                check(cudaFree(device));
                return 2;
            }
            for (unsigned i = 0; i < n; ++i) {
                const Result &row = rows[i];
                std::fprintf(report, "%d,%s,%u,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",
                    slot_count, names[policy], i, (i >> 1) & 3, i & 1, row.win, row.score,
                    row.margin, row.rounds, row.calls, row.fails, row.reaction_windows,
                    row.reaction_grabs, row.reaction_ticks, row.empty_ticks,
                    row.late4_grabs, row.late8_grabs, row.opportunity);
            }
            std::fflush(report);
            std::printf("%s %d/%u%s", names[policy], wins, n,
                        policy + 1 == PolicyCount ? "\n" : "; ");
        }
    }
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::fclose(report);
    check(cudaFree(device));
    std::printf("Completed %llu matched games on CUDA in %.2fs; CPU/GPU parity checked on 128 fixtures per policy and slot setting.\n",
        static_cast<unsigned long long>(n) * PolicyCount * slots.size(), elapsed);
    return 0;
}
