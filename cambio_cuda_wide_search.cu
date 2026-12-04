// Paired full-match CUDA test: two-action keep search versus all live slots.
#define CAMBIO_CUDA_SELFPLAY_LIBRARY
#include "cambio_cuda_selfplay.cu"

struct SearchPair {
    Match binary, wide;
};

__global__ void search_width_games(SearchPair *output, unsigned start, unsigned n,
                                  unsigned seed, int budget, int horizon, int reaction_slots) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned fixture = start + i;
    output[i].binary = match(fixture, seed, Challenger, 0, budget, horizon,
                             nullptr, nullptr, false, true, false, reaction_slots);
    output[i].wide = match(fixture, seed, Challenger, 0, budget, horizon,
                           nullptr, nullptr, false, true, true, reaction_slots);
}

int main(int argc, char **argv) {
    if (argc != 8) {
        std::fprintf(stderr, "usage: cambio_cuda_wide_search fixtures seed simulations horizon weights.bin slots output.csv\n");
        return 1;
    }
    const unsigned n = std::strtoul(argv[1], nullptr, 10);
    const unsigned seed = std::strtoul(argv[2], nullptr, 10);
    const int budget = std::atoi(argv[3]);
    const int horizon = std::atoi(argv[4]);
    const int reaction_slots = std::atoi(argv[6]);
    if (!n || n % 8 || budget < 2 || horizon < 1 || reaction_slots < 0 || reaction_slots > 64) return 1;

    FILE *input = std::fopen(argv[5], "rb");
    PolicyValueNet weights[ModelCount];
    int heads[ModelCount];
    if (!input || std::fread(heads, sizeof(heads), 1, input) != 1 ||
        std::fread(weights, sizeof(weights), 1, input) != 1 || std::fgetc(input) != EOF) {
        std::fprintf(stderr, "Invalid CUDA policy weights file.\n");
        if (input) std::fclose(input);
        return 1;
    }
    std::fclose(input);
    check(cudaMemcpyToSymbol(enabled_heads, heads, sizeof(heads)));
    check(cudaMemcpyToSymbol(models, weights, sizeof(weights)));
    check(cudaDeviceSetLimit(cudaLimitStackSize, 16384));

    constexpr unsigned BatchSize = 32;
    SearchPair *device = nullptr;
    check(cudaMalloc(&device, BatchSize * sizeof(SearchPair)));
    std::vector<SearchPair> rows(n);
    FILE *report = std::fopen(argv[7], "w");
    if (!report) { check(cudaFree(device)); return 1; }
    std::fprintf(report, "fixture,seat,forgetting,slots,binary_win,wide_win,binary_winner,wide_winner,"
                         "binary_invalid,wide_invalid,wide_keep_decisions,wide_keep_actions,wide_keep_evaluations\n");
    const auto started = std::chrono::steady_clock::now();
    for (unsigned offset = 0; offset < n; offset += BatchSize) {
        const unsigned batch = std::min(BatchSize, n - offset);
        search_width_games<<<(batch + 7) / 8, 8>>>(device, offset, batch, seed,
                                                   budget, horizon, reaction_slots);
        check(cudaGetLastError());
        check(cudaMemcpy(rows.data() + offset, device, batch * sizeof(SearchPair), cudaMemcpyDeviceToHost));
    }
    int binary_wins = 0, wide_wins = 0, improvements = 0, regressions = 0, invalid = 0;
    long long wide_decisions = 0, wide_actions = 0, wide_evaluations = 0;
    for (unsigned i = 0; i < n; ++i) {
        const auto &pair = rows[i];
        const int seat = i & 3;
        if (pair.binary.invalid || pair.wide.invalid) ++invalid;
        const bool b = pair.binary.winner == seat;
        const bool w = pair.wide.winner == seat;
        binary_wins += b;
        wide_wins += w;
        improvements += !b && w;
        regressions += b && !w;
        wide_decisions += pair.wide.wide_keep_decisions;
        wide_actions += pair.wide.wide_keep_actions;
        wide_evaluations += pair.wide.wide_keep_evaluations;
        std::fprintf(report, "%u,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",
            i, seat, (i >> 2) & 1, reaction_slots, int(b), int(w),
            pair.binary.winner, pair.wide.winner, pair.binary.invalid, pair.wide.invalid,
            pair.wide.wide_keep_decisions, pair.wide.wide_keep_actions,
            pair.wide.wide_keep_evaluations);
    }
    std::fclose(report);
    check(cudaFree(device));
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::printf("Binary keep: %d/%u wins; all-slot keep: %d/%u; paired gains/losses %d/%d; invalid %d; "
                "average candidate actions %.2f, evaluations %.2f; %.2fs CUDA\n",
        binary_wins, n, wide_wins, n, improvements, regressions, invalid,
        wide_decisions ? double(wide_actions) / wide_decisions : 0.0,
        wide_decisions ? double(wide_evaluations) / wide_decisions : 0.0, seconds);
    return invalid ? 2 : 0;
}
