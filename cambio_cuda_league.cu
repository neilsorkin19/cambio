// Seat-balanced CUDA league using the same simulator as the self-play trainer.
#define CAMBIO_CUDA_SELFPLAY_LIBRARY
#include "cambio_cuda_selfplay.cu"
#include <array>

constexpr int AgentCount = ProtectAgent + 1;
constexpr int PairBlock = 48;
constexpr int MixedBlock = 8;
constexpr int LeagueBatch = 1024;

struct Table {
    int seats[4];
};

__global__ void league_games(Match *results, unsigned start, unsigned size, unsigned seed,
                              Table table, bool pair) {
    const unsigned thread = threadIdx.x + blockIdx.x * blockDim.x;
    if (thread >= size) return;
    const unsigned index = start + thread;
    if (pair) {
        const int teams[] = {3, 5, 9, 6, 10, 12};
        const int team = teams[(index / 8) % 6];
        const int candidate = table.seats[0], rival = table.seats[1];
        for (int i = 0; i < 4; ++i) table.seats[i] = team & (1 << i) ? candidate : rival;
        Match result = match(index, seed, Challenger, 0, 0, 1, nullptr, table.seats);
        if (!result.invalid) {
            const int relative = (result.winner - (index & 3)) & 3;
            result.winner = (team & (1 << relative)) ? 0 : 1;
        }
        results[thread] = result;
    } else {
        Match result = match(index, seed, Challenger, 0, 0, 1, nullptr, table.seats);
        if (!result.invalid) result.winner = (result.winner - (index & 3)) & 3;
        results[thread] = result;
    }
}

bool run_table(FILE *out, Match *buffer, const Table &table, bool pair, unsigned games, unsigned seed) {
    std::array<Match, LeagueBatch> results;
    int wins[2][4] = {}, invalid[2] = {}, played[2] = {};
    for (unsigned offset = 0; offset < games; offset += LeagueBatch) {
        const unsigned size = std::min(unsigned(LeagueBatch), games - offset);
        league_games<<<(size + 63) / 64, 64>>>(buffer, offset, size, seed, table, pair);
        check(cudaGetLastError());
        check(cudaMemcpy(results.data(), buffer, size * sizeof(Match), cudaMemcpyDeviceToHost));
        for (unsigned i = 0; i < size; ++i) {
            const int memory = ((offset + i) & 4) != 0;
            ++played[memory];
            if (results[i].invalid) ++invalid[memory];
            else ++wins[memory][results[i].winner];
        }
    }
    for (int m = 0; m < 2; ++m)
        std::fprintf(out, "%s,%u,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",
            pair ? "pair" : "mixed", seed, table.seats[0], table.seats[1], table.seats[2],
            table.seats[3], m, played[m], wins[m][0], wins[m][1], wins[m][2], wins[m][3], invalid[m]);
    return !(invalid[0] || invalid[1]);
}

int main(int argc, char **argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: cambio_cuda_league pair-games mixed-games-per-table seed weights output\n");
        return 1;
    }
    const unsigned paired = std::strtoul(argv[1], nullptr, 10);
    const unsigned mixed = std::strtoul(argv[2], nullptr, 10);
    unsigned seed = std::strtoul(argv[3], nullptr, 10);
    if (!paired || paired % PairBlock || !mixed || mixed % MixedBlock) {
        std::fprintf(stderr, "Use paired games divisible by 48 and mixed games divisible by 8.\n");
        return 1;
    }
    FILE *input = std::fopen(argv[4], "rb");
    PolicyValueNet weights[ModelCount];
    int heads[ModelCount];
    if (!input || std::fread(heads, sizeof(heads), 1, input) != 1 ||
        std::fread(weights, sizeof(weights), 1, input) != 1 || std::fgetc(input) != EOF) {
        std::fprintf(stderr, "Invalid weights file.\n");
        if (input) std::fclose(input);
        return 1;
    }
    std::fclose(input);
    check(cudaMemcpyToSymbol(enabled_heads, heads, sizeof(heads)));
    check(cudaMemcpyToSymbol(models, weights, sizeof(weights)));
    check(cudaDeviceSetLimit(cudaLimitStackSize, 16384));
    FILE *out = std::fopen(argv[5], "wb");
    if (!out) { std::perror(argv[5]); return 1; }
    std::fprintf(out, "mode,seed,a,b,c,d,memory,games,win_a,win_b,win_c,win_d,invalid\n");
    Match *buffer = gpu_buffer<Match>(LeagueBatch);
    bool valid = true;
    for (int opponent = 0; opponent < AgentCount; ++opponent) {
        valid &= run_table(out, buffer, {{Challenger, opponent, -1, -1}}, true, paired, seed);
        seed += paired;
    }
    for (int a = 0; a < AgentCount; ++a)
        for (int b = a + 1; b < AgentCount; ++b)
            for (int c = b + 1; c < AgentCount; ++c)
                for (int d = c + 1; d < AgentCount; ++d) {
                    const int agents[] = {a, b, c, d};
                    // All three arrangements of the two opposite pairs. Each kernel rotates absolute seats.
                    for (int i = 1; i <= 3; ++i) {
                        int neighbors[2], index = 0;
                        for (int j = 1; j <= 3; ++j)
                            if (j != i) neighbors[index++] = agents[j];
                        // Mirror the arrangement as well, since turns run clockwise.
                        for (int mirror = 0; mirror < 2; ++mirror) {
                            valid &= run_table(out, buffer,
                                {{a, neighbors[mirror], agents[i], neighbors[1 - mirror]}}, false, mixed, seed);
                            seed += mixed;
                        }
                    }
                }
    check(cudaFree(buffer));
    const int close_error = std::fclose(out);
    std::printf("Completed league: %s\n", valid ? "zero invalid games" : "invalid games encountered");
    return !valid || close_error ? 1 : 0;
}
