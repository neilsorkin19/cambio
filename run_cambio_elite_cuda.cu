// Paired tests of asymmetric forgetting and its recovery tactics.
#define CAMBIO_CUDA_LIBRARY
#include "cambio_cuda_study.cu"
#include <cmath>

static const char *recovery_names[] = {
    "equal recall", "worse recall", "replace within 2", "replace within 4",
    "infer location", "replace and infer", "extra peek", "pass late match",
    "replace infer and peek", "equal recall with tactics"
};

__global__ void elite_games(Result *output, unsigned offset, unsigned n, int recovery,
                            unsigned seed, int lineup) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = game(offset + i, Rules, seed, lineup, gpu_net, recovery);
}

struct PairedLoss {
    long long sum_gap = 0, ref_gap = 0, sum_delta = 0, delta2 = 0;
    long long both_gap = 0, ref_both_gap = 0, margins = 0, totals = 0;
    long long misses = 0, opponent_misses = 0, deductions = 0, switches = 0;
    int n = 0, wins = 0, ref_wins = 0, became_wins = 0, became_losses = 0;
    int big_losses = 0, both_lost = 0, failures = 0, calls = 0;

    void add(const Result &r, const Result &ref) {
        const int gap = max_i(r.margin, 0), old = max_i(ref.margin, 0);
        const int d = gap - old;
        ++n;
        wins += r.win;
        ref_wins += ref.win;
        became_wins += r.win > ref.win;
        became_losses += r.win < ref.win;
        sum_gap += gap;
        ref_gap += old;
        sum_delta += d;
        delta2 += static_cast<long long>(d) * d;
        big_losses += gap >= 15;
        if (gap && old) {
            ++both_lost;
            both_gap += gap;
            ref_both_gap += old;
        }
        margins += r.margin;
        totals += r.score;
        calls += r.calls;
        failures += r.fails;
        misses += r.own_misses;
        opponent_misses += r.other_misses;
        deductions += r.deductions;
        switches += r.switches;
    }

    void write(FILE *report, int recovery, const char *cohort, const char *reference) const {
        if (!n) return;
        const double delta = double(sum_delta) / n;
        const double interval = 1.96 * std::sqrt(std::max(0., double(delta2) / n - delta*delta) / n);
        std::fprintf(report, "%s,%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,"
                     "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                     recovery_names[recovery], cohort, reference, n, wins, ref_wins,
                     became_wins, became_losses, big_losses, both_lost, failures,
                     double(sum_gap)/n, double(ref_gap)/n, delta - interval, delta + interval,
                     both_lost ? double(both_gap)/both_lost : 0.,
                     both_lost ? double(ref_both_gap)/both_lost : 0.,
                     double(margins)/n, double(totals)/n, double(calls)/n,
                     double(misses)/n, double(opponent_misses)/n, double(deductions)/n);
    }
};

int main(int argc, char **argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: run_cambio_elite_cuda fixtures seed weights.bin summary.csv lineup\n");
        return 1;
    }
    const unsigned n = std::strtoul(argv[1], nullptr, 10);
    const unsigned seed = std::strtoul(argv[2], nullptr, 10);
    const int lineup = std::atoi(argv[5]);
    if (!n || n % 8 || lineup < 0 || lineup > 1) return 1;
    Net net;
    FILE *weights = std::fopen(argv[3], "rb");
    if (!weights || std::fread(&net, sizeof(net), 1, weights) != 1) return 1;
    std::fclose(weights);
    check(cudaMemcpyToSymbol(gpu_net, &net, sizeof(net)));
    check(cudaDeviceSetLimit(cudaLimitStackSize, 6144));
    Result *device;
    check(cudaMalloc(&device, std::min(n, 8192u) * sizeof(Result)));
    std::vector<Result> equal(n), worse(n), alternative(n);
    FILE *report = std::fopen(argv[4], "w");
    if (!report) return 1;
    std::fprintf(report, "policy,table,reference,games,wins,reference_wins,became_wins,became_losses,"
                         "losses_by_15,both_lost,failed_calls,loss_gap,reference_gap,gap_delta_lo,"
                         "gap_delta_hi,both_lost_gap,both_lost_reference_gap,signed_margin,"
                         "final_score,calls_per_game,own_forgets,other_forgets,deductions\n");
    const auto start = std::chrono::steady_clock::now();
    for (int recovery = 0; recovery < RecoveryCount; ++recovery) {
        auto &rows = recovery == EqualRecall ? equal : recovery == WorseRecall ? worse : alternative;
        for (unsigned offset = 0; offset < n; offset += 8192) {
            const unsigned batch = std::min(8192u, n - offset);
            elite_games<<<(batch + 63) / 64, 64>>>(device, offset, batch, recovery, seed, lineup);
            check(cudaGetLastError());
            check(cudaMemcpy(rows.data() + offset, device, batch * sizeof(Result), cudaMemcpyDeviceToHost));
        }
        PairedLoss versus_equal[3], versus_worse[3];
        for (unsigned i = 0; i < n; ++i) {
            const Result &row = rows[i];
            if (row.invalid || row.open != equal[i].open) {
                std::fprintf(stderr, "Invalid game for %s on fixture %u\n", recovery_names[recovery], i);
                return 2;
            }
            if (i < 384) {
                const Result cpu = game(i, Rules, seed, lineup, net, recovery);
                if (std::memcmp(&cpu, &row, sizeof(Result))) {
                    std::fprintf(stderr, "CPU/CUDA mismatch for %s on fixture %u\n", recovery_names[recovery], i);
                    return 2;
                }
            }
            versus_equal[0].add(row, equal[i]);
            versus_equal[1+(i&1)].add(row, equal[i]);
            if (recovery >= WorseRecall) {
                versus_worse[0].add(row, worse[i]);
                versus_worse[1+(i&1)].add(row, worse[i]);
            }
        }
        const char *tables[] = {"all", "physical-like", "forgetful-like"};
        for (int i = 0; i < 3; ++i) {
            versus_equal[i].write(report, recovery, tables[i], "equal recall");
            versus_worse[i].write(report, recovery, tables[i], "worse recall");
        }
        std::fflush(report);
        std::printf("%s: %d/%u wins; %.3f mean loss gap; %.1fs elapsed\n",
                    recovery_names[recovery], versus_equal[0].wins, n,
                    double(versus_equal[0].sum_gap)/n,
                    std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
        std::fflush(stdout);
    }
    std::fclose(report);
    check(cudaFree(device));
    std::printf("%llu CUDA matches complete.\n", static_cast<unsigned long long>(n) * RecoveryCount);
}
