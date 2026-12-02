// CPU vs GPU probe for batches of simplified Cambio matches.
// Uses the same deterministic match kernel on both devices. The Python
// tournament engine remains the full rules implementation.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

void check(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(error));
        std::exit(1);
    }
}

__host__ __device__ uint32_t next(uint32_t &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

__host__ __device__ int points(int card) {
    const int rank = card / 4 + 1;
    if (rank <= 10) return rank;
    if (rank == 11) return 12;
    if (rank == 12) return 15;
    return card % 4 < 2 ? -1 : 20;
}

__host__ __device__ void shuffle(int *cards, int count, uint32_t &rng) {
    for (int i = count - 1; i > 0; --i) {
        const int j = next(rng) % (i + 1);
        const int temp = cards[i];
        cards[i] = cards[j];
        cards[j] = temp;
    }
}

__host__ __device__ int simulate(uint32_t rng) {
    int totals[4] = {};
    int result = 0;
    for (int round = 0; round < 32; ++round) {
        int deck[52], discards[52], hand[4][4];
        unsigned known[4] = {3, 3, 3, 3};
        int n = 52, discarded = 0;
        for (int i = 0; i < 52; ++i) deck[i] = i;
        shuffle(deck, n, rng);
        for (int seat = 0; seat < 4; ++seat)
            for (int slot = 0; slot < 4; ++slot) hand[seat][slot] = deck[--n];

        const int starter = next(rng) % 4;
        int caller = -1, last_turn = 64;
        for (int turn = 0; turn < last_turn; ++turn) {
            const int seat = (starter + turn) % 4;
            int worst = 0, estimate = -2;
            for (int slot = 0; slot < 4; ++slot) {
                if ((next(rng) & 511) == 0) known[seat] &= ~(1u << slot);
                const int held = known[seat] & (1u << slot) ? points(hand[seat][slot]) : 7;
                if (held > estimate) {
                    worst = slot;
                    estimate = held;
                }
            }
            const bool take_top = discarded && points(discards[discarded - 1]) + 4 <= estimate;
            if (!take_top && !n) {
                const int top = discards[discarded - 1];
                for (int i = 0; i < discarded - 1; ++i) deck[n++] = discards[i];
                discards[0] = top;
                discarded = 1;
                shuffle(deck, n, rng);
            }
            const int drawn = take_top ? discards[--discarded] : deck[--n];
            int outgoing = drawn;
            if (points(drawn) < estimate) {
                outgoing = hand[seat][worst];
                hand[seat][worst] = drawn;
                known[seat] |= 1u << worst;
            }
            discards[discarded++] = outgoing;

            if (caller < 0) {
                int estimate_sum = 0;
                for (int slot = 0; slot < 4; ++slot)
                    estimate_sum += known[seat] & (1u << slot) ? points(hand[seat][slot]) : 7;
                if (estimate_sum <= 9 || turn == 59) {
                    caller = seat;
                    last_turn = turn + 5;
                }
            }
        }
        int scores[4], low = 80;
        for (int seat = 0; seat < 4; ++seat) {
            scores[seat] = 0;
            for (int slot = 0; slot < 4; ++slot) scores[seat] += points(hand[seat][slot]);
            if (scores[seat] < low) low = scores[seat];
        }
        if (caller >= 0 && scores[caller] > low) scores[caller] += 10;
        int high = -100, ties = 0;
        for (int seat = 0; seat < 4; ++seat) totals[seat] += scores[seat];
        for (int seat = 0; seat < 4; ++seat) {
            if (totals[seat] > high) high = totals[seat];
            if (totals[seat] < totals[result]) result = seat;
        }
        for (int seat = 0; seat < 4; ++seat) ties += totals[seat] == totals[result];
        if (high >= 100 && ties == 1) break;
    }
    return result;
}

__host__ __device__ uint32_t match_seed(unsigned i) {
    return (i + 1u) * 2654435761u;
}

__global__ void matches(int *output, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = simulate(match_seed(i));
}

int main(int argc, char **argv) {
    const unsigned count = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 131072;
    const unsigned workers = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 12;
    if (!count || !workers) return 1;
    using clock = std::chrono::steady_clock;
    std::vector<int> cpu(count), gpu(count);
    int *device;
    check(cudaMalloc(&device, count * sizeof(int)));
    matches<<<(count + 127) / 128, 128>>>(device, count);
    check(cudaDeviceSynchronize()); // Warm up CUDA before timing.

    auto start = clock::now();
    matches<<<(count + 127) / 128, 128>>>(device, count);
    check(cudaMemcpy(gpu.data(), device, count * sizeof(int), cudaMemcpyDeviceToHost));
    const double gpu_seconds = std::chrono::duration<double>(clock::now() - start).count();
    check(cudaFree(device));

    start = clock::now();
    std::vector<std::thread> threads;
    for (unsigned worker = 0; worker < workers; ++worker) {
        threads.emplace_back([&, worker] {
            for (unsigned i = worker; i < count; i += workers) cpu[i] = simulate(match_seed(i));
        });
    }
    for (auto &thread : threads) thread.join();
    const double cpu_seconds = std::chrono::duration<double>(clock::now() - start).count();
    if (!std::equal(cpu.begin(), cpu.end(), gpu.begin())) {
        std::fprintf(stderr, "CPU/GPU winners differ.\n");
        return 2;
    }
    std::printf("%u matches, identical CPU/GPU winners\n", count);
    std::printf("GPU %.3fs (including copy), CPU %u workers %.3fs, speedup %.2fx\n",
                gpu_seconds, workers, cpu_seconds, cpu_seconds / gpu_seconds);
}
