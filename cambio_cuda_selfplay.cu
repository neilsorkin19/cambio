// GPU self-play and matched tournaments using the CUDA Cambio rules engine.
#define CAMBIO_CUDA_LIBRARY
#include "cambio_cuda_study.cu"
#include <cmath>

constexpr int ModelCount = 4;
constexpr int SampleLimit = 48;
constexpr int InputCount = 64;
constexpr int Batch = 256;
enum AgentId {
    Bootstrap, Champion, Challenger, Archive, TightAgent, LateKingAgent,
    RulesAgent, GreedyAgent, RandomAgent, RushAgent, WaitAgent, ProtectAgent
};

struct PolicyValueNet {
    float w1[InputCount][32], b1[32], w2[32][16], b2[16], wp[16][3], bp[3], wv[16], bv;
};
__constant__ PolicyValueNet models[ModelCount];
__constant__ int enabled_heads[ModelCount];

struct Example {
    float x[InputCount], head, policy, outcome;
};
static_assert(sizeof(Example) == (InputCount + 3) * sizeof(float), "Example format changed");
struct Match {
    int winner, invalid, examples;
    int wide_keep_decisions, wide_keep_actions, wide_keep_evaluations;
};

__device__ void features(const Round &state, int player, Decision head, const Estimate &est,
                         int card, float *x) {
    const int top = state.top();
    const int highest = max_i(max_i(state.total[0], state.total[1]),
                              max_i(state.total[2], state.total[3]));
    float rival = 1000.f;
    for (int i = 0; i < 3; ++i) x[i] = i == head;
    x[3] = min_i(state.turn, 60) / 60.f;
    x[4] = ((player - state.starter) & 3) / 3.f;
    x[5] = player / 3.f;
    x[7] = est.mean / 15.f;
    x[8] = (highest - state.total[player]) / 60.f;
    // The draw head uses the public top. The keep head also sees the privately drawn card.
    x[9] = top < 0 ? 0.f : value(top) / 20.f;
    x[10] = top < 0;
    x[11] = card < 0 ? 0.f : value(card) / 20.f;
    x[12] = card < 0 ? 0.f : rank_id(card) / 13.f;
    int matches = 0;
    if (card >= 0) {
        for (Bits slots = state.known[player][player]; slots; slots &= slots - 1)
            matches += rank_id(state.hand[player][first(slots)]) == rank_id(card);
    }
    x[13] = matches / 4.f;
    x[14] = 0;
    x[15] = est.seen / 52.f;
    for (int i = 0; i < 4; ++i) {
        const int p = (player + i) & 3;
        if (i) rival = min_f(rival, est.score[p]);
        float *row = x + 16 + i * 8;
        row[0] = est.score[p] / 24.f;
        row[1] = est.unknown[p] / 4.f;
        row[2] = est.known[p] / 4.f;
        row[3] = est.hi[p] / 20.f;
        row[4] = est.lo[p] / 20.f;
        row[5] = state.total[p] / 100.f;  // Public scoreboard before this round's points.
        row[6] = p == state.caller;
        row[7] = !state.occ[p];
        const int remembered = min_i(state.rounds_seen, state.hard_memory > 1 ? 2 : 4);
        int wins = 0, calls = 0, early = 0, failed = 0;
        for (int j = 0; j < remembered; ++j) {
            const auto &round = state.history[(state.rounds_seen - 1 - j) % 4];
            wins += (round.winners & (1 << p)) != 0;
            if (round.caller == p) {
                ++calls;
                early += round.call_turn <= 8;
                failed += round.failed;
            }
        }
        float *history = x + 48 + i * 4;
        history[0] = float(wins) / max_i(1, remembered);
        history[1] = float(calls) / max_i(1, remembered);
        history[2] = float(early) / max_i(1, calls);
        history[3] = float(failed) / max_i(1, calls);
    }
    x[6] = (rival - est.score[player]) / 24.f;
}

__device__ float predict(int model, const float *x, Decision head, bool value_only) {
    const auto &net = models[model];
    float hidden[32], enriched[16];
    for (int j = 0; j < 32; ++j) hidden[j] = net.b1[j];
    for (int i = 0; i < InputCount; ++i) {
        if (x[i] != 0.f)
            for (int j = 0; j < 32; ++j) hidden[j] += net.w1[i][j] * x[i];
    }
    for (int j = 0; j < 16; ++j) enriched[j] = net.b2[j];
    for (int i = 0; i < 32; ++i) {
        if (hidden[i] > 0.f)
            for (int j = 0; j < 16; ++j) enriched[j] += net.w2[i][j] * hidden[i];
    }
    float logit = value_only ? net.bv : net.bp[head];
    for (int j = 0; j < 16; ++j)
        logit += max_f(0.f, enriched[j]) * (value_only ? net.wv[j] : net.wp[j][head]);
    return logit;
}

__device__ float sigmoid(float logit) { return 1.f / (1.f + expf(-logit)); }
__device__ float uniform(uint32_t &rng) { return (next(rng) >> 8) * (1.f / 16777216.f); }

struct DirectAgents {
    int seats[4];
    int forced = -1;
    uint32_t seed = 0;

    __device__ bool choose(Round &state, int player, Decision head, bool rule,
                           const Estimate &est, int card) {
        if (forced >= 0) {
            const bool action = forced;
            forced = -1;
            return action;
        }
        const int id = seats[player];
        if (id == RandomAgent) {
            // A separate deterministic random stream avoids dependence on hidden card identities.
            const uint32_t key = state.turn * 0x9e3779b9u + player * 0x7f4a7c15u + head;
            return mix(seed ^ key) & 1u;
        }
        if (id == RushAgent && head == CallDecision) return true;
        if (id == WaitAgent && head == CallDecision) return false;
        if (id == GreedyAgent && head != CallDecision) {
            const int slot = state.worst(player, player, est.mean);
            return value(card) < state.slot_value(player, player, slot, est.mean);
        }
        if (id == ProtectAgent && head == CallDecision) {
            if (rule) return true;
            if (state.turn < 3 || est.unknown[player] || est.score[player] > 15.f) return false;
            float rival = 1e6f, high = -1e6f;
            for (int p = 0; p < 4; ++p) {
                if (p == player) continue;
                if (state.total[p] < state.total[player] + 12) return false;
                const float projected = state.total[p] + est.score[p];
                rival = min_f(rival, projected);
                high = max_f(high, projected);
            }
            return high >= 95.f && rival - state.total[player] - est.score[player] >= 12.f;
        }
        if (id == TightAgent && head == CallDecision)
            return rule && est.score[player] + 3 * est.unknown[player] <= 1;
        if (id == LateKingAgent && head == DrawDecision && value(card) == -1)
            return state.caller >= 0 && state.slot_value(player, player, state.worst(player, player, est.mean),
                                                       est.mean) >= 4.f;
        if (id >= ModelCount || !(enabled_heads[id] & (1 << head))) return rule;
        float x[InputCount];
        features(state, player, head, est, head == KeepDecision ? card : -1, x);
        return predict(id, x, head, false) >= 0.f;
    }

    __device__ int choose_keep_action(Round &state, int player, bool rule, int suggested_slot,
                                      const Estimate &est, int card, bool pickup) {
        if (pickup) return suggested_slot;
        return choose(state, player, KeepDecision, rule, est, card)
            ? suggested_slot : -1;
    }
};

// Keep the public pile and the observer's known slots fixed. Sample other
// slots and the deck from the remaining cards. Approximate rival memory from
// observed card exposure and table recall, without reading rivals' actual recall.
__device__ void sample_world(Round &state, int observer, int drawn_card, uint32_t seed) {
    Bits seen = state.discard_ids;
    if (drawn_card >= 0) seen |= bit(drawn_card);
    for (int p = 0; p < 4; ++p)
        for (Bits slots = state.known[observer][p]; slots; slots &= slots - 1)
            seen |= bit(state.hand[p][first(slots)]);
    Byte pool[52];
    int length = 0;
    for (Bits cards = ((bit(52) - 1) & ~seen); cards; cards &= cards - 1)
        pool[length++] = Byte(first(cards));
    shuffle(pool, length, seed);
    for (int p = 0; p < 4; ++p)
        for (Bits slots = state.occ[p] & ~state.known[observer][p]; slots; slots &= slots - 1)
            state.hand[p][first(slots)] = pool[--length];
    for (int i = 0; i < state.n; ++i) state.deck[i] = pool[i];
    for (int rival = 0; rival < 4; ++rival) {
        if (rival == observer) continue;
        for (int p = 0; p < 4; ++p) {
            Bits remembered = state.exposed[rival][p];
            const int rate = (rival == p ? 3 : 8 + min_i(count(state.occ[p]), 8) * 3)
                * state.hard_memory;
            const int miss = min_i(950, rate * (state.turn - 1) / 3);
            for (Bits slots = remembered; slots; slots &= slots - 1)
                if ((next(seed) & 1023) < unsigned(miss)) remembered &= ~bit(first(slots));
            state.known[rival][p] = remembered;
        }
    }
    state.deck_rng = mix(seed ^ 0xdc3c) | 1u;
    state.race_rng = mix(seed ^ 0x53ab) | 1u;
    state.memory_rng = mix(seed ^ 0x4c37) | 1u;
}

__device__ float round_reward(const Round &state, int observer) {
    int points[4];
    state.scores(points);
    float ties = 0.f;
    for (int p = 0; p < 4; ++p) {
        if (points[p] < points[observer]) return 0.f;
        ties += points[p] == points[observer];
    }
    return 1.f / ties;
}

// Called after points and any failed-call penalty have been added to totals.
__device__ int winner_after_round(const Round &state, bool &tiebreak) {
    int high = state.total[0], winner = 0, ties = 0;
    for (int p = 1; p < 4; ++p) {
        high = max_i(high, state.total[p]);
        if (state.total[p] < state.total[winner]) winner = p;
    }
    if (high < 100 && !tiebreak) return -1;
    tiebreak = true;
    for (int p = 0; p < 4; ++p) ties += state.total[p] == state.total[winner];
    return ties == 1 ? winner : -1;
}

__device__ float finish_continuation(Round &state, int observer, DirectAgents &agents, uint32_t seed,
                                     int round_index, bool tiebreak, bool match_objective) {
    if (!match_objective) return round_reward(state, observer);
    if (!state.valid_cards()) return -1.f;
    int points[4];
    state.scores(points);
    for (int p = 0; p < 4; ++p) state.total[p] += points[p];
    state.remember_round(points);
    int winner = winner_after_round(state, tiebreak);
    for (int r = round_index + 1; winner < 0 && r < 100; ++r) {
        const int starter = (state.starter + 1) & 3;
        const unsigned round_seed = seed + r * 0x9e3779b9u;
        agents.seed = mix(round_seed ^ 0x9013c339u);
        state.init(round_seed, starter, r);
        if (!state.play(gpu_net, agents)) return -1.f;
        winner = winner_after_round(state, tiebreak);
    }
    return winner < 0 ? -1.f : float(winner == observer);
}

__device__ __noinline__ float continuation(const Round &root, int observer, Decision head, int card,
                                           int action, DirectAgents agents, uint32_t seed, int horizon,
                                           int round_index, bool tiebreak, bool match_objective,
                                           bool multi_keep = false, bool pickup = false) {
    Round state = root;
    Result scratch{};
    state.result = &scratch;
    sample_world(state, observer, head == KeepDecision ? card : -1, seed);
    const int existing = state.caller;
    if (head == CallDecision) {
        if (action) {
            state.caller = observer;
            state.call_turn = state.turn;
            state.last = 4;
        }
    } else {
        if (head == DrawDecision) {
            agents.forced = action;
            state.take_turn(observer, agents);
        } else {
            const bool keep = multi_keep ? action >= 0 : action != 0;
            const int slot = multi_keep ? action : (keep ? state.worst(observer, observer,
                               state.estimate(observer).mean) : -1);
            state.resolve_draw(observer, card, pickup, slot, keep);
        }
        if (!state.after_turn(observer, existing, gpu_net, agents))
            return finish_continuation(state, observer, agents, seed, round_index, tiebreak, match_objective);
    }
    int player = (observer + 1) & 3;
    while (match_objective || horizon-- > 0) {
        if (!state.next_player(player))
            return finish_continuation(state, observer, agents, seed, round_index, tiebreak, match_objective);
        if (match_objective && state.turn >= 400) return -1.f;
        ++state.turn;
        const int caller = state.caller;
        state.forget();
        state.take_turn(player, agents);
        if (!state.after_turn(player, caller, gpu_net, agents))
            return finish_continuation(state, observer, agents, seed, round_index, tiebreak, match_objective);
        player = (player + 1) & 3;
    }
    if (!state.next_player(player)) return round_reward(state, observer);
    const Estimate estimate = state.estimate(observer);
    float x[InputCount];
    features(state, observer, CallDecision, estimate, -1, x);
    return sigmoid(predict(agents.seats[observer], x, CallDecision, true));
}

struct SearchAgents {
    DirectAgents direct;
    int focal, budget, horizon, round_index, seen = 0;
    uint32_t rng;
    Example *examples;
    bool match_objective = false, tiebreak = false;
    bool wide_keep = false;

    __device__ __noinline__ bool choose(Round &state, int player, Decision head, bool rule,
                                       const Estimate &est, int card) {
        if (player != focal || !budget)
            return direct.choose(state, player, head, rule, est, card);
        const int id = direct.seats[player];
        float x[InputCount];
        features(state, player, head, est, head == KeepDecision ? card : -1, x);
        float prior = (enabled_heads[id] & (1 << head))
            ? sigmoid(predict(id, x, head, false)) : (rule ? .8f : .2f);
        // A small uniform mixture keeps both choices open when a head saturates.
        prior = .05f + .9f * prior;
        int visits[2] = {};
        float rewards[2] = {};
        const uint32_t first_deal = next(rng) | 1u;
        for (int i = 0; i < budget; ++i) {
            int action = i;
            if (i >= 2) {
                const float exploration = 1.2f * sqrtf(float(i));
                const float a = rewards[0] / visits[0] + exploration * (1.f - prior) / (1 + visits[0]);
                const float b = rewards[1] / visits[1] + exploration * prior / (1 + visits[1]);
                action = b > a;
            }
            const float reward = continuation(state, player, head, card, action, direct,
                i < 2 ? first_deal : (next(rng) | 1u), horizon, round_index, tiebreak, match_objective);
            if (reward < 0.f) {
                state.result->invalid = 1;
                return direct.choose(state, player, head, rule, est, card);
            }
            rewards[action] += reward;
            ++visits[action];
        }
        const float target = float(visits[1]) / budget;
        if (examples) {
            const int index = seen < SampleLimit ? seen : int(next(rng) % (seen + 1));
            ++seen;
            if (index < SampleLimit) {
                Example &sample = examples[index];
                for (int j = 0; j < InputCount; ++j) sample.x[j] = x[j];
                sample.head = float(head);
                sample.policy = target;
                sample.outcome = float(round_index);
            }
            return uniform(rng) < target;
        }
        if (visits[1] != visits[0]) return visits[1] > visits[0];
        const float a = rewards[0] / visits[0], b = rewards[1] / visits[1];
        return a == b ? prior >= .5f : b > a;
    }

    __device__ int choose_keep_action(Round &state, int player, bool rule, int suggested_slot,
                                      const Estimate &est, int card, bool pickup) {
        if (pickup && !wide_keep) return suggested_slot;
        if (player != focal || !budget || !wide_keep) {
            const bool keep = player == focal
                ? choose(state, player, KeepDecision, rule, est, card)
                : direct.choose(state, player, KeepDecision, rule, est, card);
            return pickup || keep ? suggested_slot : -1;
        }

        int actions[53], action_count = 0;
        if (!pickup) actions[action_count++] = -1;  // Decline the deck card.
        for (Bits slots = state.occ[player]; slots && action_count < 53; slots &= slots - 1)
            actions[action_count++] = first(slots);
        if (!action_count) return -1;

        const int simulations = max_i(budget, action_count);
        float x[InputCount];
        features(state, player, KeepDecision, est, card, x);
        float keep_prior = (enabled_heads[direct.seats[player]] & (1 << KeepDecision))
            ? sigmoid(predict(direct.seats[player], x, KeepDecision, false))
            : (rule ? .8f : .2f);
        keep_prior = .05f + .9f * keep_prior;

        float priors[53] = {};
        float total_weight = 0.f;
        for (int i = 0; i < action_count; ++i) {
            if (pickup) priors[i] = actions[i] == suggested_slot ? 2.f : 1.f;
            else if (actions[i] < 0) priors[i] = 1.f - keep_prior;
            else priors[i] = keep_prior * (actions[i] == suggested_slot ? 2.f : 1.f);
            total_weight += priors[i];
        }
        for (int i = 0; i < action_count; ++i) {
            priors[i] /= total_weight;
        }

        int visits[53] = {};
        float rewards[53] = {};
        const uint32_t first_deal = next(rng) | 1u;
        for (int i = 0; i < simulations; ++i) {
            int action_index = i < action_count ? i : 0;
            if (i >= action_count) {
                float best = -1e30f;
                const float exploration = 1.2f * sqrtf(float(i));
                for (int candidate = 0; candidate < action_count; ++candidate) {
                    const float score = rewards[candidate] / visits[candidate]
                        + exploration * priors[candidate] / (1 + visits[candidate]);
                    if (score > best) { best = score; action_index = candidate; }
                }
            }
            const float reward = continuation(state, player, KeepDecision, card,
                actions[action_index], direct, i < action_count ? first_deal : (next(rng) | 1u),
                horizon, round_index, tiebreak, match_objective, true, pickup);
            if (reward < 0.f) {
                state.result->invalid = 1;
                return direct.choose_keep_action(state, player, rule, suggested_slot, est, card, pickup);
            }
            rewards[action_index] += reward;
            ++visits[action_index];
        }

        int selected = 0;
        int kept = 0;
        for (int i = 0; i < action_count; ++i) {
            if (actions[i] >= 0) kept += visits[i];
            if (visits[i] > visits[selected] ||
                (visits[i] == visits[selected] && rewards[i] * visits[selected] > rewards[selected] * visits[i]) ||
                (visits[i] == visits[selected] && rewards[i] * visits[selected] == rewards[selected] * visits[i]
                 && priors[i] > priors[selected])) selected = i;
        }
        ++state.result->wide_keep_decisions;
        state.result->wide_keep_actions += action_count;
        state.result->wide_keep_evaluations += simulations;

        if (examples) {
            const int index = seen < SampleLimit ? seen : int(next(rng) % (seen + 1));
            ++seen;
            if (index < SampleLimit) {
                Example &sample = examples[index];
                for (int j = 0; j < InputCount; ++j) sample.x[j] = x[j];
                sample.head = float(KeepDecision);
                sample.policy = pickup ? 1.f : float(kept) / simulations;
                sample.outcome = float(round_index);
            }
            int draw = int(uniform(rng) * simulations), cumulative = 0;
            for (int i = 0; i < action_count; ++i) {
                cumulative += visits[i];
                if (draw < cumulative) return actions[i];
            }
        }
        return actions[selected];
    }
};

__device__ Match match(unsigned index, unsigned seed, int candidate, int lineup,
                       int budget, int horizon, Example *examples, const int *table = nullptr,
                       bool expanded = false, bool match_objective = false,
                       bool wide_keep = false, int reaction_slots = 0) {
    Result result{};
    Round state{};
    state.policy = Rules;
    state.focal = index & 3;
    state.hard_memory = index & 4 ? 3 : 1;
    state.result = &result;
    state.uniform_rules = table != nullptr || expanded;
    state.track_history = match_objective || table != nullptr;
    state.reaction_slots = reaction_slots;
    const unsigned game_seed = mix(index + seed);
    const int starter = mix(game_seed ^ 0x50cc3u) & 3;
    SearchAgents agents{ {}, state.focal, budget, horizon, 0, 0,
                        mix(game_seed ^ 0x35acd3u) | 1u, examples };
    agents.match_objective = match_objective;
    agents.wide_keep = wide_keep;
    const int rotation = (index / 8) % 3;
    const int variety = (index / 24) % 6;
    const int study[6][3] = {
        {Champion, Champion, Champion}, {Bootstrap, Archive, Champion},
        {Bootstrap, ProtectAgent, LateKingAgent}, {Champion, TightAgent, RulesAgent},
        {Archive, WaitAgent, GreedyAgent}, {Archive, RandomAgent, RushAgent},
    };
    const int gauntlet[6][3] = {
        {Bootstrap, ProtectAgent, LateKingAgent}, {Bootstrap, TightAgent, RulesAgent},
        {Bootstrap, LateKingAgent, WaitAgent}, {Bootstrap, TightAgent, ProtectAgent},
        {Bootstrap, GreedyAgent, RulesAgent}, {Bootstrap, LateKingAgent, RulesAgent},
    };
    for (int p = 0; p < 4; ++p) {
        const int relative = (p - state.focal) & 3;
        const int mixed[] = {Bootstrap, TightAgent, LateKingAgent};
        const int league[] = {Champion, Archive, Bootstrap};
        if (table) agents.direct.seats[p] = table[relative];
        else if (!relative) agents.direct.seats[p] = candidate;
        else if (expanded && examples) agents.direct.seats[p] = study[variety][(relative - 1 + rotation) % 3];
        else if (expanded && lineup == 1)
            agents.direct.seats[p] = gauntlet[variety][(relative - 1 + rotation) % 3];
        else if (examples && (index & 8) == 0) agents.direct.seats[p] = Champion;
        else if (examples) agents.direct.seats[p] = league[(relative - 1 + rotation) % 3];
        else if (lineup == 0) agents.direct.seats[p] = Champion;
        else agents.direct.seats[p] = mixed[(relative - 1 + rotation) % 3];
    }
    float outcomes[100];
    bool tiebreak = false;
    for (int r = 0; r < 100; ++r) {
        agents.round_index = r;
        agents.tiebreak = tiebreak;
        const unsigned round_seed = game_seed + r * 0x9e3779b9u;
        agents.direct.seed = mix(round_seed ^ 0x9013c339u);
        state.init(round_seed, (starter + r) & 3, r);
        if (!state.play(gpu_net, agents) || result.invalid) return {-1, 1, 0};
        if (examples && !match_objective) outcomes[r] = round_reward(state, state.focal);
        const int winner = winner_after_round(state, tiebreak);
        if (winner < 0) continue;
        const int size = min_i(agents.seen, SampleLimit);
        if (examples) {
            for (int i = 0; i < size; ++i) examples[i].outcome = match_objective
                ? float(winner == state.focal) : outcomes[int(examples[i].outcome)];
        }
        return {winner, 0, size, result.wide_keep_decisions,
                result.wide_keep_actions, result.wide_keep_evaluations};
    }
    return {-1, 1, 0};
}

__global__ void self_play(Match *results, Example *examples, unsigned start, unsigned n,
                          unsigned seed, int budget, int horizon, bool expanded, bool match_objective) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) results[i] = match(start + i, seed, Champion, 0, budget, horizon,
                                  examples + size_t(i) * SampleLimit, nullptr, expanded, match_objective);
}

struct Pair { Match challenger, champion; };
__global__ void tournament(Pair *results, unsigned start, unsigned n, unsigned seed,
                           int lineup, int budget, int horizon, bool expanded, bool match_objective) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    results[i] = {match(start + i, seed, Challenger, lineup, budget, horizon, nullptr, nullptr, expanded, match_objective),
                  match(start + i, seed, Champion, lineup, budget, horizon, nullptr, nullptr, expanded, match_objective)};
}

template <class T>
T *gpu_buffer(size_t count) {
    T *data = nullptr;
    check(cudaMalloc(&data, count * sizeof(T)));
    return data;
}

#ifndef CAMBIO_CUDA_SELFPLAY_LIBRARY
int main(int argc, char **argv) {
    if (argc != 9 && argc != 10) {
        std::fprintf(stderr, "usage: cambio_cuda_selfplay train|arena|train-league|arena-league games seed simulations horizon weights output batch [match]\n");
        return 1;
    }
    const bool expanded = std::strcmp(argv[1], "train-league") == 0 || std::strcmp(argv[1], "arena-league") == 0;
    const bool train = std::strcmp(argv[1], "train") == 0 || std::strcmp(argv[1], "train-league") == 0;
    const bool match_objective = argc == 10 && std::strcmp(argv[9], "match") == 0;
    if (argc == 10 && !match_objective) return 1;
    const unsigned n = std::strtoul(argv[2], nullptr, 10), seed = std::strtoul(argv[3], nullptr, 10);
    const int budget = std::atoi(argv[4]), horizon = std::atoi(argv[5]), batch = std::atoi(argv[8]);
    if ((!train && !expanded && std::strcmp(argv[1], "arena") != 0) || !n ||
        budget < 0 || budget == 1 || (train && budget == 0) || horizon < 1 ||
        batch < 32 || batch > Batch * 16) return 1;
    FILE *input = std::fopen(argv[6], "rb");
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
    // Search copies the round state onto the thread's stack before rolling it out.
    check(cudaDeviceSetLimit(cudaLimitStackSize, 16384));
    FILE *output = std::fopen(argv[7], "wb");
    if (!output) { std::perror(argv[7]); return 1; }
    int invalid = 0;
    long long samples = 0;
    if (train) {
        auto *gpu_results = gpu_buffer<Match>(batch);
        auto *gpu_examples = gpu_buffer<Example>(batch * SampleLimit);
        std::vector<Match> results(batch);
        std::vector<Example> examples(batch * SampleLimit);
        for (unsigned start = 0; start < n; start += batch) {
            const unsigned size = std::min(unsigned(batch), n - start);
            self_play<<<(size + 63) / 64, 64>>>(gpu_results, gpu_examples, start, size, seed, budget, horizon, expanded, match_objective);
            check(cudaGetLastError());
            check(cudaMemcpy(results.data(), gpu_results, size * sizeof(Match), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(examples.data(), gpu_examples, size * SampleLimit * sizeof(Example), cudaMemcpyDeviceToHost));
            for (unsigned i = 0; i < size; ++i) {
                invalid += results[i].invalid;
                const int count = results[i].examples;
                if (std::fwrite(examples.data() + i * SampleLimit, sizeof(Example), count, output) != count)
                    return 1;
                samples += count;
            }
        }
        check(cudaFree(gpu_examples));
        check(cudaFree(gpu_results));
        std::printf("%u games, %lld decisions, %d invalid\n", n, samples, invalid);
    } else {
        auto *gpu_results = gpu_buffer<Pair>(batch);
        std::vector<Pair> results(batch);
        std::fprintf(output, "lineup,fixture,challenger_win,champion_win\n");
        for (int lineup = 0; lineup < 2; ++lineup) {
            for (unsigned start = 0; start < n; start += batch) {
                const unsigned size = std::min(unsigned(batch), n - start);
                tournament<<<(size + 63) / 64, 64>>>(gpu_results, start, size,
                    seed + (1u << 20) * lineup, lineup, budget, horizon, expanded, match_objective);
                check(cudaGetLastError());
                check(cudaMemcpy(results.data(), gpu_results, size * sizeof(Pair), cudaMemcpyDeviceToHost));
                for (unsigned i = 0; i < size; ++i) {
                    const auto &pair = results[i];
                    const unsigned fixture = start + i, focal = fixture & 3;
                    invalid += pair.challenger.invalid + pair.champion.invalid;
                    std::fprintf(output, "%d,%u,%d,%d\n", lineup, fixture,
                        pair.challenger.winner == int(focal), pair.champion.winner == int(focal));
                }
            }
        }
        check(cudaFree(gpu_results));
        std::printf("%llu arena games, %d invalid\n", 4ull * n, invalid);
    }
    const int close_error = std::fclose(output);
    return invalid || close_error ? 1 : 0;
}
#endif
