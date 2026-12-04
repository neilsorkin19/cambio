// Paired policy experiments in a CUDA implementation of Cambio.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <intrin.h>
#include <vector>

#define HD __host__ __device__
using Bits = unsigned long long;
using Byte = unsigned char;

enum Policy {
    Rules, Tight, Loose, RushLead, ProtectFinish, PeekOverFace, KeepOverPeek,
    PassLate, GrabLate, RedEarly, RedAfterCall, LearnedCall, PolicyCount
};
enum Recovery {
    EqualRecall, WorseRecall, ReplaceTwo, ReplaceFour, Reconstruct,
    ReplaceAndReconstruct, ExtraPeek, PassCostlyMatch, CombineAndPeek,
    EqualPrepared, RecoveryCount
};
static const char *names[] = {"rules", "tight-call", "loose-call", "rush-lead",
    "protect-finish", "peek-over-face", "keep-over-peek", "pass-late-match",
    "grab-late-match", "red-early", "red-after-call", "learned-call"};

struct Net {
    float w1[48][32], b1[32], w2[32][16], b2[16], call[16], bias;
};
__constant__ Net gpu_net;

HD int max_i(int a, int b) { return a > b ? a : b; }
HD int min_i(int a, int b) { return a < b ? a : b; }
HD float max_f(float a, float b) { return a > b ? a : b; }
HD float min_f(float a, float b) { return a < b ? a : b; }
HD Bits bit(int p) { return 1ull << p; }
HD int first(Bits mask) {
#if defined(__CUDA_ARCH__)
    return __ffsll(mask) - 1;
#else
    unsigned long i;
    _BitScanForward64(&i, mask);
    return int(i);
#endif
}
HD int count(Bits mask) {
#if defined(__CUDA_ARCH__)
    return __popcll(mask);
#else
    return int(__popcnt64(mask));
#endif
}
HD int rank_id(int card) { return card / 4 + 1; }
HD int value(int card) {
    const int r = rank_id(card);
    if (r <= 10) return r;
    if (r == 11) return 12;
    if (r == 12) return 15;
    return card % 4 < 2 ? -1 : 20;
}
HD uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
HD uint32_t next(uint32_t &rng) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    return rng ^= rng << 5;
}
HD void shuffle(Byte *deck, int n, uint32_t &rng) {
    for (int i = n - 1; i > 0; --i) {
        const int j = next(rng) % (i + 1);
        const Byte tmp = deck[i];
        deck[i] = deck[j];
        deck[j] = tmp;
    }
}

struct Result {
    int win, score, rounds, calls, fails, open, switches, opportunity, invalid;
    int margin, own_misses, other_misses, deductions;
    int reaction_windows, reaction_grabs, reaction_ticks, empty_ticks;
    int late4_grabs, late8_grabs;
    int wide_keep_decisions, wide_keep_actions, wide_keep_evaluations;
};

struct Estimate {
    float mean, score[4], hi[4], lo[4];
    int unknown[4], known[4], seen;
};

struct Action {
    int player = -1, slot = -1;
};

enum Decision { DrawDecision, KeepDecision, CallDecision };

struct RuleDecisions {
    template <class State>
    HD bool choose(State &, int, Decision, bool rule, const Estimate &, int) { return rule; }
    template <class State>
    HD int choose_keep_action(State &, int, bool keep, int slot, const Estimate &, int, bool pickup) {
        return pickup || keep ? slot : -1;
    }
};

struct Round {
    Byte deck[52], pile[52], hand[4][52];
    Bits occ[4], known[4][4], discard_ids;
    Bits exposed[4][4];  // Seen at least once, regardless of subsequent forgetting.
    int total[4], n, size, owner, stack, caller, last, turn, starter;
    int focal, policy, hard_memory, lineup;
    int reaction_slots = 0;
    bool uniform_rules = false;
    bool track_history = false;
    struct PublicRound {
        int winners, caller, call_turn;
        bool failed;
    };
    PublicRound history[4];
    int rounds_seen = 0, call_turn = 0;
    int recovery = -1;
    uint32_t recall_seed;
    Bits loose = 0, locations[52];
    uint32_t deck_rng, race_rng, memory_rng;
    Result *result;

    HD void init(uint32_t seed, int start, int index) {
        n = 52;
        size = 0;
        discard_ids = 0;
        caller = owner = -1;
        last = -1;
        turn = 0;
        call_turn = 0;
        stack = 0;
        starter = start;
        deck_rng = mix(seed ^ 0xca2911a1u) | 1u;
        race_rng = mix(seed ^ 0xa188ae91u) | 1u;
        memory_rng = mix(seed ^ 0x31acc0b3u) | 1u;
        recall_seed = memory_rng;
        loose = 0;
        for (int card = 0; card < 52; ++card) deck[card] = Byte(card);
        shuffle(deck, n, deck_rng);
        for (int p = 0; p < 4; ++p) {
            occ[p] = 15;
            for (int q = 0; q < 4; ++q) known[p][q] = exposed[p][q] = p == q ? 3 : 0;
            for (int s = 0; s < 4; ++s) hand[p][s] = deck[--n];
        }
        if (index == 0) result->open = value(hand[focal][0]) + value(hand[focal][1]);
    }

    HD int top() const { return size ? pile[size - 1] : -1; }
    HD int observers(int p, int s, bool remembered = true) const {
        int mask = 0;
        for (int q = 0; q < 4; ++q)
            if ((remembered ? known[q][p] : exposed[q][p]) & bit(s)) mask |= 1 << q;
        return mask;
    }
    HD void observe(int p, int s, int mask, int public_mask) {
        for (int q = 0; q < 4; ++q) {
            if (mask & (1 << q)) known[q][p] |= bit(s);
            else known[q][p] &= ~bit(s);
            if (public_mask & (1 << q)) exposed[q][p] |= bit(s);
            else exposed[q][p] &= ~bit(s);
        }
    }
    HD void peek(int observer, int p, int s) {
        known[observer][p] |= bit(s);
        exposed[observer][p] |= bit(s);
    }
    HD void discard(int card) {
        pile[size++] = Byte(card);
        discard_ids |= bit(card);
        loose &= ~bit(card);
    }
    HD bool replenish() {
        if (!n && size > 1) {
            n = size - 1;
            for (int i = 0; i < n; ++i) deck[i] = pile[i];
            pile[0] = pile[size - 1];
            size = 1;
            discard_ids = bit(pile[0]);
            shuffle(deck, n, deck_rng);
        }
        return n != 0;
    }
    HD int remove(int p, int s) {
        occ[p] &= ~bit(s);
        observe(p, s, 0, 0);
        return hand[p][s];
    }
    HD void gift(int p, int card, int mask, int public_mask, int from, int source_slot) {
        const int slot = first(~occ[p]);
        // A correct match and its gift never increase the total of 16 occupied slots.
        if (loose) move_clues(from, source_slot, p, slot, false);
        hand[p][slot] = Byte(card);
        occ[p] |= bit(slot);
        observe(p, slot, mask, public_mask);
    }
    HD void swap(int p, int s, int q, int t) {
        if (loose) move_clues(p, s, q, t, true);
        const int a = observers(p, s), b = observers(q, t);
        const int public_a = observers(p, s, false), public_b = observers(q, t, false);
        const Byte tmp = hand[p][s];
        hand[p][s] = hand[q][t];
        hand[q][t] = tmp;
        observe(p, s, b, public_b);
        observe(q, t, a, public_a);
    }
    HD void forget() {
        if (recovery >= 0) {
            forget_elite();
            return;
        }
        for (int p = 0; p < 4; ++p) {
            const int rival_rate = 8 + min_i(count(occ[p]), 8) * 3;
            for (int q = 0; q < 4; ++q) {
                const int rate = (q == p ? 3 : rival_rate) * hard_memory;
                for (Bits mask = known[q][p]; mask; mask &= mask - 1) {
                    const int s = first(mask);
                    if ((next(memory_rng) & 1023) < uint32_t(rate)) known[q][p] &= ~bit(s);
                }
            }
        }
    }
    HD bool reconstructs() const {
        return recovery == Reconstruct || recovery == ReplaceAndReconstruct ||
               recovery == CombineAndPeek || recovery == EqualPrepared;
    }
    HD void move_clues(int p, int s, int q, int t, bool swap_slots) {
        const Bits a = bit(p * 16 + s), b = bit(q * 16 + t);
        for (Bits ids = loose; ids; ids &= ids - 1) {
            Bits &places = locations[first(ids)];
            const Bits moved = (places & a ? b : 0) | (swap_slots && (places & b) ? a : 0);
            places = (places & ~(a | b)) | moved;
        }
    }
    HD void clear_location(int p, int s) {
        const Bits place = bit(p * 16 + s);
        for (Bits ids = loose; ids; ids &= ids - 1) locations[first(ids)] &= ~place;
    }
    HD void forget_elite() {
        for (int p = 0; p < 4; ++p) {
            const int rival_rate = 8 + min_i(count(occ[p]), 8) * 3;
            for (int q = 0; q < 4; ++q) {
                const bool worse = q == focal && recovery != EqualRecall && recovery != EqualPrepared;
                const int rate = (q == p ? 3 : rival_rate) * (worse ? 3 : 2);
                Bits misses = 0;
                for (Bits mask = known[q][p]; mask; mask &= mask - 1) {
                    const int s = first(mask);
                    // The same draw is used for a given slot even when earlier memories differ.
                    const uint32_t trial = mix(recall_seed ^ (turn * 0x9e3779b9u)
                                              ^ ((q*64 + p*16 + s) * 0x85ebca6bu));
                    if ((trial & 2047) < uint32_t(rate)) misses |= bit(s);
                }
                known[q][p] &= ~misses;
                if (q != focal || !misses) continue;
                if (p == q) result->own_misses += count(misses);
                else result->other_misses += count(misses);
                if (!reconstructs()) continue;
                const Bits candidates = (occ[p] & ~known[q][p]) << (p * 16);
                for (Bits cards = misses; cards; cards &= cards - 1) {
                    const int card = hand[p][first(cards)];
                    locations[card] = candidates;
                    loose |= bit(card);
                }
            }
        }
        recover_clues();
    }
    HD void recover_clues() {
        if (!loose) return;
        Bits available = 0;
        for (int p = 0; p < 4; ++p) {
            available |= (occ[p] & ~known[focal][p]) << (p * 16);
            for (Bits mask = known[focal][p]; mask; mask &= mask - 1)
                loose &= ~bit(hand[p][first(mask)]);
        }
        bool progress;
        do {
            progress = false;
            for (Bits ids = loose; ids; ids &= ids - 1) {
                const int card = first(ids);
                Bits &places = locations[card];
                places &= available;
                if (!places) loose &= ~bit(card);
                else if (!(places & (places - 1))) {
                    const int position = first(places), p = position / 16, s = position % 16;
                    // Check simulation correctness. This card identity is deduced above.
                    if (hand[p][s] != card) {
                        result->invalid = 1;
                        loose &= ~bit(card);
                        continue;
                    }
                    known[focal][p] |= bit(s);
                    loose &= ~bit(card);
                    available &= ~places;
                    ++result->deductions;
                    progress = true;
                }
            }
        } while (progress);
    }
    HD Estimate estimate(int observer) const {
        Estimate est{};
        Bits seen = discard_ids;
        int seen_value = 0;
        for (int p = 0; p < 4; ++p) {
            const Bits mask = known[observer][p];
            est.known[p] = count(mask);
            est.unknown[p] = count(occ[p] & ~mask);
            est.hi[p] = -1;
            est.lo[p] = 21;
            for (Bits cards = mask; cards; cards &= cards - 1) {
                const int c = hand[p][first(cards)];
                const int v = value(c);
                seen |= bit(c);
                est.score[p] += v;
                est.hi[p] = max_f(est.hi[p], v);
                est.lo[p] = min_f(est.lo[p], v);
            }
            if (!mask) est.hi[p] = est.lo[p] = 0;
        }
        for (Bits cards = seen; cards; cards &= cards - 1) seen_value += value(first(cards));
        est.seen = count(seen);
        est.mean = est.seen == 52 ? 366.f / 52 : (366.f - seen_value) / (52 - est.seen);
        for (int p = 0; p < 4; ++p) est.score[p] += est.unknown[p] * est.mean;
        return est;
    }
    HD float slot_value(int observer, int p, int s, float mean) const {
        return (known[observer][p] & bit(s)) ? float(value(hand[p][s])) : mean;
    }
    HD int worst(int observer, int p, float mean) const {
        int selected = -1;
        float high = -30;
        bool unknown = false;
        for (Bits cards = occ[p]; cards; cards &= cards - 1) {
            const int s = first(cards);
            const bool new_unknown = !(known[observer][p] & bit(s));
            const float v = new_unknown ? mean : float(value(hand[p][s]));
            if (v > high || (v == high && new_unknown && !unknown)) {
                selected = s;
                high = v;
                unknown = new_unknown;
            }
        }
        return selected;
    }
    HD bool match_known(int observer, int p, int r) const {
        for (Bits cards = known[observer][p]; cards; cards &= cards - 1)
            if (rank_id(hand[p][first(cards)]) == r) return true;
        return false;
    }
    HD int threat(int player, const Estimate &est, int exclude) const {
        int selected = -1;
        float best = 1e6f;
        for (int shift = 1; shift < 4; ++shift) {
            const int p = (player + shift) & 3;
            if (occ[p] && !(exclude & (1 << p))) {
                const float priority = total[p] + est.score[p] - (p == caller ? 10000 : 0);
                if (priority < best) {
                    best = priority;
                    selected = p;
                }
            }
        }
        return selected;
    }
    HD Action power_target(int player, int r, const Estimate &est, float worst_value) const {
        int exclude = 0;
        Action low, unknown;
        float low_value = r == 13 ? 30.f : worst_value;
        for (int i = 0; i < 3; ++i) {
            const int p = threat(player, est, exclude);
            if (p < 0) break;
            exclude |= 1 << p;
            const Bits missing = occ[p] & ~known[player][p];
            if (missing && unknown.player < 0) unknown = {p, first(missing)};
            if (r == 12 && missing) return unknown;
            for (Bits slots = r == 13 ? known[player][p] : occ[p]; slots; slots &= slots - 1) {
                const int s = first(slots);
                const float v = slot_value(player, p, s, est.mean);
                if (v < low_value) {
                    low_value = v;
                    low = {p, s};
                }
            }
        }
        if (r == 13 && unknown.player >= 0 && !(low_value <= 2 && low_value < worst_value))
            return unknown;
        return r == 12 ? Action{} : low;
    }
    HD bool switch_action(int player, Policy variant, bool baseline, bool alternate) {
        if (player != focal || baseline == alternate) return baseline;
        result->opportunity |= 1 << variant;
        if (policy != variant) return baseline;
        ++result->switches;
        return alternate;
    }
    HD Action nominate(int player) {
        if (!occ[player]) return {};
        const int r = rank_id(top());
        bool possible = match_known(player, player, r);
        if (owner == player) {
            for (int p = 0; p < 4; ++p)
                if (p != player && match_known(player, p, r)) possible = true;
        }
        if (!possible || !occ[owner]) return {};
        const Estimate est = estimate(player);
        const int gift_slot = worst(player, owner, est.mean);
        float transfer = slot_value(player, owner, gift_slot, est.mean);
        if (owner != player && est.unknown[owner])
            transfer = max_f(transfer, min_f(20, est.mean + 5));
        Action selected;
        float best = 0;
        for (Bits slots = known[player][player]; slots; slots &= slots - 1) {
            const int s = first(slots), c = hand[player][s];
            if (rank_id(c) != r) continue;
            float gain = value(c);
            if (owner != player && stack >= 2) {
                if (player == focal && recovery == PassCostlyMatch) continue;
                const bool normal = gain > transfer;
                bool allowed = switch_action(player, PassLate, normal, false);
                if (policy != PassLate || player != focal)
                    allowed = switch_action(player, GrabLate, normal, gain > 0);
                if (!allowed) continue;
                gain = max_f(.01f, gain - transfer);
            }
            if (gain > best) { best = gain; selected = {player, s}; }
        }
        if (owner == player && transfer > 0) {
            int exclude = 0;
            for (int i = 0; i < 3; ++i) {
                const int p = threat(player, est, exclude);
                if (p < 0) break;
                exclude |= 1 << p;
                for (Bits slots = known[player][p]; slots; slots &= slots - 1) {
                    const int s = first(slots), c = hand[p][s];
                    if (rank_id(c) != r) continue;
                    const float gain = transfer + .55f * (transfer - value(c)) + (p == caller);
                    if (gain > best) { best = gain; selected = {p, s}; }
                }
            }
        }
        return selected;
    }
    HD void grab(int player, Action a) {
        const bool needs_gift = player != a.player || (a.player != owner && stack >= 2);
        discard(remove(a.player, a.slot));
        ++stack;
        if (needs_gift) {
            const int s = worst(owner, owner, estimate(owner).mean);
            const int mask = observers(owner, s);
            const int public_mask = observers(owner, s, false);
            const int card = remove(owner, s);
            gift(a.player, card, mask, public_mask, owner, s);
        }
        if (caller >= 0 && !occ[caller]) {
            caller = -1;
            last = -1;
        }
        if (result) ++result->reaction_grabs;
    }
    HD void power(int player, int card, bool defer_queen_match = false) {
        if (!occ[player]) return;
        const int r = rank_id(card);
        if (r <= 9) {
            const Bits slots = occ[player] & ~known[player][player];
            if (slots) peek(player, player, first(slots));
            return;
        }
        const Estimate est = estimate(player);
        const int slot = worst(player, player, est.mean);
        const float v = slot_value(player, player, slot, est.mean);
        const Action target = power_target(player, r, est, v);
        if (target.player < 0) return;
        if (r <= 11) {
            swap(player, slot, target.player, target.slot);
        } else {
            peek(player, target.player, target.slot);
            const int shown = hand[target.player][target.slot];
            if (r == 13 && v > value(shown)) swap(player, slot, target.player, target.slot);
            if (r == 12 && !defer_queen_match && rank_id(shown) == 12) {
                const Action proposal = nominate(player);
                if (proposal.player == target.player && proposal.slot == target.slot)
                    grab(player, proposal);
            }
        }
    }
    HD void resolve(int player, int card) {
        ++result->reaction_windows;
        if (reaction_slots > 0) {
            const bool has_power = card >= 0 && rank_id(card) >= 7 && value(card) != -1;
            const int power_slot = reaction_slots == 1 ? 0 : 1;
            for (int slot = 0; slot < reaction_slots; ++slot) {
                recover_clues();
                if (has_power && slot == power_slot)
                    power(player, card, true);

                Action selected;
                int best_time = 1 << 29;
                for (int p = 0; p < 4; ++p) {
                    const Action proposal = nominate(p);
                    if (proposal.player < 0) continue;
                    const int reach = p == proposal.player ? 210 : 380;
                    const int noise = int(next(race_rng) % 113) - 56;
                    const int arrival = 180 + reach + 12 * (proposal.slot / 2) + noise
                        - (slot == 0 && p == player ? 120 : 0);
                    if (arrival < best_time) {
                        best_time = arrival;
                        selected = {p, proposal.player * 64 + proposal.slot};
                    }
                }
                ++result->reaction_ticks;
                if (selected.player < 0) {
                    ++result->empty_ticks;
                    continue;
                }
                const Action proposal = {selected.slot / 64, selected.slot % 64};
                if (slot >= 4) ++result->late4_grabs;
                if (slot >= 8) ++result->late8_grabs;
                grab(selected.player, proposal);
            }
            return;
        }
        bool pending_power = card >= 0 && rank_id(card) >= 7 && value(card) != -1;
        Action pending[4];
        int due[4] = {}, now = 0;
        for (;;) {
            recover_clues();
            int next_action = pending_power ? 4 : -1;
            int time = pending_power ? 230 : 1 << 29;
            for (int p = 0; p < 4; ++p) {
                const Action a = nominate(p);
                if (a.player < 0) {
                    pending[p] = {};
                    continue;
                }
                if (a.player != pending[p].player || a.slot != pending[p].slot) {
                    // Nominal reaction plus approximate reach and private preview.
                    const int reach = p == a.player ? 210 : 380;
                    const int noise = int(next(race_rng) % 113) - 56;
                    due[p] = now + 180 + reach + 12 * (a.slot / 2) + noise
                             - (now == 0 && p == player ? 120 : 0);
                    pending[p] = a;
                }
                if (due[p] < time) { time = due[p]; next_action = p; }
            }
            if (next_action < 0) return;
            now = time;
            ++result->reaction_ticks;
            if (next_action == 4) {
                pending_power = false;
                power(player, card);
            } else {
                const Action a = pending[next_action];
                pending[next_action] = {};
                if (next_action < 0) ++result->empty_ticks;
                else grab(next_action, a);
            }
        }
    }
    template <class Agent>
    HD void take_turn(int player, Agent &agent) {
        const Estimate est = estimate(player);
        int slot = worst(player, player, est.mean);
        const float worst_value = slot_value(player, player, slot, est.mean);
        const int top_card = top();
        const float draw_cutoff = 9 + ((known[player][player] & bit(slot)) ? 0.f : 1.25f);
        bool pickup = top_card >= 0 && value(top_card) <= 6 && worst_value - value(top_card) >= draw_cutoff;
        if (top_card >= 0 && value(top_card) == -1 && worst_value >= 4) {
            if (caller < 0 && turn <= 12) pickup = switch_action(player, RedEarly, pickup, true);
            if (caller >= 0) pickup = switch_action(player, RedAfterCall, pickup, true);
        }
        if (!n && size == 1) pickup = true;
        else if (top_card >= 0) pickup = agent.choose(*this, player, DrawDecision, pickup, est, top_card);
        int card;
        if (pickup) {
            card = pile[--size];
            discard_ids &= ~bit(card);
        } else {
            replenish();
            card = deck[--n];
        }
        owner = player;
        stack = 1;
        bool keep = pickup;
        if (!pickup) {
            const int r = rank_id(card);
            const float gain = worst_value - value(card) +
                               ((known[player][player] & bit(slot)) ? 0.f : .75f);
            float benefit = 0;
            for (Bits slots = known[player][player]; slots; slots &= slots - 1) {
                const int c = hand[player][first(slots)];
                if (rank_id(c) == r) benefit += max_i(0, value(c));
            }
            for (int p = 0; p < 4; ++p)
                if (p != player && match_known(player, p, r))
                    benefit = max_f(benefit, max_f(0, worst_value) * .9f);
            if (r >= 7 && r <= 9 && est.unknown[player]) benefit += 6;
            if (r >= 10 && value(card) != -1) {
                const Action target = power_target(player, r, est, worst_value);
                if (target.player >= 0 && r == 12) benefit += 5.5f;
                else if (target.player >= 0)
                    benefit += max_f(0, worst_value - slot_value(player, target.player, target.slot, est.mean));
            }
            keep = gain > benefit;
            if (player == focal && keep && r <= 4 && est.unknown[player] &&
                (known[player][player] & bit(slot)) && est.mean > value(card) &&
                !match_known(player, player, r)) {
                const int cap = recovery == ReplaceTwo ? 2 :
                    recovery == ReplaceFour || recovery == ReplaceAndReconstruct ||
                    recovery == CombineAndPeek || recovery == EqualPrepared ? 4 : 0;
                if (cap && worst_value - est.mean <= cap) {
                    slot = first(occ[player] & ~known[player][player]);
                    ++result->switches;
                }
            }
            if (r >= 7 && r <= 9 && est.unknown[player] && worst_value >= 12 &&
                (known[player][player] & bit(slot)) && !match_known(player, player, r)) {
                if (player == focal && (recovery == ExtraPeek || recovery == CombineAndPeek ||
                                        recovery == EqualPrepared)) {
                    result->switches += keep;
                    keep = false;
                }
                const bool normal = keep;
                keep = switch_action(player, PeekOverFace, normal, false);
                if (policy != PeekOverFace || player != focal)
                    keep = switch_action(player, KeepOverPeek, normal, true);
            }
            slot = agent.choose_keep_action(*this, player, keep, slot, est, card, pickup);
            keep = slot >= 0;
        }
        resolve_draw(player, card, pickup, slot, keep);
    }
    HD void resolve_draw(int player, int card, bool pickup, int slot, bool keep) {
        if (keep) {
            if (loose) clear_location(player, slot);
            discard(hand[player][slot]);
            hand[player][slot] = Byte(card);
            const int mask = pickup ? 15 : (1 << player);
            observe(player, slot, mask, mask);
        } else discard(card);
        resolve(player, keep ? -1 : card);
    }
    HD bool neural_call(int player, const Estimate &est, float rival, const Net &net) const {
        float x[48] = {};
        int high = total[0];
        for (int p = 1; p < 4; ++p) high = max_i(high, total[p]);
        x[2] = 1;
        x[3] = min_i(turn, 60) / 60.f;
        x[4] = ((player - starter) & 3) / 3.f;
        x[5] = player / 3.f;
        x[6] = (rival - est.score[player]) / 24.f;
        x[7] = est.mean / 15;
        x[8] = (high - total[player]) / 60.f;
        x[9] = value(top()) / 20.f;
        x[15] = est.seen / 52.f;
        for (int i = 0; i < 4; ++i) {
            const int p = (player + i) & 3;
            float *row = &x[16 + 8*i];
            row[0] = est.score[p] / 24;
            row[1] = est.unknown[p] / 4.f;
            row[2] = est.known[p] / 4.f;
            row[3] = est.hi[p] / 20;
            row[4] = est.lo[p] / 20;
            row[5] = total[p] / 100.f;
            row[7] = !occ[p];
        }
        float first_layer[32];
        for (int j = 0; j < 32; ++j) first_layer[j] = net.b1[j];
        for (int i = 0; i < 48; ++i)
            if (x[i] != 0) for (int j = 0; j < 32; ++j) first_layer[j] += net.w1[i][j] * x[i];
        float second[16];
        for (int j = 0; j < 16; ++j) second[j] = net.b2[j];
        for (int i = 0; i < 32; ++i)
            if (first_layer[i] > 0)
                for (int j = 0; j < 16; ++j) second[j] += net.w2[i][j] * first_layer[i];
        float logit = net.bias;
        for (int j = 0; j < 16; ++j) logit += max_f(0, second[j]) * net.call[j];
        return logit >= 0;
    }
    template <class Agent>
    HD bool should_call(int player, const Net &net, Agent &agent) {
        if (turn >= 60) return true;
        const Estimate est = estimate(player);
        float rival = 1e6f, match_margin = 1e6f, highest_projected = -1000;
        int lead = 1000;
        for (int p = 0; p < 4; ++p) {
            if (p == player) continue;
            rival = min_f(rival, est.score[p]);
            lead = min_i(lead, total[p] - total[player]);
            highest_projected = max_f(highest_projected, total[p] + est.score[p]);
            match_margin = min_f(match_margin, total[p] + est.score[p] - total[player] - est.score[player]);
        }
        const float adjusted = est.score[player] + 3 * est.unknown[player];
        bool normal = adjusted <= 4 && rival - adjusted >= 4;
        if (uniform_rules) return agent.choose(*this, player, CallDecision, normal, est, -1);
        if (recovery >= 0) {
            const int style = (player - focal) & 3;
            // The alternate lineup uses two of the best call gates with the same model.
            if (lineup == 1 && style == 3 && !est.unknown[player]) return normal;
            if (lineup == 1 && style == 2 && normal) return true;
            return neural_call(player, est, rival, net);
        }
        if (player != focal) {
            // One rival uses a score-aware finish rule, one a higher early threshold.
            const int style = (player - focal) & 3;
            if (style == 1 && lineup == 1) return neural_call(player, est, rival, net);
            if (style == 2 && turn >= 3 && highest_projected >= 100 && match_margin >= 16 &&
                est.score[player] <= 15) return true;
            if (style == 3) return turn >= 8 && adjusted <= 7 && rival - adjusted >= 3;
            return agent.choose(*this, player, CallDecision, normal, est, -1);
        }
        const bool tight = switch_action(player, Tight, normal, adjusted <= 0 && rival - adjusted >= 4);
        const bool loose = switch_action(player, Loose, normal, adjusted <= 7 && rival - adjusted >= 3);
        const bool rush = switch_action(player, RushLead, normal, normal || lead >= 12);
        const bool protect = switch_action(player, ProtectFinish, normal,
            normal || (turn >= 3 && lead >= 12 && highest_projected >= 95 &&
                       match_margin >= 12 && est.unknown[player] == 0 && est.score[player] <= 15));
        if (policy == Tight) return tight;
        if (policy == Loose) return loose;
        if (policy == RushLead) return rush;
        if (policy == ProtectFinish) return protect;
        if (policy == LearnedCall) return neural_call(player, est, rival, net);
        return agent.choose(*this, player, CallDecision, normal, est, -1);
    }
    HD bool valid_cards() const {
        Bits cards = discard_ids;
        int n_cards = size + n;
        for (int i = 0; i < n; ++i) cards |= bit(deck[i]);
        for (int p = 0; p < 4; ++p) {
            n_cards += count(occ[p]);
            for (Bits slots = occ[p]; slots; slots &= slots - 1) cards |= bit(hand[p][first(slots)]);
        }
        return n_cards == 52 && cards == (bit(52) - 1) && count(discard_ids) == size;
    }
    HD bool next_player(int &player) {
        if (!(occ[0] | occ[1] | occ[2] | occ[3])) return false;
        while (!occ[player]) {
            if (last > 0 && --last == 0) break;
            player = (player + 1) & 3;
        }
        return last != 0;
    }
    template <class Agent>
    HD bool after_turn(int player, int existing, const Net &net, Agent &agent) {
        if (existing >= 0 && caller >= 0 && --last == 0) return false;
        if (caller < 0 && occ[player] && should_call(player, net, agent)) {
            caller = player;
            call_turn = turn;
            last = 4;
        }
        return true;
    }
    HD void scores(int *scores) const {
        int low = 1000;
        for (int p = 0; p < 4; ++p) {
            scores[p] = 0;
            for (Bits slots = occ[p]; slots; slots &= slots - 1) scores[p] += value(hand[p][first(slots)]);
            low = min_i(low, scores[p]);
        }
        if (caller >= 0 && scores[caller] > low) scores[caller] += 10;
    }
    HD void remember_round(const int *points) {
        if (!track_history) return;
        const int low = min_i(min_i(points[0], points[1]), min_i(points[2], points[3]));
        int winners = 0;
        for (int p = 0; p < 4; ++p)
            if (points[p] == low) winners |= 1 << p;
        history[rounds_seen % 4] = {winners, caller, call_turn, caller >= 0 && points[caller] > low};
        ++rounds_seen;
    }
    template <class Agent>
    HD bool play(const Net &net, Agent &agent) {
        int player = starter;
        for (turn = 1; turn <= 400; ++turn) {
            if (!next_player(player)) break;
            const int existing = caller;
            if (turn > 1) forget();
            take_turn(player, agent);
            if (!after_turn(player, existing, net, agent)) break;
            player = (player + 1) & 3;
        }
        if (turn > 400 || !valid_cards()) return false;
        int points[4];
        scores(points);
        if (caller == focal) ++result->calls;
        if (caller == focal && points[caller] >
                min_i(min_i(points[0], points[1]), min_i(points[2], points[3]))) ++result->fails;
        for (int p = 0; p < 4; ++p) total[p] += points[p];
        remember_round(points);
        return true;
    }
    HD bool play(const Net &net) {
        RuleDecisions agent;
        return play(net, agent);
    }
};

HD Result game(unsigned index, int policy, unsigned seed, int lineup, const Net &net,
               int recovery = -1, int reaction_slots = 0) {
    Result result{};
    Round round{};
    round.policy = policy;
    round.recovery = recovery;
    round.lineup = lineup;
    round.reaction_slots = reaction_slots;
    round.focal = (index >> 1) & 3;
    round.hard_memory = index & 1 ? 3 : 1;
    round.result = &result;
    const unsigned game_seed = mix(index + seed);
    const int starter = mix(game_seed ^ 0x50cc3u) & 3;
    bool tiebreak = false;
    for (int i = 0; i < 100; ++i) {
        round.init(game_seed + i * 0x9e3779b9u, (starter + i) & 3, i);
        if (!round.play(net)) break;
        int low = round.total[0], high = low, winner = 0, ties = 0;
        for (int p = 1; p < 4; ++p) {
            if (round.total[p] < low) { low = round.total[p]; winner = p; }
            high = max_i(high, round.total[p]);
        }
        if (high < 100 && !tiebreak) continue;
        for (int p = 0; p < 4; ++p) ties += round.total[p] == low;
        if (ties == 1) {
            result.win = winner == round.focal;
            result.score = round.total[round.focal];
            int best_rival = 1 << 30;
            for (int p = 0; p < 4; ++p)
                if (p != round.focal) best_rival = min_i(best_rival, round.total[p]);
            result.margin = result.score - best_rival;
            result.rounds = i + 1;
            return result;
        }
        tiebreak = true;
    }
    result.invalid = 1;
    return result;
}

__global__ void games(Result *output, unsigned start, unsigned n, int policy, unsigned seed,
                      int lineup, int reaction_slots = 0) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = game(start + i, policy, seed, lineup, gpu_net, -1, reaction_slots);
}

void check(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(error));
        std::exit(1);
    }
}

struct Stats {
    int n = 0, wins = 0, ref_wins = 0, better = 0, worse = 0, calls = 0, fails = 0;
    int ref_calls = 0, ref_fails = 0, rounds = 0, switches = 0;
    long long score = 0, ref_score = 0;
    void add(const Result &r, const Result &ref) {
        ++n; wins += r.win; ref_wins += ref.win;
        better += r.win > ref.win; worse += r.win < ref.win;
        calls += r.calls; fails += r.fails; rounds += r.rounds;
        ref_calls += ref.calls; ref_fails += ref.fails;
        score += r.score; ref_score += ref.score; switches += r.switches;
    }
    void write(FILE *file, const char *label, const char *cohort) const {
        std::fprintf(file, "%s,%s,%d,%d,%d,%d,%d,%lld,%lld,%d,%d,%d,%d,%d,%d\n",
            label, cohort, n,wins,ref_wins,better,worse,score,ref_score,rounds,
            calls,fails,ref_calls,ref_fails,switches);
    }
};

#ifndef CAMBIO_CUDA_LIBRARY
int main(int argc, char **argv) {
    if (argc < 5 || argc > 7) {
        std::fprintf(stderr, "usage: cambio_cuda_study fixtures seed weights.bin results.csv [lineup: 0 or 1] [reaction-slots: 0 for legacy]\n");
        return 1;
    }
    const unsigned n = std::strtoul(argv[1], nullptr, 10);
    const unsigned seed = std::strtoul(argv[2], nullptr, 10);
    const int lineup = argc == 6 ? std::atoi(argv[5]) : 0;
    const int reaction_slots = argc == 7 ? std::atoi(argv[6]) : 0;
    if (!n || n % 8 || lineup < 0 || lineup > 1 || reaction_slots < 0 || reaction_slots > 64) return 1;
    Net net;
    FILE *weights = std::fopen(argv[3], "rb");
    if (!weights || std::fread(&net, sizeof(net), 1, weights) != 1) {
        std::fprintf(stderr, "Cannot read the checkpoint weights file.\n");
        return 1;
    }
    std::fclose(weights);
    check(cudaMemcpyToSymbol(gpu_net, &net, sizeof(net)));
    check(cudaDeviceSetLimit(cudaLimitStackSize, 4096));
    Result *device;
    check(cudaMalloc(&device, std::min(n, 8192u) * sizeof(Result)));
    std::vector<Result> baseline(n), actual(n);
    FILE *report = std::fopen(argv[4], "w");
    if (!report) return 1;
    std::fprintf(report, "policy,cohort,games,wins,ref_wins,better,worse,score,ref_score,rounds,"
                          "calls,fails,ref_calls,ref_fails,switches\n");
    const char *cohorts[] = {"all", "physical-memory", "forgetful-memory", "opportunity",
                             "open-3-or-less", "open-4-6", "open-7-10", "open-11-15", "open-16-plus"};
    const auto start = std::chrono::steady_clock::now();
    for (int policy = 0; policy < PolicyCount; ++policy) {
        auto &rows = policy == Rules ? baseline : actual;
        for (unsigned offset = 0; offset < n; offset += 8192) {
            const unsigned batch = std::min(8192u, n - offset);
            games<<<(batch + 63) / 64, 64>>>(device, offset, batch, policy, seed, lineup, reaction_slots);
            check(cudaGetLastError());
            check(cudaMemcpy(rows.data() + offset, device, batch * sizeof(Result), cudaMemcpyDeviceToHost));
        }
        Stats groups[9];
        for (unsigned i = 0; i < n; ++i) {
            const Result &row = rows[i], &ref = baseline[i];
            if (row.invalid || ref.invalid || row.open != ref.open) {
                std::fprintf(stderr, "%s failed validation on fixture %u\n", names[policy], i);
                return 2;
            }
            if (i < 384) {
                const Result cpu = game(i, policy, seed, lineup, net, -1, reaction_slots);
                if (std::memcmp(&cpu, &row, sizeof(Result))) {
                    std::fprintf(stderr, "%s differs between CPU and CUDA on fixture %u\n", names[policy], i);
                    return 2;
                }
            }
            if (policy != Rules && policy != LearnedCall &&
                !(ref.opportunity & (1 << policy)) && (row.win != ref.win || row.score != ref.score)) {
                std::fprintf(stderr, "%s changed an unexposed game %u\n", names[policy], i);
                return 2;
            }
            groups[0].add(row, ref);
            groups[1 + (i & 1)].add(row, ref);
            if (ref.opportunity & (1 << policy)) groups[3].add(row, ref);
            const int opening = row.open <= 3 ? 4 : row.open <= 6 ? 5 : row.open <= 10 ? 6 :
                                row.open <= 15 ? 7 : 8;
            groups[opening].add(row, ref);
        }
        for (int i = 0; i < 9; ++i)
            if (groups[i].n) groups[i].write(report, names[policy], cohorts[i]);
        std::fflush(report);
        std::printf("%s: %d/%u wins, %d matched opportunities, %.1fs elapsed\n", names[policy],
            groups[0].wins,n,groups[3].n,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        std::fflush(stdout);
    }
    std::fclose(report);
    check(cudaFree(device));
    std::printf("%llu complete games on CUDA; CPU/GPU parity and card conservation checked.\n",
                static_cast<unsigned long long>(n) * PolicyCount);
}
#endif
