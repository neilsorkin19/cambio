"""Episode runners for Cambio search self-play and complete-game evaluation.

Search is responsible for selecting actions from an observation.  This module
only owns the episode lifecycle: deterministic seeds, round construction,
binding players to the current round, and attaching round outcomes to the
search targets.
"""

from random import Random

from cambio_arena import STYLES
from cambio_engine import play_game
from cambio_neural import TABLES, round_factory


def _table(table):
    if isinstance(table, str):
        try:
            return TABLES[table]
        except KeyError as exc:
            raise ValueError(f"Unknown Cambio table: {table}") from exc
    return table


def _bind_round(factory, players):
    """Wrap a Round factory and bind round-aware agents before it starts."""
    def create(*args):
        state = factory(*args)
        for seat, player in enumerate(players):
            bind = getattr(player, "bind", None)
            if bind is not None:
                bind(state, seat)
        return state
    return create


def _round(seed, table, players, cumulative=(0, 0, 0, 0)):
    """Run exactly one deterministic round and return its ordinary result."""
    decks = Random(seed)
    races = Random(seed ^ 0xCA6B10)
    starter = decks.randrange(4)
    factory = _bind_round(round_factory(seed, table), players)
    state = factory(players, decks, races, tuple(cumulative), starter, False, False,
                    None, None)
    return state.run(400)


def _search_player(model, seed, simulations, explore, records):
    # Import lazily so importing this episode module remains possible while a
    # training worker is only using the engine utilities.
    from cambio_az_search import SearchPlayer

    return SearchPlayer(model, Random(seed), simulations=simulations,
                        explore=explore, records=records)


def train_episode(seed, table="physical", model=None, simulations=8, stage="train",
                  search_seats=None, cumulative=(0, 0, 0, 0), opponent=None):
    """Run a single round and return ``(x, head, pi, round_win)`` examples.

    By default all four seats use the same search model, giving self-play
    targets from the policy currently being iterated.  Pass an integer from 1
    through 4 to select that many consecutive seats, rotating the starting
    seat with ``seed``; or pass explicit seat indices. Non-search seats play
    the supplied fixed opponent, which also plays in imagined continuations.
    The evolved teacher is the default outside the search seats.
    """
    table = _table(table)
    if search_seats is None:
        seats = set(range(4))
    elif isinstance(search_seats, int):
        if not 1 <= search_seats <= 4:
            raise ValueError("search_seats must be between one and four")
        first = seed % 4
        seats = {(first + i) % 4 for i in range(search_seats)}
    else:
        seats = {int(seat) for seat in search_seats}
        if not seats or any(seat not in range(4) for seat in seats):
            raise ValueError("search_seats must contain seat indices from zero to three")

    explore = stage == "train"
    seat_records = [[] for _ in range(4)]
    players = []
    for seat in range(4):
        if seat in seats:
            player_seed = (seed ^ (0x9E3779B97F4A7C15 * (seat + 1))) & ((1 << 64) - 1)
            players.append(_search_player(model, player_seed, simulations, explore,
                                          seat_records[seat]))
        else:
            players.append(STYLES["evolved"] if opponent is None else opponent)

    if opponent is not None:
        rollout_players = tuple(p.rollout_policy if seat in seats else p
                                for seat, p in enumerate(players))
        for seat in seats:
            players[seat].rollout_players = rollout_players

    result = _round(seed, table, players, cumulative)
    examples = []
    low_score = min(result["scores"])
    for seat, records in enumerate(seat_records):
        round_win = float(result["scores"][seat] == low_score)
        examples.extend((x, head, pi, round_win) for x, head, pi in records)
    return examples, result


def _opponent_list(opponents, seat, candidate):
    if opponents is None:
        return [STYLES["evolved"] for _ in range(4)]
    if isinstance(opponents, dict):
        return [opponents.get(i, STYLES["evolved"]) for i in range(4)]
    if isinstance(opponents, (list, tuple)):
        if len(opponents) == 4:
            return list(opponents)
        if len(opponents) != 3:
            raise ValueError("opponents must be one policy, three opponents, or four seats")
        it = iter(opponents)
        return [candidate if i == seat else next(it) for i in range(4)]
    return [opponents for _ in range(4)]


def eval_episode(seed, table="physical", seat=0, candidate=None, opponents=None,
                 simulations=8, max_rounds=100, max_turns=400, target_score=100):
    """Play a complete game and return compact candidate metrics.

    ``candidate`` is an already constructed DirectPlayer or SearchPlayer.
    ``opponents`` can be a policy shared by all other seats, a three-policy
    sequence, or a four-seat sequence.  Round-aware players are rebound at the
    start of every round, keeping private information confined to their View.
    """
    if candidate is None:
        raise ValueError("candidate must be a constructed player")
    if seat not in range(4):
        raise ValueError("seat must be from zero to three")
    table = _table(table)
    players = _opponent_list(opponents, seat, candidate)
    if len(players) != 4:
        raise ValueError("exactly four players are required")
    players[seat] = candidate
    factory = _bind_round(round_factory(seed, table), players)
    game = play_game(players, seed, max_rounds=max_rounds, max_turns=max_turns,
                     round_factory=factory, target_score=target_score)
    candidate_calls = [call for rnd in game["rounds"] for call in rnd["calls"]
                       if call["player"] == seat]
    return {
        "seed": seed,
        "table": table.name,
        "seat": seat,
        "win": int(game["winner"] == seat),
        "score": game["totals"][seat],
        "rounds": len(game["rounds"]),
        "calls": len(candidate_calls),
        "fails": sum(call["status"] == "fail" for call in candidate_calls),
    }
