"""Flip 7 edition 3.1 multiplayer engine, independent of notebook mechanics.

Rules: references.tex's publisher PDF (pp. 3--11) and Flip 7 FAQ, read
2026-12-14. Seat 0 starts; the first seat rotates left each round. The
opening deal is mandatory, then each active seat gets one hit/stay decision.
Opening actions pause dealing; already inactive seats are skipped.

Action targeting is a MODEL, not an official strategy: Freeze/Flip Three
go to the highest full-hand-score active opponent, else self; extra Second
Chance goes to the lowest unprotected active opponent, else the discard.
Ties in target value use seat order. The pool's Coin_Flip_Strategy instead
chooses uniformly among legal targets (including self for Freeze/Flip Three,
never self for an extra SC). These choices use the policy's global RNG,
separate from the deck RNG. Policy-facing Player.score stays zero
for comparability with the historical pool; public hands remain visible.
Strategies are reused and reset_round() is called when provided.

Only number/modifier/Second Chance cards enter policy-facing hands, as in
the notebook. Other physically displayed cards are in Player.displayed.
A player whose opening action was assigned away must hit until they have
a card in front of them: resolved actions elsewhere do not permit staying.
Deck/discard persist between rounds; no cards still displayed (even busted
hands) are recycled mid-round. Spent SC and its cancelled duplicate are
discarded immediately. Forced Freeze/Flip Three resolve in drawn order,
after three cards, only if the drawer has not busted; SC resolves at once.
The seventh distinct number ends the entire round immediately.
"""

import random
from dataclasses import dataclass, field

NUMBERS = [n for n in range(1, 13) for _ in range(n)] + [0]
MODIFIERS = ["+2", "+4", "+6", "+8", "+10", "x2"]
CARDS = NUMBERS + [c for c in ("Freeze", "Second Chance", "Flip Three")
                   for _ in range(3)] + MODIFIERS
RANK = {card: i for i, card in enumerate(dict.fromkeys(CARDS))}


def hand_score(hand):
    """Full score before the (non-multiplied) Flip 7 bonus."""
    numbers = sum(c for c in hand if isinstance(c, int))
    return numbers * (2 if "x2" in hand else 1) + sum(
        int(c[1:]) for c in hand if isinstance(c, str) and c.startswith("+")
    )


@dataclass(eq=False)
class Player:
    id: int
    strategy: object
    hand: list = field(default_factory=list)
    displayed: list = field(default_factory=list)
    score: int = 0
    round_done: bool = False
    busted: bool = False
    frozen: bool = False


class Game:
    """Reusable game state. ``deck`` fixtures are supplied in draw order.

    With no fixture, shuffle a fresh physical deck once. ``rng`` supplies
    shuffle(); by default its private stream is seeded with 128 bits from
    Python's global policy stream. play_round()
    returns seat-ordered points; play() continues ties with *all* players.
    """

    def __init__(self, strategies, *, rng=None, deck=None, dealer=0):
        if not 2 <= len(strategies) <= 18:
            raise ValueError("Expected 2--18 strategies")
        self.strategies = list(strategies)
        self.rng = random.Random(random.getrandbits(128)) if rng is None else rng
        self.deck = list(CARDS) if deck is None else list(reversed(deck))
        if deck is None:
            self.rng.shuffle(self.deck)
        self.discard = []
        self.dealer = dealer % len(strategies)
        self.players = []
        self.scores = [0] * len(strategies)
        self.rounds = 0
        self.flip7_player = None
        self.reshuffles = 0

    def _draw(self):
        if not self.deck:
            if not self.discard:
                raise RuntimeError("No drawable or discarded cards")
            self.deck, self.discard = self.discard, []
            self.rng.shuffle(self.deck)
            self.reshuffles += 1
        return self.deck.pop()

    def _target(self, player, *, second_chance=False):
        others = [p for p in self.players if p is not player and not p.round_done
                  and (not second_chance or "Second Chance" not in p.hand)]
        if type(player.strategy).__name__ == "Coin_Flip_Strategy":
            eligible = others if second_chance else others + (
                [player] if not player.round_done else [])
            return random.choice(eligible) if eligible else None
        if second_chance:
            return min(others, key=lambda p: hand_score(p.hand), default=None)
        return max(others, key=lambda p: hand_score(p.hand), default=player)

    def _action(self, player, card):
        # Deferred cards were kept in front of their drawer until assignment.
        player.displayed.remove(card)
        if not any(not p.round_done for p in self.players):
            player.displayed.append(card)
            return
        target = self._target(player)
        target.displayed.append(card)
        if card == "Freeze":
            target.frozen = target.round_done = True
        else:
            self._forced_three(target)

    def _receive(self, player, card, deferred=None):
        if isinstance(card, int):
            if card in player.hand:
                if "Second Chance" in player.hand:
                    player.hand.remove("Second Chance")
                    self.discard.extend(["Second Chance", card])
                else:
                    player.displayed.append(card)  # busting duplicate stays out
                    player.busted = player.round_done = True
            else:
                player.hand.append(card)
                if sum(isinstance(c, int) for c in player.hand) == 7:
                    self.flip7_player = player.id
                    for p in self.players:
                        p.round_done = True
        elif card in MODIFIERS:
            player.hand.append(card)
        elif card == "Second Chance":
            target = player if card not in player.hand else self._target(
                player, second_chance=True)
            if target is None:
                self.discard.append(card)
            else:
                target.hand.append(card)
                target.hand.sort(key=RANK.__getitem__)
        elif card in ("Freeze", "Flip Three"):
            player.displayed.append(card)
            if deferred is None:
                self._action(player, card)
            else:
                deferred.append(card)
        else:
            raise ValueError(f"Unknown card: {card!r}")
        player.hand.sort(key=RANK.__getitem__)

    def _forced_three(self, player):
        deferred = []
        for _ in range(3):
            if player.round_done:
                break
            self._receive(player, self._draw(), deferred)
        for card in deferred:
            if player.busted or self.flip7_player is not None:
                break
            self._action(player, card)

    def play_round(self):
        self.players = [Player(i, s) for i, s in enumerate(self.strategies)]
        self.flip7_player = None
        for strategy in self.strategies:
            reset = getattr(strategy, "reset_round", None)
            if reset is not None:
                reset()
        order = self.players[self.dealer:] + self.players[:self.dealer]
        # Opening actions resolve before the next seat receives its first card.
        for player in order:
            if not player.round_done:
                self._receive(player, self._draw())
        while any(not p.round_done for p in self.players):
            for player in order:
                if player.round_done:
                    continue
                others = [p for p in self.players if p is not player]
                has_card = bool(player.hand or player.displayed)
                if has_card and not player.strategy.draw_card(
                        player.hand, player, others):
                    player.round_done = True
                else:
                    self._receive(player, self._draw())
        points = [
            0 if p.busted else hand_score(p.hand) + (15 if p.id == self.flip7_player else 0)
            for p in self.players
        ]
        for p in self.players:
            self.discard.extend(p.hand)
            self.discard.extend(p.displayed)
        self.scores = [a + b for a, b in zip(self.scores, points)]
        self.rounds += 1
        self.dealer = (self.dealer + 1) % len(self.players)
        return points

    def play(self, *, target=200, max_rounds=500):
        tie_rounds = 0
        first_tie_leaders = None
        for _ in range(max_rounds):
            self.play_round()
            top = max(self.scores)
            if top < target:
                continue
            leaders = [i for i, score in enumerate(self.scores) if score == top]
            if len(leaders) == 1:
                winner = leaders[0]
                return {
                    "scores": self.scores.copy(), "winner_ids": leaders,
                    "rounds_played": self.rounds, "tie_rounds": tie_rounds,
                    "overtook": first_tie_leaders is not None and winner not in first_tie_leaders,
                }
            if first_tie_leaders is None:
                first_tie_leaders = set(leaders)
            tie_rounds += 1
        raise RuntimeError(f"Exceeded {max_rounds} rounds without a unique winner")


def simulate_game(strategies, **kwargs):
    return Game(strategies, **kwargs).play()
