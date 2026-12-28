"""Replay Python's exact deals, refills and random decisions in game.hpp."""
from functools import lru_cache
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import interleaved as rules

SC = "Second Chance"
IDS = list(range(13)) + rules.MODIFIERS + [SC, "Freeze", "Flip Three"]


@lru_cache(None)
def gain(hand):
    cards = rules.CARDS.copy()
    for c in hand:
        cards.remove(c)
    old = rules.hand_score(hand)
    delta = 0
    for c in cards:
        if isinstance(c, int) and c in hand:
            if SC not in hand:
                delta -= old
        else:
            new = hand + (c,)
            delta += rules.hand_score(new) - old
            if sum(isinstance(v, int) for v in new) == 7:
                delta += 15
    return delta >= 0


class Policy:
    def __init__(self, code):
        self.code = code

    def draw_card(self, hand, *_):
        if self.code == 400:
            return True
        if self.code == 402:
            return gain(tuple(hand))
        family, c = divmod(self.code, 100)
        value = rules.hand_score(hand) if family >= 2 else sum(v for v in hand if isinstance(v, int))
        return value < c or (family in (0, 2) and SC in hand)


class Coin_Flip_Strategy:
    def draw_card(self, *_):
        return random.choice([False, True])


class Reference(rules.Game):
    def _draw(self):
        self.draws += 1
        if self.draws > 512:
            self.capped += 1
            raise RuntimeError("No drawable or discarded cards")
        if (not self.deck and self.discard and set(self.discard) == {SC}
                and all(p.round_done or SC in p.hand for p in self.players)):
            self.inert += 1
            raise RuntimeError("No drawable or discarded cards")
        return super()._draw()

    def _receive(self, player, *args):
        self.drawn.add(player.id)
        super()._receive(player, *args)

    def play_round(self):
        self.drawn = set()
        self.draws = 0
        try:
            result = super().play_round()
        except RuntimeError as err:
            if str(err) != "No drawable or discarded cards":
                raise
            self.dry += 1
            result = []
            for p in self.players:
                result.append(0 if p.busted else rules.hand_score(p.hand))
                self.discard.extend(p.hand + p.displayed)
            assert len(self.discard) + len(self.deck) == 94
            self.scores = [a + b for a, b in zip(self.scores, result)]
            self.rounds += 1
            self.dealer = (self.dealer + 1) % len(result)
        for p in self.players:
            self.stats[p.id][0] += self.flip7_player == p.id
            self.stats[p.id][1] += p.busted
            self.stats[p.id][2] += p.id not in self.drawn
        return result


def fixture(policies, seed):
    rng = random.Random(seed)
    shuffles, choices = [], []

    def shuffle(deck):
        rng.shuffle(deck)
        shuffles.append([len(deck), *(IDS.index(v) for v in reversed(deck))])

    def choose(options):
        choices.append(rng.randrange(len(options)))
        return options[choices[-1]]

    with patch.object(random, "choice", choose):
        game = Reference([Coin_Flip_Strategy() if code == 401 else Policy(code) for code in policies],
                         rng=type("Deck", (), {"shuffle": staticmethod(shuffle)})())
        game.dry = game.inert = game.capped = 0
        game.stats = [[0, 0, 0] for _ in policies]
        result = game.play()
    data = [len(policies), len(shuffles), *policies, *(v for row in shuffles for v in row),
            len(choices), *choices]
    expected = [result["winner_ids"][0], game.rounds, result["tie_rounds"], game.reshuffles,
                game.dry, game.inert, game.capped]
    for score, stats in zip(game.scores, game.stats):
        expected.extend([score, *stats])
    return " ".join(map(str, data)), expected


def main():
    rng = random.Random(202612271)
    pool = [400, 401, 402, 25, 26, 30, 227, 230, 325]
    inputs, expected = [], []
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "replay"
        subprocess.run(["g++", "-std=c++17", "-O2", HERE/"replay.cpp", "-o", exe], check=True)
        for n in range(3, 19):
            for i in range(150):
                if i < 50:
                    codes = [rng.randint(15, 40) for _ in range(n)]
                elif i < 100:
                    codes = [rng.randint(15, 40) + 100*rng.randrange(4) for _ in range(n)]
                else:
                    codes = rng.choices(pool, k=n)
                data, row = fixture(codes, rng.getrandbits(64))
                inputs.append(data)
                expected.append(row)
        for i in range(100):
            data, row = fixture([400]*18, i)
            inputs.append(data)
            expected.append(row)
        output = subprocess.check_output([exe], input="\n".join(inputs), text=True).splitlines()
    assert len(output) == len(expected)
    for i, (line, row) in enumerate(zip(output, expected)):
        assert list(map(int, line.split())) == row, (i, line, row)
    totals = [sum(col) for col in zip(*expected)]
    assert totals[2] and totals[3] and totals[4] > totals[5]+totals[6] and min(totals[5:7]), totals[:7]
    print(f"{len(output)} games matched: {totals[1]} rounds, {totals[2]} tied rounds, "
          f"{totals[3]} reshuffles, {totals[4]} affected rounds ({totals[5]} SC-only, {totals[6]} capped).")


if __name__ == "__main__":
    main()
