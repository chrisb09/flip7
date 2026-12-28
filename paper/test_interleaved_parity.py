"""Replay Python games in the C++ interleaved sweep using every recorded shuffle."""
import random
import subprocess
import tempfile

from interleaved import Game
from n15_40 import CARD_TO_ID, compile_binary


class Cutoff:
    def __init__(self, cutoff):
        self.cutoff = cutoff

    def draw_card(self, hand, _player, _others):
        return "Second Chance" in hand or sum(
            card for card in hand if isinstance(card, int)
        ) < self.cutoff


class RecordingRandom(random.Random):
    def __init__(self, seed):
        super().__init__(seed)
        self.decks = []

    def shuffle(self, cards):
        super().shuffle(cards)
        self.decks.append(list(map(CARD_TO_ID.__getitem__, cards)))


def main():
    rng = random.Random(20261214)
    count = 1200
    expected = []
    tape = [str(count)]
    refills = ties = 0
    for i in range(count):
        players = 3 + i % 6
        cutoffs = [rng.randint(15, 40) for _ in range(players)]
        decks = RecordingRandom(rng.getrandbits(128))
        game = Game([Cutoff(c) for c in cutoffs], rng=decks)
        result = game.play()
        expected.append([result["rounds_played"], *result["scores"]])
        refills += game.reshuffles
        ties += result["tie_rounds"]
        tape.append(" ".join(map(str, [players, len(decks.decks), *cutoffs])))
        tape.extend(" ".join(map(str, [len(deck), *deck])) for deck in decks.decks)
    assert refills and ties, (refills, ties)

    with tempfile.TemporaryDirectory(prefix="flip7-parity-") as workdir:
        exe = compile_binary(workdir)
        result = subprocess.run(
            [str(exe), "--interleaved-replay"], input="\n".join(tape) + "\n",
            text=True, capture_output=True,
        )
    actual = [list(map(int, line.split())) for line in result.stdout.splitlines()]
    if result.returncode:
        raise RuntimeError(f"C++ replay stopped after {len(actual)} games:\n{result.stderr}")
    assert len(actual) == count
    for i, (cpp, python) in enumerate(zip(actual, expected)):
        assert cpp == python, (i, cpp, python)
    print(f"{count}/{count} interleaved games matched ({refills} reshuffles; {ties} tie rounds).")


if __name__ == "__main__":
    main()
