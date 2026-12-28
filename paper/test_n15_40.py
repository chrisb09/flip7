"""C++ checks: python3 -m unittest discover -s paper -p 'test_n15_40.py'."""

import random
import subprocess
import tempfile
import unittest

import interleaved
import n15_40 as sweep


class NumberCutoff:
    def __init__(self, cutoff):
        self.cutoff = cutoff

    def draw_card(self, hand, *_):
        return ("Second Chance" in hand
                or sum(c for c in hand if isinstance(c, int)) < self.cutoff)


class RecordingRandom(random.Random):
    def __init__(self, seed):
        super().__init__(seed)
        self.decks = []

    def shuffle(self, cards):
        super().shuffle(cards)
        self.decks.append([sweep.CARD_TO_ID[c] for c in cards])


class SweepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="flip7-sweep-test-", dir="/tmp/opencode")
        cls.exe = sweep.compile_binary(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_round_fixtures(self):
        self.assertEqual(sweep.verify_interleaved(self.exe), 11)

    def test_legacy_notebook_parity(self):
        sweep.verify_against_notebook(self.exe, n_games=200)

    def test_independent_python_full_game_parity(self):
        count = 1200
        rng = random.Random(81324)
        payload = [str(count)]
        expected = []
        reshuffles = 0
        for g in range(count):
            n = 3 + g % 6
            cutoffs = [rng.randint(15, 40) for _ in range(n)]
            deck_rng = RecordingRandom(g + 192000)
            game = interleaved.Game([NumberCutoff(c) for c in cutoffs], rng=deck_rng)
            result = game.play()
            expected.append([result["rounds_played"]] + result["scores"])
            reshuffles += game.reshuffles
            payload.append(f"{n} {len(deck_rng.decks)} " + " ".join(map(str, cutoffs)))
            for deck in deck_rng.decks:
                payload.append(f"{len(deck)} " + " ".join(map(str, deck)))
        proc = subprocess.run(
            [str(self.exe), "--interleaved-replay"], input="\n".join(payload) + "\n",
            text=True, capture_output=True, check=True,
        )
        actual = [[int(v) for v in line.split()] for line in proc.stdout.splitlines()]
        self.assertEqual(actual, expected)
        self.assertGreater(reshuffles, count)
        print(f"Python/C++ parity: {count} games, {reshuffles} discard reshuffles")

    def test_whole_game_cross_product_identities_both_modes(self):
        for mode in ([], ["--interleaved"]):
            out = subprocess.run(
                [str(self.exe), "--threads", "1", "--scale", "0.0001", *mode],
                capture_output=True, text=True, check=True,
            ).stdout
            cells, joint, games = {}, {}, {}
            for line in out.splitlines():
                p = line.split()
                if p[0] == "CELL":
                    cells[int(p[1]), int(p[2])] = (int(p[3]), float(p[7]))
                elif p[0] == "JOINT":
                    n, c, d, g = map(int, p[1:5])
                    games[n] = g
                    joint[n, c, d] = tuple(map(float, p[5:]))
            cutoffs = range(15, 41)
            for n, g in games.items():
                self.assertAlmostEqual(sum(joint[n, c, d][0]
                                           for c in cutoffs for d in cutoffs), n*n*g)
                self.assertAlmostEqual(sum(joint[n, c, d][2]
                                           for c in cutoffs for d in cutoffs), g)
                for c in cutoffs:
                    a, w = cells[n, c]
                    self.assertAlmostEqual(sum(joint[n, c, d][0] for d in cutoffs), n*a)
                    self.assertAlmostEqual(sum(joint[n, c, d][1] for d in cutoffs), a)
                    self.assertAlmostEqual(sum(joint[n, d, c][1] for d in cutoffs), n*w)
                    for d in cutoffs:
                        self.assertEqual(joint[n, c, d][0], joint[n, d, c][0])
                        self.assertAlmostEqual(joint[n, c, d][2], joint[n, d, c][2])


if __name__ == "__main__":
    unittest.main()
