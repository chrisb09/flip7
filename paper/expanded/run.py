"""Reproduce the two cutoff experiments. Run controls separately (README)."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


ROOT = Path(__file__).resolve().parent
EXPERIMENTS = {"numbers": (1, 260_000_000, 20261227001),
               "families": (4, 234_000_000, 20261237001)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--experiment", choices=list(EXPERIMENTS))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    flags = ["-O3", "-march=native", "-std=c++17", "-pthread", "-Wall", "-Wextra"]
    sources = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
               for f in ("game.hpp", "sweep.cpp", "run.py")}
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work) / "sweep"
        subprocess.run(["g++", *flags, ROOT/"sweep.cpp", "-o", exe], check=True)
        for name, (families, seats, seed) in EXPERIMENTS.items():
            if args.experiment and name != args.experiment:
                continue
            prefix = args.out / name
            if any(args.out.glob(name+"*")):
                raise FileExistsError(f"Use a fresh directory for {name}")
            start = time.monotonic()
            print(f"{name}, {families} families", flush=True)
            subprocess.run([exe, str(families), str(seats), str(seed), str(args.threads), prefix],
                           check=True)
            elapsed = time.monotonic()-start
            with (args.out / (name+"_diagnostics.csv")).open() as f:
                games = sum(int(r["games"]) for r in csv.DictReader(f))
            assert games == sum((seats+n-1)//n for n in range(3,19))
            with prefix.with_suffix(".csv").open("rb") as src, gzip.GzipFile(
                    prefix.with_suffix(".csv.gz"), "wb", mtime=0) as dest:
                shutil.copyfileobj(src, dest)
            prefix.with_suffix(".csv").unlink()
            info = dict(games=games, families=families, seats_per_size=seats, seed=seed,
                        seconds=elapsed, threads=args.threads, flags=flags, sha256=sources,
                        compiler=subprocess.check_output(["g++","-dumpfullversion"], text=True).strip())
            prefix.with_suffix(".json").write_text(json.dumps(info, indent=2)+"\n")
            print(info, flush=True)


if __name__ == "__main__":
    main()
