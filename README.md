# When to Stop in Flip 7

**Exact Solo Theory and Multiplayer Simulation**  
Christian F. Brinkmann, Thomas Norrenbrock, and Tobias H. Brinkmann

[Read online](https://paper.christian-f-brinkmann.de/flip7/) ·
[Download the paper](https://paper.christian-f-brinkmann.de/flip7/flip7.pdf) ·
[German strategy flyer (2 pages, PDF)](paper/flip7-flyer-de.pdf) ·
[Reproduce the results](paper/README.md)

How much more risk should you take when more people sit down to play?
We compare simple stopping rules with an exact solo benchmark and analyze
993,183,385 multiplayer games at tables of three to 18 players.

Against opponents who use uniformly sampled number-only cutoffs from 15
to 40 and keep drawing while protected by Second Chance, a simple rule
works well. Add only the number cards, keep drawing while protected, and
otherwise stop at `min(29, 24 + floor(players / 2))` points. The paper
describes the trade-off between winning and busting, and how the result
depends on the opponent pool.

## Repository guide

- [Manuscript](paper/flip7.tex), [PDF](paper/flip7.pdf) and [offline edition](paper/site/)
- [Multiplayer engine and analysis](paper/expanded/), [data](paper/expanded/data/) and [tables and figures](paper/expanded/results/)
- [Exact solo solver](paper/exact.py) and [independent recurrence](paper/sevens.py)
- [Exploratory notebook](flip7.ipynb) and earlier experiments in `paper/` for background

The [reproduction guide](paper/README.md) identifies the files used for
the current paper. The supplied data are sufficient to regenerate its
multiplayer tables and figures without running new games.
