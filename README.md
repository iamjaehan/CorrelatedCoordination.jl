# CorrelatedCoordination.jl

Correlated equilibria (CE) and their reduced-rank and chance-constrained
variants for finite games, all solved as linear programs (JuMP + HiGHS).
Players minimize cost.

| Concept | Call | Paper |
|:--|:--|:--|
| CE | `CE()` | Aumann 1974 |
| RRCE: mixture of pure Nash equilibria | `RRCE()` | Im et al. 2024 |
| CCCE: chance-constrained CE | `CCCE(alpha = 0.95, sigma = σ)` | Im et al. 2026a |
| RRCCCE: mixture of chance-constrained pure NE | `RRCCCE(alpha = 0.95, sigma = σ)` | Im et al. 2026b |
| Restricted variants | any of the above with `support = S` | Im et al. 2026b |

## Install

```julia
pkg> add https://github.com/iamjaehan/CorrelatedCoordination.jl
```

## Quick start

```julia
using CorrelatedCoordination

g = chicken()                                   # a built-in 2-player game
s = solve_ce(g, CE())                           # minimize total expected cost
distribution(s)        # [(2,2) => 0.5, (2,1) => 0.25, (1,2) => 0.25]
s.expected_costs       # [-5.25, -5.25]

solve_ce(g, RRCE(); objective = MaxCost())
solve_ce(g, CCCE(alpha = 0.95, sigma = 0.5))
```

More: `examples/quickstart.jl`, `examples/vertiport.jl`.

## Defining a game

```julia
g = bimatrix_game(A, B)                         # 2 players, cost matrices
g = TensorGame([C1, C2, C3])                    # costs[i][a1, a2, a3] = J_i(a)
g = FunctionGame((i, a) -> J(i, a), (m1, m2, m3))   # cost computed on demand
```

`a` is a tuple of action indices. `cost(g, i, a)` evaluates a cost, and
`tabulate(g)` turns any game into a `TensorGame` whose arrays (`g.costs[i]`)
you can edit directly. Built-in games: `chicken`, `prisoners_dilemma`,
`battle_of_sexes`, `matching_pennies`, `runway_queue_game`, `vertiport_game`.

## What is solved

For a distribution z over joint actions, the obedience constraint of player
i, recommended action ā_i and deviation a_i' is

```
Σ_{a: a_i = ā_i} z(a) [ J_i(a_i', a_-i) − J_i(a) ]  ≥  κ · p_i(ā_i),     p_i(ā_i) = Σ_{a: a_i = ā_i} z(a)
```

with κ = 0 for CE and κ = Φ⁻¹(α) σ_i for CCCE. There is one such constraint for
every (i, ā_i, a_i'), Σ_i m_i(m_i − 1) in total. RRCE and RRCCCE instead
enumerate the pure equilibria and optimize over their mixtures, so their LP has
no obedience constraints. Every mixture of pure equilibria still satisfies them.

`solve_ce(g, concept; objective, support, optimizer)` options:

- `objective`: `SumCost()` (default), `MaxCost()`, `MeanMax(β)`,
  `WeightedSum(w)`, `FairnessThreshold(Δ)` (RRCE paper, Eq. 20), `Feasibility()`,
  `CustomObjective(f)`.
- `support`: `:full` (default), a list of joint actions, or a predicate.
  This restricts z (CE/CCCE) or the pure-equilibrium search (RRCE/RRCCCE).
- `sigma`: a number, a per-player vector, or `(i, ā_i, a_i') -> σ`.

## Reading the result

```julia
s.status                     # :optimal, :infeasible, :no_pure_equilibrium, ...
s.profiles, s.probs          # the distribution; distribution(s) lists its support
s.expected_costs             # C_i(z)
s.objective_value
s.n_pure_equilibria          # RRCE / RRCCCE
s.deviation_duals            # (i, ai, ai′, dual) per obedience constraint in the LP (CE / CCCE)

check_equilibrium(g, s)      # re-checks every obedience constraint
equilibrium_slack(g, s)      # the tightest constraint and its slack
is_pure_equilibrium(g, a)    # is joint action a a pure NE?
simulate_play(rng, g, s; sigma = σ)   # realized cost and deviation rate under noise
gini(s), fairness_gap(s)
```

## Paper examples

```bash
julia --project=. papers/rrce2024.jl             # RRCE paper, Figs. 2-3
julia --project=. papers/ccce2026_alpha.jl       # CCCE paper, Fig. 3
julia --project=. papers/ccce2026_infogain.jl    # CCCE paper, Fig. 4
```

Add `--quick` for a smaller run. Results are written to `papers/results/`.
Both papers used the PATH solver. These scripts use an LP solver, so
computation times can differ from the papers.

## Citing

```bibtex
@article{aumann1974subjectivity,
  author  = {Aumann, Robert J.},
  title   = {Subjectivity and Correlation in Randomized Strategies},
  journal = {Journal of Mathematical Economics},
  volume  = {1},
  number  = {1},
  pages   = {67--96},
  year    = {1974}
}

@article{im2024coordination,
  author  = {Im, Jaehan and Yu, Yue and Fridovich-Keil, David and Topcu, Ufuk},
  title   = {Coordination in Noncooperative Multiplayer Matrix Games via Reduced Rank Correlated Equilibria},
  journal = {IEEE Control Systems Letters},
  volume  = {8},
  pages   = {1637--1642},
  year    = {2024},
  doi     = {10.1109/LCSYS.2024.3414976}
}

@article{im2026chance,
  author  = {Im, Jaehan and Topcu, Ufuk and Fridovich-Keil, David},
  title   = {Chance-Constrained Correlated Equilibria for Robust Noncooperative Coordination},
  journal = {IEEE Control Systems Letters},
  volume  = {10},
  pages   = {1273--1278},
  year    = {2026},
  doi     = {10.1109/LCSYS.2026.3705300}
}

@article{im2026scaling,
  author  = {Im, Jaehan and Topcu, Ufuk and Fridovich-Keil, David},
  title   = {Scaling Chance-Constrained Correlated Equilibrium Computation for Exclusive Resource-Assignment Games},
  journal = {arXiv preprint arXiv:2609.13565},
  year    = {2026}
}
```

## Tests

```julia
pkg> test CorrelatedCoordination
```

## Acknowledgements

This package was developed at The University of Texas at Austin, in the
[Autonomous Systems Group](https://autonomy.oden.utexas.edu/Groups/autonomous-systems-group)
and the [CLeAR Lab](https://clearoboticslab.github.io/), as part of the
research in the papers listed above.

## License

MIT. See [LICENSE](LICENSE).
