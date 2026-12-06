# CorrelatedCoordination.jl

A small Julia toolkit for computing **correlated equilibria (CE)** and their
**reduced-rank** and **chance-constrained** variants in finite normal-form
games. Every concept is solved as a **linear program** (JuMP + HiGHS by default).

| Concept | Call | Feasible set | Reference |
|:--|:--|:--|:--|
| CE | `CE()` | correlated equilibria | [Aumann 1974] |
| RRCE | `RRCE()` | reduced-rank CE: convex hull of pure Nash equilibria | [Im et al. 2024] |
| CCCE | `CCCE(alpha=…, sigma=…)` | chance-constrained CE | [Im et al. 2026] |
| RRCCCE | `RRCCCE(alpha=…, sigma=…)` | reduced-rank CCCE: convex hull of chance-constrained PNE | [Scaling CCCE] |
| Restricted CCCE (or any of the above) | `solve_ce(…; support = S)` | the same, with the distribution supported on `S` | [Scaling CCCE] |

## Install

```julia
pkg> add https://github.com/iamjaehan/CorrelatedCoordination.jl
```

## Quick start

```julia
using CorrelatedCoordination

g = chicken()                                          # built-in example (costs)
s = solve_ce(g, CE())                                  # welfare-maximizing CE
distribution(s)        # [(2,2) => 0.5, (2,1) => 0.25, (1,2) => 0.25]
s.expected_costs       # [-5.25, -5.25]

solve_ce(g, CCCE(alpha = 0.95, sigma = 0.5))           # chance-constrained CE
solve_ce(g, RRCE(); objective = MaxCost())             # fair mixture of pure NE
```

See `examples/quickstart.jl` and `examples/vertiport.jl`.

## Formulations

Players **minimize cost** J_i(a). Let z be a distribution over a support S ⊆ X
(S = X by default) and p_i(ā_i) = Σ_{a∈S: a_i=ā_i} z(a).

**CE / CCCE.** For every player i, recommendation ā_i, and deviation a_i' (over the
*full* action set of i, even when S is restricted):

```
Σ_{a∈S: a_i=ā_i} z(a) [ J_i(a_i', a_-i) − J_i(a) ]  ≥  κ_i · p_i(ā_i)
```

- CE: κ_i = 0.
- CCCE: κ_i = q_α σ_i, with q_α = Φ⁻¹(α). This is the deterministic equivalent of
  P(obedience) ≥ α when the deviation gain is perturbed by η_i p_i(ā_i), η_i ~ N(0, σ_i²).
  Each obedience constraint is chance-constrained individually under Gaussian
  noise; this is the model of [Im et al. 2026]. Other noise models or joint
  chance constraints are not built in, but a per-row margin function `sigma`
  (see below) covers many variations.

**RRCE / RRCCCE.** First find the pure profiles a ∈ S with
J_i(a_i', a_-i) − J_i(a) ≥ κ_i for all i, a_i' (PNE for κ=0, CC-PNE for κ = q_α σ_i),
then optimize over mixtures z = Σ_k λ_k δ(a^k). Every such mixture is itself a
(CC-)CE, and the LP has only |PNE| variables and no deviation rows.

**Objectives** (all functions of the expected costs C_i(z) = Σ_a z(a) J_i(a), so all stay LPs):

| Objective | Minimizes |
|:--|:--|
| `SumCost()` (default) | Σ_i C_i |
| `WeightedSum(w)` | Σ_i w_i C_i |
| `MaxCost()` | max_i C_i |
| `MeanMax(β)` | β · mean_i C_i + (1−β) · max_i C_i |
| `FairnessThreshold(Δ)` | Σ_i max(C_i + Δ, max_j C_j) − nΔ (the RRCE fairness objective) |
| `Feasibility()` | 0 (any feasible point) |
| `CustomObjective(f)` | `f(model, c, z)`; you build the expression |

## Defining your own game

```julia
# dense: one cost tensor per player, costs[i][a_1, …, a_N]
g = TensorGame([C1, C2, C3])
g = bimatrix_game(A, B)                    # 2 players, cost matrices
g = bimatrix_game(A, B; payoff = true)     # given as payoffs (converted to costs)

# implicit: cost computed on demand (nothing of size |X| is built)
g = FunctionGame((i, a) -> my_cost(i, a), (m1, m2, m3))
```

Any type implementing `action_sizes(g)` and `cost(g, i, a::NTuple)` as a subtype of
`AbstractGame{N}` also works. `tabulate(g)` turns an implicit game into a dense one.

## Restricted problems

`support` accepts `:full`, a list of joint profiles, or a predicate:

```julia
g = vertiport_game(3, 5; γ = 2.0, W = W)
F = exclusive_profiles(3, 5)                     # |F| = n^r instead of 2^(rn)

solve_ce(g, CCCE(alpha = 0.95, sigma = 2.0); support = F)     # Restricted CCCE
solve_ce(g, RRCCCE(alpha = 0.95, sigma = 2.0); support = F)   # CC-PNE search only over F
solve_ce(g, RRCCCE(alpha = 0.95, sigma = 2.0); support = F,
         verify = false)                          # skip the check if F is certified
solve_ce(g, CE(); support = a -> a[1] != a[2])    # predicate form
```

With a `FunctionGame` and a list `support`, the full joint action space is
never enumerated, so this scales to games whose X would not fit in memory.

`sigma` can be a number, a per-player vector, or a function `(i, ā_i, a_i') -> σ`
(for example, to switch the chance constraint off on selected rows).

## Results and checks

`solve_ce` returns a `CESolution` with `status` (`:optimal`, `:infeasible`,
`:no_pure_equilibrium`, …), `profiles`, `probs`, `expected_costs`,
`objective_value`, `n_candidates`, `n_pure_equilibria`, `n_constraints`,
and `timings = (search, build, solve, total)`.

```julia
check_equilibrium(g, s)                       # independent re-check vs. full action sets
equilibrium_slack(g, s)                       # worst deviation row and its slack
violation_probabilities(g, s; sigma = σ)      # exact P(obedience fails) per row (≤ 1−α for CCCE)
simulate_violations(rng, g, s; sigma = σ)     # Monte Carlo version, shared η_i per player
sample_profile(rng, s)                        # draw a recommendation
gini(s), fairness_gap(s)
```

`gini` uses the standard definition Σ_i Σ_j |c_i − c_j| / (2 n² mean(c)).

Use another LP solver with `optimizer = Gurobi.Optimizer` and so on, and get the
JuMP model back with `keep_model = true` (for duals or extra constraints).

## Citing

If you use CorrelatedCoordination in your research, please cite the papers that introduce the
concepts you use.

- **[Aumann 1974]** R. J. Aumann. Subjectivity and correlation in randomized
  strategies. *Journal of Mathematical Economics*, 1(1):67–96, 1974.
- **[Im et al. 2024]** J. Im, Y. Yu, D. Fridovich-Keil, and U. Topcu. Coordination
  in noncooperative multiplayer matrix games via reduced rank correlated
  equilibria. *IEEE Control Systems Letters*, 8:1637–1642, 2024.
  [doi:10.1109/LCSYS.2024.3414976](https://doi.org/10.1109/LCSYS.2024.3414976),
  [arXiv:2403.10384](https://arxiv.org/abs/2403.10384)
- **[Im et al. 2026]** J. Im, U. Topcu, and D. Fridovich-Keil. Chance-constrained
  correlated equilibria for robust noncooperative coordination.
  *IEEE Control Systems Letters*, 10:1273–1278, 2026.
  [doi:10.1109/LCSYS.2026.3705300](https://doi.org/10.1109/LCSYS.2026.3705300),
  [arXiv:2603.14141](https://arxiv.org/abs/2603.14141)
- **[Scaling CCCE]** J. Im, U. Topcu, and D. Fridovich-Keil. Scaling
  chance-constrained correlated equilibrium computation for exclusive
  resource-assignment games. arXiv preprint, 2026.
  [arXiv:2609.13565](https://arxiv.org/abs/2609.13565)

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

The tests cover textbook values (Aumann's chicken, prisoner's dilemma, matching
pennies), the inclusions RRCE ⊆ CE and restricted ⊆ full, the reduction of CCCE
to CE at σ = 0, the equality of Restricted-CCCE and RRCCCE on the exclusive set
of the vertiport game, and the α-level guarantee of the chance constraint.
