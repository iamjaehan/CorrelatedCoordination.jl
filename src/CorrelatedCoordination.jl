"""
    CorrelatedCoordination

LP-based correlated-equilibrium toolkit for finite normal-form games with
costs (players minimize).

Solution concepts (all solved as linear programs):

| concept      | feasible set                                                         |
|:-------------|:---------------------------------------------------------------------|
| `CE()`       | correlated equilibria                                                |
| `CCCE(...)`  | chance-constrained CE (deviation margin q_α σ_i)                     |
| `RRCE()`     | reduced-rank CE: convex hull of pure Nash equilibria                 |
| `RRCCCE(...)`| reduced-rank CCCE: hull of chance-constrained pure NE (CC-PNE)       |

Any of them can be *restricted* to a candidate set of joint profiles with the
`support` keyword of [`solve_ce`](@ref), e.g. Restricted-CCCE =
`solve_ce(game, CCCE(...); support = S)`.
"""
module CorrelatedCoordination

using JuMP
import HiGHS
using Random: AbstractRNG, default_rng
using SpecialFunctions: erf, erfinv

include("games.jl")
include("margins.jl")
include("concepts.jl")
include("objectives.jl")
include("solution.jl")
include("equilibria.jl")
include("solve.jl")
include("analysis.jl")
include("zoo.jl")

# games
export AbstractGame, TensorGame, FunctionGame,
       num_players, action_sizes, cost, cost_vector, action_labels,
       all_profiles, num_profiles, tabulate, from_payoffs, bimatrix_game
# margins
export AbstractMargin, ZeroMargin, GaussianMargin, deviation_margin, alpha_to_z
# concepts
export SolutionConcept, CE, CCCE, RRCE, RRCCCE, margin_of, is_hull
# objectives
export AbstractObjective, SumCost, WeightedSum, MaxCost, MeanMax,
       FairnessThreshold, Feasibility, CustomObjective
# solving
export solve_ce, CESolution, isoptimal, distribution, sample_profile
# equilibria / analysis
export is_pure_equilibrium, pure_equilibria,
       expected_costs, equilibrium_slack, check_equilibrium,
       violation_probabilities, simulate_violations, simulate_play,
       gini, fairness_gap
# example games
export chicken, prisoners_dilemma, battle_of_sexes, matching_pennies,
       vertiport_game, exclusive_profiles, runway_queue_game

end # module
