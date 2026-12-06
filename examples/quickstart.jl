# Run: julia --project=. examples/quickstart.jl   (from the CorrelatedCoordination folder)
using CorrelatedCoordination

# --- 1. A game: built-in, from matrices, or from a cost function -------------
g = chicken()                                         # costs = −payoffs

# Your own 2-player game from cost matrices (rows: player 1, cols: player 2):
my = bimatrix_game([1 4; 0 3], [1 0; 4 3])

# Your own N-player game from a cost function J(i, a), a::NTuple{N,Int}:
congestion = FunctionGame((i, a) -> count(==(a[i]), a), (3, 3, 3))   # 3 players, 3 routes

# --- 2. Solve: pick a concept and an objective --------------------------------
s = solve_ce(g, CE())                                 # welfare-max CE (SumCost)
display(s); println()
println("distribution: ", distribution(s))

s_cc = solve_ce(g, CCCE(alpha = 0.95, sigma = 0.5))   # chance-constrained CE
s_rr = solve_ce(g, RRCE(); objective = MaxCost())     # fair mixture of pure NE
println("CCCE costs  = ", s_cc.expected_costs)
println("RRCE costs  = ", s_rr.expected_costs)

s_c = solve_ce(congestion, CE(); objective = MaxCost())
println("congestion: max cost ", s_c.objective_value, " using ", length(distribution(s_c)), " profiles")

# --- 3. Check what you got ---------------------------------------------------
println("CCCE valid?       ", check_equilibrium(g, s_cc))
println("worst row slack:  ", equilibrium_slack(g, s_cc).slack)
println("max P(violation): ", maximum(v.prob for v in violation_probabilities(g, s_cc; sigma = 0.5)))
