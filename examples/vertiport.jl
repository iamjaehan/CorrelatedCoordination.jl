# Run: julia --project=. examples/vertiport.jl   (from the CorrelatedCoordination folder)
#
# All solution concepts on the vertiport occupancy game, full joint action
# space X vs. the exclusive-assignment set F (restricted variants).
using CorrelatedCoordination
using Printf

r, n = 2, 4                     # resources, agents  ->  |X| = 2^(r n) = 256, |F| = n^r = 16
γ, unit = 2.0, 5.0              # congestion penalty unit·γ per co-occupant
ρ = [4.0, 5.5, 4.5, 6.0]        # per-agent yield cost
W = repeat(ρ, 1, r)             # w_iv = ρ_i
σ = 2.5                         # q_α σ ≈ 4.1: only 1 of the 16 profiles in F is a CC-PNE
α = 0.95

g = vertiport_game(r, n; γ = γ, unit = unit, W = W)
F = exclusive_profiles(r, n)
obj = FairnessThreshold(3.0)

runs = [
    ("CE",              CE(),                         :full),
    ("CCCE",            CCCE(alpha = α, sigma = σ),   :full),
    ("Restricted CCCE", CCCE(alpha = α, sigma = σ),   F),
    ("RRCE",            RRCE(),                       :full),
    ("RRCCCE / X",      RRCCCE(alpha = α, sigma = σ), :full),
    ("RRCCCE / F",      RRCCCE(alpha = α, sigma = σ), F),
]

@printf("%-16s %-20s %10s %8s %6s %6s %9s\n", "method", "status", "objective", "gini", "|S|", "#PNE", "time[s]")
for (name, concept, support) in runs
    s = solve_ce(g, concept; objective = obj, support = support)
    ok = isoptimal(s)
    @printf("%-16s %-20s %10s %8s %6d %6s %9.4f\n", name, s.status,
            ok ? @sprintf("%.4f", s.objective_value) : "-",
            ok ? @sprintf("%.4f", gini(s)) : "-",
            s.n_candidates, something(s.n_pure_equilibria, "-"), s.timings.total)
    ok && @assert check_equilibrium(g, s)
end
