# =============================================================================
# Im, Topcu, Fridovich-Keil. "Chance-Constrained Correlated Equilibria for Robust
# Noncooperative Coordination." IEEE L-CSS 10:1273–1278, 2026.
#
# Fig. 4: information acquisition. Solve the baseline CC-CE (α = 0.9), pick five
# deviation constraints c = (i, a_i, a_i') by one of four rules, halve their
# uncertainty (σ_c → 0.5 σ_c), re-solve, and compare the nominal cost with the
# baseline. Rules:
#   Random     five constraints uniformly at random
#   Top-σ      largest σ_i(c)
#   Top-λ      largest optimal dual λ*_c (shadow price)
#   InfoGain   largest InfoGain_c = σ_i(c) λ*_c π_c   (Eq. 16)
# Same noise model as ccce2026_alpha.jl; γ ∈ {1.3, 1.5, 1.8, 2.0}.
# Ranking is over all n·m(m−1) = 36 deviation constraints; a constraint that the
# LP never needed has λ*_c = 0.
#
# Game: `ccce2026_game(γ)` in common.jl.
#
# Run (from the package root):
#   julia --project=. papers/ccce2026_infogain.jl            # 10 trials per γ
#   julia --project=. papers/ccce2026_infogain.jl --quick    # 3 trials per γ
# =============================================================================
include("common.jl")

const N, R, ALPHA, K = 3, 2, 0.9, 5
const GAMMAS = [1.3, 1.5, 1.8, 2.0]
const SIGMA_MAX = 1.6
const STRATEGIES = ["Random", "Top-σ", "Top-λ", "InfoGain"]
const SIGMA_SCALE = 0.5     # factor applied to the selected σ_c

# every deviation constraint with its σ, dual and recommendation probability
function constraint_table(g, s, σ)
    duals = Dict((d.i, d.ai, d.ai′) => d.dual for d in s.deviation_duals)
    π = Dict{Tuple{Int,Int},Float64}()
    for (a, p) in zip(s.profiles, s.probs), i in 1:N
        π[(i, a[i])] = get(π, (i, a[i]), 0.0) + p
    end
    m = action_sizes(g)[1]
    return [(key = (i, ai, ai′), σ = σ[i], λ = get(duals, (i, ai, ai′), 0.0), π = get(π, (i, ai), 0.0))
            for i in 1:N for ai in 1:m for ai′ in 1:m if ai′ != ai]
end

function pick(rows, strategy, rng)
    strategy == "Random" && return [r.key for r in rows[randperm(rng, length(rows))[1:K]]]
    score = strategy == "Top-σ" ? (r -> r.σ) :
            strategy == "Top-λ" ? (r -> r.λ) : (r -> r.σ * r.λ * r.π)
    return [r.key for r in sort(rows; by = score, rev = true)[1:K]]
end

function main(; trials = 10, seed = 42)
    rng = MersenneTwister(seed)
    out = NamedTuple[]
    for γ in GAMMAS
        g = ccce2026_game(γ)
        for t in 1:trials
            σ = SIGMA_MAX .* rand(rng, N)
            base = solve_ce(g, CCCE(alpha = ALPHA, sigma = σ))
            isoptimal(base) || continue
            tab = constraint_table(g, base, σ)
            for strat in STRATEGIES
                removed = Set(pick(tab, strat, rng))
                σc = (i, ai, ai′) -> (i, ai, ai′) in removed ? SIGMA_SCALE * σ[i] : σ[i]
                s = solve_ce(g, CCCE(alpha = ALPHA, sigma = σc))
                push!(out, (gamma = γ, trial = t, method = strat,
                             nominal = s.objective_value, baseline = base.objective_value,
                             normalized = s.objective_value / base.objective_value))
            end
        end
    end

    println("\nCC-CE paper, Fig. 4  (α=$ALPHA, σ × $(SIGMA_SCALE) on $K constraints, $trials trials per γ)")
    println("mean nominal cost normalized by the baseline CC-CE (lower is better):")
    @printf("%-6s", "γ"); foreach(s -> @printf("%10s", s), STRATEGIES); println()
    for γ in GAMMAS
        @printf("%-6.2f", γ)
        for strat in STRATEGIES
            @printf("%10.4f", _mean([r.normalized for r in out if r.gamma == γ && r.method == strat]))
        end
        println()
    end
    write_csv(quick_mode() ? "ccce2026_infogain_quick.csv" : "ccce2026_infogain.csv", out)
end

if abspath(PROGRAM_FILE) == @__FILE__
    quick_mode() ? main(trials = 3) : main()
end
