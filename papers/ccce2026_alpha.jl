# =============================================================================
# Im, Topcu, Fridovich-Keil. "Chance-Constrained Correlated Equilibria for Robust
# Noncooperative Coordination." IEEE L-CSS 10:1273–1278, 2026.
#
# Fig. 3: Naive-CE vs. CC-CE over the confidence level α.
#
# Setting (Sec. VI): n = 3 aircraft queues, m = 2 vertiports (4 actions each),
# congestion multiplier γ = 2 (game: see below), coordinator objective Eq. 23
# (total expected cost), σ_i ~ U(0, 1.6) per agent
# and trial, 100 trials, 100 noise realizations per solution.
#
# Metrics per method: nominal cost E_z[Σ_i J_i], realized cost after agents
# respond to their noisy deviation incentives (Eqs. 5–7, `simulate_play`), and
# deviation rate (fraction of realizations with at least one deviator).
#
# Game: `ccce2026_game(γ)` in common.jl.
#
# Run (from the package root):
#   julia --project=. papers/ccce2026_alpha.jl            # paper setting
#   julia --project=. papers/ccce2026_alpha.jl --quick    # 10 trials
# =============================================================================
include("common.jl")

const N, R, GAMMA = 3, 2, 2.0
const ALPHAS = [0.66, 0.80, 0.90, 0.95, 0.99, 0.999]
const SIGMA_MAX = 1.6

function main(; trials = 100, noise = 100, seed = 42)
    rng = MersenneTwister(seed)
    g = ccce2026_game(GAMMA)
    methods = [("Naive-CE", CE()); [(@sprintf("CC-CE a=%.3g", α), α) for α in ALPHAS]]
    rows = NamedTuple[]
    for t in 1:trials
        σ = SIGMA_MAX .* rand(rng, N)
        for (name, spec) in methods
            concept = spec isa CE ? spec : CCCE(alpha = spec, sigma = σ)
            s = solve_ce(g, concept)                  # objective: SumCost (Eq. 23)
            if !isoptimal(s)
                push!(rows, (trial = t, method = name, status = string(s.status), nominal = NaN,
                             realized = NaN, deviation_rate = NaN))
                continue
            end
            ev = simulate_play(rng, g, s; sigma = σ, nsamples = noise)
            push!(rows, (trial = t, method = name, status = "optimal", nominal = ev.expected_cost,
                         realized = ev.realized_mean, deviation_rate = ev.deviation_rate))
        end
    end

    println("\nCC-CE paper, Fig. 3  (n=$N, m=$R vertiports, γ=$GAMMA, σ_i~U(0,$SIGMA_MAX), $trials trials × $noise realizations)")
    @printf("%-14s %10s %10s %10s %16s %8s\n", "method", "nominal", "realized", "dev.rate", "realized vs CE", "solved")
    base = _mean([r.realized for r in rows if r.method == "Naive-CE" && r.status == "optimal"])
    for (name, _) in methods
        ok = [r for r in rows if r.method == name && r.status == "optimal"]
        rz = _mean([r.realized for r in ok])
        @printf("%-14s %10.3f %10.3f %10.3f %+15.1f%% %4d/%d\n", name,
                _mean([r.nominal for r in ok]), rz, _mean([r.deviation_rate for r in ok]),
                100 * (rz - base) / base, length(ok), trials)
    end
    write_csv(quick_mode() ? "ccce2026_alpha_quick.csv" : "ccce2026_alpha.csv", rows)
end

if abspath(PROGRAM_FILE) == @__FILE__
    quick_mode() ? main(trials = 10) : main()
end
