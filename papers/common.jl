# Shared helpers for the paper scripts (no dependencies beyond CorrelatedCoordination).
using CorrelatedCoordination
using Printf
using Random

const RESULTS_DIR = joinpath(@__DIR__, "results")

_mean(x) = isempty(x) ? NaN : sum(x) / length(x)
_std(x) = length(x) < 2 ? 0.0 : sqrt(sum((v - _mean(x))^2 for v in x) / (length(x) - 1))
function _median(x)
    isempty(x) && return NaN
    s = sort(collect(x)); k = length(s)
    return isodd(k) ? s[(k + 1) ÷ 2] : (s[k ÷ 2] + s[k ÷ 2 + 1]) / 2
end

"`--quick` on the command line?"
quick_mode() = "--quick" in ARGS

"Write a vector of NamedTuples (same keys) to a CSV file in papers/results/."
function write_csv(name::AbstractString, rows)
    isempty(rows) && return nothing
    mkpath(RESULTS_DIR)
    path = joinpath(RESULTS_DIR, name)
    ks = keys(first(rows))
    open(path, "w") do io
        println(io, join(ks, ","))
        for r in rows
            println(io, join((x isa AbstractFloat ? @sprintf("%.10g", x) : string(x) for x in values(r)), ","))
        end
    end
    println("wrote ", relpath(path, pwd()))
    return path
end

"""
    ccce2026_game(γ; n = 3, r = 2)

Game of the CC-CE paper's experiments (Im et al., L-CSS 2026): n aircraft queues,
r vertiports, cost in minutes

    J_i(x) = 5γ Σ_v x_iv (N_v(x) − 1) + 5 (n − 1) Σ_v (1 − x_iv).

"""
ccce2026_game(γ; n = 3, r = 2) = vertiport_game(r, n; γ = γ, unit = 5.0, W = fill(5.0 * (n - 1), n, r))
