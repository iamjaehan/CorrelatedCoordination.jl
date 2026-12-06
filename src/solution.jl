# =============================================================================
# Solution container
# =============================================================================

"""
    CESolution

Result of [`solve_ce`](@ref).

Fields
- `concept`, `objective`  : what was solved
- `status::Symbol`        : `:optimal`, `:infeasible`, `:no_pure_equilibrium`, or
                            the solver's termination status as a Symbol
- `profiles`, `probs`     : the correlated distribution: `probs[k]` is the
                            probability of joint profile `profiles[k]`
                            (for hull concepts, `profiles` are the pure equilibria)
- `expected_costs`        : C_i(z) per player
- `objective_value`       : optimal LP objective (`NaN` if not solved)
- `n_candidates`          : |S| (size of the support / candidate set)
- `n_pure_equilibria`     : number of (CC-)PNE found (hull concepts), else `nothing`
- `n_constraints`         : number of deviation rows added (deviation concepts)
- `deviation_duals`       : `(i, ai, ai′, dual)` per deviation row: the shadow price of
                            obedience constraint (i, ai → ai′) (deviation concepts with
                            an LP solver that returns duals; rows pruned as redundant are
                            omitted, their dual is 0)
- `timings`               : `(search, build, solve, total)` seconds
- `model`                 : the JuMP model if `keep_model = true`, else `nothing`
"""
struct CESolution{N,C<:SolutionConcept,O<:AbstractObjective}
    concept::C
    objective::O
    status::Symbol
    raw_status::String
    profiles::Vector{NTuple{N,Int}}
    probs::Vector{Float64}
    expected_costs::Vector{Float64}
    objective_value::Float64
    n_candidates::Int
    n_pure_equilibria::Union{Nothing,Int}
    n_constraints::Int
    deviation_duals::Vector{NamedTuple{(:i, :ai, :ai′, :dual),Tuple{Int,Int,Int,Float64}}}
    timings::NamedTuple{(:search, :build, :solve, :total),NTuple{4,Float64}}
    model::Union{Nothing,JuMP.Model}
end

isoptimal(s::CESolution) = s.status === :optimal

"""
    distribution(sol; atol = 1e-9) -> Vector{Pair{NTuple,Float64}}

Profiles with probability above `atol`, most likely first.
"""
function distribution(s::CESolution; atol::Real = 1e-9)
    keep = findall(>(atol), s.probs)
    pairs = [s.profiles[k] => s.probs[k] for k in keep]
    sort!(pairs; by = last, rev = true)
    return pairs
end

"""
    sample_profile([rng,] sol) -> NTuple

Draw one joint recommendation from the solution's distribution.
"""
function sample_profile(rng::AbstractRNG, s::CESolution)
    isoptimal(s) || throw(ArgumentError("cannot sample from a solution with status $(s.status)"))
    u = rand(rng) * sum(s.probs)
    acc = 0.0
    for k in eachindex(s.probs)
        acc += s.probs[k]
        u <= acc && return s.profiles[k]
    end
    return s.profiles[findlast(>(0), s.probs)]
end
sample_profile(s::CESolution) = sample_profile(default_rng(), s)

function Base.show(io::IO, ::MIME"text/plain", s::CESolution)
    println(io, "CESolution: ", s.concept, " / ", nameof(typeof(s.objective)), " -> ", s.status)
    if isoptimal(s)
        println(io, "  objective      = ", round(s.objective_value; sigdigits = 6))
        println(io, "  expected costs = ", round.(s.expected_costs; sigdigits = 5))
        println(io, "  support used   = ", count(>(1e-9), s.probs), " of ", length(s.probs), " profiles")
    end
    print(io, "  |S| = ", s.n_candidates)
    s.n_pure_equilibria === nothing || print(io, ", pure equilibria = ", s.n_pure_equilibria)
    s.n_constraints > 0 && print(io, ", deviation rows = ", s.n_constraints)
    t = s.timings
    print(io, "\n  time: search ", _fmt(t.search), ", build ", _fmt(t.build), ", solve ", _fmt(t.solve))
end
Base.show(io::IO, s::CESolution) = print(io, "CESolution(", s.concept, ", ", s.status, ")")

_fmt(t) = string(round(t; sigdigits = 3), "s")
