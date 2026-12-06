# =============================================================================
# Post-solve analysis: verification, chance-constraint checks, fairness metrics
# =============================================================================

"""
    expected_costs(g, profiles, probs) -> Vector{Float64}

C_i(z) = Σ_k probs[k] · J_i(profiles[k]).
"""
function expected_costs(g::AbstractGame{N}, profiles, probs) where {N}
    c = zeros(N)
    for (a, p) in zip(profiles, probs), i in 1:N
        c[i] += p * cost(g, i, a)
    end
    return c
end
expected_costs(g::AbstractGame, s::CESolution) = expected_costs(g, s.profiles, s.probs)

# Deviation rows of a distribution: one per (i, ai, ai′) with p_i(ai) > 0.
# gain = Σ_{a: a_i = ai} z(a) [J_i(ai′, a_-i) − J_i(a)]   (≥ 0 means obedient)
function _deviation_rows(g::AbstractGame{N}, profiles, probs) where {N}
    sz = action_sizes(g)
    rows = NamedTuple{(:i, :ai, :ai′, :p, :gain),Tuple{Int,Int,Int,Float64,Float64}}[]
    for i in 1:N
        groups = [Int[] for _ in 1:sz[i]]
        for k in eachindex(profiles)
            push!(groups[profiles[k][i]], k)
        end
        for ai in 1:sz[i]
            ks = groups[ai]
            p = sum((probs[k] for k in ks); init = 0.0)
            p <= 0 && continue
            for ai′ in 1:sz[i]
                ai′ == ai && continue
                gain = 0.0
                for k in ks
                    a = profiles[k]
                    gain += probs[k] * (cost(g, i, Base.setindex(a, ai′, i)) - cost(g, i, a))
                end
                push!(rows, (i = i, ai = ai, ai′ = ai′, p = p, gain = gain))
            end
        end
    end
    return rows
end

"""
    equilibrium_slack(g, sol; margin = margin_of(sol.concept))
    equilibrium_slack(g, profiles, probs; margin = ZeroMargin())

Worst deviation row: min over (i, ai, ai′) of gain − κ_i(ai, ai′) · p_i(ai).
Returns `(slack, row)`; the distribution satisfies the concept iff `slack ≥ 0`
(up to solver tolerance). Deviations range over the full action sets.
"""
function equilibrium_slack(g::AbstractGame, profiles, probs; margin::AbstractMargin = ZeroMargin())
    worst = Inf
    worst_row = nothing
    for r in _deviation_rows(g, profiles, probs)
        s = r.gain - deviation_margin(margin, r.i, r.ai, r.ai′) * r.p
        if s < worst
            worst, worst_row = s, r
        end
    end
    return (slack = worst, row = worst_row)
end
equilibrium_slack(g::AbstractGame, s::CESolution; margin::AbstractMargin = margin_of(s.concept)) =
    equilibrium_slack(g, s.profiles, s.probs; margin = margin)

"""
    check_equilibrium(g, sol; margin = margin_of(sol.concept), tol = 1e-7) -> Bool

Independent re-check that the solution's distribution satisfies every
deviation constraint of its concept against the FULL action sets.
"""
check_equilibrium(g::AbstractGame, s::CESolution; margin::AbstractMargin = margin_of(s.concept),
                  tol::Real = 1e-7) =
    isoptimal(s) && equilibrium_slack(g, s; margin = margin).slack >= -tol

"""
    violation_probabilities(g, sol; sigma) -> Vector{NamedTuple}

Exact per-row probability that the obedience constraint is violated when the
deviation gain of row (i, ai, ai′) is perturbed by η_i · p_i(ai), η_i ~ N(0, σ_i²):
    P(gain + η_i p < 0) = Φ(−gain / (σ_i p)).
A CCCE at level α guarantees every entry is ≤ 1 − α. `sigma` accepts the same
forms as `CCCE` (number, per-player vector, or `(i, ai, ai′) -> σ`).
"""
function violation_probabilities(g::AbstractGame, s::CESolution; sigma)
    out = NamedTuple{(:i, :ai, :ai′, :p, :gain, :prob),NTuple{6,Float64}}[]
    for r in _deviation_rows(g, s.profiles, s.probs)
        σ = _sigma(sigma, r.i, r.ai, r.ai′)
        prob = σ > 0 ? _normcdf(-r.gain / (σ * r.p)) : (r.gain < 0 ? 1.0 : 0.0)
        push!(out, (i = r.i, ai = r.ai, ai′ = r.ai′, p = r.p, gain = r.gain, prob = prob))
    end
    return out
end

"""
    simulate_violations([rng,] g, sol; sigma, nsamples = 10_000)

Monte Carlo: draw η_i ~ N(0, σ_i²) once per player per sample (shared by all of
player i's rows) and record whether any obedience row is violated.
Returns `(any_rate, row_rates)` where `row_rates[r]` is the empirical violation
frequency of row r (same order as `violation_probabilities`).
"""
function simulate_violations(rng::AbstractRNG, g::AbstractGame{N}, s::CESolution;
                             sigma, nsamples::Int = 10_000) where {N}
    rows = _deviation_rows(g, s.profiles, s.probs)
    σp = [_sigma_player(sigma, i) for i in 1:N]
    hits = zeros(Int, length(rows))
    any_hits = 0
    η = zeros(N)
    for _ in 1:nsamples
        for i in 1:N
            η[i] = σp[i] * randn(rng)
        end
        hit = false
        for (k, r) in enumerate(rows)
            if r.gain + η[r.i] * r.p < 0
                hits[k] += 1
                hit = true
            end
        end
        any_hits += hit
    end
    return (any_rate = any_hits / nsamples, row_rates = hits ./ nsamples)
end
simulate_violations(g::AbstractGame, s::CESolution; kw...) = simulate_violations(default_rng(), g, s; kw...)

"""
    gini(c) -> Float64

Gini coefficient Σ_i Σ_j |c_i − c_j| / (2 n² mean(c)) (0 = perfectly equal).
"""
function gini(c::AbstractVector{<:Real})
    n = length(c)
    μ = sum(c) / n
    μ == 0 && return 0.0
    return sum(abs(c[i] - c[j]) for i in 1:n, j in 1:n) / (2 * n^2 * μ)
end
gini(s::CESolution) = gini(s.expected_costs)

"""
    fairness_gap(c) = max(c) − min(c)
"""
fairness_gap(c::AbstractVector{<:Real}) = maximum(c) - minimum(c)
fairness_gap(s::CESolution) = fairness_gap(s.expected_costs)

"""
    simulate_play([rng,] g, sol; sigma, nsamples = 1000, tol = 1e-8)

Play the recommendation `nsamples` times under noisy deviation incentives
(the agent-level noise model of Im et al., L-CSS 2026, Eqs. 5–7):

1. draw a joint recommendation a ~ z;
2. every agent i draws η_i ~ N(0, σ_i²) and compares following a_i with its best
   alternative a_i' = argmin_{a_i'} gain(a_i → a_i'), where gain is the expected
   deviation gain under z (see `violation_probabilities`);
3. agent i deviates to a_i' iff η_i · p_i(a_i) − gain > tol; all agents decide
   simultaneously.

Returns `(expected_cost, realized_mean, realized_std, deviation_rate, mean_deviators)`:
the nominal total cost Σ_i C_i(z), the mean / std of the realized total cost
Σ_i J_i(a_realized), the fraction of rollouts with at least one deviator, and
the mean number of deviators per rollout.
"""
function simulate_play(rng::AbstractRNG, g::AbstractGame{N}, s::CESolution;
                       sigma, nsamples::Int = 1000, tol::Real = 1e-8) where {N}
    isoptimal(s) || throw(ArgumentError("cannot simulate a solution with status $(s.status)"))
    # best alternative and its gain for every (i, ai) that is recommended with p > 0
    best = Dict{Tuple{Int,Int},Tuple{Int,Float64,Float64}}()     # (i, ai) => (ai′, gain, p)
    for r in _deviation_rows(g, s.profiles, s.probs)
        key = (r.i, r.ai)
        if !haskey(best, key) || r.gain < best[key][2]
            best[key] = (r.ai′, r.gain, r.p)
        end
    end
    σp = [_sigma_player(sigma, i) for i in 1:N]
    realized = Vector{Float64}(undef, nsamples)
    any_dev = 0
    n_dev = 0
    for t in 1:nsamples
        a = sample_profile(rng, s)
        a_real = a
        k = 0
        for i in 1:N
            η = σp[i] * randn(rng)
            b = get(best, (i, a[i]), nothing)
            b === nothing && continue                     # single-action player
            ai′, gain, p = b
            if η * p - gain > tol
                a_real = Base.setindex(a_real, ai′, i)
                k += 1
            end
        end
        realized[t] = sum(cost(g, i, a_real) for i in 1:N)
        any_dev += k > 0
        n_dev += k
    end
    μ = sum(realized) / nsamples
    sd = nsamples > 1 ? sqrt(sum((x - μ)^2 for x in realized) / (nsamples - 1)) : 0.0
    return (expected_cost = sum(s.expected_costs), realized_mean = μ, realized_std = sd,
            deviation_rate = any_dev / nsamples, mean_deviators = n_dev / nsamples)
end
simulate_play(g::AbstractGame, s::CESolution; kw...) = simulate_play(default_rng(), g, s; kw...)
