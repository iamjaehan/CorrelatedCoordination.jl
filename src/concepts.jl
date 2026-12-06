# =============================================================================
# Solution concepts
#
#   deviation-constrained LP over z ∈ Δ(S)      convex hull of pure equilibria
#   ---------------------------------------     -------------------------------
#   CE()          κ = 0                          RRCE()          PNE
#   CCCE(...)     κ = q_α σ_i                    RRCCCE(...)     CC-PNE
#
# S defaults to the full joint action space X; pass `support` to `solve_ce`
# for the restricted variants. For the RR concepts `support` is the candidate
# set searched for pure equilibria.
# =============================================================================

abstract type SolutionConcept end

"""
    CE()

Correlated equilibrium (Aumann 1974): z ∈ Δ(S) with all obedience constraints (κ = 0).
"""
struct CE <: SolutionConcept end

"""
    CCCE(; sigma, alpha = nothing, zalpha = nothing)

Chance-constrained CE (Im et al., IEEE L-CSS 2026): obedience must hold with probability ≥ α under Gaussian
noise of std `sigma` on the deviation gain, i.e. margin κ = q_α σ_i.
Give the confidence level `alpha` or the quantile `zalpha` directly.
"""
struct CCCE{S} <: SolutionConcept
    margin::GaussianMargin{S}
end
CCCE(; sigma, alpha = nothing, zalpha = nothing) = CCCE(GaussianMargin(_resolve_zalpha(alpha, zalpha), sigma))

"""
    RRCE()

Reduced-rank correlated equilibrium (Im et al., IEEE L-CSS 2024): mixture over pure Nash equilibria: z = Σ_k λ_k δ(a^k), a^k ∈ PNE ∩ S.
Every such z is a CE, and since no deviation rows are needed the LP has only
|PNE| variables.
"""
struct RRCE <: SolutionConcept end

"""
    RRCCCE(; sigma, alpha = nothing, zalpha = nothing)

Reduced-rank CCCE (Im et al., arXiv:2609.13565): mixture over chance-constrained pure Nash equilibria (CC-PNE): pure profiles
where every unilateral deviation costs at least q_α σ_i more.
"""
struct RRCCCE{S} <: SolutionConcept
    margin::GaussianMargin{S}
end
RRCCCE(; sigma, alpha = nothing, zalpha = nothing) = RRCCCE(GaussianMargin(_resolve_zalpha(alpha, zalpha), sigma))

margin_of(::CE) = ZeroMargin()
margin_of(c::CCCE) = c.margin
margin_of(::RRCE) = ZeroMargin()
margin_of(c::RRCCCE) = c.margin

"""
    is_hull(concept)

`true` for concepts solved as a convex hull of pure equilibria (RRCE, RRCCCE).
"""
is_hull(::SolutionConcept) = false
is_hull(::RRCE) = true
is_hull(::RRCCCE) = true

Base.show(io::IO, ::CE) = print(io, "CE")
Base.show(io::IO, ::RRCE) = print(io, "RRCE")
Base.show(io::IO, c::CCCE) = print(io, "CCCE(zalpha=", round(c.margin.zalpha; sigdigits = 5), ")")
Base.show(io::IO, c::RRCCCE) = print(io, "RRCCCE(zalpha=", round(c.margin.zalpha; sigdigits = 5), ")")
