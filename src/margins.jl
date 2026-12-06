# =============================================================================
# Deviation margins
#
# Every concept in this package uses the deviation inequality
#
#   Σ_{a: a_i = ā_i} z(a) [ J_i(a_i', a_-i) − J_i(a) ]  ≥  κ_i(ā_i, a_i') · p_i(ā_i)
#
# with p_i(ā_i) = Σ_{a: a_i = ā_i} z(a). The margin κ distinguishes the concepts:
#
#   ZeroMargin       κ = 0                 -> CE / PNE
#   GaussianMargin   κ = q_α · σ_i         -> CC-CE / CC-PNE
#
# GaussianMargin is the deterministic equivalent of the chance constraint
#   P( Σ z(a)[J̃_i(a_i', a_-i) − J̃_i(a)] ≥ 0 ) ≥ α
# when the realized deviation gain is perturbed by η_i · p_i(ā_i), η_i ~ N(0, σ_i²).
# =============================================================================

abstract type AbstractMargin end

"""
    deviation_margin(margin, i, ai, ai′) -> Float64

Required advantage of following recommendation `ai` over deviating to `ai′`
for player `i`, per unit of recommendation probability.
"""
function deviation_margin end

struct ZeroMargin <: AbstractMargin end
deviation_margin(::ZeroMargin, i::Int, ai::Int, ai′::Int) = 0.0

"""
    GaussianMargin(zalpha, sigma)

κ_i(ai, ai′) = zalpha · σ, where `sigma` may be
- a `Real`                      : same σ for every player,
- an `AbstractVector`           : σ_i per player,
- a function `(i, ai, ai′) -> σ`: fully per-constraint σ (e.g. to switch the
  chance constraint off on selected rows by returning 0).
"""
struct GaussianMargin{S} <: AbstractMargin
    zalpha::Float64
    sigma::S
end

_sigma(s::Real, i, ai, ai′) = Float64(s)
_sigma(s::AbstractVector, i, ai, ai′) = Float64(s[i])
_sigma(s, i, ai, ai′) = Float64(s(i, ai, ai′))
_sigma_player(s::Real, i) = Float64(s)
_sigma_player(s::AbstractVector, i) = Float64(s[i])
_sigma_player(s, i) = throw(ArgumentError("a per-constraint sigma function has no single σ_i; pass sigma explicitly"))

deviation_margin(m::GaussianMargin, i::Int, ai::Int, ai′::Int) = m.zalpha * _sigma(m.sigma, i, ai, ai′)

"""
    alpha_to_z(α) -> q_α

Standard-normal quantile Φ⁻¹(α) (e.g. `alpha_to_z(0.95) ≈ 1.6449`).
"""
alpha_to_z(α::Real) = (0 < α < 1) ? sqrt(2) * erfinv(2α - 1) :
                      throw(ArgumentError("α must be in (0, 1), got $α"))

_normcdf(x) = 0.5 * (1 + erf(x / sqrt(2)))

function _resolve_zalpha(alpha, zalpha)
    if zalpha === nothing && alpha === nothing
        throw(ArgumentError("give either alpha (confidence level) or zalpha (quantile)"))
    elseif zalpha !== nothing && alpha !== nothing
        throw(ArgumentError("give only one of alpha / zalpha"))
    end
    return zalpha === nothing ? alpha_to_z(alpha) : Float64(zalpha)
end
