# =============================================================================
# Coordinator objectives
#
# Every objective is a function of the expected costs C_i(z) = Σ_a z(a) J_i(a)
# (affine in z), so every built-in choice keeps the problem an LP.
#
# To add one: define `struct MyObj <: AbstractObjective ... end` and
#   build_objective!(model, obj::MyObj, c::Vector{AffExpr}, z) -> JuMP expression
# (add auxiliary variables / constraints to `model` as needed).
# =============================================================================

abstract type AbstractObjective end

"""
    build_objective!(model, obj, c, z)

Add whatever `obj` needs to `model` and return the expression to minimize.
`c[i]` is player i's expected cost (an `AffExpr` in `z`), `z` the decision variables.
"""
function build_objective! end

"Minimize total expected cost Σ_i C_i (utilitarian)."
struct SumCost <: AbstractObjective end
build_objective!(model, ::SumCost, c, z) = sum(c)

"Minimize Σ_i w_i C_i."
struct WeightedSum <: AbstractObjective
    w::Vector{Float64}
end
WeightedSum(w::AbstractVector{<:Real}) = WeightedSum(Float64.(w))
function build_objective!(model, o::WeightedSum, c, z)
    length(o.w) == length(c) || throw(ArgumentError("WeightedSum needs $(length(c)) weights"))
    return sum(o.w[i] * c[i] for i in eachindex(c))
end

"Minimize max_i C_i (egalitarian / min-max)."
struct MaxCost <: AbstractObjective end
function build_objective!(model, ::MaxCost, c, z)
    t = @variable(model, base_name = "t")
    @constraint(model, [i in eachindex(c)], t >= c[i])
    return t
end

"""
    MeanMax(β)

Minimize β · mean_i C_i + (1 − β) · max_i C_i (β = 1: utilitarian, β = 0: min-max).
"""
struct MeanMax <: AbstractObjective
    β::Float64
    MeanMax(β::Real) = (0 <= β <= 1) ? new(Float64(β)) : throw(ArgumentError("β must be in [0, 1]"))
end
function build_objective!(model, o::MeanMax, c, z)
    t = @variable(model, base_name = "t")
    @constraint(model, [i in eachindex(c)], t >= c[i])
    return o.β * sum(c) / length(c) + (1 - o.β) * t
end

"""
    FairnessThreshold(Δ)

RRCE fairness-threshold objective: Σ_i max(C_i + Δ, max_j C_j) − nΔ.
Equals Σ_i C_i while all costs lie within Δ of each other, and penalizes the
gap to the worst-off player beyond that. Epigraph LP with variables v_i, w.
"""
struct FairnessThreshold <: AbstractObjective
    Δ::Float64
end
function build_objective!(model, o::FairnessThreshold, c, z)
    n = length(c)
    v = @variable(model, [1:n], base_name = "v")
    w = @variable(model, base_name = "w")
    @constraint(model, [i in 1:n], w >= c[i])
    @constraint(model, [i in 1:n], v[i] >= c[i] + o.Δ)
    @constraint(model, [i in 1:n], v[i] >= w)
    return sum(v) - n * o.Δ
end

"Pure feasibility problem (objective 0): returns some point of the feasible set."
struct Feasibility <: AbstractObjective end
build_objective!(model, ::Feasibility, c, z) = zero(AffExpr)

"""
    CustomObjective(f)

`f(model, c, z)` returns the expression to minimize (it may add variables and
constraints). Keep it linear to stay an LP, or pass a suitable `optimizer`.
"""
struct CustomObjective{F} <: AbstractObjective
    f::F
end
build_objective!(model, o::CustomObjective, c, z) = o.f(model, c, z)

"""
    objective_value_of(obj, c::Vector{Float64})

Closed-form value of a built-in objective at expected-cost vector `c`
(used for reporting; `nothing` for objectives without one).
"""
objective_value_of(::SumCost, c) = sum(c)
objective_value_of(o::WeightedSum, c) = sum(o.w .* c)
objective_value_of(::MaxCost, c) = maximum(c)
objective_value_of(o::MeanMax, c) = o.β * sum(c) / length(c) + (1 - o.β) * maximum(c)
objective_value_of(o::FairnessThreshold, c) = sum(max(ci + o.Δ, maximum(c)) for ci in c) - length(c) * o.Δ
objective_value_of(::Feasibility, c) = 0.0
objective_value_of(::AbstractObjective, c) = nothing
