# =============================================================================
# Pure-strategy (CC-)Nash equilibria
# =============================================================================

"""
    is_pure_equilibrium(g, a; margin = ZeroMargin()) -> Bool

`true` iff for every player i and deviation a_i' ≠ a_i
    J_i(a_i', a_-i) − J_i(a) ≥ κ_i(a_i, a_i').
With `ZeroMargin` this is a pure Nash equilibrium; with a `GaussianMargin` a
chance-constrained PNE (CC-PNE).
"""
function is_pure_equilibrium(g::AbstractGame{N}, a::NTuple{N,Int};
                             margin::AbstractMargin = ZeroMargin()) where {N}
    sz = action_sizes(g)
    for i in 1:N
        c0 = cost(g, i, a)
        for ai′ in 1:sz[i]
            ai′ == a[i] && continue
            cost(g, i, Base.setindex(a, ai′, i)) - c0 < deviation_margin(margin, i, a[i], ai′) && return false
        end
    end
    return true
end

"""
    pure_equilibria(g; margin = ZeroMargin(), support = :full) -> Vector{NTuple}

All pure profiles in `support` (default: the whole joint action space) that pass
[`is_pure_equilibrium`](@ref). Pass a concept's `margin_of(concept)` as `margin`.
"""
function pure_equilibria(g::AbstractGame{N}; margin::AbstractMargin = ZeroMargin(),
                         support = :full) where {N}
    S = resolve_support(g, support)
    return filter(a -> is_pure_equilibrium(g, a; margin = margin), S)
end

# -----------------------------------------------------------------------------
# Support handling (shared by the solvers)
# -----------------------------------------------------------------------------

"""
    resolve_support(g, support) -> Vector{NTuple{N,Int}}

`support` may be `:full`, a collection of joint profiles (tuples or vectors),
or a predicate `a -> Bool` applied to every profile of the game.
"""
resolve_support(g::AbstractGame, s::Symbol) =
    s === :full ? all_profiles(g) : throw(ArgumentError("unknown support :$s (use :full, a list of profiles, or a predicate)"))

function resolve_support(g::AbstractGame{N}, s::Function) where {N}
    return filter(s, all_profiles(g))
end

function resolve_support(g::AbstractGame{N}, s) where {N}
    sz = action_sizes(g)
    out = NTuple{N,Int}[]
    seen = Set{NTuple{N,Int}}()
    for p in s
        length(p) == N || throw(ArgumentError("profile $p has $(length(p)) entries, game has $N players"))
        a = ntuple(i -> Int(p[i]), N)
        all(1 <= a[i] <= sz[i] for i in 1:N) || throw(ArgumentError("profile $a is outside the action sets $sz"))
        a in seen && continue
        push!(seen, a); push!(out, a)
    end
    isempty(out) && throw(ArgumentError("support is empty"))
    return out
end
