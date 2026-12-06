# =============================================================================
# Game interface
#
# A game is anything that implements
#     num_players(g)::Int
#     action_sizes(g)::NTuple{N,Int}        # m_1, ..., m_N
#     cost(g, i, a::NTuple{N,Int})::Real    # cost of player i at joint profile a
# Players MINIMIZE cost. Use `from_payoffs` if your game is given in payoffs.
# =============================================================================

abstract type AbstractGame{N} end

num_players(::AbstractGame{N}) where {N} = N
function action_sizes end
function cost end

"""
    action_labels(g, i)

Human-readable labels of player `i`'s actions (default `1:m_i`).
"""
action_labels(g::AbstractGame, i::Int) = collect(1:action_sizes(g)[i])

"""
    cost_vector(g, a) -> Vector{Float64}

All players' costs at joint profile `a`.
"""
cost_vector(g::AbstractGame{N}, a::NTuple{N,Int}) where {N} = [Float64(cost(g, i, a)) for i in 1:N]

"""
    all_profiles(g) -> Vector{NTuple{N,Int}}

Every joint action profile (|X| = Π m_i of them). The first player's index
varies fastest, matching Julia's column-major order.
"""
function all_profiles(g::AbstractGame{N}) where {N}
    sz = action_sizes(g)
    return vec(collect(Iterators.product(ntuple(i -> 1:sz[i], N)...)))
end

num_profiles(g::AbstractGame) = prod(action_sizes(g))

# -----------------------------------------------------------------------------
# Dense game: one cost tensor per player
# -----------------------------------------------------------------------------

"""
    TensorGame(costs; labels = nothing)

Dense game. `costs[i]` is an `N`-dimensional array with
`costs[i][a_1, ..., a_N] = J_i(a)`. Optional `labels[i]` names player `i`'s actions.
"""
struct TensorGame{N} <: AbstractGame{N}
    costs::Vector{Array{Float64,N}}
    labels::Union{Nothing,Vector{Vector{Any}}}
    function TensorGame{N}(costs, labels) where {N}
        length(costs) == N || throw(ArgumentError("need one cost tensor per player ($N), got $(length(costs))"))
        sz = size(costs[1])
        all(size(c) == sz for c in costs) || throw(ArgumentError("all cost tensors must have the same size"))
        if labels !== nothing
            length(labels) == N || throw(ArgumentError("need one label vector per player"))
            all(length(labels[i]) == sz[i] for i in 1:N) || throw(ArgumentError("label count must match action count"))
        end
        new{N}(costs, labels)
    end
end

function TensorGame(costs::AbstractVector{<:AbstractArray{<:Real,N}}; labels = nothing) where {N}
    lab = labels === nothing ? nothing : [Any[l...] for l in labels]
    return TensorGame{N}([Array{Float64,N}(c) for c in costs], lab)
end

action_sizes(g::TensorGame) = size(g.costs[1])
cost(g::TensorGame{N}, i::Int, a::NTuple{N,Int}) where {N} = @inbounds g.costs[i][a...]
action_labels(g::TensorGame, i::Int) = g.labels === nothing ? collect(1:action_sizes(g)[i]) : g.labels[i]

"""
    from_payoffs(payoffs; labels = nothing)

Build a cost game from payoff tensors (players maximize payoff): `J_i = -u_i`.
"""
from_payoffs(payoffs::AbstractVector{<:AbstractArray{<:Real}}; labels = nothing) =
    TensorGame([-Float64.(p) for p in payoffs]; labels = labels)

"""
    bimatrix_game(A, B; payoff = false, labels = nothing)

Two-player game with row-player matrix `A` and column-player matrix `B`.
Entries are costs unless `payoff = true`.
"""
function bimatrix_game(A::AbstractMatrix, B::AbstractMatrix; payoff::Bool = false, labels = nothing)
    size(A) == size(B) || throw(ArgumentError("A and B must have the same size"))
    return payoff ? from_payoffs([A, B]; labels = labels) : TensorGame([A, B]; labels = labels)
end

# -----------------------------------------------------------------------------
# Implicit game: cost given by a function (no m^N table is ever built)
# -----------------------------------------------------------------------------

"""
    FunctionGame(f, sizes; labels = nothing)

Game whose cost is computed on demand by `f(i, a::NTuple{N,Int})`. Use this when
|X| is too large to tabulate, e.g. together with a restricted `support`.
"""
struct FunctionGame{N,F} <: AbstractGame{N}
    f::F
    sizes::NTuple{N,Int}
    labels::Union{Nothing,Vector{Vector{Any}}}
end

function FunctionGame(f, sizes::NTuple{N,<:Integer}; labels = nothing) where {N}
    lab = labels === nothing ? nothing : [Any[l...] for l in labels]
    return FunctionGame{N,typeof(f)}(f, Int.(sizes), lab)
end
FunctionGame(f, sizes::AbstractVector{<:Integer}; kw...) = FunctionGame(f, Tuple(sizes); kw...)

action_sizes(g::FunctionGame) = g.sizes
cost(g::FunctionGame{N}, i::Int, a::NTuple{N,Int}) where {N} = g.f(i, a)
action_labels(g::FunctionGame, i::Int) = g.labels === nothing ? collect(1:g.sizes[i]) : g.labels[i]

"""
    tabulate(g) -> TensorGame

Evaluate every cost once and store it densely (speeds up repeated solves on
small games; requires Π m_i · N numbers of memory).
"""
function tabulate(g::AbstractGame{N}) where {N}
    sz = action_sizes(g)
    costs = [Array{Float64,N}(undef, sz) for _ in 1:N]
    for a in Iterators.product(ntuple(i -> 1:sz[i], N)...)
        for i in 1:N
            costs[i][a...] = cost(g, i, a)
        end
    end
    labels = [action_labels(g, i) for i in 1:N]
    return TensorGame{N}(costs, [Any[l...] for l in labels])
end

function Base.show(io::IO, g::AbstractGame)
    print(io, nameof(typeof(g)), " with ", num_players(g), " players, actions ", action_sizes(g))
end
