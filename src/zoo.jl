# =============================================================================
# Example games
# =============================================================================

"""
    chicken()

Aumann's game of chicken (payoffs, converted to costs). Actions `[:Dare, :Chicken]`.

|         | Dare | Chicken |
|:--------|:-----|:--------|
| Dare    | 0, 0 | 7, 2    |
| Chicken | 2, 7 | 6, 6    |

The welfare-maximizing CE puts 1/2 on (Chicken, Chicken) and 1/4 on each
asymmetric profile, giving each player 5.25 — more than any Nash equilibrium.
"""
chicken() = bimatrix_game([0 7; 2 6], [0 2; 7 6]; payoff = true,
                          labels = [[:Dare, :Chicken], [:Dare, :Chicken]])

"Prisoner's dilemma (payoffs → costs). Actions `[:Cooperate, :Defect]`."
prisoners_dilemma() = bimatrix_game([3 0; 5 1], [3 5; 0 1]; payoff = true,
                                    labels = [[:Cooperate, :Defect], [:Cooperate, :Defect]])

"Battle of the sexes (payoffs → costs). Actions `[:Opera, :Football]`."
battle_of_sexes() = bimatrix_game([2 0; 0 1], [1 0; 0 2]; payoff = true,
                                  labels = [[:Opera, :Football], [:Opera, :Football]])

"Matching pennies (payoffs → costs). No pure equilibrium; the unique CE is uniform."
matching_pennies() = bimatrix_game([1 -1; -1 1], [-1 1; 1 -1]; payoff = true,
                                   labels = [[:Heads, :Tails], [:Heads, :Tails]])

# -----------------------------------------------------------------------------
# Vertiport / shared-resource occupancy game
# -----------------------------------------------------------------------------

"""
    vertiport_game(r, n; γ, unit = 5.0, W = nothing) -> FunctionGame

`n` agents each choose, for every one of `r` resources, whether to occupy it
(`m = 2^r` actions per agent). Nominal cost

    J_i(x) = unit·γ · Σ_v x_iv (N_v(x) − 1)  +  Σ_v W[i,v] (1 − x_iv)

with N_v(x) the number of agents occupying v: a congestion penalty `unit·γ`
per co-occupant plus a yield cost `W[i,v]` for every resource agent i leaves.
`W = nothing` uses the homogeneous yield cost `unit` everywhere.

Action `k` of every agent has label `action_labels(g, i)[k]::NTuple{r,Bool}`
(occupancy pattern): action 1 occupies everything, and the first resource
varies fastest. This is the exclusive resource-assignment game of
Im et al. (arXiv:2609.13565).
"""
function vertiport_game(r::Int, n::Int; γ::Real, unit::Real = 5.0, W = nothing)
    labels = vec(collect(Iterators.product(ntuple(_ -> (true, false), r)...)))
    m = length(labels)
    occ = [Int(labels[a][v]) for a in 1:m, v in 1:r]                     # m × r
    Wm = W === nothing ? fill(Float64(unit), n, r) : Float64.(W)
    size(Wm) == (n, r) || throw(ArgumentError("W must be n × r = $n × $r"))
    congestion = Float64(unit * γ)

    f = let occ = occ, Wm = Wm, congestion = congestion, r = r
        function (i::Int, a)
            c = 0.0
            ai = a[i]
            for v in 1:r
                if occ[ai, v] == 1
                    Nv = 0
                    for aj in a
                        Nv += occ[aj, v]
                    end
                    c += congestion * (Nv - 1)
                else
                    c += Wm[i, v]
                end
            end
            return c
        end
    end
    return FunctionGame(f, ntuple(_ -> m, n); labels = [labels for _ in 1:n])
end

"""
    exclusive_profiles(r, n) -> Vector{NTuple{n,Int}}

Exclusive-assignment candidate set F of `vertiport_game(r, n; ...)`: every
resource is occupied by exactly one agent (|F| = n^r, versus |X| = 2^(rn)).
Pass it as `support` to get Restricted-CCCE or an RRCCCE over F.
"""
function exclusive_profiles(r::Int, n::Int)
    # occupancy pattern (o_1..o_r) -> action index; `true` = 1, `false` = 2 per digit
    idx(pattern) = 1 + sum((pattern[v] ? 0 : 1) << (v - 1) for v in 1:r)
    F = NTuple{n,Int}[]
    for y in Iterators.product(ntuple(_ -> 1:n, r)...)          # y[v] = occupant of v
        push!(F, ntuple(i -> idx(ntuple(v -> y[v] == i, r)), n))
    end
    return F
end

# -----------------------------------------------------------------------------
# Runway queue game (Im et al., IEEE L-CSS 2024, Eqs. 16–17)
# -----------------------------------------------------------------------------

"""
    runway_queue_game(r, n; δ, ρ = 5.0, υ = ones(n)) -> FunctionGame

Runway queue game of the RRCE paper (Im et al., L-CSS 2024). `n` aircraft queues
each choose, for every one of `r` runways, whether to occupy or yield it
(`m = 2^r` actions). The cost is the pairwise sum (Eq. 17)

    J_i(a) = υ_i Σ_{j≠i} Σ_v c(o_iv, o_jv),   c(O,O) = δ, c(O,Y) = 0, c(Y,·) = ρ,

with arrival rate `υ_i`, yield penalty `ρ` (5 in the paper) and collision
penalty `δ ≫ ρ`. Unlike `vertiport_game`, the yield cost grows with the number
of other queues. Action labels and ordering are the same as `vertiport_game`.
"""
function runway_queue_game(r::Int, n::Int; δ::Real, ρ::Real = 5.0, υ = ones(n))
    labels = vec(collect(Iterators.product(ntuple(_ -> (true, false), r)...)))
    m = length(labels)
    occ = [labels[a][v] for a in 1:m, v in 1:r]
    length(υ) == n || throw(ArgumentError("υ must have n = $n entries"))
    υv = Float64.(υ)
    f = let occ = occ, υv = υv, δ = Float64(δ), ρ = Float64(ρ), r = r, n = n
        function (i::Int, a)
            c = 0.0
            for j in 1:n
                j == i && continue
                for v in 1:r
                    c += occ[a[i], v] ? (occ[a[j], v] ? δ : 0.0) : ρ
                end
            end
            return υv[i] * c
        end
    end
    return FunctionGame(f, ntuple(_ -> m, n); labels = [labels for _ in 1:n])
end
