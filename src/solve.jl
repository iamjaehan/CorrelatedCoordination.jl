# =============================================================================
# solve_ce: one entry point for every concept
# =============================================================================

"""
    solve_ce(game, concept = CE(); objective = SumCost(), support = :full,
             verify = true, optimizer = HiGHS.Optimizer, silent = true,
             keep_model = false) -> CESolution

Solve `concept` on `game` as a linear program.

- `concept`   : `CE()`, `CCCE(; sigma, alpha|zalpha)`, `RRCE()`, `RRCCCE(; sigma, alpha|zalpha)`
- `objective` : `SumCost()`, `WeightedSum(w)`, `MaxCost()`, `MeanMax(β)`,
                `FairnessThreshold(Δ)`, `Feasibility()`, `CustomObjective(f)`
- `support`   : `:full` (all of X), a list of joint profiles, or a predicate.
    * CE / CCCE: z is restricted to `support` ("restricted CE/CCCE"); deviations
      a_i' still range over player i's FULL action set, so the result is a
      genuine (CC-)CE of the original game.
    * RRCE / RRCCCE: the candidate set searched for pure equilibria.
- `verify`    : hull concepts only. `false` skips the per-profile equilibrium
                check and uses `support` as the equilibrium set directly — only
                valid when you have a certificate that every candidate is a
                (CC-)PNE.
- `optimizer` : any JuMP-compatible LP solver (default HiGHS).
"""
function solve_ce(g::AbstractGame{N}, concept::SolutionConcept = CE();
                  objective::AbstractObjective = SumCost(),
                  support = :full,
                  verify::Bool = true,
                  optimizer = HiGHS.Optimizer,
                  silent::Bool = true,
                  keep_model::Bool = false) where {N}
    t0 = time()
    if is_hull(concept)
        return _solve_hull(g, concept, objective, support, verify, optimizer, silent, keep_model, t0)
    else
        verify || @warn "`verify` only applies to hull concepts (RRCE/RRCCCE); ignored."
        return _solve_deviation(g, concept, objective, support, optimizer, silent, keep_model, t0)
    end
end

# -----------------------------------------------------------------------------
# CE / CCCE: distribution over S with deviation (obedience) rows
# -----------------------------------------------------------------------------
function _solve_deviation(g::AbstractGame{N}, concept, objective, support,
                          optimizer, silent, keep_model, t0) where {N}
    local S
    t_search = @elapsed (S = resolve_support(g, support))
    d = length(S)
    sz = action_sizes(g)
    margin = margin_of(concept)

    model = Model(optimizer)
    silent && set_silent(model)

    local z, J, nrows, rowkeys, rowcons
    t_build = @elapsed begin
        J = [Float64(cost(g, i, S[k])) for i in 1:N, k in 1:d]     # n × d

        @variable(model, z[1:d] >= 0)
        @constraint(model, sum(z) == 1)

        nrows = 0
        rowkeys = NTuple{3,Int}[]
        rowcons = ConstraintRef[]
        coef = Float64[]
        for i in 1:N
            # profiles in S grouped by player i's recommended action
            groups = [Int[] for _ in 1:sz[i]]
            for k in 1:d
                push!(groups[S[k][i]], k)
            end
            for ai in 1:sz[i]
                ks = groups[ai]
                isempty(ks) && continue
                for ai′ in 1:sz[i]
                    ai′ == ai && continue
                    κ = deviation_margin(margin, i, ai, ai′)
                    resize!(coef, length(ks))
                    for (t, k) in enumerate(ks)
                        coef[t] = cost(g, i, Base.setindex(S[k], ai′, i)) - J[i, k] - κ
                    end
                    # every coefficient ≥ 0  ->  implied by z ≥ 0, skip the row
                    all(>=(0), coef) && continue
                    con = @constraint(model, sum(coef[t] * z[ks[t]] for t in eachindex(ks)) >= 0)
                    push!(rowkeys, (i, ai, ai′)); push!(rowcons, con)
                    nrows += 1
                end
            end
        end

        c_exprs = [@expression(model, sum(J[i, k] * z[k] for k in 1:d)) for i in 1:N]
        @objective(model, Min, build_objective!(model, objective, c_exprs, z))
    end

    t_solve = @elapsed optimize!(model)
    return _package(g, concept, objective, model, z, J, S, d, nothing, nrows,
                    t_search, t_build, t_solve, keep_model, t0; rowkeys, rowcons)
end

# -----------------------------------------------------------------------------
# RRCE / RRCCCE: mixture over pure (CC-)Nash equilibria found in the candidates
# -----------------------------------------------------------------------------
function _solve_hull(g::AbstractGame{N}, concept, objective, support, verify,
                     optimizer, silent, keep_model, t0) where {N}
    margin = margin_of(concept)
    local cands, E
    t_search = @elapsed begin
        cands = resolve_support(g, support)
        E = verify ? filter(a -> is_pure_equilibrium(g, a; margin = margin), cands) : cands
    end
    d = length(E)

    if d == 0
        tt = (search = t_search, build = 0.0, solve = 0.0, total = time() - t0)
        return CESolution{N,typeof(concept),typeof(objective)}(
            concept, objective, :no_pure_equilibrium, "no (CC-)PNE in the candidate set",
            E, Float64[], fill(NaN, N), NaN, length(cands), 0, 0, _NO_DUALS, tt, nothing)
    end

    model = Model(optimizer)
    silent && set_silent(model)

    local λ, J
    t_build = @elapsed begin
        J = [Float64(cost(g, i, E[k])) for i in 1:N, k in 1:d]
        @variable(model, λ[1:d] >= 0)
        @constraint(model, sum(λ) == 1)
        c_exprs = [@expression(model, sum(J[i, k] * λ[k] for k in 1:d)) for i in 1:N]
        @objective(model, Min, build_objective!(model, objective, c_exprs, λ))
    end

    t_solve = @elapsed optimize!(model)
    return _package(g, concept, objective, model, λ, J, E, length(cands), d, 0,
                    t_search, t_build, t_solve, keep_model, t0)
end

# -----------------------------------------------------------------------------
function _status_symbol(model)
    st = termination_status(model)
    if st == MOI.OPTIMAL || (st in (MOI.LOCALLY_SOLVED, MOI.ALMOST_OPTIMAL) &&
                             primal_status(model) == MOI.FEASIBLE_POINT)
        return :optimal
    elseif st in (MOI.INFEASIBLE, MOI.LOCALLY_INFEASIBLE, MOI.INFEASIBLE_OR_UNBOUNDED)
        return :infeasible
    else
        return Symbol(lowercase(string(st)))
    end
end

const _DualRow = NamedTuple{(:i, :ai, :ai′, :dual),Tuple{Int,Int,Int,Float64}}
const _NO_DUALS = _DualRow[]

function _package(::AbstractGame{N}, concept, objective, model, z, J, S, ncand, npe, nrows,
                  t_search, t_build, t_solve, keep_model, t0;
                  rowkeys = NTuple{3,Int}[], rowcons = ConstraintRef[]) where {N}
    status = _status_symbol(model)
    raw = string(termination_status(model))
    if status === :optimal
        p = max.(value.(z), 0.0)
        p ./= sum(p)
        c = J * p
        obj = objective_value(model)
    else
        p = fill(NaN, length(S))
        c = fill(NaN, N)
        obj = NaN
    end
    # shadow prices of the deviation rows (≥ 0 for this min / ≥ form); rows that
    # were pruned as redundant are inactive and omitted (their dual is 0)
    duals = (status === :optimal && has_duals(model)) ?
        [(i = k[1], ai = k[2], ai′ = k[3], dual = Float64(dual(c))) for (k, c) in zip(rowkeys, rowcons)] :
        _NO_DUALS
    tt = (search = Float64(t_search), build = Float64(t_build), solve = Float64(t_solve),
          total = time() - t0)
    return CESolution{N,typeof(concept),typeof(objective)}(
        concept, objective, status, raw, S, p, c, obj, ncand, npe, nrows, duals, tt,
        keep_model ? model : nothing)
end
