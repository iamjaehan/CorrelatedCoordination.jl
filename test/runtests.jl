using CorrelatedCoordination
using Test
using Random

@testset "CorrelatedCoordination" begin

@testset "games" begin
    g = chicken()
    @test num_players(g) == 2
    @test action_sizes(g) == (2, 2)
    @test cost(g, 1, (1, 2)) == -7.0           # Dare vs Chicken: row gets 7
    @test length(all_profiles(g)) == num_profiles(g) == 4
    gv = vertiport_game(2, 3; γ = 2.0)
    gt = tabulate(gv)
    @test all(cost(gv, i, a) == cost(gt, i, a) for a in all_profiles(gv), i in 1:3)
    @test action_labels(gv, 1)[1] == (true, true)
end

@testset "margins" begin
    @test alpha_to_z(0.95) ≈ 1.6448536 atol = 1e-6
    @test CCCE(alpha = 0.95, sigma = 1.0).margin.zalpha ≈ alpha_to_z(0.95)
    @test_throws ArgumentError CCCE(sigma = 1.0)
    @test_throws ArgumentError CCCE(alpha = 0.9, zalpha = 1.0, sigma = 1.0)
    m = GaussianMargin(2.0, (i, ai, aj) -> i == 1 ? 0.0 : 1.5)
    @test deviation_margin(m, 1, 1, 2) == 0.0
    @test deviation_margin(m, 2, 1, 2) == 3.0
end

@testset "CE on classic games" begin
    g = chicken()
    s = solve_ce(g, CE())
    @test isoptimal(s)
    @test s.objective_value ≈ -10.5 atol = 1e-7        # Aumann: 5.25 each
    @test s.expected_costs ≈ [-5.25, -5.25] atol = 1e-7
    @test check_equilibrium(g, s)
    D = Dict(distribution(s))
    @test keys(D) == Set([(2, 2), (1, 2), (2, 1)])
    @test [D[(2, 2)], D[(1, 2)], D[(2, 1)]] ≈ [0.5, 0.25, 0.25] atol = 1e-7

    sp = solve_ce(prisoners_dilemma(), CE())
    @test only(distribution(sp)) == ((2, 2) => 1.0)

    mp = matching_pennies()
    sm = solve_ce(mp, CE(); objective = Feasibility())
    @test sm.probs ≈ fill(0.25, 4) atol = 1e-7          # unique CE
    @test solve_ce(mp, RRCE()).status === :no_pure_equilibrium
end

@testset "RRCE ⊆ CE" begin
    g = chicken()
    r = solve_ce(g, RRCE())
    @test r.n_pure_equilibria == 2
    @test Set(r.profiles) == Set([(1, 2), (2, 1)])
    @test r.objective_value ≈ -9.0 atol = 1e-7
    @test r.objective_value >= solve_ce(g, CE()).objective_value - 1e-9
    @test check_equilibrium(g, r)
    rm = solve_ce(g, RRCE(); objective = MaxCost())   # fair mixing of the two PNE
    @test rm.expected_costs ≈ [-4.5, -4.5] atol = 1e-7
end

@testset "CCCE reduces to CE at σ = 0, tightens with σ" begin
    g = chicken()
    ce = solve_ce(g, CE())
    @test solve_ce(g, CCCE(zalpha = 1.6449, sigma = 0.0)).objective_value ≈ ce.objective_value atol = 1e-8
    vals = [solve_ce(g, CCCE(zalpha = 1.6449, sigma = σ)).objective_value for σ in (0.0, 0.5, 1.0)]
    @test issorted(vals)                                # feasible set shrinks
    @test solve_ce(g, CCCE(zalpha = 1.6449, sigma = 100.0)).status === :infeasible
end

@testset "vertiport: full / restricted / hull" begin
    r, n, γ, Δ = 2, 3, 2.0, 3.0
    W = [4.0 5.0; 5.0 4.0; 4.0 5.0]                     # partial certification
    g = vertiport_game(r, n; γ = γ, unit = 5.0, W = W)
    F = exclusive_profiles(r, n)
    @test length(F) == n^r
    # each resource held by exactly one agent
    occ(a, v) = count(i -> action_labels(g, i)[a[i]][v], 1:n)
    @test all(occ(a, v) == 1 for a in F, v in 1:r)

    cc = CCCE(zalpha = 1.6449, sigma = 2.5)
    rr = RRCCCE(zalpha = 1.6449, sigma = 2.5)
    obj = FairnessThreshold(Δ)

    full = solve_ce(g, cc; objective = obj)
    red  = solve_ce(g, cc; objective = obj, support = F)
    hull = solve_ce(g, rr; objective = obj, support = F)
    hullX = solve_ce(g, rr; objective = obj)

    @test all(isoptimal, (full, red, hull, hullX))
    @test all(s -> check_equilibrium(g, s), (full, red, hull, hullX))
    # restriction can only hurt; on F the restricted CCCE equals the CC-PNE hull
    @test full.objective_value <= red.objective_value + 1e-8
    @test red.objective_value ≈ hull.objective_value atol = 1e-7
    @test hull.n_pure_equilibria < length(F)            # only part of F certified
    @test hullX.objective_value <= hull.objective_value + 1e-8
    # reported objective matches closed form
    @test CorrelatedCoordination.objective_value_of(obj, full.expected_costs) ≈ full.objective_value atol = 1e-7

    # chance constraint really holds at level α = Φ(1.6449) ≈ 0.95
    vp = violation_probabilities(g, full; sigma = 2.5)
    @test maximum(v.prob for v in vp) <= 0.05 + 1e-4
    mc = simulate_violations(MersenneTwister(1), g, full; sigma = 2.5, nsamples = 20_000)
    @test maximum(mc.row_rates) <= 0.06

    # support given as predicate / vectors gives the same LP
    Fset = Set(F)
    @test solve_ce(g, cc; objective = obj, support = a -> a in Fset).objective_value ≈ red.objective_value atol = 1e-8
    @test solve_ce(g, cc; objective = obj, support = [collect(a) for a in F]).objective_value ≈ red.objective_value atol = 1e-8
end

@testset "hull with certificate (verify = false)" begin
    r, n, γ = 2, 3, 2.0
    g = vertiport_game(r, n; γ = γ, unit = 5.0)          # homogeneous: unit·min(1,γ−1) = 5
    F = exclusive_profiles(r, n)
    rr = RRCCCE(zalpha = 1.6449, sigma = 3.0)             # q σ ≈ 4.93 ≤ 5: certified
    @test all(a -> is_pure_equilibrium(g, a; margin = margin_of(rr)), F)
    a = solve_ce(g, rr; support = F, objective = MaxCost())
    b = solve_ce(g, rr; support = F, objective = MaxCost(), verify = false)
    @test a.objective_value ≈ b.objective_value atol = 1e-8
end

@testset "objectives" begin
    g = vertiport_game(2, 3; γ = 2.0)
    for obj in (SumCost(), WeightedSum([1, 2, 3]), MaxCost(), MeanMax(0.4), FairnessThreshold(1.0))
        s = solve_ce(g, CE(); objective = obj)
        @test isoptimal(s)
        @test CorrelatedCoordination.objective_value_of(obj, s.expected_costs) ≈ s.objective_value atol = 1e-6
    end
    # custom: minimize player 1's cost
    s = solve_ce(g, CE(); objective = CustomObjective((model, c, z) -> c[1]))
    @test s.objective_value ≈ s.expected_costs[1] atol = 1e-8
    @test s.expected_costs[1] <= solve_ce(g, CE()).expected_costs[1] + 1e-8
end

@testset "runway queue game (RRCE paper)" begin
    q = runway_queue_game(2, 3; δ = 10.0, ρ = 5.0, υ = [1.0, 2.0, 1.0])
    @test cost(q, 1, (1, 1, 1)) == 2 * 2 * 10.0          # occupy both, both opponents too
    @test cost(q, 1, (4, 1, 1)) == 2 * 2 * 5.0           # yield both runways
    @test cost(q, 1, (1, 4, 4)) == 0.0                   # sole occupant
    @test cost(q, 2, (4, 4, 1)) == 2.0 * 2 * 2 * 5.0     # υ_2 = 2 scales the cost
    s = solve_ce(q, RRCE())
    @test isoptimal(s) && check_equilibrium(q, s)
end

@testset "duals and simulated play" begin
    g = runway_queue_game(2, 3; δ = 10.0, ρ = 5.0)
    σ = [0.5, 1.0, 1.5]
    s = solve_ce(g, CCCE(alpha = 0.9, sigma = σ))
    @test length(s.deviation_duals) == s.n_constraints
    @test all(d -> d.dual >= -1e-9, s.deviation_duals)
    @test any(d -> d.dual > 1e-6, s.deviation_duals)     # margins are binding here
    # dual = first-order sensitivity of the optimum to the margin: tightening
    # σ of player 1 a little raises the cost by ≈ q_α Σ_c λ_c π_c dσ
    π1 = Dict{Int,Float64}()
    for (a, p) in zip(s.profiles, s.probs); π1[a[1]] = get(π1, a[1], 0.0) + p; end
    slope = alpha_to_z(0.9) * sum(d.dual * get(π1, d.ai, 0.0) for d in s.deviation_duals if d.i == 1)
    h = 1e-4
    s2 = solve_ce(g, CCCE(alpha = 0.9, sigma = σ .+ [h, 0, 0]))
    @test (s2.objective_value - s.objective_value) / h ≈ slope rtol = 1e-3

    rng = MersenneTwister(5)
    ce = solve_ce(g, CE())
    ev0 = simulate_play(rng, g, ce; sigma = 0.0, nsamples = 2000)
    @test ev0.deviation_rate == 0.0                      # no noise: nobody leaves a CE
    @test ev0.expected_cost ≈ sum(ce.expected_costs)
    ev = simulate_play(rng, g, ce; sigma = σ, nsamples = 2000)
    evc = simulate_play(rng, g, s; sigma = σ, nsamples = 2000)
    @test evc.deviation_rate < ev.deviation_rate         # chance constraints reduce deviations
end

@testset "misc" begin
    @test gini([1.0, 1.0, 1.0]) == 0.0
    @test gini([0.0, 0.0, 3.0]) ≈ 2 / 3
    @test fairness_gap([1.0, 4.0, 2.0]) == 3.0
    s = solve_ce(chicken(), CE())
    @test sample_profile(MersenneTwister(3), s) in s.profiles
    @test expected_costs(chicken(), s) ≈ s.expected_costs
    @test solve_ce(chicken(), CE(); keep_model = true).model !== nothing
end

end
