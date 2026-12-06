# =============================================================================
# Im, Yu, Fridovich-Keil, Topcu. "Coordination in Noncooperative Multiplayer
# Matrix Games via Reduced Rank Correlated Equilibria." IEEE L-CSS 8:1637–1642, 2024.
#
# Figs. 2–3: computation time, average delay cost and Gini index of CE, RRCE and
# a Nash baseline on the runway queue game, for n = 2..7 queues and r = 1..3
# runways (m = 2^r actions, up to 2^21 joint actions).
#
# Game (Eqs. 16–17): `runway_queue_game(r, n; δ, ρ, υ)`,
#     J_i(a) = υ_i Σ_{j≠i} Σ_v c(o_iv, o_jv),  c(O,O) = δ, c(O,Y) = 0, c(Y,·) = ρ.
# Coordinator objective: the fairness-threshold objective, Eq. 20
# (`FairnessThreshold(Δ)`).
#
# Methods
#   CE          Eq. 14: LP over the full joint distribution (|X| ≤ 2^9, as in
#               the paper)
#   Brute-RRCE  Eq. 15 over all pure NE found by enumeration (`RRCE()`)
#   Nash        no coordination: one pure NE drawn uniformly at random per trial
#
# Parameters as in the paper's experiments: ρ = 5, δ = 1000ρ, fixed arrival
# rates υ_i (below), Δ = 0.1 n, 30 trials. The Gini index is computed as in
# the paper, Σ_{i<j} |c_i − c_j| / (2 n² mean(c)).
#
# Run (from the package root):
#   julia --project=. papers/rrce2024.jl            # n = 2..7, r = 1..3, 30 trials
#   julia --project=. papers/rrce2024.jl --quick    # n = 2..4, r = 1..2, 5 trials
# =============================================================================
include("common.jl")

const RHO = 5.0                    # yield penalty ρ
const DELTA_COLLISION = 1000RHO    # collision penalty δ
const UPSILON = [5.743634505273297, 4.786110901049589, 3.457826833269652, 3.854818609208209,
                 4.814772972788456, 4.546629163427745, 4.394415300232811, 5.49925856558372,
                 3.0008753071514014, 4.719508107688774]   # arrival rates υ_i (first n used)
fair_delta(n) = 0.1n               # fairness threshold Δ in Eq. 20
const CE_MAX_PROFILES = 2^9
paper_gini(c) = gini(c) / 2        # Σ_{i<j} |c_i − c_j| / (2 n² mean(c))

function main(; ns = 2:7, rs = 1:3, trials = 30, seed = 2024)
    rng = MersenneTwister(seed)
    rows = NamedTuple[]
    # warm-up so that no timed solve includes JIT compilation
    w = runway_queue_game(1, 2; δ = DELTA_COLLISION, ρ = RHO)
    solve_ce(w, CE(); objective = FairnessThreshold(0.2)); solve_ce(w, RRCE(); objective = FairnessThreshold(0.2))

    for r in rs, n in ns
        nX = (2^r)^n
        obj = FairnessThreshold(fair_delta(n))
        g = runway_queue_game(r, n; δ = DELTA_COLLISION, ρ = RHO, υ = UPSILON[1:n])
        for t in 1:trials
            rec(method, c, time, npe) = push!(rows, (r = r, n = n, joint_actions = nX, trial = t,
                method = method, avg_cost = sum(c) / n, gini = paper_gini(c), time = time, n_pne = npe))

            if nX <= CE_MAX_PROFILES
                s = solve_ce(g, CE(); objective = obj)
                isoptimal(s) && rec("CE", s.expected_costs, s.timings.total, -1)
            end
            s = solve_ce(g, RRCE(); objective = obj)
            if isoptimal(s)
                rec("Brute-RRCE", s.expected_costs, s.timings.total, s.n_pure_equilibria)
                a = s.profiles[rand(rng, 1:length(s.profiles))]        # Nash: a random PNE
                rec("Nash", cost_vector(g, a), NaN, s.n_pure_equilibria)
            end
        end
        @printf("  r=%d n=%d (|X|=2^%d) done\n", r, n, round(Int, log2(nX)))
    end

    println("\nRRCE paper, Figs. 2–3  (median over $trials trials; δ=$DELTA_COLLISION, ρ=$RHO, Δ=0.1n)")
    @printf("%2s %2s %7s | %-10s %10s %9s %8s | %6s\n", "r", "n", "|X|", "method", "time[s]", "avg cost", "Gini", "#PNE")
    for r in rs, n in ns
        for method in ("CE", "Brute-RRCE", "Nash")
            sel = [x for x in rows if x.r == r && x.n == n && x.method == method]
            isempty(sel) && continue
            tm = method == "Nash" ? "-" : @sprintf("%.4f", _median([x.time for x in sel]))
            @printf("%2d %2d %7s | %-10s %10s %9.3f %8.4f | %6s\n", r, n, "2^$(round(Int, log2(sel[1].joint_actions)))",
                    method, tm, _median([x.avg_cost for x in sel]),
                    _median([x.gini for x in sel]), method == "CE" ? "-" : string(round(Int, _median([x.n_pne for x in sel]))))
        end
    end
    write_csv(quick_mode() ? "rrce2024_quick.csv" : "rrce2024.csv", rows)
end

if abspath(PROGRAM_FILE) == @__FILE__
    quick_mode() ? main(ns = 2:4, rs = 1:2, trials = 5) : main()
end
