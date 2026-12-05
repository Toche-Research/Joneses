# Transition between two steady states, bond economy (Moll, Huggett_transition.jl / .m).

"""
    SteadyStateTransition(; initial, T=20, nt=100, maxit=1000, tol=1e-5, update=ExcessDemandUpdate())

Unanticipated permanent change: the economy starts in the steady state of `initial` (a Simulation
on the same state space) and converges to the steady state of the simulation's own model.
For a `BondEconomy` the interest-rate path is iterated until max |dS| < tol (bond market clears
at every t).
"""
struct SteadyStateTransition{S<:Simulation,U<:AbstractPathUpdate} <: AbstractTransition
    initial::S
    T::Float64
    nt::Int
    maxit::Int
    tol::Float64
    update::U
end

SteadyStateTransition(; initial, T=20.0, nt=100, maxit=1000, tol=1e-5, update=ExcessDemandUpdate()) =
    SteadyStateTransition(initial, T, nt, maxit, tol, update)

function solve_transition(sim::Simulation, ss::SteadyState, alg::SteadyStateTransition)
    validate_transition(sim, alg)
    sim.model.closure isa BondEconomy || error("SteadyStateTransition is implemented for BondEconomy terminal models")
    S = ss.state; H = sim.model.household; wage_ = sim.model.closure.w
    @info "SteadyStateTransition: solving the initial steady state ($(alg.initial.name))"
    ss0 = solve_steady_state(alg.initial)
    (ss0.state.a == S.a && ss0.state.z == S.z) || error("initial and terminal models must share the state space")
    nt = alg.nt; dt = alg.T / nt
    t = collect((0:nt-1) .* dt)
    N = S.na * S.nz; Id = sparse(1.0I, N, N); Az = income_generator(S)
    w8 = state_weights(S); av = vec(repeat(S.a, 1, S.nz))
    m0 = vec(ss0.g) .* w8
    r = fill(ss.prices.r, nt)
    ξ = alg.update.ξ0 .* exp.(-alg.update.ξ_decay .* (1:nt)) .- exp(-alg.update.ξ_decay * nt)
    A_t = Vector{SparseMatrixCSC{Float64,Int}}(undef, nt); c_t = Vector{Matrix{Float64}}(undef, nt)
    masses = Vector{Vector{Float64}}(undef, nt + 1)
    Sb = zeros(nt); dS = zeros(nt); C = zeros(nt)
    hist = Float64[]; converged = false; it = 0
    for outer it in 1:alg.maxit
        V = ss.V
        for n in nt:-1:1
            p_n = Prices(r[n], wage_, NoBudget(), ss.prices.g)
            up = upwind(V, S, H.utility, p_n; y=drift_income(S, H, p_n))
            A = generator(S, up; Az=Az); A_t[n] = population_generator(S, A, H.mortality); c_t[n] = up.c
            V = reshape(((1 / dt + discount_rate(H, p_n)) * Id - A) \ (vec(up.u) .+ vec(V) ./ dt), S.na, S.nz)
        end
        masses[1] = m0
        for n in 1:nt
            masses[n+1] = (Id - dt * sparse(A_t[n]')) \ masses[n]
            Sb[n] = sum(av .* masses[n]); dS[n] = sum(av .* masses[n+1]) - Sb[n]
            C[n] = sum(vec(c_t[n]) .* masses[n])
        end
        d = maximum(abs, dS); push!(hist, d)
        @info @sprintf("SteadyStateTransition iteration %3d: max |dS| = %.3e", it, d)
        if d < alg.tol
            converged = true; break
        end
        r = r .- ξ .* dS
    end
    validate_path_masses(masses)
    converged || @warn "SteadyStateTransition did not converge in $(alg.maxit) iterations (max |dS| = $(hist[end]))"
    w = fill(wage_, nt)
    gw = [gini(av, masses[n]) for n in 1:nt]
    gc = [gini(vec(c_t[n]), masses[n]) for n in 1:nt]
    gy = [gini(vec(wage_ .* S.z' .+ r[n] .* S.a), masses[n]) for n in 1:nt]
    gs = [reshape(masses[n] ./ w8, S.na, S.nz) for n in 1:nt]
    TransitionPath(t, fill(NaN, nt), r, w, Sb, Sb, C, fill(NaN, nt), gw, gc, gy, gs, copy(c_t), converged, it, hist[end], hist)
end

transition_label(alg::SteadyStateTransition) = "from $(alg.initial.name)"
