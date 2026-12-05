# Transition after an unanticipated ("MIT") aggregate shock, closed economy (Moll, aiyagari_poisson_MITshock.m):
#   1. guess a capital path K(t) (start: steady state); 2. prices r(t), w(t) from K(t) and TFP(t);
#   3. HJB backward from V(T) = V_ss, one implicit step of size dt per period;
#   4. KFE forward from the steady-state distribution with the generators A(t);
#   5. update the path K(t) with a swappable rule until max_t |K_supply(t) - K(t)| < tol.

"""
    MITShock(; shock, T=200, nt=400, maxit=300, tol=1e-5, update=ConstantRelaxation(0.1))

Transition after an unanticipated shock, from the steady-state distribution back to the steady state.
"""
struct MITShock{S<:AbstractShock,U<:AbstractPathUpdate} <: AbstractTransition
    shock::S
    T::Float64
    nt::Int
    maxit::Int
    tol::Float64
    update::U
end

MITShock(; shock=TFPShock(), T=200.0, nt=400, maxit=300, tol=1e-5, update=ConstantRelaxation()) =
    MITShock(shock, T, nt, maxit, tol, update)

function solve_transition(sim::Simulation, ss::SteadyState, alg::MITShock)
    validate_transition(sim, alg)
    m = sim.model
    m.closure isa ClosedEconomy || error("MITShock: a TFP shock requires a ClosedEconomy")
    S = ss.state; H = m.household; T0 = m.closure.technology; L = ss.L
    nt = alg.nt; dt = alg.T / nt
    t = collect((0:nt-1) .* dt)
    tfp = tfp_path(alg.shock, T0.tfp, nt, dt)
    tech(n) = CobbDouglas(T0.α, T0.δ, tfp[n])
    N = S.na * S.nz; Id = sparse(1.0I, N, N); Az = income_generator(S)
    w8 = state_weights(S)
    m0 = vec(ss.g) .* w8                               # steady-state mass
    K = fill(ss.K, nt)
    r = zeros(nt); w = zeros(nt); Ks = zeros(nt); C = zeros(nt)
    A_t = Vector{SparseMatrixCSC{Float64,Int}}(undef, nt); c_t = Vector{Matrix{Float64}}(undef, nt)
    masses = Vector{Vector{Float64}}(undef, nt)
    hist = Float64[]; converged = false; it = 0
    for outer it in 1:alg.maxit
        for n in 1:nt
            r[n] = interest_rate(tech(n), K[n], L); w[n] = wage(tech(n), K[n], L)
        end
        V = ss.V
        for n in nt:-1:1                                 # HJB backward
            p_n = Prices(r[n], w[n], NoBudget(), ss.prices.g)
            up = upwind(V, S, H.utility, p_n; y=drift_income(S, H, p_n))
            A = generator(S, up; Az=Az)
            A_t[n] = population_generator(S, A, H.mortality); c_t[n] = up.c
            V = reshape(((1 / dt + discount_rate(H, p_n)) * Id - A) \ (vec(up.u) .+ vec(V) ./ dt), S.na, S.nz)
        end
        mass = m0                                        # KFE forward
        for n in 1:nt
            masses[n] = mass
            Ks[n] = sum(vec(repeat(S.a, 1, S.nz)) .* mass)
            C[n] = sum(vec(c_t[n]) .* mass)
            mass = (Id - dt * sparse(A_t[n]')) \ mass
        end
        d = maximum(abs, Ks .- K); push!(hist, d)
        @info @sprintf("MITShock iteration %3d: max |aggregate wealth - capital| = %.3e", it, d)
        K = update_path(alg.update, K, Ks, t, alg.T)
        if d < alg.tol
            converged = true; break
        end
    end
    validate_path_masses(masses)
    converged || @warn "MITShock did not converge in $(alg.maxit) iterations (distance $(hist[end]))"
    for n in 1:nt; r[n] = interest_rate(tech(n), K[n], L); w[n] = wage(tech(n), K[n], L); end
    av = vec(repeat(S.a, 1, S.nz))
    gw = [gini(av, mm) for mm in masses]
    gc = [gini(vec(c_t[n]), masses[n]) for n in 1:nt]
    gy = [gini(vec(w[n] .* S.z' .+ r[n] .* S.a), masses[n]) for n in 1:nt]
    Y = [output(tech(n), K[n], L) for n in 1:nt]
    gs = [reshape(mm ./ w8, S.na, S.nz) for mm in masses]
    TransitionPath(t, tfp, r, w, K, Ks, C, Y, gw, gc, gy, gs, copy(c_t), converged, it, hist[end], hist)
end

transition_label(alg::MITShock{<:TFPShock}) = "TFP shock $(round(100 * alg.shock.tfp_jump, digits=2))%"
