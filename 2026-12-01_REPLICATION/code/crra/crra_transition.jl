# Transition dynamics of the isoelastic (CRRA) heterogeneous-agent economy of crra_sweep.jl along a perfect-foresight
# path of trend growth g_t (MIT shock: the whole path is announced at t = 0 and then known). Same household, income
# process, borrowing limit (k ≥ 0), technology and grid as crra_sweep.jl; the steady states are solved with the same
# DynamicDistributions calls (bisection on r), with tighter tolerances.
#
# Detrending with time-varying growth. A_t = exp(∫_0^t g_s ds), ĉ = c/A, Ĉ = C/A, k̂ = k/A. With u(v) = v^{1-γ}/(1-γ),
#   e^{-ρt} u(c/C^θ) = e^{-∫_0^t ρ̂_s ds} · Ĉ_t^{θ(γ-1)} · ĉ^{1-γ}/(1-γ),   ρ̂_t = ρ + (1-θ)(γ-1) g_t,
# so the detrended household problem has the time-varying discount rate ρ̂_t (eq. (rhohat) of the paper, with g_t) and a
# time-varying utility weight ω_t = (Ĉ_t/Ĉ_T)^{θ(γ-1)} (normalized by the terminal steady state):
#   ρ̂_t V = max_ĉ { ω_t u(ĉ) + V_k [(r_t - g_t) k̂ + ŵ_t z - ĉ] } + λ (V' - V) + ∂_t V,   FOC ω_t u'(ĉ) = V_k.
# Outside balanced growth ω_t moves, and its growth rate θ(γ-1)(Ċ/C - g) is term (iv) ("keeping up") of the Euler
# equation (eq. (euler)): the weight formulation is equivalent to discounting at ρ̂_t - θ(γ-1)(Ċ_t/C_t - g_t) with ω ≡ 1
# (option form = :discount, used as a check). On a balanced growth path ω is constant and drops out.
# Firms: r_t = α tfp K̂^{α-1} L^{1-α} - δ, ŵ_t = (1-α) tfp K̂^α L^{-α}; K̂_0 is predetermined (A is continuous).
# National (gross) saving rate: s_t = 1 - Ĉ_t/Ŷ_t; the investment measure [dK̂/dt + (g_t + δ) K̂_t]/Ŷ_t is also computed
# (the gap between the two is reported as a check).
#
# Algorithm. Uniform time grid t_n = (n-1)Δt, n = 1..nt, horizon T = nt Δt (terminal steady state from T on).
# Household block (Achdou et al. 2022, MIT shock): given the paths r_n, ŵ_n, ω_n, ρ̂_n, (i) HJB backward from the
# terminal steady-state value, one implicit upwind step per period (the policy at t_n is chosen with V(t_{n+1}));
# (ii) KFE forward from the initial steady-state distribution, m_{n+1} = (I - Δt A_n')^{-1} m_n; outputs K̂^s_n = Σ a m_n
# and Ĉ^s_n = Σ ĉ_n m_n. Equilibrium: K̂^s = K̂ and Ĉ^s = Ĉ at every date. The fixed point is solved by a quasi-Newton
# iteration on the paths (K̂_2..K̂_nt, Ĉ_1..Ĉ_nt), with the Jacobian of the household block computed once at the terminal
# steady state by the "fake news" algorithm (Auclert, Bardóczy, Rognlie and Straub 2021) adapted to the implicit
# continuous-time scheme; simple relaxation (K ← K + λ(K^s - K)) oscillates for these shocks. The Jacobian only
# steers the iteration: the converged paths solve the nonlinear equations (residuals reported).
using DynamicDistributions, Printf, Logging, LinearAlgebra, SparseArrays
const DD = DynamicDistributions
struct RelativeCRRA <: DD.AbstractUtility; γ::Float64; θ::Float64; end          # as in crra_sweep.jl
DD.u(U::RelativeCRRA, c) = U.γ == 1 ? log(c) : c^(1 - U.γ)/(1 - U.γ)
DD.uprime(U::RelativeCRRA, c) = c^(-U.γ)
DD.uprime_inv(U::RelativeCRRA, x) = x^(-1/U.γ)
DD.growth_curvature(U::RelativeCRRA) = U.θ + (1 - U.θ)*U.γ
struct WeightedCRRA <: DD.AbstractUtility; γ::Float64; ω::Float64; end          # ω u(ĉ): the flow payoff at date t
DD.u(U::WeightedCRRA, c) = U.ω*c^(1 - U.γ)/(1 - U.γ)
DD.uprime(U::WeightedCRRA, c) = U.ω*c^(-U.γ)
DD.uprime_inv(U::WeightedCRRA, x) = (x/U.ω)^(-1/U.γ)

const ρ = 0.05
process(cal) = cal == "moll" ? TwoStateMarkov(z1=1.0, z2=2.0, λ12=1/3, λ21=1/3) :        # as in crra_sweep.jl
               cal == "joneses" ? TwoStateMarkov(z1=1.25, z2=1.75, λ12=0.1, λ21=0.1) :
               cal == "norisk" ? TwoStateMarkov(z1=1.5, z2=1.5, λ12=1/3, λ21=1/3) : error("calibration $cal")
const BASE = simulation_spec("aiyagari_poisson")
const TECH = BASE.model.closure.technology                                   # Cobb–Douglas α = 1/3, δ = 0.05, tfp = 0.1
ρhat(γ, θ, g) = ρ + (1 - θ)*(γ - 1)*g

"""Steady state on a balanced growth path at g, as in crra_sweep.jl (bisection on r below ρ + κg), with tolerances
`tol` on excess supply (crra_sweep: 1e-5) and `hjbtol` on the value function (crra_sweep: 1e-6)."""
function steady(γ, θ, g, cal; amax=4.0, na=4000, tol=1e-9, hjbtol=1e-9)
    H = Household(RelativeCRRA(γ, θ), ρ)
    cl = ClosedEconomy(TECH, BASE.model.closure.labor, g)
    rmax = 0.99*(ρ + DD.growth_curvature(H.utility)*g)
    e = BASE.equilibrium
    sim = Simulation(BASE.name, BASE.description, Model(H, process(cal), PowerGrid(amin=0.0, amax=amax, na=na, power=2.0), cl),
                     ImplicitHJB(Δ=1000.0, maxit=500, tol=hjbtol), BASE.kfe,
                     BisectionR(e.rmin, rmax, clamp(e.r0, e.rmin, rmax), tol, 80))
    ss = solve_steady_state(sim)
    S = ss.state; m = vec(ss.g) .* DD.state_weights(S)
    Y = output(TECH, ss.K, ss.L); C = sum(vec(ss.c) .* m)
    (S=S, V=ss.V, m=m, H=H, γ=γ, θ=θ, g=g, K=ss.K, KD=ss.K_demand, r=ss.prices.r, w=ss.prices.w, Y=Y, C=C,
     s=(TECH.δ + g)*ss.K/Y, s_c=1 - C/Y, L=ss.L, converged=ss.converged)
end

"""Balanced growth path without income risk (z ≡ 1.5): r = ρ + κg, all households at K̂ (used for the
representative-agent check; the wealth distribution is then indeterminate and is put at a point)."""
function steady_norisk(γ, θ, g; amax=4.0, na=4000)
    H = Household(RelativeCRRA(γ, θ), ρ)
    S = DD.StateSpace(PowerGrid(amin=0.0, amax=amax, na=na, power=2.0), DD.discretize(process("norisk")))
    L = 1.5; r = ρ + DD.growth_curvature(H.utility)*g
    K = capital_demand(TECH, r, L); w = wage(TECH, K, L)
    sol = DD.solve_hjb(S, H, Prices(r, w, DD.NoBudget(), g), ImplicitHJB(Δ=1000.0, maxit=500, tol=1e-10))
    m = point_mass(S, K)
    Y = output(TECH, K, L); C = Y - (TECH.δ + g)*K
    (S=S, V=sol.V, m=m, H=H, γ=γ, θ=θ, g=g, K=K, KD=K, r=r, w=w, Y=Y, C=C, s=(TECH.δ + g)*K/Y, s_c=1 - C/Y, L=L, converged=sol.converged)
end
"""Unit mass at wealth k (split linearly between the two neighbouring nodes), equally in the income states."""
function point_mass(S, k)
    m = zeros(S.na*S.nz); h = clamp(searchsortedlast(S.a, k), 1, S.na - 1); x = (k - S.a[h])/(S.a[h+1] - S.a[h])
    for j in 1:S.nz; m[h + (j-1)*S.na] = (1 - x)/S.nz; m[h + 1 + (j-1)*S.na] = x/S.nz; end
    m
end

# ------------------------------------------------------------------------------------------------ household block
"""Backward HJB along input paths (r, w, ω, ρ̂, g) from the terminal value V_T: generators and policies at t_n.
With `store = false` only the policies and the vectors A_n'm̄ (for a given mass m̄) are kept (Jacobian passes)."""
function backward(S, γ, V_T, r, w, ω, ρh, g, dt; Az=DD.income_generator(S), store=true, mbar=nothing)
    nt = length(r); N = S.na*S.nz; Id = sparse(1.0I, N, N)
    A_t = Vector{SparseMatrixCSC{Float64,Int}}(undef, store ? nt : 0); c_t = Vector{Matrix{Float64}}(undef, nt)
    Am = Vector{Vector{Float64}}(undef, store ? 0 : nt)
    V = V_T
    for n in nt:-1:1
        up = DD.upwind(V, S, WeightedCRRA(γ, ω[n]), Prices(r[n], w[n], DD.NoBudget(), g[n]))
        A = DD.generator(S, up; Az=Az, check=false); c_t[n] = up.c
        store ? (A_t[n] = A) : (Am[n] = A'*mbar)
        V = reshape(((1/dt + ρh[n])*Id - A) \ (vec(up.u) .+ vec(V) ./ dt), S.na, S.nz)
    end
    store ? (A_t, c_t) : (Am, c_t)
end
"""Forward KFE (implicit) from mass m0; aggregate wealth and consumption at t_n, and the mass at T."""
function forward(S, A_t, c_t, m0, dt)
    nt = length(A_t); N = S.na*S.nz; Id = sparse(1.0I, N, N); av = vec(repeat(S.a, 1, S.nz))
    Ks = zeros(nt); Cs = zeros(nt); cons = zeros(nt); m = m0; tot = 0.0; neg = 0.0; top = 0.0
    for n in 1:nt
        Ks[n] = dot(av, m); Cs[n] = dot(vec(c_t[n]), m)
        M = reshape(m, S.na, S.nz); cons[n] = sum(M[1, :]); top = max(top, sum(M[end, :]))
        tot = max(tot, abs(sum(m) - 1)); neg = min(neg, minimum(m))
        m = (Id - dt*sparse(A_t[n]')) \ m
    end
    (Ks=Ks, Cs=Cs, mT=m, KT=dot(av, m), constrained=cons, mass_err=tot, min_mass=neg, top_mass=top)
end

"""Input paths of the household block implied by the paths K̂, Ĉ and g."""
function inputs(K, C, g, γ, θ, CT, L, dt; form=:weight, keepingup=true)
    r = [interest_rate(TECH, k, L) for k in K]; w = [wage(TECH, k, L) for k in K]
    ρh = ρhat.(γ, θ, g); e = θ*(γ - 1)
    if !keepingup || e == 0
        ω = ones(length(K))
    elseif form == :weight
        ω = (C ./ CT).^e
    else                                                   # ω ≡ 1, discount rate ρ̂_t - θ(γ-1) dlog Ĉ/dt (forward difference)
        ω = ones(length(K)); ρh = ρh .- e .* (log.([C[2:end]; CT]) .- log.(C)) ./ dt
    end
    (r=r, w=w, ω=ω, ρh=ρh)
end

# ------------------------------------------------------------------------------------------------ Jacobian
"""
Jacobians of the household block (outputs K̂^s, Ĉ^s at t_1..t_nt) with respect to the input paths r, w, ω, ρ̂ (and g,
which enters the wealth drift (r - g)k̂, if requested), at the steady state `ss` (internal note: the "fake news"
algorithm of Auclert, Bardóczy, Rognlie and Straub 2021, adapted to the implicit scheme; central finite differences of
size h at the last date of a backward pass). J[out, in][n, s] = ∂ out_n / ∂ in_s. In the nonlinear solver the
Jacobian only chooses the update direction: the converged paths do not depend on it.
"""
function jacobians(ss, nt, dt; inputs=(:r, :w, :ω, :ρh), hs=Dict(:r => 1e-5, :w => 1e-5*ss.w, :ω => 1e-5, :ρh => 1e-5, :g => 1e-5))
    S = ss.S; N = S.na*S.nz; Id = sparse(1.0I, N, N); Az = DD.income_generator(S); av = vec(repeat(S.a, 1, S.nz))
    γ, θ, g = ss.γ, ss.θ, ss.g; mss = ss.m
    up = DD.upwind(ss.V, S, WeightedCRRA(γ, 1.0), Prices(ss.r, ss.w, DD.NoBudget(), g))
    Ass = DD.generator(S, up; Az=Az, check=false); css = vec(up.c)
    F1 = lu(Id - dt*sparse(Ass')); F2 = lu(Id - dt*Ass)
    E = Dict(:K => zeros(N, nt), :C => zeros(N, nt))      # E_l = ((I - Δt A)^{-1})^l o,  l = 0..nt-1
    for (o, o0) in ((:K, av), (:C, css))
        x = copy(o0); for l in 1:nt; E[o][:, l] = x; x = F2 \ x; end
    end
    J = Dict{Tuple{Symbol,Symbol},Matrix{Float64}}()
    base = Dict(:r => fill(ss.r, nt), :w => fill(ss.w, nt), :ω => ones(nt), :ρh => fill(ρhat(γ, θ, g), nt), :g => fill(g, nt))
    for x in inputs
        res = map((1.0, -1.0)) do sgn
            inp = Dict(k => copy(v) for (k, v) in base); inp[x][nt] += sgn*hs[x]
            backward(S, γ, ss.V, inp[:r], inp[:w], inp[:ω], inp[:ρh], inp[:g], dt; Az=Az, store=false, mbar=mss)
        end
        D = zeros(N, nt); y = zeros(nt)                       # column j+1: lag j = nt - n
        for n in 1:nt
            j = nt - n
            D[:, j+1] = F1 \ (dt .* (res[1][1][n] .- res[2][1][n]) ./ (2hs[x]))
            y[j+1] = dot(vec(res[1][2][n] .- res[2][2][n]) ./ (2hs[x]), mss)
        end
        for o in (:K, :C)
            Ecal = E[o]'*D                                   # Ecal[l+1, j+1] = E_l · D^{(j)}
            G = zeros(nt, nt)
            for s in 1:nt, n in 2:nt
                G[n, s] = (s > 1 ? G[n-1, s-1] : 0.0) + Ecal[n-1, s]
            end
            Jo = copy(G)
            if o == :C
                for s in 1:nt, n in 1:s; Jo[n, s] += y[s-n+1]; end
            end
            J[(o, x)] = Jo
        end
    end
    J
end

"""
Jacobian of the equilibrium residual F = (K̂^s - K̂, Ĉ^s - Ĉ) (rows: K at t_2..t_nt, C at t_1..t_nt; the residual at t_1
is identically zero because K̂_1 is predetermined) in the unknowns (K̂_2..K̂_nt, Ĉ_1..Ĉ_nt), at the steady state ssT.
"""
function residual_jacobian(J, ssT, nt, dt; form=:weight, keepingup=true)
    L = ssT.L; e = ssT.θ*(ssT.γ - 1)
    hK = 1e-6*ssT.K
    drdK = (interest_rate(TECH, ssT.K + hK, L) - interest_rate(TECH, ssT.K - hK, L))/(2hK)
    dwdK = (wage(TECH, ssT.K + hK, L) - wage(TECH, ssT.K - hK, L))/(2hK)
    dKdK = J[(:K, :r)]*drdK .+ J[(:K, :w)]*dwdK; dCdK = J[(:C, :r)]*drdK .+ J[(:C, :w)]*dwdK
    if !keepingup || e == 0
        dKdC = zeros(nt, nt); dCdC = zeros(nt, nt)
    elseif form == :weight
        dKdC = J[(:K, :ω)]*(e/ssT.C); dCdC = J[(:C, :ω)]*(e/ssT.C)
    else
        M = zeros(nt, nt); for n in 1:nt; M[n, n] = e/(ssT.C*dt); n < nt && (M[n, n+1] = -e/(ssT.C*dt)); end
        dKdC = J[(:K, :ρh)]*M; dCdC = J[(:C, :ρh)]*M
    end
    Id_nt = Matrix(1.0I, nt, nt)
    Jf = [dKdK[:, 2:end].-Id_nt[:, 2:end]  dKdC; dCdK[:, 2:end]  dCdC.-Id_nt]
    Jf[2:end, :]
end

"""
    linear_irf(ss, J, Fac, dG) -> (dK, dC)

First-order general-equilibrium response of K̂_n and Ĉ_n (n = 1..nt) to deviations of trend growth from its steady-state
value, dG (nt × m: one path per column), from and back to the steady state ss; Fac = lu(residual_jacobian(...)).
Trend growth enters the wealth drift and the discount rate ρ̂ = ρ + (1-θ)(γ-1)g.
"""
function linear_irf(ss, J, Fac, dG::AbstractMatrix)
    nt = size(dG, 1); dρ = (1 - ss.θ)*(ss.γ - 1)
    dK_direct = J[(:K, :g)]*dG .+ J[(:K, :ρh)]*(dρ .* dG); dC_direct = J[(:C, :g)]*dG .+ J[(:C, :ρh)]*(dρ .* dG)
    X = -(Fac \ [dK_direct[2:end, :]; dC_direct])
    dK = [zeros(1, size(dG, 2)); X[1:nt-1, :]]; dC = X[nt:end, :]
    dK, dC
end

# ------------------------------------------------------------------------------------------------ transition
"""
    transition(ss0, ssT, gfun; T, dt, form=:weight, keepingup=true, tol=1e-9, maxit=60, J=nothing, m0=ss0.m)

Perfect-foresight transition from the distribution m0 (default: the steady state ss0) to the steady state ssT, along
the growth path g_n = gfun(t_n). `keepingup = false` freezes ω at one (drops term (iv); used only to show that the
checks detect it). Returns the paths at t_n and diagnostics.
"""
function transition(ss0, ssT, gfun; T=200.0, dt=0.25, form=:weight, keepingup=true, tol=1e-9, maxit=30, J=nothing,
                    m0=ss0.m, verbose=true)
    S = ssT.S; γ, θ = ssT.γ, ssT.θ; L = ssT.L; nt = round(Int, T/dt); t = collect(0:nt-1) .* dt
    g = gfun.(t); av = vec(repeat(S.a, 1, S.nz)); K0 = dot(av, m0); e = θ*(γ - 1)
    tj = time(); J = J === nothing ? jacobians(ssT, nt, dt) : J; tjac = time() - tj
    Jf = residual_jacobian(J, ssT, nt, dt; form=form, keepingup=keepingup)
    Fac = lu(Jf)
    K = ssT.K .+ (K0 - ssT.K) .* exp.(-t ./ 15); K[1] = K0
    C = fill(ssT.C, nt)
    function evaluate(K, C)
        ip = inputs(K, C, g, γ, θ, ssT.C, L, dt; form=form, keepingup=keepingup)
        A_t, c_t = backward(S, γ, ssT.V, ip.r, ip.w, ip.ω, ip.ρh, g, dt)
        fw = forward(S, A_t, c_t, m0, dt)
        RK = fw.Ks .- K; RC = fw.Cs .- C
        (ip=ip, fw=fw, RK=RK, RC=RC, d=max(maximum(abs, RK)/K0, maximum(abs, RC)/ss0.C))
    end
    ev = evaluate(K, C); hist = [ev.d]; converged = ev.d < tol; it = 0; nls = 0
    while !converged && it < maxit
        it += 1
        verbose && @printf("    it %3d: max relative gap %.2e (K at t = %.2f, C at t = %.2f)\n", it, ev.d, t[argmax(abs.(ev.RK))], t[argmax(abs.(ev.RC))])
        # stall: no halving of the best gap in the last 8 iterations (the quasi-Newton step has reached its accuracy)
        (it > 8 && minimum(hist[end-7:end]) > 0.5*minimum(hist[1:end-8])) && break
        Δ = -(Fac \ [ev.RK[2:end]; ev.RC])
        λ = 1.0
        while true                                        # backtracking: accept the step if the gap falls
            Kn = copy(K); Cn = C .+ λ .* Δ[nt:end]; Kn[2:end] .+= λ .* Δ[1:nt-1]
            if all(Kn .> 0) && all(Cn .> 0)
                evn = evaluate(Kn, Cn)
                if evn.d < ev.d || λ < 1/16
                    K, C, ev = Kn, Cn, evn; break
                end
            end
            λ /= 2; nls += 1
        end
        push!(hist, ev.d); converged = ev.d < tol
    end
    verbose && @printf("    final gap %.2e after %d iterations (%d step halvings)\n", ev.d, it, nls)
    fw, ip = ev.fw, ev.ip
    Y = [output(TECH, k, L) for k in fw.Ks]
    s = 1 .- fw.Cs ./ Y
    s_inv = (([fw.Ks[2:end]; fw.KT] .- fw.Ks) ./ dt .+ (g .+ TECH.δ) .* fw.Ks) ./ Y
    (t=t, dt=fill(dt, nt), g=g, K=fw.Ks, C=fw.Cs, Y=Y, r=ip.r, w=ip.w, ω=ip.ω, s=s, s_inv=s_inv, constrained=fw.constrained,
     converged=converged, iterations=it, gap=hist[end], hist=hist, mass_err=fw.mass_err, min_mass=fw.min_mass,
     top_mass=fw.top_mass, KT=fw.KT, CT=fw.Cs[end], tjac=tjac, J=J)
end

"""Annual averages over [h, h+1) of a path x_n, h = 0..H."""
annual(tr, x; H=10) = [sum(x[i]*tr.dt[i] for i in eachindex(tr.t) if h - 1e-9 <= tr.t[i] < h + 1 - 1e-9) for h in 0:H]

const PATH_HEADER = "case,gamma,theta,t,g,K,C,Y,r,s,s_inv,constrained"
function write_path(io, case, tr, γ, θ)
    for n in eachindex(tr.t)
        @printf(io, "%s,%.1f,%.1f,%.4f,%.6f,%.9f,%.9f,%.9f,%.8f,%.9f,%.9f,%.6e\n", case, γ, θ, tr.t[n], tr.g[n], tr.K[n],
                tr.C[n], tr.Y[n], tr.r[n], tr.s[n], tr.s_inv[n], tr.constrained[n])
    end
end

"""Growth path of experiment (b): g_t = g0 + 0.01 β_h on [h, h+1), h = 0..10 (β_h: local projection of growth on a
one-point growth shock, empirics/out/data/lp_growth_on_growth.csv), g0 afterwards."""
function lp_growth_path(; g0=0.02, file=joinpath(@__DIR__, "..", "empirics", "out", "data", "lp_growth_on_growth.csv"))
    lp = [parse.(Float64, split(l, ",")) for l in readlines(file)[2:end]]
    β = Dict(round(Int, l[1]) => l[2] for l in lp)
    t -> g0 + 0.01*get(β, floor(Int, t + 1e-9), 0.0)
end

# ------------------------------------------------------------------------------------------------ experiments
# Usage: julia --project=.. crra_transition.jl <calibration> [na] [T] [dt] [cases]
# (a) permanent rise in trend growth from 2% to 3% at t = 0; (b) the growth path of lp_growth_path().
# cases: "all" or a comma list such as "2:1,4:0" (γ:θ). Writes out/data/transitions/{summary,paths}_<tag>.csv.
if abspath(PROGRAM_FILE) == @__FILE__
    global_logger(ConsoleLogger(stderr, Logging.Warn))
    cal = length(ARGS) > 0 ? ARGS[1] : "moll"
    na = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 4000
    T = length(ARGS) > 2 ? parse(Float64, ARGS[3]) : 200.0
    dt = length(ARGS) > 3 ? parse(Float64, ARGS[4]) : 0.25
    cases = length(ARGS) > 4 && ARGS[5] != "all" ? [Tuple(parse.(Float64, split(c, ":"))) for c in split(ARGS[5], ",")] :
            [(γ, θ) for γ in (2.0, 4.0) for θ in (0.0, 0.5, 1.0)]
    tag = @sprintf("%s_na%d_T%d_dt%g", cal, na, round(Int, T), dt) * (length(ARGS) > 4 && ARGS[5] != "all" ? "_" * replace(ARGS[5], ":" => "-", "," => "_") : "")
    out = joinpath(@__DIR__, "out", "transitions"); mkpath(out)                 # logs and text reports
    dat = joinpath(@__DIR__, "out", "data", "transitions"); mkpath(dat)         # produced data
    gLP = lp_growth_path()
    @printf("%s: %d time steps\n", tag, round(Int, T/dt)); flush(stdout)
    sumio = open(joinpath(dat, "summary_$tag.csv"), "w")
    println(sumio, "calibration,na,T,dt,experiment,gamma,theta,converged,iterations,gap,ss_converged,K0,r0_ss,s0_ss,s0_c_ss,rT_ss,sT_ss,s_path_first,s_path_last,K_T_vs_ssT,C_T_vs_ssT,max_saving_identity_gap,mass_err,min_mass,top_mass,seconds_jacobian,seconds_total")
    pio = open(joinpath(dat, "paths_$tag.csv"), "w"); println(pio, PATH_HEADER)
    for (γ, θ) in cases
        tt = time()
        ss2 = steady(γ, θ, 0.02, cal; na=na); ss3 = steady(γ, θ, 0.03, cal; na=na)
        @printf("γ=%.0f θ=%.1f: steady states s(2%%)=%.6f s(3%%)=%.6f (%.0f s)\n", γ, θ, ss2.s, ss3.s, time() - tt); flush(stdout)
        for (ex, gfun, ssT) in (("lp", gLP, ss2), ("permanent", t -> 0.03, ss3))
            t1 = time()
            tr = transition(ss2, ssT, gfun; T=T, dt=dt)
            sec = time() - t1
            ident = maximum(abs.(tr.s .- tr.s_inv))
            @printf(sumio, "%s,%d,%g,%g,%s,%.1f,%.1f,%s,%d,%.2e,%s,%.9f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.2e,%.2e,%.2e,%.2e,%.2e,%.2e,%.1f,%.1f\n",
                    cal, na, T, dt, ex, γ, θ, tr.converged, tr.iterations, tr.gap, ss2.converged && ssT.converged, ss2.K, ss2.r, ss2.s, ss2.s_c,
                    ssT.r, ssT.s, tr.s[1], tr.s[end], tr.KT/ssT.K - 1, tr.CT/ssT.C - 1, ident, tr.mass_err, tr.min_mass, tr.top_mass, tr.tjac, sec)
            flush(sumio)
            write_path(pio, ex, tr, γ, θ); flush(pio)
            sa = annual(tr, tr.s)
            @printf("  %-9s %2d it, %.0f s (Jacobian %.0f s): s - s0 (pp), years 0..10: %s\n", ex, tr.iterations, sec, tr.tjac,
                    join([@sprintf("%.3f", 100*(x - ss2.s)) for x in sa], " "))
            flush(stdout)
        end
    end
    close(sumio); close(pio)
end
