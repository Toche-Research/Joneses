# A reference level that adjusts gradually (Section "A reference level that adjusts gradually" of the paper and the
# matching section of the Online Appendix). Preferences are u(c/R^θ) with an external reference stock
#   dR/dt = ν (C − R),
# which converges to current average consumption as ν → ∞ (the paper's baseline) and is frozen in levels as ν → 0 (close
# to the "(iv) off" economies of crra_transition_keepingup.jl, where the detrended reference is frozen). On a balanced growth path
# R = C ν/(ν + g), a constant multiple of C, so every steady state of crra_sweep.jl is unchanged for any ν.
#
# Detrending. R̂ = R/A obeys dR̂/dt = ν (Ĉ − R̂) − g_t R̂, and e^{-ρt} u(c/R^θ) = e^{-∫ρ̂} · R̂_t^{θ(γ-1)} · ĉ^{1-γ}/(1-γ):
# the household block of crra_transition.jl is unchanged except that the utility weight is ω_t = (R̂_t/R̂_T)^{θ(γ-1)}
# with R̂_T = Ĉ_T ν/(ν + g_T), in place of (Ĉ_t/Ĉ_T)^{θ(γ-1)}. The reference R̂ is a predetermined state: at the date of
# an unanticipated shock it is at its old steady-state value Ĉ_0 ν/(ν + g_0).
#
# Discretization. R̂_{n+1} = R̂_n + Δt [ν (Ĉ_n − R̂_n) − g_n R̂_n] (explicit Euler on the same grid as the household
# block, which is first order in Δt like the rest of the scheme); the weight at date n is ω_n = (R̂_n/R̂_T)^{θ(γ-1)}.
# Linearized around a steady state (g*, R̂*), dR̂ = M_C dĈ + M_g dg with M_C, M_g strictly lower triangular,
# M_C[n, m] = a^{n-1-m} Δt ν, M_g[n, m] = −a^{n-1-m} Δt R̂*, a = 1 − Δt (ν + g*). The Jacobians of the household block
# are those of crra_transition.jl (they do not depend on ν); only the chain rule through ω changes.
#
# This file defines the functions; the experiments are in crra_transition_reference_linear.jl (first-order responses
# to news, for the local projections of make_reference_lp.py) and in the main block below (nonlinear transitions
# after a permanent rise in trend growth and along the data's growth path, for a list of ν).
# Usage: julia --project=.. crra_transition_reference.jl [na] [cases] [nus] [experiments], e.g.
#        julia --project=.. crra_transition_reference.jl 4000 2:1,4:1 Inf,0.3,0.1 permanent
# Writes out/data/transitions/reference_na<na>[_<cases>][_nu<nus>].csv (annual averages of s − s0, years 0..30,
# percentage points, and the detrended reference and average consumption at the start of each year); a later run with
# other ν writes its own file, and make_reference_figures.py reads them all.
include(joinpath(@__DIR__, "crra_transition.jl"))

"""Steady-state detrended reference for average consumption C and growth g."""
reference_ss(C, g, ν) = isinf(ν) ? C : (ν > 0 || error("ν must be positive"); C*ν/(ν + g))

"""Detrended reference along the paths Ĉ_n, g_n from R̂_1 = R1 (ν = Inf: R̂ = Ĉ)."""
function reference_path(C, g, R1, ν, dt)
    isinf(ν) && return copy(C)
    nt = length(C); R = similar(C); R[1] = R1
    for n in 1:nt-1
        R[n+1] = R[n] + dt*(ν*(C[n] - R[n]) - g[n]*R[n])
    end
    R
end

"""Input paths of the household block implied by K̂, Ĉ, g and the reference from R1 (compare `inputs`)."""
function inputs_ref(K, C, g, γ, θ, CT, gT, L, dt, ν, R1)
    r = [interest_rate(TECH, k, L) for k in K]; w = [wage(TECH, k, L) for k in K]
    ρh = ρhat.(γ, θ, g); e = θ*(γ - 1)
    R = reference_path(C, g, R1, ν, dt); RT = reference_ss(CT, gT, ν)
    ω = e == 0 ? ones(length(K)) : (R ./ RT).^e
    (r=r, w=w, ω=ω, ρh=ρh, R=R)
end

"""M_C and M_g (nt × nt) with dR̂ = M_C dĈ + M_g dg, dR̂_1 = 0, at a steady state (g*, R̂*)."""
function reference_matrices(ν, gs, Rs, nt, dt)
    isinf(ν) && return Matrix(1.0I, nt, nt), zeros(nt, nt)
    a = 1 - dt*(ν + gs); abs(a) < 1 || error("reference_matrices: Δt (ν + g) = $(dt*(ν+gs)) is not below 2")
    pw = [a^j for j in 0:nt-1]
    MC = zeros(nt, nt); Mg = zeros(nt, nt)
    for m in 1:nt-1, n in m+1:nt
        MC[n, m] = pw[n-m]*dt*ν; Mg[n, m] = -pw[n-m]*dt*Rs
    end
    MC, Mg
end

"""Jacobian of the equilibrium residual in (K̂_2..K̂_nt, Ĉ_1..Ĉ_nt) with the reference stock (compare `residual_jacobian`)."""
function residual_jacobian_ref(J, ssT, nt, dt, ν)
    L = ssT.L; e = ssT.θ*(ssT.γ - 1)
    hK = 1e-6*ssT.K
    drdK = (interest_rate(TECH, ssT.K + hK, L) - interest_rate(TECH, ssT.K - hK, L))/(2hK)
    dwdK = (wage(TECH, ssT.K + hK, L) - wage(TECH, ssT.K - hK, L))/(2hK)
    dKdK = J[(:K, :r)]*drdK .+ J[(:K, :w)]*dwdK; dCdK = J[(:C, :r)]*drdK .+ J[(:C, :w)]*dwdK
    if e == 0
        dKdC = zeros(nt, nt); dCdC = zeros(nt, nt)
    else
        RT = reference_ss(ssT.C, ssT.g, ν); MC, _ = reference_matrices(ν, ssT.g, RT, nt, dt)
        dωdC = (e/RT) .* MC
        dKdC = J[(:K, :ω)]*dωdC; dCdC = J[(:C, :ω)]*dωdC
    end
    Id_nt = Matrix(1.0I, nt, nt)
    Jf = [dKdK[:, 2:end].-Id_nt[:, 2:end]  dKdC; dCdK[:, 2:end]  dCdC.-Id_nt]
    Jf[2:end, :]
end

"""First-order responses of K̂ and Ĉ to trend-growth deviations dG (nt × m), with the reference stock (compare `linear_irf`).
Trend growth enters the wealth drift, the discount rate ρ̂ and the drift of the detrended reference."""
function linear_irf_ref(ss, J, Fac, dG::AbstractMatrix, ν, dt)
    nt = size(dG, 1); dρ = (1 - ss.θ)*(ss.γ - 1); e = ss.θ*(ss.γ - 1)
    dK_direct = J[(:K, :g)]*dG .+ J[(:K, :ρh)]*(dρ .* dG); dC_direct = J[(:C, :g)]*dG .+ J[(:C, :ρh)]*(dρ .* dG)
    if e != 0 && !isinf(ν)
        RT = reference_ss(ss.C, ss.g, ν); _, Mg = reference_matrices(ν, ss.g, RT, nt, dt)
        dω = (e/RT) .* (Mg*dG)
        dK_direct .+= J[(:K, :ω)]*dω; dC_direct .+= J[(:C, :ω)]*dω
    end
    X = -(Fac \ [dK_direct[2:end, :]; dC_direct])
    dK = [zeros(1, size(dG, 2)); X[1:nt-1, :]]; dC = X[nt:end, :]
    dK, dC
end

"""
    transition_ref(ss0, ssT, gfun, ν; T, dt, tol, maxit, J, m0, verbose)

Perfect-foresight transition with the reference stock from the distribution m0 (default: ss0) and the reference at its
ss0 value, to the steady state ssT along g_n = gfun(t_n) (compare `transition`). Returns the paths and diagnostics,
including the detrended reference R̂_n.
"""
function transition_ref(ss0, ssT, gfun, ν; T=200.0, dt=0.25, tol=1e-9, maxit=30, J=nothing, m0=ss0.m, verbose=true)
    S = ssT.S; γ, θ = ssT.γ, ssT.θ; L = ssT.L; nt = round(Int, T/dt); t = collect(0:nt-1) .* dt
    g = gfun.(t); av = vec(repeat(S.a, 1, S.nz)); K0 = dot(av, m0)
    R1 = reference_ss(ss0.C, ss0.g, ν)
    tj = time(); J = J === nothing ? jacobians(ssT, nt, dt) : J; tjac = time() - tj
    Fac = lu(residual_jacobian_ref(J, ssT, nt, dt, ν))
    K = ssT.K .+ (K0 - ssT.K) .* exp.(-t ./ 15); K[1] = K0
    C = fill(ssT.C, nt)
    function evaluate(K, C)
        ip = inputs_ref(K, C, g, γ, θ, ssT.C, ssT.g, L, dt, ν, R1)
        A_t, c_t = backward(S, γ, ssT.V, ip.r, ip.w, ip.ω, ip.ρh, g, dt)
        fw = forward(S, A_t, c_t, m0, dt)
        RK = fw.Ks .- K; RC = fw.Cs .- C
        (ip=ip, fw=fw, RK=RK, RC=RC, d=max(maximum(abs, RK)/K0, maximum(abs, RC)/ss0.C))
    end
    ev = evaluate(K, C); hist = [ev.d]; converged = ev.d < tol; it = 0; nls = 0
    while !converged && it < maxit
        it += 1
        verbose && @printf("    it %3d: max relative gap %.2e\n", it, ev.d)
        (it > 8 && minimum(hist[end-7:end]) > 0.5*minimum(hist[1:end-8])) && break
        Δ = -(Fac \ [ev.RK[2:end]; ev.RC])
        λ = 1.0
        while true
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
    (t=t, dt=fill(dt, nt), g=g, K=fw.Ks, C=fw.Cs, R=ip.R, Y=Y, r=ip.r, w=ip.w, ω=ip.ω, s=s, converged=converged,
     iterations=it, gap=hist[end], hist=hist, KT=fw.KT, CT=fw.Cs[end], tjac=tjac, J=J)
end

# ------------------------------------------------------------------------------------------------ experiments
if abspath(PROGRAM_FILE) == @__FILE__
    global_logger(ConsoleLogger(stderr, Logging.Warn))
    na = length(ARGS) > 0 ? parse(Int, ARGS[1]) : 4000
    cases = length(ARGS) > 1 ? [Tuple(parse.(Float64, split(c, ":"))) for c in split(ARGS[2], ",")] : [(2.0, 1.0), (4.0, 1.0)]
    nus = length(ARGS) > 2 ? parse.(Float64, split(ARGS[3], ",")) : [Inf, 1.0, 0.3, 0.1, 0.03]
    exps = length(ARGS) > 3 ? split(ARGS[4], ",") : ["permanent", "lp"]
    suffix = (length(ARGS) > 1 ? "_" * replace(ARGS[2], ":" => "-", "," => "_") : "") * (length(ARGS) > 2 ? "_nu" * replace(ARGS[3], "," => "_") : "")
    dat = joinpath(@__DIR__, "out", "data", "transitions"); mkpath(dat)
    gLP = lp_growth_path(); dt = 0.25; T = 200.0
    io = open(joinpath(dat, "reference_na$(na)$(suffix).csv"), "w")
    println(io, "experiment,gamma,theta,nu,h,ds_pp,R_over_C,C_over_C0,gap,iterations,seconds")
    for (γ, θ) in cases
        ss2 = steady(γ, θ, 0.02, "moll"; na=na); ss3 = "permanent" in exps ? steady(γ, θ, 0.03, "moll"; na=na) : ss2
        for (ex, gfun, ssT) in (("lp", gLP, ss2), ("permanent", t -> 0.03, ss3))
            ex in exps || continue
            J = jacobians(ssT, round(Int, T/dt), dt)
            for ν in nus
                t0 = time()
                tr = transition_ref(ss2, ssT, gfun, ν; T=T, dt=dt, J=J, verbose=false)
                sec = time() - t0
                sa = annual(tr, tr.s; H=30)
                for h in 0:30
                    n = round(Int, h/dt) + 1
                    @printf(io, "%s,%.1f,%.1f,%g,%d,%.6f,%.6f,%.6f,%.1e,%d,%.0f\n", ex, γ, θ, ν, h, 100*(sa[h+1] - ss2.s),
                            tr.R[n]/tr.C[n], tr.C[n]/ss2.C, tr.gap, tr.iterations, sec)
                end
                flush(io)
                @printf("%s γ=%.0f θ=%.1f ν=%g (gap %.1e, %d it, %.0f s): s - s0 (pp), years 0..10: %s\n", ex, γ, θ, ν, tr.gap,
                        tr.iterations, sec, join([@sprintf("%.3f", 100*(x - ss2.s)) for x in sa[1:11]], " ")); flush(stdout)
            end
        end
    end
    close(io)
end
