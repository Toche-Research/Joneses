# Sweep behind the sentence in the CARA appendix that the conditions of Lemma (cara_unique) are
# sufficient and not necessary.  It counts the sign changes of E(Phi) - eta*psi on (0, rho), where E
# is equation (bgp_one) of the online appendix, and records for each parameter combination whether
# the lemma's two conditions hold.
#
# Run as:  julia --project=. cara/bgp_one_sweep.jl
# Writes:  out/bgp_one_sweep.csv  and a summary to stdout.
#
# The functions below are the appendix's own:
#   X(Phi)   the root above 1 of  l (x-1)^2 / x = Phi          (Phi_inv in src/joneses_model.jl)
#   beta(x)  -l12 (1-x) + l21 (1 - 1/x)
#   E(Phi)   [(r+d-a(d+g)) / ((1-a)(r+d))] * [log X(Phi) + beta(X(Phi))/(rho-Phi)],  r = rho+g-Phi
# Conditions: kbar = a/[(1-a)(d+g)], xbar = 2 + rho/l;
#   (C1) rho*kbar <= 1       (C2) (l12+l21)/l21 >= rho*kbar*log(xbar)

using Printf

ell(l12, l21) = l12 * l21 / (l12 + l21)

"The root above 1 of ell (x-1)^2 / x = phi."
function Xof(l12, l21, phi)
    L = ell(l12, l21)
    b = 2L + phi
    (b + sqrt(b^2 - 4L^2)) / (2L)
end

betaof(l12, l21, x) = -l12 * (1 - x) + l21 * (1 - 1 / x)

"E(Phi) of equation (bgp_one).  Returns NaN where the bracket in front is not positive."
function Eof(; rho, delta, g, l12, l21, alpha, phi)
    r = rho + g - phi
    num = r + delta - alpha * (delta + g)
    num > 0 || return NaN
    x = Xof(l12, l21, phi)
    (num / ((1 - alpha) * (r + delta))) * (log(x) + betaof(l12, l21, x) / (rho - phi))
end

"Number of sign changes of E(Phi) - etapsi on a grid of n interior points of (0, rho)."
function nsignchanges(; rho, delta, g, l12, l21, alpha, etapsi, n = 20_001)
    prev = 0
    count = 0
    @inbounds for i in 1:n
        phi = rho * i / (n + 1)
        v = Eof(rho = rho, delta = delta, g = g, l12 = l12, l21 = l21, alpha = alpha, phi = phi) - etapsi
        isfinite(v) || continue
        s = v > 0 ? 1 : (v < 0 ? -1 : 0)
        s == 0 && continue
        if prev != 0 && s != prev
            count += 1
        end
        prev = s
    end
    count
end

function conditions(; rho, delta, g, l12, l21, alpha)
    kbar = alpha / ((1 - alpha) * (delta + g))
    xbar = 2 + rho / ell(l12, l21)
    c1 = rho * kbar <= 1
    c2 = (l12 + l21) / l21 >= rho * kbar * log(xbar)
    (kbar = kbar, xbar = xbar, c1 = c1, c2 = c2, rhokbar = rho * kbar)
end

function main()
    alpha = 1 / 3
    rhos   = [0.03, 0.04, 0.05, 0.06, 0.08]
    deltas = [0.03, 0.05, 0.07]
    gs     = [0.00, 0.01, 0.02, 0.03]
    lams   = [0.05, 0.10, 0.20]
    etapsis = [1.0, 2.0, 3.0, 4.0, 20 / 3, 10.0, 15.0, 20.0, 30.0, 60.0]

    rows = String[]
    push!(rows, "rho,delta,g,lambda,etapsi,rho_kbar,cond1,cond2,sign_changes")
    total = 0
    one = 0
    failing = 0
    failing_one = 0
    failing_cases = NamedTuple[]
    worst = NamedTuple[]

    for rho in rhos, delta in deltas, g in gs, lam in lams, ep in etapsis
        total += 1
        c = conditions(rho = rho, delta = delta, g = g, l12 = lam, l21 = lam, alpha = alpha)
        k = nsignchanges(rho = rho, delta = delta, g = g, l12 = lam, l21 = lam,
                         alpha = alpha, etapsi = ep)
        push!(rows, @sprintf("%.4f,%.4f,%.4f,%.4f,%.6f,%.6f,%d,%d,%d",
                             rho, delta, g, lam, ep, c.rhokbar, c.c1, c.c2, k))
        k == 1 && (one += 1)
        if !(c.c1 && c.c2)
            failing += 1
            k == 1 && (failing_one += 1)
            length(failing_cases) < 6 &&
                push!(failing_cases, (rho = rho, delta = delta, g = g, lam = lam, ep = ep,
                                      rhokbar = c.rhokbar, c1 = c.c1, c2 = c.c2, k = k))
        end
        k != 1 && length(worst) < 6 &&
            push!(worst, (rho = rho, delta = delta, g = g, lam = lam, ep = ep, k = k))
    end

    mkpath(joinpath(@__DIR__, "..", "out"))
    open(joinpath(@__DIR__, "..", "out", "bgp_one_sweep.csv"), "w") do io
        for r in rows
            println(io, r)
        end
    end

    println("combinations swept                                  : ", total)
    println("with exactly one sign change of E(Phi) - eta*psi    : ", one)
    println("with a condition of the lemma failing               : ", failing)
    println("  of those, still exactly one sign change           : ", failing_one)
    println()
    if !isempty(failing_cases)
        println("first combinations at which a condition fails:")
        for c in failing_cases
            @printf("  rho=%.2f delta=%.2f g=%.2f lambda=%.2f etapsi=%.4g  rho*kbar=%.4f  C1=%s C2=%s  sign changes=%d\n",
                    c.rho, c.delta, c.g, c.lam, c.ep, c.rhokbar, c.c1, c.c2, c.k)
        end
        println()
    end
    if isempty(worst)
        println("no combination has a number of sign changes other than one")
    else
        println("combinations whose count is not one:")
        for c in worst
            @printf("  rho=%.2f delta=%.2f g=%.2f lambda=%.2f etapsi=%.4g  sign changes=%d\n",
                    c.rho, c.delta, c.g, c.lam, c.ep, c.k)
        end
    end
    println()
    println("the case rho=8%, delta=3%, g=0:")
    for ep in (20 / 3, 20.0)
        c = conditions(rho = 0.08, delta = 0.03, g = 0.0, l12 = 0.10, l21 = 0.10, alpha = alpha)
        k = nsignchanges(rho = 0.08, delta = 0.03, g = 0.0, l12 = 0.10, l21 = 0.10,
                         alpha = alpha, etapsi = ep)
        @printf("  etapsi=%.4g  rho*kbar=%.4f (C1 %s)  C2 %s  sign changes=%d\n",
                ep, c.rhokbar, c.c1 ? "holds" : "FAILS", c.c2 ? "holds" : "FAILS", k)
    end
end

main()
