# Verification of the closed form of Appendix C (Proposition 3): the Hamilton-Jacobi-Bellman residual of the
# individual solution on the balanced growth path of the closed economy, and the wealth level below which consumption
# in the bad income state turns negative (the natural limit of exponential utility, the first of the two defects of the
# closed form that Appendix C reports). The largest relative residual is the "satisfied to 1e-8" of Appendix C.
# Prints to stdout; writes nothing. Needs only the Julia standard library. Run from code/: julia src/checks.jl
include("joneses_model.jl")
using LinearAlgebra, Printf
# 1. HJB residual of the closed-form individual solution (closed economy BGP, detrended by C):
#    ρV = max_ĉ u(ĉ) + V'((r - g)k + ŵ_i - ĉ) + Σ λ_ij (V_j - V_i),  V_i(k) = -exp(-η(m k + a_i))/(η m), k = wealth/C.
p = Params(g=0.02); b = bgp_closed(p)
Δ = log(b.x)/p.η; K̂ = b.k/b.c; ā = 1 - b.m*K̂
a1 = ā + (1 - π1(p))*Δ; a2 = ā - π1(p)*Δ
w1 = b.w*(1 + p.ψ/2)/b.c; w2 = b.w*(1 - p.ψ/2)/b.c                  # wages relative to C
V(i, k) = -exp(-p.η*(b.m*k + (i == 1 ? a1 : a2)))/(p.η*b.m)
worst = 0.0
for k in range(-0.5, 20.0, length=50), i in 1:2
    h = 1e-6; Vp = (V(i, k + h) - V(i, k - h))/(2h)
    chat = -log(Vp)/p.η                                              # FOC: e^{-ηĉ} = V'
    wi = i == 1 ? w1 : w2; j = 3 - i; λ = i == 1 ? p.λ12 : p.λ21
    rhs = -exp(-p.η*chat)/p.η + Vp*((b.r - p.g)*k + wi - chat) + λ*(V(j, k) - V(i, k))
    global worst = max(worst, abs(p.ρ*V(i, k) - rhs)/abs(p.ρ*V(i, k)))
end
@printf("closed-form check: max relative HJB residual %.2e; intercepts a1 = %.4f, a2 = %.4f (consumption at zero wealth / C)\n", worst, a1, a2)
@printf("consumption of a household in the bad state is negative below wealth/C = %.2f (natural limit of CARA)\n", -a2/b.m)
