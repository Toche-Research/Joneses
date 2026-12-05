# Individual quantities of the closed-form exponential economy at the baseline calibration, quoted in Section 4 and in
# Appendix C of the paper: the balanced growth path at g = 2% (r, r - g, Phi, x, m, k, c, y, the saving rate, K/C and
# K/Y), the consumption intercepts of the two income states and the implied gap, relative risk aversion over
# consumption and over wealth, and the open-economy balanced growth path at four growth rates.
# Prints to stdout; writes nothing. Needs only the Julia standard library. Run from code/: julia src/numbers.jl
include("joneses_model.jl"); using Printf
p = Params(g=0.02); b = bgp_closed(p)
Δ = log(b.x)/p.η; K̂ = b.k/b.c; ā = 1 - b.m*K̂; a1 = ā + (1-π1(p))*Δ; a2 = ā - π1(p)*Δ
@printf("baseline g=2%%: r=%.4f r-g=%.4f Φ=%.4f x=%.4f m=%.4f k=%.4f c=%.4f y=%.4f s=%.4f K/C=%.3f K/Y=%.3f\n", b.r, b.r-p.g, b.Φ, b.x, b.m, b.k, b.c, b.y, b.s, K̂, b.k/b.y)
@printf("intercepts a1=%.4f a2=%.4f gap=%.4f; RRA over consumption at mean (η c/C=η): %.1f; Arrow-Pratt RRA over wealth at mean wealth η m K/C = %.2f\n", a1, a2, Δ, p.η, p.η*b.m*K̂)
@printf("income gap ψ = %.3f of mean wage; consumption gap relative to mean consumption %.4f\n", p.ψ, Δ)
for g in (0.0, 0.01, 0.02, 0.03)
    o = bgp_open(Params(g=g)); @printf("open g=%.2f: x=%.4f ĉ=%.4f k̂=%.3f\n", g, o.x, o.c, o.k)
end
