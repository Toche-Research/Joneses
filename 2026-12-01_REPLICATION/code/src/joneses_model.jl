# Keeping up with the Joneses with uninsurable Poisson income risk.
# Preferences u(c/C) = -exp(-η c/C)/η (relative consumption, θ = 1); two income states with wages w(1 ± ψ/2) per
# effective worker, switching rates λ12 (good → bad) and λ21; labour-augmenting growth g; open economy (r given) or
# closed economy (Cobb–Douglas, f(k) = k^α, depreciation δ).
# Individual consumption is linear: c_i = m k + a_i C (common slope m). Aggregate dynamics, with x = e^{η(a_1 - a_2)}:
#   Ċ/C = r - ρ + Φ(x),  Φ(x) = ℓ (x - 1)²/x,  ℓ = λ12 λ21/(λ12 + λ21),
#   ẋ/x = m log x + β(x) - η ψ m w/ĉ,   β(x) = -λ12 (1 - x) + λ21 (1 - 1/x),
#   ṁ = m (m - ρ + Φ(x)),   k̂' = r k̂ + w - ĉ - g k̂  (open)   or   f(k̂) - ĉ - (δ + g) k̂  (closed),
# where hats are per effective worker.
Base.@kwdef struct Params
    ρ::Float64 = 0.05; η::Float64 = 20.0; ψ::Float64 = 1/3; λ12::Float64 = 0.10; λ21::Float64 = 0.10
    g::Float64 = 0.02; r::Float64 = 0.04          # r: used in the open economy only
    α::Float64 = 1/3; δ::Float64 = 0.05           # closed economy
end
ℓ(p) = p.λ12*p.λ21/(p.λ12 + p.λ21)
π1(p) = p.λ21/(p.λ12 + p.λ21)                    # share of households in the good state
Φ(p, x) = ℓ(p)*(x - 1)^2/x
β(p, x) = -p.λ12*(1 - x) + p.λ21*(1 - 1/x)
"""x ≥ 1 with Φ(x) = φ (the root above 1 of ℓx² - (2ℓ + φ)x + ℓ = 0)."""
Φinv(p, φ) = (L = ℓ(p); b = 2L + φ; (b + sqrt(b^2 - 4L^2))/(2L))
f(p, k) = k^p.α; fprime(p, k) = p.α*k^(p.α - 1); wage(p, k) = (1 - p.α)*k^p.α
rate(p, k) = fprime(p, k) - p.δ

# ---------------- balanced growth: open economy ----------------
function bgp_open(p::Params; w=1.0)
    (p.ρ > p.r - p.g > 0) || return nothing
    x = Φinv(p, p.g + p.ρ - p.r); m = p.r - p.g
    c = p.η*p.ψ*m*w/(β(p, x) + m*log(x))
    k = (c - w)/(p.r - p.g)
    s = p.g*k/(w + p.r*k)                          # saving / national income (wages + interest)
    (x=x, m=m, c=c, k=k, s=s, Φ=Φ(p, x), r=p.r, w=w)
end

# ---------------- balanced growth: closed economy ----------------
function bgp_closed(p::Params)
    klo = ((p.ρ + p.g + p.δ)/p.α)^(1/(p.α - 1)) * (1 + 1e-12)   # r = ρ + g  (Φ = 0)
    khi = ((p.g + p.δ)/p.α)^(1/(p.α - 1)) * (1 - 1e-12)         # r = g      (m = 0)
    resid(k) = begin
        r = rate(p, k); x = Φinv(p, p.ρ + p.g - r); m = r - p.g
        c = f(p, k) - (p.δ + p.g)*k
        c*(β(p, x) + m*log(x)) - p.η*p.ψ*m*wage(p, k)
    end
    lo, hi = klo, khi
    resid(lo) < 0 && resid(hi) > 0 || error("bgp_closed: no sign change")
    for _ in 1:200
        mid = (lo + hi)/2; resid(mid) < 0 ? (lo = mid) : (hi = mid)
    end
    k = (lo + hi)/2; r = rate(p, k); x = Φinv(p, p.ρ + p.g - r); m = r - p.g; c = f(p, k) - (p.δ + p.g)*k
    (x=x, m=m, c=c, k=k, s=(p.δ + p.g)*k/f(p, k), Φ=Φ(p, x), r=r, w=wage(p, k), y=f(p, k))
end

# ---------------- dynamics ----------------
"""Time derivative of the state X = (ĉ, x, m, k̂); closed = true uses factor prices from k̂."""
function rhs(p::Params, X; closed::Bool, w_open=1.0)
    c, x, m, k = X
    r = closed ? rate(p, k) : p.r; w = closed ? wage(p, k) : w_open
    μ = r - p.ρ + Φ(p, x)                          # growth rate of aggregate consumption
    kdot = closed ? f(p, k) - c - (p.δ + p.g)*k : (r - p.g)*k + w - c
    [c*(μ - p.g), x*(m*log(x) + β(p, x) - p.η*p.ψ*m*w/c), m*(m - p.ρ + Φ(p, x)), kdot]
end
function jacobian(p, X; closed)
    J = zeros(4, 4)
    for j in 1:4
        h = 1e-7*max(1.0, abs(X[j])); e = zeros(4); e[j] = h
        J[:, j] = (rhs(p, X + e; closed=closed) - rhs(p, X - e; closed=closed))/(2h)
    end
    J
end
