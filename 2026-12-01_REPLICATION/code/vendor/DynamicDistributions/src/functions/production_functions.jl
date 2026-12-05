# Production technology (closed economies).
# Interface: output(T, K, L), interest_rate(T, K, L), wage(T, K, L), capital_demand(T, r, L).


"""
    CobbDouglas(α, δ, tfp)

Y = tfp · K^α · L^(1-α);  r = α·tfp·(K/L)^(α-1) - δ;  w = (1-α)·tfp·(K/L)^α.
"""
struct CobbDouglas <: AbstractTechnology
    α::Float64
    δ::Float64
    tfp::Float64
end

CobbDouglas(; α=0.35, δ=0.10, tfp=1.0) = CobbDouglas(α, δ, tfp)

output(T::CobbDouglas, K, L) = T.tfp * K^T.α * L^(1 - T.α)

interest_rate(T::CobbDouglas, K, L) = T.α * T.tfp * (K / L)^(T.α - 1) - T.δ

wage(T::CobbDouglas, K, L) = (1 - T.α) * T.tfp * (K / L)^T.α

capital_demand(T::CobbDouglas, r, L) = L * (T.α * T.tfp / (r + T.δ))^(1 / (1 - T.α))

"""
    CES(α, δ, tfp, ε)

Constant elasticity of substitution ε between capital and labor, with ρ = (ε-1)/ε and k = K/L:
Y = tfp · [α K^ρ + (1-α) L^ρ]^(1/ρ) = tfp · L · [α k^ρ + 1 - α]^(ε/(ε-1));
r = α·tfp·[α + (1-α) k^(-ρ)]^(1/(ε-1)) - δ;  w = (1-α)·tfp·[α k^ρ + 1 - α]^(1/(ε-1)).
ε = 1 is Cobb-Douglas (handled exactly); ε → 0 is Leontief, ε → ∞ linear. With ε ≠ 1, α is a distribution
parameter, not the capital share. Capital demand exists only for r + δ on the side of α^(ε/(ε-1))·tfp that the
marginal product can reach (below it when ε < 1, above it when ε > 1); elsewhere `capital_demand` returns NaN.
"""
struct CES <: AbstractTechnology
    α::Float64
    δ::Float64
    tfp::Float64
    ε::Float64
end

CES(; α=0.35, δ=0.10, tfp=1.0, ε=0.8) = CES(α, δ, tfp, ε)

_cd(T::CES) = CobbDouglas(T.α, T.δ, T.tfp)

output(T::CES, K, L) = T.ε == 1 ? output(_cd(T), K, L) :
    (ρ = (T.ε - 1) / T.ε; T.tfp * (T.α * K^ρ + (1 - T.α) * L^ρ)^(1 / ρ))

interest_rate(T::CES, K, L) = T.ε == 1 ? interest_rate(_cd(T), K, L) :
    (ρ = (T.ε - 1) / T.ε; T.α * T.tfp * (T.α + (1 - T.α) * (K / L)^(-ρ))^(1 / (T.ε - 1)) - T.δ)

wage(T::CES, K, L) = T.ε == 1 ? wage(_cd(T), K, L) :
    (ρ = (T.ε - 1) / T.ε; (1 - T.α) * T.tfp * (T.α * (K / L)^ρ + 1 - T.α)^(1 / (T.ε - 1)))

function capital_demand(T::CES, r, L)
    T.ε == 1 && return capital_demand(_cd(T), r, L)
    ρ = (T.ε - 1) / T.ε
    x = (((r + T.δ) / (T.α * T.tfp))^(T.ε - 1) - T.α) / (1 - T.α)     # = k^(-ρ)
    (r + T.δ > 0 && x > 0) || return NaN
    return L * x^(-1 / ρ)
end
