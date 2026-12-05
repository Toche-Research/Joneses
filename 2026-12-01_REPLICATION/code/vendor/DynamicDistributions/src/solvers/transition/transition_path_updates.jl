# Rules that update a guessed price/capital path between transition iterations.


"""K ← relax·K_supply + (1-relax)·K, the same weight at every t (Moll Aiyagari MIT shock)."""
struct ConstantRelaxation <: AbstractPathUpdate
    relax::Float64
end

ConstantRelaxation(; relax=0.1) = ConstantRelaxation(relax)

"""K(t) ← ξ(t)·K_supply(t) + (1-ξ(t))·K(t), ξ(t) = ξ0·(e^{-ξ_decay·t} - e^{-ξ_decay·T}): a capital-path
analogue of the decaying weights of Moll's Huggett transition (which updates r, see ExcessDemandUpdate)."""
struct DecayingRelaxation <: AbstractPathUpdate
    ξ0::Float64
    ξ_decay::Float64
end

DecayingRelaxation(; ξ0=1.0, ξ_decay=0.05) = DecayingRelaxation(ξ0, ξ_decay)

update_path(u::ConstantRelaxation, K, Ks, t, T) = u.relax .* Ks .+ (1 - u.relax) .* K

function update_path(u::DecayingRelaxation, K, Ks, t, T)
    ξ = clamp.(u.ξ0 .* (exp.(-u.ξ_decay .* t) .- exp(-u.ξ_decay * T)), 0, 1)
    ξ .* Ks .+ (1 .- ξ) .* K
end

# ---------------------------------------------------------------------------------------------
# Transition between two steady states, bond economy (Moll, Huggett_transition.jl / .m)
# ---------------------------------------------------------------------------------------------
"""
    ExcessDemandUpdate(; ξ0=20.0, ξ_decay=0.05)

r(tₙ) ← r(tₙ) - ξₙ·dSₙ with dSₙ = S(tₙ₊₁) - S(tₙ) the change in aggregate bond holdings and
ξₙ = ξ0·exp(-ξ_decay·n) - exp(-ξ_decay·nt) (n = time index, exactly as in Moll's code).
"""
struct ExcessDemandUpdate <: AbstractPathUpdate
    ξ0::Float64
    ξ_decay::Float64
end

ExcessDemandUpdate(; ξ0=20.0, ξ_decay=0.05) = ExcessDemandUpdate(ξ0, ξ_decay)
