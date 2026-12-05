# Continuous-time Markov chains (two-state and general n-state).

"""
    MarkovChain(z, Λ)

Continuous-time Markov chain on the levels `z` with intensity matrix `Λ`
(Λ[i,j] = Poisson rate of jumping from state i to state j, i ≠ j; rows sum to 0).
"""
struct MarkovChain <: AbstractIncomeProcess
    z::Vector{Float64}
    Λ::Matrix{Float64}
end

"""
    TwoStateMarkov(; z1, z2, λ12, λ21)

Two-state chain: λ12 = rate of switching 1→2, λ21 = rate of switching 2→1 (per unit of time).
"""
TwoStateMarkov(; z1, z2, λ12, λ21) = MarkovChain([z1, z2], [-λ12 λ12; λ21 -λ21])

function discretize(p::MarkovChain)
    nz = length(p.z)
    validate_intensity_matrix(p.z, p.Λ)
    DiscretizedProcess(copy(p.z), sparse(p.Λ), ones(nz))
end
