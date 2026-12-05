# Mortality: a Blanchard–Yaari (perpetual-youth) death hazard as a household ingredient.
#
# Households die at a constant rate (the hazard) and are replaced by newborns, so that the population
# is stationary. For the household, death is a discount: the HJB equation discounts at ρ + hazard
# (`discount_rate`), and with fair annuities the return on wealth is r + hazard (`annuity_premium`),
# the premium paid by the insurer who inherits the estate. For the population, death and birth are
# flows: the Kolmogorov-forward equation has an outflow at rate hazard from every state and an inflow of
# newborns at the newborn state (`population_generator`). Without annuities the estates are not
# redistributed: the wealth of the dead leaves the economy (a Blanchard economy where estates are lost
# or taxed away), and the newborn wealth is a parameter, `a_newborn`.
#
# Interface of an `AbstractMortality`: hazard(M), annuity_premium(M), newborn_mass(S, M). Adding a
# variant (an age-dependent hazard needs an age state and is outside this interface; an explicit
# bequest rule only needs another `newborn_mass`): a struct, these methods, one include line here.

"""No mortality (infinitely lived households): every result is that of the base model."""
struct NoMortality <: AbstractMortality end

"""
    PerpetualYouth(; hazard, annuity=true, a_newborn=0.0)

Constant death hazard (per year). With `annuity = true` the household earns r + hazard on its wealth
(fair annuity, Blanchard 1985; Yaari 1965); with `annuity = false` it earns r and the estate is lost.
Newborns hold `a_newborn` (on the asset grid, between amin and amax; placed on the two neighbouring
nodes by linear interpolation) and draw their productivity from the stationary distribution of the
income process.
"""
struct PerpetualYouth <: AbstractMortality
    hazard::Float64
    annuity::Bool
    a_newborn::Float64
end
PerpetualYouth(; hazard, annuity=true, a_newborn=0.0) = PerpetualYouth(Float64(hazard), annuity, Float64(a_newborn))

"""Death rate per year (0 without mortality)."""
hazard(::NoMortality) = 0.0
hazard(M::PerpetualYouth) = M.hazard

"""Premium on the return to wealth paid by the annuity (hazard with fair annuities, 0 otherwise)."""
annuity_premium(::NoMortality) = 0.0
annuity_premium(M::PerpetualYouth) = M.annuity ? M.hazard : 0.0

"""
    newborn_mass(S, M) -> Vector (length na·nz, sums to one)

Distribution of newborns over the stacked states: the mass at `a_newborn` (split between the two
nodes around it) in each income state, in the proportions of the stationary distribution of z.
"""
function newborn_mass(S::StateSpace, M::PerpetualYouth)
    a = S.a; na, nz = S.na, S.nz
    a[1] <= M.a_newborn <= a[end] || throw(DomainError(M.a_newborn, "a_newborn must lie on the asset grid [$(a[1]), $(a[end])]"))
    i = clamp(searchsortedlast(a, M.a_newborn), 1, na - 1)
    θ = (M.a_newborn - a[i]) / (a[i+1] - a[i])
    pz = stationary_distribution(DiscretizedProcess(S.z, S.Λ, S.ωz)) .* S.ωz     # probability mass per z node
    ψ = zeros(na * nz)
    for j in 1:nz
        ψ[i + (j - 1) * na] += (1 - θ) * pz[j]
        ψ[i + 1 + (j - 1) * na] += θ * pz[j]
    end
    return ψ ./ sum(ψ)
end

"""
    population_generator(S, A, M) -> sparse generator

The generator of the population process for the Kolmogorov-forward equation: the household generator
`A` (drift and income switching, which excludes death: for the household death is a discount) plus
death at rate hazard from every state and rebirth at the newborn distribution ψ, hazard·(𝟙ψᵀ - I). Its
rows sum to zero and its off-diagonal entries are non-negative, like `A`, so every check and every KFE
algorithm applies unchanged: the stationary equation Aᵀm - hazard·m + hazard·ψ = 0 is its stationary KFE,
with Σm = 1 implied. Without mortality `A` itself is returned.
"""
population_generator(::StateSpace, A::SparseMatrixCSC, ::NoMortality) = A
function population_generator(S::StateSpace, A::SparseMatrixCSC, M::PerpetualYouth)
    M.hazard == 0 && return A
    N = size(A, 1); ψ = newborn_mass(S, M)
    cols = findall(>(0), ψ)
    rows = Int[]; cls = Int[]; vals = Float64[]
    sizehint!(rows, N * length(cols) + N); sizehint!(cls, N * length(cols) + N); sizehint!(vals, N * length(cols) + N)
    for j in cols, k in 1:N
        push!(rows, k); push!(cls, j); push!(vals, M.hazard * ψ[j])
    end
    for k in 1:N
        push!(rows, k); push!(cls, k); push!(vals, -M.hazard)
    end
    return A + sparse(rows, cls, vals, N, N)
end

describe(::NoMortality) = "no mortality"
describe(M::PerpetualYouth) = @sprintf("perpetual youth: death hazard %.4g per year, %s, newborn wealth %.4g",
                                       M.hazard, M.annuity ? "fair annuities (return r + hazard)" : "no annuities (estates lost)", M.a_newborn)
FIELD_DEFAULTS[:mortality] = NoMortality()
