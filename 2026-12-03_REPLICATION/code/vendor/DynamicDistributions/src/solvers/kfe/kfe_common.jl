# Stationary Kolmogorov forward (Fokker–Planck) equation: Aᵀ m = 0, where m is the probability
# mass per state; the density is g = m / (ωa ωz), normalized so Σ g ωa ωz = 1.
# Variants: kfe_fixed_row.jl (Moll), kfe_time_stepping.jl.


"""Convert a mass vector to a normalized density matrix."""
function mass_to_density(S::StateSpace, m::AbstractVector)
    w = state_weights(S)
    m = m ./ sum(m)
    reshape(m ./ w, S.na, S.nz)
end
