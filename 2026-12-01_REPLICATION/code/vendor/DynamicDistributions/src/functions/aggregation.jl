# Aggregation over the distribution: masses, integrals, asset supply.

"""Probability mass of each (a,z) state."""
state_mass(S::StateSpace, g::AbstractMatrix) = g .* (S.ωa * S.ωz')

asset_supply(S::StateSpace, g) = integrate(S, repeat(S.a, 1, S.nz), g)
