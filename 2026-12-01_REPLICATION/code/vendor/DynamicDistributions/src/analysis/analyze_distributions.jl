# Distributions of model variables (wealth, income, labor income, consumption) on the grid.
# All use the probability mass m = g·ωa·ωz of each state; consumption uses the POLICY c(a,z).

"""Distribution of a variable as (values, masses) vectors."""
variable_distribution(S::StateSpace, X::AbstractMatrix, g::AbstractMatrix) = (vec(X), vec(state_mass(S, g)))
