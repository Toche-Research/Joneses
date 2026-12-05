# Utility u(c/C^θ) with CRRA γ, for the steady-state scripts of this folder. The package detrends with
# ρ + (growth_curvature - 1)g, so growth_curvature is θ + (1-θ)γ, the inverse of the long-run elasticity of
# intertemporal substitution.
#
# Scale. Utility is divided by a positive constant S, which changes no choice, no price and no distribution: the
# value function is divided by S and marginal utility by S. At high risk aversion the value function near the
# borrowing limit is of the order of c^(1-γ)/((γ-1)ρ) with c of the order of 0.05 (income at the borrowing limit, in
# the model's units), about 10^12 at γ = 10; double precision then rounds its changes by more than the solver's
# absolute tolerance (10^-6), and the value-function iteration cannot meet its stopping test even after it has
# converged. Dividing by S = 0.2^(1-γ)/((γ-1)ρ) brings the value function to a size at which rounding is far below
# the tolerance, at every interest rate the equilibrium search visits. (A scale based on c = 0.05 makes the value
# function so small in the economies with the highest interest rates that the linear system becomes singular.)
# S = 1 for γ <= 6, where the published results were computed and the test is met; S applies for γ > 6 only.
using DynamicDistributions
const DD = DynamicDistributions
struct RelativeCRRA <: DD.AbstractUtility; γ::Float64; θ::Float64; S::Float64; end
utility_scale(γ, ρ) = γ <= 6 ? 1.0 : 0.2^(1 - γ)/((γ - 1)*ρ)
RelativeCRRA(γ, θ) = RelativeCRRA(γ, θ, 1.0)
DD.u(U::RelativeCRRA, c) = (U.γ == 1 ? log(c) : c^(1 - U.γ)/(1 - U.γ))/U.S
DD.uprime(U::RelativeCRRA, c) = c^(-U.γ)/U.S
DD.uprime_inv(U::RelativeCRRA, x) = (U.S*x)^(-1/U.γ)
DD.growth_curvature(U::RelativeCRRA) = U.θ + (1 - U.θ)*U.γ
