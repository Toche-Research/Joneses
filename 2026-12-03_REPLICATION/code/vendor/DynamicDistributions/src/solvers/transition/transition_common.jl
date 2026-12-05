# Transition dynamics: common types (AbstractTransition, TransitionPath, path updates).
# Variants: transition_mit_shock.jl, transition_steady_state.jl, transition_initial_distribution.jl.


struct TransitionPath
    t::Vector{Float64}
    tfp::Vector{Float64}         # NaN where TFP is not defined (exchange or open economies)
    r::Vector{Float64}
    w::Vector{Float64}
    K::Vector{Float64}           # capital path used for prices (final guess)
    K_supply::Vector{Float64}    # asset supply implied by the distribution
    C::Vector{Float64}
    Y::Vector{Float64}
    gini_wealth::Vector{Float64}
    gini_consumption::Vector{Float64}
    gini_income::Vector{Float64}
    g::Vector{Matrix{Float64}}   # density at each t
    c::Vector{Matrix{Float64}}   # consumption policy c(a, z, t) at each t
    converged::Bool
    iterations::Int
    distance::Float64
    distance_history::Vector{Float64}
    policy::Any                  # PolicyResults of a PolicyTransition (policies/), otherwise nothing
end
TransitionPath(t, tfp, r, w, K, Ks, C, Y, gw, gc, gy, g, c, converged, iterations, distance, history) =
    TransitionPath(t, tfp, r, w, K, Ks, C, Y, gw, gc, gy, g, c, converged, iterations, distance, history, nothing)

"""Short name of a transition experiment, used in figure legends."""
transition_label(alg::AbstractTransition) = string(nameof(typeof(alg)))
