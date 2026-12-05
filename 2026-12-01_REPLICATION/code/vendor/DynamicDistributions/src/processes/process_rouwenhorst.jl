# Rouwenhorst discretization of a discrete-time AR(1) for log z, converted to intensities.

"""
    Rouwenhorst(; n, ar1_persistence, ar1_sd, period=1.0, conversion=:linear, normalize=true)

n-state Markov chain for log z from Rouwenhorst's method applied to the discrete-time AR(1)
log zₜ = ar1_persistence·log zₜ₋₁ + ar1_sd·εₜ with periods of length `period` (years).
The transition matrix P is converted to continuous-time intensities by
- `conversion = :linear`: Λ = (P - I)/period (first order; always a proper generator), or
- `conversion = :log`:    Λ = log(P)/period (exact embedding; error if it has negative rates).
`normalize`: scale z so its stationary mean is 1.
(Grid and P as in references/moll_matlab/achdou/replication/rouwenhorst.m.)
"""
struct Rouwenhorst <: AbstractIncomeProcess
    n::Int
    ar1_persistence::Float64
    ar1_sd::Float64
    period::Float64
    conversion::Symbol
    normalize::Bool
end

Rouwenhorst(; n, ar1_persistence, ar1_sd, period=1.0, conversion=:linear, normalize=true) =
    Rouwenhorst(n, ar1_persistence, ar1_sd, period, conversion, normalize)

function rouwenhorst_matrix(n, ρ)
    p = (1 + ρ) / 2
    P = [p 1-p; 1-p p]
    for m in 3:n
        Z = zeros(m - 1)
        P = p .* [P Z; Z' 0] .+ (1 - p) .* [Z P; 0 Z'] .+ (1 - p) .* [Z' 0; P Z] .+ p .* [0 Z'; Z P]
        P ./= sum(P, dims=2)
    end
    return P
end

function discretize(p::Rouwenhorst)
    p.n >= 2 || error("Rouwenhorst: n must be ≥ 2")
    width = sqrt((p.n - 1) * p.ar1_sd^2 / (1 - p.ar1_persistence^2))
    logz = collect(range(-width, width, length=p.n))
    P = rouwenhorst_matrix(p.n, p.ar1_persistence)
    Λ = if p.conversion == :linear
        (P - I) ./ p.period
    elseif p.conversion == :log
        L = real(log(P)) ./ p.period
        offdiag = [L[i, j] for i in 1:p.n, j in 1:p.n if i != j]
        minimum(offdiag) >= -1e-12 || error("Rouwenhorst: log(P) has negative off-diagonal rates (min $(minimum(offdiag))); use conversion=:linear")
        L .-= Diagonal(vec(sum(L, dims=2)))     # exact zero row sums
        max.(L, 0) .+ Diagonal(diag(L)) .- Diagonal(max.(diag(L), 0))
    else
        error("Rouwenhorst: conversion must be :linear or :log")
    end
    z = exp.(logz)
    d = DiscretizedProcess(z, sparse(Λ), ones(p.n))
    if p.normalize
        z = z ./ mean_productivity(d)
        d = DiscretizedProcess(z, sparse(Λ), ones(p.n))
    end
    return d
end
