# A Monte Carlo panel of individual households, simulated from the policy functions of a stationary
# equilibrium: wealth drifts at s(a, z) (linear interpolation in a), income switches with the intensities Λ.
# Ranks are computed against the stationary distribution (which does not change), so that a household's
# rank path shows where it stands in the population at each date.

"""
    simulate_panel(S, s, m; N=2000, T=50.0, dt=0.02, record=0.5, seed=1) -> NamedTuple

N households drawn from the stationary masses m (states of S), simulated for T years with Euler steps dt.
Returns times, wealth paths a[t, i], income-state paths j[t, i] (recorded every `record` years).
"""
function simulate_panel(S::StateSpace, s::AbstractMatrix, m::AbstractVector; N::Int=2000, T::Real=50.0, dt::Real=0.02,
                        record::Real=0.5, seed::Integer=1)
    rng = Random.MersenneTwister(seed)
    cm = cumsum(m ./ sum(m))
    a = zeros(N); j = zeros(Int, N)
    for i in 1:N
        k = min(searchsortedfirst(cm, rand(rng)), length(cm))
        a[i] = S.a[mod1(k, S.na)]; j[i] = (k - 1) ÷ S.na + 1
    end
    Λ = Matrix(S.Λ)
    every = max(1, round(Int, record / dt)); dt = record / every     # an integer number of steps per record
    nrec = round(Int, T / record) + 1
    A = zeros(nrec, N); J = zeros(Int, nrec, N); A[1, :] = a; J[1, :] = j
    nsteps = every * (nrec - 1); r = 1
    for step in 1:nsteps
        for i in 1:N
            a[i] = clamp(a[i] + interp_drift(S, s, a[i], j[i]) * dt, S.a[1], S.a[end])
            # income switch: leave state j at rate -Λ[j,j], to l with probability Λ[j,l]/(-Λ[j,j])
            out = -Λ[j[i], j[i]]
            if out > 0 && rand(rng) < 1 - exp(-out * dt)
                u = rand(rng) * out; acc = 0.0
                for l in 1:S.nz
                    l == j[i] && continue
                    acc += Λ[j[i], l]
                    if u <= acc; j[i] = l; break; end
                end
            end
        end
        if step % every == 0
            r += 1; A[r, :] = a; J[r, :] = j
        end
    end
    return (t=collect(0:nrec-1) .* record, a=A, j=J)
end

function interp_drift(S::StateSpace, s::AbstractMatrix, x::Real, j::Int)
    k = clamp(searchsortedlast(S.a, x), 1, S.na - 1)
    θ = (x - S.a[k]) / (S.a[k+1] - S.a[k])
    (1 - θ) * s[k, j] + θ * s[k+1, j]
end

"""
    rank_paths(x_paths, xs, m) -> ranks

Ranks of simulated values in the stationary distribution of the variable with state values xs and masses m
(mid-rank of the interpolated CDF).
"""
function rank_paths(X::AbstractMatrix, xs::AbstractVector, m::AbstractVector)
    o = sortperm(xs); v = xs[o]; w = m[o] ./ sum(m)
    Fhi = cumsum(w); Flo = Fhi .- w
    R = similar(X, Float64)
    for k in eachindex(X)
        x = X[k]
        i = searchsortedlast(v, x)
        if i == 0
            R[k] = 0.0
        elseif i == length(v)
            R[k] = (Flo[i] + Fhi[i]) / 2
        else
            # between nodes: interpolate the mid-ranks of the two neighbours
            θ = (x - v[i]) / (v[i+1] - v[i])
            R[k] = (1 - θ) * (Flo[i] + Fhi[i]) / 2 + θ * (Flo[i+1] + Fhi[i+1]) / 2
        end
    end
    return R
end

"""
    panel_mobility(R; median=0.5) -> NamedTuple

From rank paths R[t, i] (rows: dates every Δt): mean number of crossings of the median per household per year,
mean absolute rank change over the panel, share of households who cross the median at least twice, and the
pairwise overtaking rate (sign changes of R_i - R_k per pair per year, over N/2 disjoint random pairs).
"""
function panel_mobility(R::AbstractMatrix, t::AbstractVector; median::Real=0.5, seed::Integer=2)
    nt, N = size(R); years = t[end] - t[1]
    cross = [sum(sign.(R[2:end, i] .- median) .!= sign.(R[1:end-1, i] .- median)) for i in 1:N]
    rng = Random.MersenneTwister(seed); p = Random.randperm(rng, N)
    overt = Float64[]
    for k in 1:2:N-1
        d = R[:, p[k]] .- R[:, p[k+1]]
        push!(overt, sum(sign.(d[2:end]) .* sign.(d[1:end-1]) .< 0))
    end
    return (median_crossings_per_year=sum(cross) / N / years,
            share_crossing_twice=sum(cross .>= 2) / N,
            mean_abs_rank_change=sum(abs.(R[end, :] .- R[1, :])) / N,
            overtakings_per_pair_per_year=sum(overt) / length(overt) / years)
end
