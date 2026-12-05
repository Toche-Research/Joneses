# Ranks of the states of a stationary distribution.

"""
    state_ranks(x, m) -> R

Mid-rank of each state in the distribution of x with masses m: R = F(x⁻) + m(x)/2, where m(x) is the mass of
all states with the same value of x. Mid-ranks average to 1/2 whatever the atoms (households who tie share the
average rank).
"""
function state_ranks(x::AbstractVector, m::AbstractVector)
    o = sortperm(x); M = sum(m)
    R = similar(x, Float64)
    k = 1; below = 0.0
    while k <= length(o)
        j = k
        while j < length(o) && x[o[j+1]] == x[o[k]]; j += 1; end
        tie = sum(m[o[i]] for i in k:j) / M
        for i in k:j; R[o[i]] = below + tie / 2; end
        below += tie; k = j + 1
    end
    return R
end

"""
    quantile_weights(x, m, n) -> W (states × n)

Share of each state's mass that belongs to each of n equal quantile groups of x: a state occupies the interval
[F(x⁻), F(x)] of ranks, split between the groups it overlaps (so a group always has mass 1/n, even with atoms).
"""
function quantile_weights(x::AbstractVector, m::AbstractVector, n::Int)
    o = sortperm(x); M = sum(m)
    W = zeros(length(x), n)
    k = 1; below = 0.0
    while k <= length(o)
        j = k
        while j < length(o) && x[o[j+1]] == x[o[k]]; j += 1; end
        tie = sum(m[o[i]] for i in k:j) / M
        lo, hi = below, below + tie
        for q in 1:n
            ov = max(0.0, min(hi, q / n) - max(lo, (q - 1) / n))
            if ov > 0 && tie > 0
                for i in k:j; W[o[i], q] = ov / tie; end
            end
        end
        below = hi; k = j + 1
    end
    return W
end
