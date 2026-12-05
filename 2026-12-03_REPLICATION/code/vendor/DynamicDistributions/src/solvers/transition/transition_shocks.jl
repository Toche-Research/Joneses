# Aggregate shocks driving a transition.


"""
    TFPShock(; tfp_jump, persistence)

TFP(0) = (1 + tfp_jump)·TFP_ss, then dTFP/dt = persistence·(TFP_ss - TFP) (Euler steps of size dt,
as in Moll's code: corr = 0.8 per year ↔ persistence = 1 - corr = 0.2).
"""
struct TFPShock <: AbstractShock
    tfp_jump::Float64
    persistence::Float64
end

TFPShock(; tfp_jump=-0.03, persistence=0.2) = TFPShock(tfp_jump, persistence)

function tfp_path(s::TFPShock, tfp_ss, nt, dt)
    A = zeros(nt); A[1] = (1 + s.tfp_jump) * tfp_ss
    for n in 1:nt-1; A[n+1] = A[n] + dt * s.persistence * (tfp_ss - A[n]); end
    return A
end
