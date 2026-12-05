# Every iterative algorithm either converges or says so: error (strict) or warning.

function validate_convergence(name, converged::Bool, iterations, distance, tol, strict::Bool)
    converged && return nothing
    msg = "$name did not converge: $iterations iterations, distance $distance ≥ tol $tol"
    strict ? error(msg) : @warn msg
    return nothing
end
