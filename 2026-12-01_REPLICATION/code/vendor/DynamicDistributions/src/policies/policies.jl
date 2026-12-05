# Redistribution policies, one directory per scheme (interface: policy_interface.jl).
# Add a scheme: create its directory with one file defining its type and the interface methods, and
# add the include line here. Tex description: tex/main-appendix-policies.tex.

include("policy_interface.jl")
include("labor_compression_linear/labor_compression_linear.jl")
include("labor_compression_loglinear/labor_compression_loglinear.jl")
include("wealth_levy_one_time/wealth_levy_one_time.jl")
include("wealth_transfer_income_states/wealth_transfer_income_states.jl")
include("wealth_tax_permanent/wealth_tax_permanent.jl")
include("regime_change/regime_change.jl")
include("policy_transition.jl")
include("policy_registry.jl")
