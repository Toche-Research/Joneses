# src/policies/

The redistribution policies, one directory per scheme. `policies.jl` is the master file.
`policy_interface.jl` defines the abstract types and the methods a scheme must provide
(`budget`, `wealth_map`, `apply_once`, `revenue`, `describe`); `policy_transition.jl` runs a policy
as a transition, optionally together with a change of regime; `policy_registry.jl` lists the
available policies and builds the policy experiments.

The schemes are `labor_compression_linear/`, `labor_compression_loglinear/`,
`wealth_levy_one_time/`, `wealth_transfer_income_states/`, `wealth_tax_permanent/` and
`regime_change/`. They are described in `tex/main-appendix-policies.tex`.
