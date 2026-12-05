# Model registry. Each file parameters_<model>.jl registers one or more named specifications
# with `register_spec!`. Add a model: create parameters_<model>.jl and add one include line
# below (in parameters/parameters.jl). Nothing else changes.
#
# A specification = a `Simulation` (model + algorithms) + its dynamics experiment:
#   dynamics = a function returning a transition algorithm, or `nothing` with a stated reason
#   (`no_dynamics_reason`) when the model has no well-defined transition; dynamics plots are then
#   skipped and the reason is written to the log, configuration.txt and plots/README.md.

struct SpecEntry
    description::String
    build::Function
    dynamics::Union{Function,Nothing}
    no_dynamics_reason::String
    source_file::String
end

const SPEC_REGISTRY = Dict{String,SpecEntry}()

"""
    register_spec!(name; description, build, dynamics=nothing, no_dynamics_reason="")

Register a named specification. `build()` must return a `Simulation` whose `name` is `name`.
"""
function register_spec!(name::AbstractString; description, build, dynamics=nothing, no_dynamics_reason="")
    haskey(SPEC_REGISTRY, name) && error("specification '$name' is registered twice")
    dynamics === nothing && isempty(no_dynamics_reason) &&
        error("specification '$name': give a dynamics experiment or a no_dynamics_reason")
    file = something(Base.source_path(), "")
    SPEC_REGISTRY[name] = SpecEntry(description, build, dynamics, no_dynamics_reason, basename(file))
    return name
end

available_specs() = sort(collect(keys(SPEC_REGISTRY)))
spec_description(name) = _entry(name).description
spec_source_file(name) = _entry(name).source_file
no_dynamics_reason(name) = _entry(name).no_dynamics_reason
_entry(name) = haskey(SPEC_REGISTRY, name) ? SPEC_REGISTRY[name] :
    error("Unknown spec '$name'. Available: $(join(available_specs(), ", "))")

"""
    simulation_spec(name; overrides=Pair{String,String}[])

Named specification, optionally with dotted-path overrides (see `with_overrides`).
"""
function simulation_spec(name::AbstractString; overrides=Pair{String,String}[])
    sim = _entry(name).build()
    sim.name == name || error("spec '$name' builds a Simulation named '$(sim.name)'")
    isempty(overrides) ? sim : with_overrides(sim, overrides)
end

"""Dynamics experiment of a named specification (`nothing` if it has none)."""
transition_spec(name::AbstractString) = (d = _entry(name).dynamics; d === nothing ? nothing : d())

include("parameters_achdou22_open.jl")
include("parameters_achdou22_closed.jl")
include("parameters_aiyagari_poisson.jl")
include("parameters_aiyagari94.jl")
include("parameters_huggett_bond.jl")
include("parameters_huggett_open.jl")
include("parameters_rank.jl")
