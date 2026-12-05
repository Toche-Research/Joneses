# Round-trip conversion of specifications (Simulation, Model, algorithms, ...) to plain
# dictionaries, so every run's full specification can be written to TOML and read back
# exactly (reproducibility), and so any field can be overridden by a dotted path.

const _SCALAR = Union{Number,String,Bool}

to_dict(x::_SCALAR) = x

to_dict(x::Symbol) = ":" * String(x)

to_dict(x::AbstractVector) = [to_dict(v) for v in x]

to_dict(x::AbstractMatrix) = [collect(to_dict.(x[i, :])) for i in 1:size(x, 1)]

function to_dict(x)
    T = typeof(x)
    isstructtype(T) || error("to_dict: cannot serialize $(T)")
    d = Dict{String,Any}("type" => String(nameof(T)))
    for f in fieldnames(T)
        d[String(f)] = to_dict(getfield(x, f))
    end
    return d
end

_from(::Type{T}, v) where {T<:Number} = convert(T, v)

_from(::Type{String}, v) = String(v)

_from(::Type{Bool}, v) = Bool(v)

_from(::Type{Symbol}, v) = Symbol(lstrip(v, ':'))

_from(::Type{Vector{T}}, v) where {T} = T[_from(T, x) for x in v]

_from(::Type{Matrix{T}}, v) where {T} = T[_from(T, v[i][j]) for i in eachindex(v), j in eachindex(v[1])]

function _from(T::Type, v)
    if v isa AbstractString && startswith(v, ":")
        return Symbol(v[2:end])
    elseif v isa AbstractDict
        return from_dict(v)
    elseif T isa Union
        for S in Base.uniontypes(T)
            try
                return _from(S, v)
            catch
            end
        end
    end
    return v
end

"""Rebuild an object from `to_dict` output (types are looked up in DynamicDistributions)."""
function from_dict(d::AbstractDict)
    T = getfield(@__MODULE__, Symbol(d["type"]))
    T isa UnionAll && (T = T)   # parametric types: fields determine parameters
    names = fieldnames(T isa UnionAll ? Base.unwrap_unionall(T) : T)
    ftypes = fieldtypes(T isa UnionAll ? Base.unwrap_unionall(T) : T)
    args = [_from(ft isa TypeVar ? Any : ft, haskey(d, String(f)) ? d[String(f)] : _field_default(T, f))
            for (f, ft) in zip(names, ftypes)]
    return T(args...)
end

# Fields added after runs were saved: their value in older saved specifications.
const FIELD_DEFAULTS = Dict{Symbol,Any}(:growth => 0.0, :rank_weight => NaN, :rank_weight_rate => Inf)
# (:mortality => NoMortality() is added in mortality.jl, once the type exists)
_field_default(T, f) = haskey(FIELD_DEFAULTS, f) ? FIELD_DEFAULTS[f] :
    error("from_dict: no value for field '$f' of $(nameof(T isa UnionAll ? Base.unwrap_unionall(T) : T))")

"""Parse a command-line string into the type of an existing value."""
parse_like(old::Bool, s::AbstractString) = parse(Bool, s)

parse_like(old::Integer, s::AbstractString) = parse(Int, s)

parse_like(old::AbstractFloat, s::AbstractString) = parse(Float64, s)

parse_like(old::String, s::AbstractString) = startswith(old, ":") ? ":" * lstrip(s, ':') : String(s)

parse_like(old, s::AbstractString) = (v = tryparse(Float64, s); v === nothing ? String(s) : v)

"""
    with_overrides(x, overrides::Vector{Pair{String,String}})

Return a copy of `x` with fields replaced by dotted paths, e.g.
`"model.household.ρ" => "0.04"`, `"hjb.Δ" => "500"`, `"model.grid.na" => "200"`.
Values are parsed to the type of the field they replace. Unknown paths are an error.
"""
function with_overrides(x, overrides)
    d = to_dict(x)
    for (path, val) in overrides
        keys_ = split(path, '.')
        node = d
        for k in keys_[1:end-1]
            haskey(node, k) || error("Unknown parameter path '$path' (no field '$k')")
            node = node[k]
        end
        k = String(keys_[end])
        haskey(node, k) || error("Unknown parameter path '$path' (no field '$k'); available: $(join(sort(collect(keys(node))), ", "))")
        node[k] = val isa AbstractString ? parse_like(node[k], val) : val
    end
    return from_dict(d)
end
