# Small helpers: package root, versions, git commit, timestamps.

const PKG_ROOT = normpath(joinpath(@__DIR__, "..", ".."))

function package_versions()
    mf = joinpath(PKG_ROOT, "Manifest.toml")
    isfile(mf) || return Dict{String,String}()
    deps = get(TOML.parsefile(mf), "deps", Dict())
    Dict(String(k) => string(get(v[1], "version", "stdlib")) for (k, v) in deps)
end

function git_commit()
    try
        return readchomp(pipeline(`git -C $PKG_ROOT rev-parse HEAD`, stderr=devnull))
    catch
        return "not a git repository"
    end
end

timestamp() = Dates.format(now(), "yyyy-mm-dd-HH-MM-SS")
