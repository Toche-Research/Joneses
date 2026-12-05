# Income processes, one file per process type (see processes_common.jl for the interface).
# Add a process: create process_<name>.jl and add one include line here.

include("processes_common.jl")
include("process_markov.jl")
include("process_rouwenhorst.jl")
include("process_ou.jl")
include("process_log_ou.jl")
include("process_growth.jl")
