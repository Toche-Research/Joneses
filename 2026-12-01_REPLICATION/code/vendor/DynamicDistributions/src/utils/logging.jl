# Simulation log: every message goes to the console and to simulation.log with a timestamp.
# Uses Julia's standard logging (@info, @warn, @error, @debug) throughout the package.

struct TeeLogger <: AbstractLogger
    io::IO
    level::LogLevel
end

Logging.min_enabled_level(l::TeeLogger) = l.level

Logging.shouldlog(l::TeeLogger, args...) = true

Logging.catch_exceptions(l::TeeLogger) = false

function Logging.handle_message(l::TeeLogger, level, message, _module, group, id, file, line; kwargs...)
    ts = Dates.format(now(), "yyyy-mm-dd HH:MM:SS.sss")
    lv = level >= Logging.Error ? "ERROR" : level >= Logging.Warn ? "WARN " : level >= Logging.Info ? "INFO " : "DEBUG"
    extra = isempty(kwargs) ? "" : "  " * join(["$k=$v" for (k, v) in kwargs], ", ")
    msg = "[$ts] [$lv] $message$extra"
    println(l.io, msg); flush(l.io)
    println(stdout, msg)
end

"""Run `f()` with all log messages also written to `logfile`."""
function with_logfile(f, logfile::AbstractString; level=Logging.Info)
    open(logfile, "a") do io
        with_logger(f, TeeLogger(io, level))
    end
end
