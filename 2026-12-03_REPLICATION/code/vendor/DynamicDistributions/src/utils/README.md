# src/utils/

Utilities used throughout the package. `utils.jl` is the master file. `helpers.jl` holds the package
root, the package versions, the git commit and the timestamps. `descriptions.jl` is the
one-meaning-per-symbol table: every field name used in a specification type is described there, and
the same table is printed in a run's `configuration.txt` and in `docs/NOTATION.md`. The test suite
checks that no field is missing, so a symbol cannot silently acquire a second meaning.

`serialization.jl` converts specifications to and from plain dictionaries, which is what makes a
run's full specification writable to TOML and readable back exactly, and what lets any field be
overridden by a dotted path. `logging.jl` sends every message both to the console and to the run's
`simulation.log`, with a timestamp, through Julia's standard logging.
