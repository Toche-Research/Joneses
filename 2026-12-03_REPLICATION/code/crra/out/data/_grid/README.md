<!-- Describes what belongs in this directory. -->

# code/crra/out/data/_grid

Generated output from the CRRA block. **This directory is generated** and is reproducible by rerunning the
code; nothing in it should be edited by hand, and it is safe to delete and rebuild.

It is kept in the repository so that the evidence behind a claim can be inspected without rerunning
a long computation.

The fine-grid binaries this directory holds are intermediates of the transition solver. They are
large and are **not** distributed; without them the transition tables cannot be regenerated even by
someone who has the solver.
