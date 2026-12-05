<!-- Describes what belongs in this directory. -->

# code/empirics/out/data

Generated output from the empirical pipeline. **This directory is generated** and is reproducible by rerunning the
code; nothing in it should be edited by hand, and it is safe to delete and rebuild.

It is kept in the repository so that the evidence behind a claim can be inspected without rerunning
a long computation.

## Sources of the built panels

`panel.csv`, `panel_ext.csv` and `panel5_ext.csv` hold series that come from the Global Macro Database (Müller, Xu,
Lehbib and Chen, 2025), the Penn World Table 10.01 (Feenstra, Inklaar and Timmer, 2015) and the United Nations' World
Population Prospects 2019. They are shipped for replication, under the terms of those sources, which
`code/data/README.md` states. `data_description.json` holds the numbers of `code/data/DATA_DESCRIPTION.md`.
