# Licences for this replication package

Four different things live here and they cannot all carry the same licence, because not all of
them are the author's to license.

## The code: MIT

Everything under `code/` that was written for this paper is released under the MIT Licence, in
`code/LICENSE`. Use it, change it, redistribute it; keep the copyright notice. The one part of
`code/` not written for this paper is the vendored solver, treated separately below under the same
licence.

## The vendored solver: MIT

`code/vendor/DynamicDistributions/` is a copy of DynamicDistributions, a continuous-time
heterogeneous-agent solver written by the author for use across several papers rather than for this
one. It is the author's to license and carries the same MIT Licence, in
`code/vendor/DynamicDistributions/LICENSE`. Keeping its own licence file beside it is what MIT asks
for: the copyright notice travels with the copy. `vendor/DynamicDistributions/VENDORED.md` records
the version, the date the copy was taken and a digest of every file, so the copy can be checked
against the original.

## The generated output: CC BY 4.0

The derived series, tables and figures the scripts write, meaning everything under `code/out/`, are
released under the Creative Commons Attribution 4.0 International Licence
(https://creativecommons.org/licenses/by/4.0/). Reuse them with attribution to the author and to
this paper.

## The data: the terms of each source

The raw data this paper reads are not distributed here and are not the author's to license. `code/data/README.md`
names each source, where to obtain it, the files read, the citation and the terms. The panels built from these sources
are distributed, under `code/empirics/out/data/` (`panel.csv`, `panel_ext.csv`, `panel5_ext.csv`). They are not covered
by the licence of the generated output above: they hold series of the Global Macro Database, the Penn World Table and
World Population Prospects, and remain under the terms of those sources. In particular the Global Macro Database is
for research use only, is not to be republished elsewhere, and allows its data in a replication package when labelled
as coming from it.
