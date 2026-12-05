# code/data

The data the paper uses. The three raw sources are not shipped here; this folder says where to download them and
where to put them. The panels built from them are shipped, in `../empirics/out/data/` (`panel.csv`,
`panel_ext.csv`, `panel5_ext.csv`), so every table and figure of the paper is reproduced without downloading
anything: the raw sources are needed only by `empirics/build_panel.py` and `empirics/build_panel_ext.py`, to rebuild
the panels.

None of these data are the author's. Each belongs to the source named, under the terms stated; the notices in this
file are to be kept with any copy, and they apply to the built panels as well, which are derived from the three
sources.

| Folder | Source | Shipped | Used by |
|---|---|---|---|
| `Global-Macro-Database/` | Global Macro Database (Müller, Xu, Lehbib and Chen, 2025), with two of the sources it aggregates: World Development Indicators and the Jordà-Schularick-Taylor Macrohistory Database | no: download | `empirics/build_panel.py`, `empirics/build_panel_ext.py` |
| `pwt10/` | Penn World Table 10.01 (Feenstra, Inklaar and Timmer, 2015), as the R package `pwt10` | no: download | `empirics/build_panel.py`, `empirics/build_panel_ext.py` |
| `wpp2019/` | United Nations, World Population Prospects 2019, as the R package `wpp2019` | no: download | `empirics/build_panel_ext.py` |

`DATA_DESCRIPTION.md` describes the samples of the growth-saving regressions: period, countries, observations, mean
and standard deviation of the saving rate and of growth, by region and by country. It is written by
`empirics/data_description.py` from the built panels.

## Where each file goes

The three sources are repositories; cloning each into this folder puts every file where the scripts look for it.

```
cd code/data
git clone https://github.com/KMueller-Lab/Global-Macro-Database
git clone https://github.com/cran/pwt10
git clone https://github.com/cran/wpp2019
```

The files that the scripts read, about 31 MB in all:

```
Global-Macro-Database/data/final/data_final.dta
Global-Macro-Database/data/raw/aggregators/WB/WDI.dta
Global-Macro-Database/data/raw/aggregators/JST/JSTdatasetR6.dta
Global-Macro-Database/data/helpers/countrylist.dta
pwt10/data/pwt10.01.rda
wpp2019/data/popM.txt
wpp2019/data/popF.txt
```

The header of `empirics/build_panel.py` and of `empirics/build_panel_ext.py` lists every variable taken from each
file and how each variable of the panels is built from them.

## Global-Macro-Database/ (not shipped)

Release 2025-01. The panels use `data_final.dta` (national accounts, saving, the current account, interest rates,
money; the years after 2023, which are projections, are dropped), the country list, and two of the raw files the
database aggregates: the World Bank's World Development Indicators (`WDI.dta`) and the Jordà-Schularick-Taylor
Macrohistory Database, release 6 (`JSTdatasetR6.dta`).

Notice. The Global Macro Database is released under the GMD Research Use Terms (version 1.0), stated in the `LICENSE`
of its repository: free for research, not for commercial use; the data are not to be republished on another site or
under another name; they may be included in the replication package of a paper if clearly labelled as coming from
the GMD; anything built on them keeps the same terms. The built panels shipped in `../empirics/out/data/` hold
series that come from the GMD and are shipped on that basis. Citation: Müller, Karsten, Chenzi Xu, Mohamed Lehbib,
and Ziliang Chen (2025), "The Global Macro Database: A New International Macroeconomic Dataset", NBER Working Paper
33714, https://doi.org/10.3386/w33714. The World Development Indicators are the World Bank's
(https://databank.worldbank.org/source/world-development-indicators); the Macrohistory Database is that of Jordà,
Schularick and Taylor (https://www.macrohistory.net/database/). Each has its own terms, to be read at its source.

## pwt10/ (not shipped)

Penn World Table, version 10.01, in the file `data/pwt10.01.rda` of the R package `pwt10`, read by
`empirics/rdata_reader.py` (R is not needed).

Notice. The Penn World Table is made available by the Groningen Growth and Development Centre under a Creative
Commons Attribution 4.0 International licence. Citation: Feenstra, Robert C., Robert Inklaar, and Marcel P. Timmer
(2015), "The Next Generation of the Penn World Table", American Economic Review, 105(10), 3150–3182; data at
https://www.ggdc.net/pwt.

## wpp2019/ (not shipped)

Population by sex and five-year age group, 1950 to 2020 (`data/popM.txt`, `data/popF.txt`), from the R package
`wpp2019`, version 1.1-1, commit `a1693cc46274ad5905bd93327e988f91692fb4da` of its repository. The dependency ratios
of the extended panel are computed from them.

Notice. © United Nations. The data of World Population Prospects are made available under a Creative Commons
Attribution 3.0 IGO licence (https://creativecommons.org/licenses/by/3.0/igo/). Citation: United Nations, Department
of Economic and Social Affairs, Population Division (2019), World Population Prospects 2019.
