# code/src

The closed-form economy with exponential utility of relative consumption (Appendix A.5 and Table G.2 of the working paper). Julia standard library only; run from `code/`.

| Script | What it does |
|---|---|
| `joneses_model.jl` | the model: balanced growth paths of the closed and the open economy, the dynamic system and its Jacobian |
| `dynamics.jl` | the stable manifold and the transition after an unexpected permanent rise in growth |
| `make_results.jl` | the balanced growth path at five growth rates (`../out/tables/tbl_closed_bgp.tex`, quoted in Appendix A.5), Table G.2 of the working paper (`tbl_sensitivity.tex`), `../out/macros/closed_numbers.tex`, and two series in `../out/data/` |
| `numbers.jl` | prints the quantities at the baseline calibration quoted in Appendix A.5 |
| `checks.jl` | prints the Hamilton-Jacobi-Bellman residual of the closed form and the wealth below which consumption in the bad state turns negative |
