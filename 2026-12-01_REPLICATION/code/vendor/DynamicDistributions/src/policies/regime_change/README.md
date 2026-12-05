# src/policies/regime_change/

`RegimeChange`, an unannounced and permanent change of regime at the start of the experiment: the
economy's trend growth rate, its income process, or the weight on consumption rank becomes something
else from then on. `NoRegimeChange` is the absence of a change and `SameProcess` the placeholder for
an income process that does not change.

Households keep their detrended wealth and their income state, and the economy moves to the
stationary detrended equilibrium of the new regime. A regime change is run by `PolicyTransition`,
alone or together with a redistribution policy, and supplies the growth slowdown, growth
acceleration and labor-income dispersion experiments of the article.
