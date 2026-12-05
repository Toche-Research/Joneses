# src/policies/wealth_levy_one_time/

`OneTimeWealthLevy`, the one-time wealth levy: at the start of the experiment, unannounced, every
household pays a fraction of its wealth above a threshold, and the proceeds are returned as an equal
lump sum to every household, so aggregate wealth is unchanged. The threshold is given as a quantile
of the pre-policy wealth distribution, and debt is not levied.

With a zero threshold and no debt the levy is a mean-preserving compression of wealth; a full rate at
a high threshold takes everything above the threshold and shares it equally.
