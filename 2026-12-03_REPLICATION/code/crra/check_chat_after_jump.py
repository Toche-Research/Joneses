"""Check behind one sentence of the Online Appendix (Section "Transitions of the isoelastic economy": after news of a
permanent jump in the level of technology, detrended average consumption falls with the jump, which is why news raises
saving here while a permanent rise in the growth rate lowers it).
Path of detrended average consumption C/A after news of a one-point permanent jump in the level of technology
(the news of the local projections on model data), first order, time step 1/16, all six economies, with and without the
keeping-up term. log(C/A) = log(Y/A) + log(1 - s): its deviation is (x - log A) - ds/(1 - s0), with x the log GDP
deviation and ds the saving-rate deviation from crra_transition_linear.jl. Writes out/data/linear/chat_after_jump.csv."""
import numpy as np, pandas as pd, os, glob
HERE = os.path.dirname(os.path.abspath(__file__)); LIN = os.path.join(HERE, 'out', 'linear'); dt = 0.0625                  # the .bin intermediates
LND = os.path.join(HERE, 'out', 'data', 'linear')                       # produced data
S0 = pd.read_csv(os.path.join(HERE, 'out', 'data', 'crra_moll.csv')); rows = []
for f in sorted(glob.glob(os.path.join(LIN, 'F_*_dt0.0625_T100_*_x_*.bin'))):
    tag = os.path.basename(f); ga, th = map(float, tag.split('_')[1].split('-')); ku = tag.split('_')[4]
    nt, M = map(int, f.rsplit('_', 1)[1][:-4].split('x'))
    X = np.fromfile(f, dtype=np.float64).reshape((M, nt)).T; S = np.fromfile(f.replace('_x_', '_s_'), dtype=np.float64).reshape((M, nt)).T
    s0 = S0[(S0.gamma == ga) & (S0.theta == th) & ((S0.g - 0.02).abs() < 1e-9)].saving_rate.iloc[0]
    x, s = X[:, 0], S[:, 0]; logA = np.r_[0.0, np.ones(nt - 1)]                  # one-point jump on the first step
    c = (x - logA) - s / (1 - s0); t = np.arange(nt) * dt
    i = int(np.argmin(c)); rising_after = bool(np.all(np.diff(c[i:int(60 / dt)]) > -1e-9))
    rows.append(dict(gamma=ga, theta=th, keepingup=ku, chat_at_min=c[i], t_min=t[i], chat_5y=c[int(5 / dt)], chat_20y=c[int(20 / dt)],
                     rises_monotonically_after_min=rising_after))
if not rows:                                                            # the .bin intermediates are not distributed
    raise SystemExit(f'no F_*.bin files in {LIN}: run crra_transition_linear.jl first. '
                     'chat_after_jump.csv left as it was.')
os.makedirs(LND, exist_ok=True)
R = pd.DataFrame(rows); R.to_csv(os.path.join(LND, 'chat_after_jump.csv'), index=False); print(R.round(3).to_string())
