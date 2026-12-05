"""Every empirical number quoted in the prose of the paper and of the working paper, as a macro.

Run:  python3 text_numbers.py      (after analysis.py, stage_timing.py and robustness.py)

Reads out/data/results.json, results_stage.json, robustness.json and country_breaks.csv and writes
../out/macros/text_numbers.tex, which both .tex files input. Nothing is estimated here: each macro is one
value from a file another script wrote, formatted at the precision the prose prints. A number quoted in the
prose that is not in this file is a number typed by hand.

Rounding. Coefficients and standard errors are rounded to the nearest, half up, on the decimal value, so that
0.735 prints as 0.74 whatever its binary representation. The two ends of an Anderson-Rubin set are rounded
outward, the lower end down and the upper end up, from the end located by bisection between two points of the grid
of step 0.005: a confidence set rounded inward would claim coverage it does not have.
"""
import json
import os
from decimal import Decimal, ROUND_HALF_UP, ROUND_FLOOR, ROUND_CEILING

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DAT = os.path.join(HERE, 'out', 'data')
MAC = os.path.join(HERE, '..', 'out', 'macros')
SRC = {n: json.load(open(os.path.join(DAT, n + '.json'))) for n in ('results', 'results_stage', 'robustness')}
BRK = pd.read_csv(os.path.join(DAT, 'country_breaks.csv'))
SIG = BRK[BRK.p < 0.05]


def J(path):
    """SRC value at 'file/key/key[i]'. A slash inside parentheses belongs to the key."""
    parts, depth, cur = [], 0, ''
    for ch in path:
        depth += (ch == '(') - (ch == ')')
        if ch == '/' and depth == 0:
            parts.append(cur); cur = ''
        else:
            cur += ch
    parts.append(cur)
    o = SRC[parts[0]]
    for p in parts[1:]:
        i = None
        if p.endswith(']'):
            p, i = p[:-1].rsplit('[', 1)
        o = o[p]
        if i is not None:
            o = o[int(i)]
    return o


def rnd(x, d, mode=ROUND_HALF_UP):
    """x at d decimals. The tables print coefficients, standard errors and p-values at three decimals; a number the
    prose gives at fewer decimals is the table's entry rounded, so that a reader who rounds the table's 0.155 gets the
    prose's 0.16 and not the 0.15 of the unrounded 0.1546. Directed roundings (the Anderson-Rubin ends) are
    applied to the unrounded value, as before."""
    q = Decimal(1).scaleb(-d)
    v = Decimal(repr(float(x)))
    if d < 3 and mode == ROUND_HALF_UP:
        v = v.quantize(Decimal('0.001'), rounding=ROUND_HALF_UP)
    s = str(v.quantize(q, rounding=mode))
    return s if float(s) != 0 else s.lstrip('-')            # never "-0.00"


def thousands(n):
    return '{:,}'.format(int(n)).replace(',', '{,}')


OX = 'robustness/decomp/All'
CR = 'results_stage/crossers/pre/specs/'
ST = 'robustness/steepening/rows/'
NUM = [
    # ---- the average relation
    ('enPooledNat', 'results/pooled_s_nat/b', 2), ('enPooledNatCountries', 'results/pooled_s_nat/countries', 0),
    ('enPooledNatThree', 'results/pooled_s_nat/b', 3),
    ('enPooledDom', 'results/pooled_s_dom/b', 2), ('enPooledPwt', 'results/pooled_s_pwt/b', 2),
    ('enMeanGroup', 'results/mg/mean', 2), ('enCCE', 'results/cce/mean', 2),
    ('enExOilFin', 'robustness/ex_oilfin/b', 2),
    # ---- timing: the local projections
    ('enLPsZero', 'results/lp_s/beta[0]', 2), ('enLPsOne', 'results/lp_s/beta[1]', 2),
    ('enLPgZero', 'results/lp_g/beta[0]', 2), ('enLPgOne', 'results/lp_g/beta[1]', 2),
    ('enLPtruncSmin', 'results/lp_trunc/s/ratio_min', 2), ('enLPtruncSmax', 'results/lp_trunc/s/ratio_max', 2),
    ('enLPtruncGmin', 'results/lp_trunc/g/ratio_min', 2), ('enLPtruncGmax', 'results/lp_trunc/g/ratio_max', 2),
    # ---- the open economy
    ('enDecNat', OX + '/nat[0]', 2), ('enDecNatThree', OX + '/nat[0]', 3), ('enDecInv', OX + '/inv[0]', 2),
    ('enDecCA', OX + '/ca[0]', 2), ('enDecBal', OX + '/bal[0]', 2), ('enDecNatFiscal', OX + '/nat_b[0]', 2),
    # ---- instrumental variables
    ('enIVfive', 'robustness/iv/tfp5_ex/b', 2), ('enIVfiveSE', 'robustness/iv/tfp5_ex/se', 2),
    ('enIVfiveF', 'robustness/iv/tfp5_ex/F', 0), ('enIVfiveOLS', 'robustness/iv/tfp5_ex/ols', 2),
    ('enIVten', 'robustness/iv/tfp10_ex/b', 2), ('enIVtenSE', 'robustness/iv/tfp10_ex/se', 2),
    ('enIVtenOLS', 'robustness/iv/tfp10_ex/ols', 2),
    ('enIVfiveAll', 'robustness/iv/tfp5_all/b', 2), ('enIVtenAll', 'robustness/iv/tfp10_all/b', 2),
    ('enIVbias', 'robustness/bias_pooled_ex/bias', 2), ('enIVcorrected', 'robustness/bias_pooled_ex/iv_corrected', 2),
    # the size of the correction, as the prose states it (the bias-corrected column of Table E.5 of the working paper prints the corrected
    # estimate, not the bias)
    ('enIVbiasAbs', 'robustness/bias_pooled_ex/bias', 'abs2'),
    ('enIVhigh', 'robustness/iv_stage/High income/b', 2), ('enIVhighOLS', 'robustness/iv_stage/High income/ols', 2),
    ('enIVintHigh', 'robustness/iv_interacted/b[2]', 2), ('enIVintHighSE', 'robustness/iv_interacted/se[2]', 2),
    ('enIVintHighOLS', 'robustness/iv_interacted/ols[2]', 2),
    # ---- saving and the interest rate
    ('enPhi', 'results/phi_r_lt/b_phi', 2), ('enPhiG', 'results/phi_r_lt/b_g', 2), ('enPhiR', 'results/phi_r_lt/b_r', 2),
    # ---- stages of development
    ('enStageLow', 'results_stage/stage/pre|low/b', 2), ('enStageMiddle', 'results_stage/stage/pre|middle/b', 2),
    ('enStageHigh', 'results_stage/stage/pre|high/b', 2),
    ('enStageIntHigh', 'results_stage/stage/pre|interacted/b[2]', 2),
    ('enStageIntHighP', 'results_stage/stage/pre|interacted/wild_p_high', 3),
    ('enStageBothFE', 'results_stage/fe/Country$\\times$stage + period$\\times$stage|all/b[2]', 2),
    ('enStageNever', 'results_stage/changers/never', 0), ('enStageChangers', 'results_stage/changers/changers', 0),
    ('enThrP', 'results_stage/threshold/pre/p1', 3), ('enThrBelow', 'results_stage/threshold/pre/b[0]', 2),
    ('enThrAbove', 'results_stage/threshold/pre/b[1]', 2),
    ('enThrSecondP', 'results_stage/threshold/pre/p2', 2), ('enThrAvgSecondP', 'results_stage/threshold/avg/p2', 3),
    ('enThrN', 'results_stage/threshold/pre/n', 'k'), ('enThrAvgN', 'results_stage/threshold/avg/n', 'k'),
    ('enCrossCountries', 'results_stage/crossers/in_regression', 0), ('enCrossAll', 'results_stage/crossers/n_crossers', 0),
    ('enCrossBothSides', 'results_stage/crossers/pre/both_sides', 0), ('enCrossN', 'results_stage/crossers/pre/n', 0),
    ('enCrossShift', CR + 'Level shift: + after dummy (main)/diff', 2),
    ('enCrossShiftP', CR + 'Level shift: + after dummy (main)/wild_p', 3),
    ('enCrossSeparate', CR + 'Country$\\times$after + period$\\times$after (separate before/after)/diff', 2),
    ('enCrossSeparateP', CR + 'Country$\\times$after + period$\\times$after (separate before/after)/wild_p', 2),
    ('enCrossNoShift', CR + 'No level shift (country + period)/diff', 2),
    ('enCrossNoShiftP', CR + 'No level shift (country + period)/wild_p', 2),
    # ---- history: twenty advanced economies
    ('enEraPreWar', 'results/era_1870/b', 2), ('enEraSeventyFour', 'results/era_1974/b', 2),
    ('enEraSinceCrisis', 'results/era_2008/b', 2),
    ('enSteep', ST + 'Baseline: twenty countries, 1950--2019/post', 2),
    ('enSteepSE', ST + 'Baseline: twenty countries, 1950--2019/se', 2),
    ('enSteepP', ST + 'Baseline: twenty countries, 1950--2019/wild_p', 2),
    ('enSteepFiftyFive', ST + 'Five-year periods from 1955/post', 2), ('enSteepFiftyFiveP', ST + 'Five-year periods from 1955/wild_p', 2),
    ('enSteepSixty', ST + 'Five-year periods from 1960/post', 2), ('enSteepSixtyP', ST + 'Five-year periods from 1960/wild_p', 2),
    ('enSteepNoPeriphery', ST + 'Without IRL, ESP, PRT, ITA/post', 2), ('enSteepNoPeripheryP', ST + 'Without IRL, ESP, PRT, ITA/wild_p', 2),
    ('enSteepCredit', 'robustness/jst/(1)/coef/g_post[0]', 2), ('enSteepCreditP', 'robustness/jst/(1)/wild_p/g_post', 2),
    # ---- breaks
    ('enBreakSig', 'results/breaks/significant', 0), ('enBreakCountries', 'results/breaks/countries', 0),
    # ---- finance and demographics
    ('enGradHigh', 'robustness/gradient/(2)/coef/g_high[0]', 2), ('enGradHighP', 'robustness/gradient/(2)/wild_p/g_high', 2),
    ('enGradHighMoney', 'robustness/gradient/(6)/coef/g_high[0]', 2), ('enGradHighMoneyP', 'robustness/gradient/(6)/wild_p/g_high', 2),
    ('enGradMoney', 'robustness/gradient/(6)/coef/g_fin[0]', 2), ('enGradMoneyP', 'robustness/gradient/(6)/wild_p/g_fin', 2),
    ('enMoneyHigh', 'robustness/money_high_fill/bm_fill_lag|high/b', 2), ('enMoneyHighSE', 'robustness/money_high_fill/bm_fill_lag|high/se', 2),
    ('enMoneyHighP', 'robustness/money_high_fill/bm_fill_lag|high/wild_p', 2),
    ('enMoneyEuro', 'robustness/money_high_fill/bm_fill_lag|euro_only/b', 2), ('enMoneyEuroSE', 'robustness/money_high_fill/bm_fill_lag|euro_only/se', 2),
    ('enGradDep', 'robustness/euro_fill/excl_with_dep/g_high[0]', 2), ('enGradDepSE', 'robustness/euro_fill/excl_with_dep/g_high[1]', 2),
    ('enGradDepCountries', 'robustness/euro_fill/excl_with_dep/countries', 0),
    # ---- possible bad controls: the terms of trade (slope with the control, and without it on the same rows) and
    # the columns of the gradient table with money over GDP of the same period and of the previous period
    ('enCtrlTot', 'robustness/ctrl_tot/b', 2), ('enCtrlTotSame', 'robustness/ctrl_tot/same', 2),
    ('enGradHighMoneyAvg', 'robustness/gradient/(3)/coef/g_high[0]', 2), ('enGradHighMoneyLag', 'robustness/gradient/(4)/coef/g_high[0]', 2),
    # ---- ten-year averages, all countries, ordinary least squares on the rows of the instrumented regression (Table 2)
    ('enIVtenAllOLS', 'robustness/iv/tfp10_all/ols', 2),
    # ---- growth in the previous five-year period only (predetermined), Table E.3 of the working paper
    ('enLagOnly', 'robustness/lag_only/b', 2), ('enLagOnlySE', 'robustness/lag_only/se', 2),
    # ---- the last period of Table B.2 of the working paper without the cell 2018-2022, which contains 2020-2021
    ('enEraToNineteenTwo', 'results/era_2008_2019/b', 2),
]

out = ['%% generated by empirics/text_numbers.py; do not edit']
VAL = {}


def mac(name, s):
    assert name not in VAL, name
    VAL[name] = s
    out.append('\\newcommand{\\%s}{%s}' % (name, s))


for name, path, d in NUM:
    v = J(path)
    mac(name, thousands(v) if d == 'k' else rnd(abs(v), 2) if d == 'abs2' else rnd(v, d))

# derived from more than one stored value
# the prose says that no 95 per cent band changes side of zero under the longer truncation, and that growth is
# not higher at any horizon beyond the first year after a rise in saving
assert J('results/lp_trunc/s/flips') == [] and J('results/lp_trunc/g/flips') == []
_g = SRC['results']['lp_g']
assert all(b / s < 1.96 for b, s in zip(_g['beta'][2:], _g['se'][2:]))      # no significantly higher growth
assert _g['beta'][10] / _g['se'][10] < -1.96                                 # and lower growth ten years later
mac('enLPgTenAbs', rnd(abs(_g['beta'][10]), 2))
late = SRC['results']['lp_s']['beta'][6:11]                       # six to ten years after the shock
mac('enLPsLateMin', rnd(min(late), 2)); mac('enLPsLateMax', rnd(max(late), 2))
ar = SRC['robustness']['iv']['tfp5_ex']['ar']
assert ar[2] and ar[3], 'the Anderson-Rubin set is quoted as an interval'
# the two ends, located by bisection (econ_ext.iv_fe, 'ar_exact'), rounded outward, as in Table 2
are = SRC['robustness']['iv']['tfp5_ex']['ar_exact']
mac('enIVfiveARlo', rnd(are[0], 2, ROUND_FLOOR)); mac('enIVfiveARhi', rnd(are[1], 2, ROUND_CEILING))
mac('enThrAt', rnd(100 * J('results_stage/threshold/pre/c1'), 0))
mac('enThrAvgAt', rnd(100 * J('results_stage/threshold/avg/c1'), 0))
up = int((SIG.slope_after > SIG.slope_before).sum()); down = int((SIG.slope_after < SIG.slope_before).sum())
assert up + down == J('results/breaks/significant') == len(SIG)
mac('enBreakUp', '%d' % up); mac('enBreakDown', '%d' % down)
mac('enBreakSeventiesNineties', '%d' % int(((SIG.break_year >= 1971) & (SIG.break_year <= 2000)).sum()))

os.makedirs(MAC, exist_ok=True)
open(os.path.join(MAC, 'text_numbers.tex'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
print('%d macros' % len(VAL))
