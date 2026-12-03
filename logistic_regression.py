"""Survey-weighted logistic models with stratified PSU Taylor covariance.

Uses a with-replacement ultimate-cluster approximation, without finite-population
corrections. Non-domain respondents contribute zero scores, retaining all PSUs.
"""
from dataclasses import dataclass
import warnings
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import t
import statsmodels.api as sm


@dataclass
class LogisticResult:
    coefficients: pd.DataFrame
    effects: pd.DataFrame
    covariance: pd.DataFrame
    fitted: object
    design_df: int


class SurveyWeightedLogisticRegression:
    @staticmethod
    def taylor_covariance(X, y, w, p, sample_ids, design):
        a = X.to_numpy(dtype=float)
        scores = pd.DataFrame(a * (w * (y - p))[:, None], index=sample_ids, columns=X.columns)
        full = design.set_index('source_row_index').join(scores).fillna({c: 0.0 for c in X.columns})
        totals = full.groupby(['stratum', 'cluster_id'], observed=True)[list(X.columns)].sum()
        meat = np.zeros((a.shape[1], a.shape[1]))
        for _, block in totals.groupby(level='stratum', observed=True):
            z = block.to_numpy()
            z = z - z.mean(axis=0)
            meat += len(z) / (len(z) - 1) * z.T @ z
        H = a.T @ ((w * p * (1 - p))[:, None] * a)
        inverse = np.linalg.inv(H)
        return inverse @ meat @ inverse, len(totals) - totals.index.get_level_values('stratum').nunique()

    def fit(self, data, columns):
        X = data.X[columns]
        a = X.to_numpy(dtype=float)
        y = data.sample.government_service_use.to_numpy(dtype=float)
        w = data.sample.survey_weight.to_numpy(dtype=float)
        w = w / w.mean()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            fit = sm.GLM(y, a, family=sm.families.Binomial(), freq_weights=w).fit(maxiter=100, tol=1e-10)
        if not fit.converged or any('separation' in str(z.message).lower() for z in caught):
            raise ValueError('Logistic fit failed or separation detected; inspect sparse categories')
        b = np.asarray(fit.params)
        p = expit(a @ b)
        cov, df = self.taylor_covariance(X, y, w, p, data.sample.source_row_index.to_numpy(), data.design)
        if not np.isfinite(cov).all() or (np.diag(cov) <= 0).any():
            raise ValueError('Invalid design-based covariance')
        se = np.sqrt(np.diag(cov))
        q = t.ppf(.975, df)
        coef = pd.DataFrame({'term': columns, 'coefficient': b, 'SE': se,
                             'odds_ratio': np.exp(b), 'lower': np.exp(b-q*se),
                             'upper': np.exp(b+q*se), 'p_value': 2*t.sf(np.abs(b/se), df)})
        effects = []
        # Weighted average discrete changes, including categorical contrasts.
        for var, terms in data.groups.items():
            present = [c for c in terms if c in columns]
            if not present:
                continue
            if var == 'age':
                j = columns.index('age')
                mean_slope = np.average(p*(1-p), weights=w)
                effect = b[j]*mean_slope
                gradient = b[j]*np.average((p*(1-p)*(1-2*p))[:,None]*a, axis=0, weights=w)
                gradient[j] += mean_slope
                error = np.sqrt(max(0, gradient @ cov @ gradient))
                effects.append({'term': 'age: Per additional year', 'reference': 'per year', 'AME': effect,
                                'SE': error, 'lower': effect-q*error, 'upper': effect+q*error})
                continue
            indices = [columns.index(c) for c in present]
            baseline = a.copy()
            baseline[:, indices] = 0
            p0 = expit(baseline @ b)
            for term, j in zip(present, indices):
                alternative = baseline.copy()
                alternative[:, j] = 1
                p1 = expit(alternative @ b)
                effect = np.average(p1-p0, weights=w)
                gradient = np.average(p1[:, None]*(1-p1[:, None])*alternative -
                                      p0[:, None]*(1-p0[:, None])*baseline, axis=0, weights=w)
                error = np.sqrt(max(0, gradient @ cov @ gradient))
                effects.append({'term': term, 'reference': data.references[var], 'AME': effect,
                                'SE': error, 'lower': effect-q*error, 'upper': effect+q*error})
        # Delta intervals condition on the observed covariate distribution.
        return LogisticResult(coef, pd.DataFrame(effects), pd.DataFrame(cov, index=columns, columns=columns), fit, df)

    def run(self, data):
        return {name: self.fit(data, cols) for name, cols in data.stages.items()}
