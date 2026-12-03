"""Weighted and unweighted dummy-column VIF; diagnostic flags only."""
import numpy as np
import pandas as pd


class VIFAnalyzer:
    def __init__(self, threshold=5.0):
        self.threshold = threshold

    def run(self, data):
        X = data.X.to_numpy(dtype=float)
        w = data.sample.survey_weight.to_numpy(dtype=float)
        rows = []
        for j, term in enumerate(data.X.columns):
            if term == 'Intercept':
                continue
            values = []
            for weights in [np.ones(len(w)), w / w.mean()]:
                y = X[:, j]
                Z = np.delete(X, j, axis=1)
                root = np.sqrt(weights)
                beta = np.linalg.lstsq(Z * root[:, None], y * root, rcond=None)[0]
                total = np.sum(weights * (y - np.average(y, weights=weights)) ** 2)
                residual = np.sum(weights * (y - Z @ beta) ** 2)
                values.append(total / residual if residual > 0 else np.inf)
            rows.append({'term': term, 'VIF': values[0], 'weighted_VIF': values[1],
                         'flag': max(values) > self.threshold})
        table = pd.DataFrame(rows)
        # Grouped GVIF is invariant to the dummy reference coding within a factor.
        predictors = data.X.columns[1:].tolist()
        centered = X[:, 1:] - np.average(X[:, 1:], axis=0, weights=w)
        covariance = np.linalg.inv(centered.T @ (w[:, None] * centered))
        scale = np.sqrt(np.diag(covariance))
        correlation = covariance / np.outer(scale, scale)
        logdet = np.linalg.slogdet(correlation)[1]
        grouped = []
        for variable, terms in data.groups.items():
            indices = [predictors.index(c) for c in terms]
            rest = [j for j in range(len(predictors)) if j not in indices]
            log_gvif = (np.linalg.slogdet(correlation[np.ix_(indices, indices)])[1]
                        + np.linalg.slogdet(correlation[np.ix_(rest, rest)])[1] - logdet)
            grouped.append({'factor': variable, 'df': len(indices), 'GVIF': np.exp(log_gvif),
                            'adjusted_GVIF': np.exp(log_gvif / (2*len(indices)))})
        self.grouped = pd.DataFrame(grouped)
        return table
