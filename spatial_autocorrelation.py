"""Global Moran I and univariate Local Moran I; no plotting or file exports.

Definitions (Moran, 1950; Anselin, 1995):
    d_i = x_i - mean(x), S0 = sum_i sum_j w_ij
    I = (n/S0) * sum_i sum_j(w_ij*d_i*d_j) / sum_i(d_i**2)
    m2 = sum_i(d_i**2)/n
    I_i = (d_i/m2) * sum_j(w_ij*d_j)

Here m2 uses n, not n-1. With z=d/sqrt(m2), I_i=z_i*(Wz)_i.
Thus sum_i(I_i)/S0 = I; for row-standardised weights I=mean(I_i).
PySAL's sample-variance local scaling differs by (n-1)/n; this changes
statistic magnitudes, not quadrants or permutation significance.

References:
Moran (1950), Notes on Continuous Stochastic Phenomena, Biometrika 37, 17-23.
Anselin (1995), Local Indicators of Spatial Association-LISA,
Geographical Analysis 27, 93-115.
https://geodacenter.github.io/workbook/6a_local_auto/lab6a.html
https://pysal.org/esda/stable/user-guide/local_spatial_autocorrelation.html

Tests use total randomisation globally and conditional randomisation locally.
Two-sided p = min(1, 2*min(p_lower,p_upper)), each tail using (count+1)/(B+1).
Maps use unadjusted two-sided p <= alpha for exploratory classification.
BH-adjusted q-values and classifications are retained separately for sensitivity
comparisons across counties within each indicator and graph.
Spatial permutations condition on county estimates, not their survey uncertainty.
"""
import numpy as np
import pandas as pd
from libpysal.weights import Queen, Rook


class MoranLISAAnalyzer:
    def __init__(self, boundaries, permutations=9999, seed=20261121, alpha=.05):
        self.boundaries = boundaries.sort_values('county').reset_index(drop=True).copy()
        self.counties = self.boundaries.county.tolist()
        self.permutations, self.seed, self.alpha = int(permutations), int(seed), float(alpha)
        if len(self.counties) < 3 or len(set(self.counties)) != len(self.counties):
            raise ValueError('Require at least three uniquely named polygons')
        if self.permutations < 99 or not 0 < self.alpha < 1:
            raise ValueError('Use at least 99 permutations and alpha between 0 and 1')
        self.binary_weights, self.weights = {}, {}
        for name, constructor in [('queen', Queen), ('rook', Rook)]:
            graph = constructor.from_dataframe(self.boundaries, ids=self.counties)
            matrix, order = graph.full()
            if list(order) != self.counties:
                raise ValueError('Weights and county order differ')
            self.binary_weights[name] = matrix
            totals = matrix.sum(axis=1, keepdims=True)
            self.weights[name] = np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals>0)
        self.global_results, self.local_results = pd.DataFrame(), pd.DataFrame()

    @staticmethod
    def statistics(values, weights):
        """Compute the documented global and local statistics directly."""
        x, w = np.asarray(values, dtype=float), np.asarray(weights, dtype=float)
        if x.ndim != 1 or w.shape != (len(x),len(x)):
            raise ValueError('Values and square weights must have matching dimensions')
        if (not np.isfinite(x).all() or not np.isfinite(w).all()
                or (w < 0).any() or not np.allclose(np.diag(w),0)):
            raise ValueError('Require finite values and nonnegative weights with zero diagonal')
        d = x-x.mean()
        ss, s0 = float(d@d), float(w.sum())
        if ss <= 0 or s0 <= 0:
            raise ValueError('Moran statistics require nonconstant values and positive weight sum')
        n = len(x)
        z = d/np.sqrt(ss/n)
        lag = w@z
        local_I = z*lag
        global_I = (n/s0)*float(d@w@d)/ss
        return global_I, local_I, z, lag

    @staticmethod
    def _pvalue(simulated, observed):
        # Inclusive ties protect discrete permutation distributions; tolerance
        # accounts only for floating-point reordering of the same sums.
        ties = np.isclose(simulated, observed, rtol=1e-12, atol=1e-12)
        lower = (np.count_nonzero((simulated < observed)|ties)+1)/(len(simulated)+1)
        upper = (np.count_nonzero((simulated > observed)|ties)+1)/(len(simulated)+1)
        return min(1., 2*min(lower,upper))

    @staticmethod
    def _bh(pvalues):
        p = np.asarray(pvalues, dtype=float)
        order = np.argsort(p)
        ranked = p[order]*len(p)/np.arange(1,len(p)+1)
        adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
        q = np.empty(len(p))
        q[order] = np.minimum(adjusted,1.)
        return q

    def _permutations(self, z, w, global_I, local_I, seed):
        rng = np.random.default_rng(seed)
        n, B = len(z), self.permutations
        global_sim = np.empty(B)
        denominator = float(z@z)
        factor = n/w.sum()
        for b in range(B):
            shuffled = rng.permutation(z)
            global_sim[b] = factor*(shuffled@w@shuffled)/denominator
        p_global = self._pvalue(global_sim, global_I)
        p_local = np.empty(n)
        for i in range(n):
            # Hold z_i fixed. Draw an ordered sample without replacement from
            # the other n-1 values, assigning it to the fixed neighbour slots.
            other = np.delete(z,i)
            nonzero = w[i] > 0
            k = int(nonzero.sum())
            random_order = np.argsort(rng.random((B,n-1)), axis=1)[:, :k]
            simulated = z[i]*(other[random_order]@w[i,nonzero])
            p_local[i] = self._pvalue(simulated,local_I[i])
        return p_global,p_local,self._bh(p_local)

    def run(self, estimates):
        required = {'source','indicator','county','weighted_percent','screen_pass'}
        if not required.issubset(estimates.columns):
            raise ValueError(f'Missing columns: {sorted(required-set(estimates.columns))}')
        global_rows, local_rows = [], []
        for index, ((source,indicator), group) in enumerate(estimates.groupby(['source','indicator'],sort=True)):
            if group.county.duplicated().any() or set(group.county) != set(self.counties):
                raise ValueError(f'{source}/{indicator}: county rows do not match boundaries')
            group = group.set_index('county').reindex(self.counties)
            x = group.weighted_percent.to_numpy(dtype=float)
            for graph, w in self.weights.items():
                status = ('skipped_sample_screen' if not group.screen_pass.fillna(False).all() else
                          'skipped_missing_values' if not np.isfinite(x).all() else
                          'skipped_islands' if np.any(w.sum(axis=1)==0) else
                          'skipped_constant' if np.ptp(x)==0 else 'tested')
                result = dict(source=source,indicator=indicator,weights=graph,status=status,
                    n=len(x),S0=float(w.sum()),expected_I=-1/(len(x)-1),
                    I=np.nan,p=np.nan,permutations=self.permutations,seed=self.seed+index)
                local = pd.DataFrame({'county':self.counties, 'local_I':np.nan,
                    'p':np.nan,'q':np.nan,'z':np.nan,'spatial_lag':np.nan,'cluster':'Not assessed',
                    'cluster_unadjusted':'Not assessed','cluster_bh':'Not assessed'})
                if status == 'tested':
                    I, li, z, lag = self.statistics(x,w)
                    p, lp, q = self._permutations(z,w,I,li,self.seed+index)
                    quadrant = np.select([(z>0)&(lag>0),(z<0)&(lag<0),(z>0)&(lag<0),(z<0)&(lag>0)],
                        ['High–High','Low–Low','High–Low','Low–High'],default='Not significant')
                    result.update(I=I,p=p)
                    local['local_I'],local['p'],local['q'] = li,lp,q
                    local['z'],local['spatial_lag'] = z,lag
                    local['cluster_unadjusted'] = np.where(lp<=self.alpha,quadrant,'Not significant')
                    local['cluster_bh'] = np.where(q<=self.alpha,quadrant,'Not significant')
                    local['cluster'] = local['cluster_unadjusted']
                global_rows.append(result)
                local_rows.append(local.assign(source=source,indicator=indicator,weights=graph))
        self.global_results = pd.DataFrame(global_rows)
        self.local_results = pd.concat(local_rows,ignore_index=True) if local_rows else pd.DataFrame()
        return {'global_moran':self.global_results.copy(), 'local_moran':self.local_results.copy(),
                'weights':{k:v.copy() for k,v in self.weights.items()}, 'county_order':self.counties.copy(),
                'settings':{'permutations':self.permutations,'seed':self.seed,'alpha':self.alpha,
                            'm2_denominator':'n','pvalue':'two-sided inclusive permutation tails',
                            'local_map_inference':'unadjusted',
                            'local_adjustment':'none for maps; BH retained within indicator and graph',
                            'global_adjustment':'none across indicators'}}
