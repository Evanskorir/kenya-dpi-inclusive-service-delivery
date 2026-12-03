"""Complementary binary prediction with PSU-separated training and testing."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve
from sklearn.exceptions import ConvergenceWarning
from regression_preparation import FinAccessRegressionPreparer


class ComplementaryRandomForest:
    def __init__(self, output_directory, seed=20261121, n_jobs=2):
        self.output = Path(output_directory) / 'finaccess_2024' / 'random_forest'
        self.seed = seed
        self.n_jobs = n_jobs

    @staticmethod
    def encoder():
        spec = FinAccessRegressionPreparer.CATEGORIES
        # Source-defined levels; fitted transformations never inspect the test set.
        return ColumnTransformer([
            ('age', StandardScaler(), ['age']),
            ('categories', OneHotEncoder(categories=[spec[v][0] for v in spec],
                                        drop='first', handle_unknown='error', sparse_output=False), list(spec))
        ])

    def forest(self, depth, leaf):
        return Pipeline([('encode', self.encoder()), ('model', RandomForestClassifier(
            n_estimators=500, max_depth=depth, min_samples_leaf=leaf,
            max_features='sqrt', class_weight=None, random_state=self.seed, n_jobs=self.n_jobs))])

    def run(self, data):
        variables = ['age'] + list(FinAccessRegressionPreparer.CATEGORIES)
        X = data.sample[variables].reset_index(drop=True)
        y = data.sample.government_service_use.to_numpy(dtype=int)
        w = data.sample.survey_weight.to_numpy(dtype=float)
        groups = data.sample.cluster_id.to_numpy()
        train, test = next(GroupShuffleSplit(n_splits=1, test_size=.20, random_state=self.seed).split(X, y, groups))
        if set(groups[train]) & set(groups[test]):
            raise AssertionError('PSU leakage between training and testing')
        if any(len(np.unique(y[z])) != 2 for z in [train, test]):
            raise ValueError('Both outcome classes are required in each split')
        cv = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=self.seed).split(X.iloc[train], y[train], groups[train]))
        tuning = []
        print('\nRandom forest: four settings, three cluster-separated training folds, 500 trees')
        for depth in [6, 12]:
            for leaf in [5, 20]:
                losses, totals = [], []
                for a, b in cv:
                    fit_rows, val_rows = train[a], train[b]
                    if set(groups[fit_rows]) & set(groups[val_rows]):
                        raise AssertionError('PSU leakage within tuning folds')
                    if len(np.unique(y[fit_rows])) != 2:
                        raise ValueError('Training fold has only one outcome class')
                    model = self.forest(depth, leaf)
                    model.fit(X.iloc[fit_rows], y[fit_rows], model__sample_weight=w[fit_rows]/w[fit_rows].mean())
                    p = model.predict_proba(X.iloc[val_rows])[:, 1]
                    losses.append(brier_score_loss(y[val_rows], p, sample_weight=w[val_rows]))
                    totals.append(w[val_rows].sum())
                score = np.average(losses, weights=totals)
                tuning.append({'max_depth': depth, 'min_samples_leaf': leaf, 'CV_Brier': score})
                print(f'  depth={depth}, leaf={leaf}: weighted CV Brier={score:.4f}')
        tuning = pd.DataFrame(tuning)
        best = tuning.loc[tuning.CV_Brier.idxmin()]
        forest = self.forest(int(best.max_depth), int(best.min_samples_leaf))
        forest.fit(X.iloc[train], y[train], model__sample_weight=w[train]/w[train].mean())
        logistic = Pipeline([('encode', self.encoder()), ('model', LogisticRegression(
            penalty=None, solver='lbfgs', max_iter=4000, tol=1e-8))])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            logistic.fit(X.iloc[train], y[train], model__sample_weight=w[train]/w[train].mean())
        if any(issubclass(z.category, ConvergenceWarning) for z in caught):
            raise ValueError('Training-only logistic comparator did not converge')
        probabilities = {'Random forest': forest.predict_proba(X.iloc[test])[:, 1],
                         'Logistic regression': logistic.predict_proba(X.iloc[test])[:, 1],
                         'Prevalence benchmark': np.full(len(test), np.average(y[train], weights=w[train]))}
        metrics = pd.DataFrame([{'model': name, 'weighted_ROC_AUC': roc_auc_score(y[test], p, sample_weight=w[test]),
                                 'weighted_Brier': brier_score_loss(y[test], p, sample_weight=w[test])}
                                for name, p in probabilities.items()])
        # Shuffle original factors, keeping all encoded columns of a factor together.
        importance = permutation_importance(forest, X.iloc[test], y[test], scoring='neg_brier_score',
            sample_weight=w[test], n_repeats=10, random_state=self.seed, n_jobs=1)
        importance = pd.DataFrame({'variable': variables, 'Brier_increase': importance.importances_mean,
                                   'permutation_SD': importance.importances_std}).sort_values('Brier_increase')
        self.plot(metrics, importance, probabilities, y[test], w[test])
        print('\nHeld-out predictive comparison (same respondents and predictors)')
        print(metrics.to_string(index=False))
        print(f'Training: {len(train):,} respondents; testing: {len(test):,} respondents; no shared PSUs')
        print('Permutation importance is predictive, not causal; correlated factors may share importance.')
        return {'forest': forest, 'logistic_comparator': logistic, 'metrics': metrics,
                'importance': importance, 'tuning': tuning, 'train_rows': train, 'test_rows': test,
                'source_row_ids': data.sample.source_row_index.to_numpy(), 'predictors': variables,
                'probabilities': probabilities, 'seed': self.seed}

    def plot(self, metrics, importance, probabilities, y, w):
        self.output.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(7, 6))
        for (name, p), color in zip(probabilities.items(), ['#ba4a15', '#28738b', '#888888']):
            if name == 'Prevalence benchmark':
                continue
            fpr, tpr, _ = roc_curve(y, p, sample_weight=w)
            auc = roc_auc_score(y, p, sample_weight=w)
            ax.plot(fpr, tpr, color=color, label=f'{name} (AUC {auc:.3f})', linewidth=2)
        ax.plot([0, 1], [0, 1], '--', color='.6', linewidth=1)
        ax.set(xlabel='False-positive rate', ylabel='True-positive rate', xlim=(0, 1), ylim=(0, 1))
        ax.legend(frameon=False, loc='lower right')
        ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout(); fig.savefig(self.output/'held_out_roc.pdf'); plt.close(fig)
        fig, ax = plt.subplots(figsize=(9, 7))
        names = {'age': 'Age', 'female': 'Sex', 'education_category': 'Education',
                 'wealth_quintile': 'Wealth quintile', 'urban': 'Residence',
                 'functional_disability': 'Functional disability', 'phone_access_category': 'Phone ownership/access',
                 'network_quality_category': 'Perceived network quality', 'internet_phone': 'Internet-capable phone',
                 'internet_frequency_category': 'Internet-use frequency', 'national_id': 'National ID',
                 'mobile_money_current_own_name': 'Current own-name mobile-money use',
                 'online_transaction_skill': 'Online-transaction skills', 'mobile_money_skill': 'Mobile-money skills',
                 'sms_skill': 'SMS skills', 'ussd_skill': 'USSD skills', 'app_skill': 'App skills'}
        labels = importance.variable.map(names)
        ax.barh(labels, importance.Brier_increase, xerr=importance.permutation_SD,
                color='#ba4a15', alpha=.9, capsize=2)
        ax.axvline(0, color='.5', linewidth=.8)
        ax.set_xlabel('Increase in held-out weighted Brier score after permutation')
        ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout(); fig.savefig(self.output/'permutation_importance.pdf'); plt.close(fig)
        display = metrics.copy()
        for col in ['weighted_ROC_AUC', 'weighted_Brier']:
            display[col] = display[col].map(lambda z: f'{z:.4f}')
        fig, ax = plt.subplots(figsize=(8, 2.5)); ax.axis('off')
        table = ax.table(cellText=display.values, colLabels=['Model', 'Weighted ROC-AUC', 'Weighted Brier'],
                         colWidths=[.4, .3, .3], cellLoc='left', loc='center')
        table.auto_set_font_size(False); table.set_fontsize(10); table.scale(1, 1.7)
        fig.savefig(self.output/'predictive_comparison.pdf', bbox_inches='tight'); plt.close(fig)
