"""Prepare the FinAccess 2024 conditional adult government-use model."""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class RegressionData:
    sample: pd.DataFrame
    design: pd.DataFrame
    X: pd.DataFrame
    groups: dict
    stages: dict
    flow: pd.Series
    references: dict


class FinAccessRegressionPreparer:
    # First category is the reference. Categories remain nominal.
    CATEGORIES = {
        'female': ([0, 1], ['Male', 'Female']),
        'education_category': ([1, 2, 3, 4, 5], ['None', 'Primary', 'Secondary', 'Tertiary', 'Other']),
        'wealth_quintile': ([1, 2, 3, 4, 5], ['Lowest', 'Second', 'Middle', 'Fourth', 'Highest']),
        'urban': ([0, 1], ['Rural', 'Urban']),
        'functional_disability': ([0, 1], ['No reported disability', 'Reported disability']),
        'phone_access_category': ([1, 2, 3, 4], ['Sole-use owner', 'Shared-use owner', 'Non-owner with access', 'No phone access']),
        'network_quality_category': ([1, 2, 3], ['Strong', 'Okay/fair/average', 'Weak']),
        'mobile_money_skill': ([1, 2, 3, 4], ['No idea', 'With difficulty', 'Can manage', 'With ease']),
        'sms_skill': ([1, 2, 3, 4], ['No idea', 'With difficulty', 'Can manage', 'With ease']),
        'ussd_skill': ([1, 2, 3, 4], ['No idea', 'With difficulty', 'Can manage', 'With ease']),
        'internet_phone': ([0, 1], ['No Internet-capable phone', 'Internet-capable phone']),
        'internet_frequency_category': ([1, 2, 3, 4, 6], ['Daily', 'Weekly', 'Monthly', 'Less often', 'Other']),
        'national_id': ([0, 1], ['No national ID', 'National ID']),
        'mobile_money_current_own_name': ([0, 1], ['No current own-name use', 'Current own-name use']),
        'online_transaction_skill': ([1, 2, 3, 4], ['No idea', 'With difficulty', 'Can manage', 'With ease']),
        'app_skill': ([1, 2, 3, 4], ['No idea', 'With difficulty', 'Can manage', 'With ease']),
    }
    CONTROLS = ['age', 'female', 'education_category', 'wealth_quintile', 'urban', 'functional_disability']
    ACCESS = ['phone_access_category', 'internet_phone', 'internet_frequency_category', 'network_quality_category']
    CAPABILITIES = ['national_id', 'mobile_money_current_own_name']
    SKILLS = ['online_transaction_skill', 'mobile_money_skill', 'sms_skill', 'ussd_skill', 'app_skill']

    def __init__(self, prepared):
        self.frame = prepared['finaccess_2024'].copy() if isinstance(prepared, dict) else prepared.copy()

    def run(self):
        f = self.frame
        required = ['source_row_index', 'age', 'county', 'cluster_id', 'survey_weight',
                    'government_service_use', 'outcome_eligible'] + list(self.CATEGORIES)
        missing = set(required) - set(f)
        if missing:
            raise ValueError(f'Missing regression fields: {sorted(missing)}')
        if f.source_row_index.isna().any() or f.source_row_index.duplicated().any():
            raise ValueError('Source row IDs must be unique and nonmissing')
        f['age'] = pd.to_numeric(f.age, errors='coerce')
        # Full original PSU roster is retained for domain variance estimation.
        if f[['county', 'urban', 'cluster_id']].isna().any().any():
            raise ValueError('Full-sample survey design fields must be complete')
        f['stratum'] = f.county.astype(str) + ':' + f.urban.astype(str)
        design = f[['source_row_index', 'stratum', 'cluster_id']].copy()
        if design.groupby('cluster_id').stratum.nunique().max() != 1:
            raise ValueError('A PSU maps to multiple strata; verify identifiers')
        roster = design[['stratum', 'cluster_id']].drop_duplicates()
        if roster.groupby('stratum').size().min() < 2:
            raise ValueError('Singleton strata require an explicit variance treatment')
        if roster.stratum.nunique() != 92:
            raise ValueError('Expected 92 FinAccess county/residence strata; verify coding')
        y = pd.to_numeric(f.government_service_use, errors='coerce')
        weight = pd.to_numeric(f.survey_weight, errors='coerce')
        # Recheck routing independently of the prepared eligibility flag.
        eligible = f.age.ge(18) & f.internet_frequency_category.isin([1, 2, 3, 4, 6])
        if not eligible.equals(f.outcome_eligible.fillna(False).astype(bool)):
            raise ValueError('Prepared eligibility disagrees with adult Internet-user routing')
        valid = np.isfinite(f.age) & eligible & y.isin([0, 1]) & np.isfinite(weight) & weight.gt(0)
        for var, (levels, _) in self.CATEGORIES.items():
            valid &= f[var].isin(levels)
        s = f.loc[valid].copy()
        if s.empty or s.government_service_use.nunique() != 2:
            raise ValueError('Regression requires both outcome classes')
        X = pd.DataFrame({'Intercept': np.ones(len(s))}, index=s.index)
        X['age'] = s.age.astype(float)
        groups, refs = {'age': ['age']}, {'age': 'per additional year'}
        for var, (levels, labels) in self.CATEGORIES.items():
            observed = [level for level in levels if s[var].eq(level).any()]
            if levels[0] not in observed or len(observed) < 2:
                raise ValueError(f'{var}: reference missing or predictor constant')
            refs[var] = labels[0]
            groups[var] = []
            for level, label in zip(levels[1:], labels[1:]):
                if level in observed:
                    col = f'{var}: {label}'
                    X[col] = s[var].eq(level).astype(float)
                    groups[var].append(col)
        if np.linalg.matrix_rank(X.to_numpy()) != X.shape[1]:
            raise ValueError('Model matrix is rank deficient; inspect redundant predictors')
        stages = {}
        for name, variables in [('M1', self.CONTROLS), ('M2', self.CONTROLS + self.ACCESS),
                                 ('M3', self.CONTROLS + self.ACCESS + self.CAPABILITIES),
                                 ('M4', self.CONTROLS + self.ACCESS + self.CAPABILITIES + self.SKILLS)]:
            stages[name] = ['Intercept'] + [col for var in variables for col in groups[var]]
        flow = pd.Series({'source_rows': len(f), 'eligible_adults': int(eligible.sum()),
                          'complete_cases': len(s), 'events': int(s.government_service_use.sum()),
                          'excluded_eligible': int(eligible.sum() - len(s)),
                          'PSUs': len(roster), 'strata': roster.stratum.nunique()})
        return RegressionData(s, design, X, groups, stages, flow, refs)
