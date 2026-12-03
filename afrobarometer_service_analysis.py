"""Conditional public-service difficulties, Afrobarometer Kenya Round 10.

Each service retains its own contact domain and valid-response denominator.
These measures do not identify digital channels or unmet need among non-seekers.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class AfrobarometerServicePreparer:
    SERVICES = {
        'health': ('Q40', 'Public medical care'),
        'identity_document': ('Q44', 'Identity documents/permits'),
        'police': ('Q45', 'Police assistance')}
    CATEGORIES = {1: 'Very easy', 2: 'Easy', 3: 'Difficult', 4: 'Very difficult'}

    def __init__(self, survey):
        self.raw = survey.frame if hasattr(survey, 'frame') else survey

    def run(self):
        raw = self.raw.copy()
        raw.columns = raw.columns.str.upper()
        if not raw.columns.is_unique:
            raise ValueError('Duplicate source fields after case normalisation')
        fields = ['Q1', 'Q101', 'URBRUR', 'Q96', 'WITHINWT_HH'] + ['Q7'+c for c in 'ABCDE']
        fields += [prefix+letter for prefix, _ in self.SERVICES.values() for letter in 'AB']
        if set(fields)-set(raw):
            raise ValueError(f'Missing Afrobarometer fields: {sorted(set(fields)-set(raw))}')
        f = raw[fields].copy()
        for col in fields:
            f[col] = pd.to_numeric(raw[col], errors='coerce')
            if (raw[col].notna() & f[col].isna()).any():
                raise ValueError(f'{col}: expected raw numeric codes, not label strings')
        f['source_row_index'] = np.arange(len(f))
        f['adult'] = f.Q1.between(18, 120)
        f['weight'] = f.WITHINWT_HH
        f['valid_weight'] = np.isfinite(f.weight) & f.weight.gt(0)
        f['sex_group'] = f.Q101.map({1: 'Men', 2: 'Women'})
        f['residence_group'] = f.URBRUR.map({1: 'Urban', 2: 'Rural'})
        f['age_group'] = pd.cut(f.Q1.where(f.adult), [18, 35, 55, np.inf], right=False,
                                labels=['18–34', '35–54', '55+'])
        f['education_group'] = f.Q96.map({0: 'No formal/informal only', 1: 'No formal/informal only',
            2: 'Primary', 3: 'Primary', 4: 'Secondary', 5: 'Secondary',
            6: 'Post-secondary', 7: 'Post-secondary', 8: 'Post-secondary', 9: 'Post-secondary'})
        deprivation = f[['Q7'+c for c in 'ABCDE']].where(lambda z: z.isin(range(5)))
        f['lived_poverty_index'] = deprivation.mean(axis=1).where(deprivation.notna().all(axis=1))
        f['poverty_group'] = pd.cut(f.lived_poverty_index, [-.01, 0, 1, 2, 4],
            labels=['None (0)', 'Low (>0–1)', 'Moderate (>1–2)', 'High (>2–4)'])
        for key, (prefix, _) in self.SERVICES.items():
            contact, difficulty = f[prefix+'A'], f[prefix+'B']
            if (~contact.dropna().isin([-1, 0, 1, 8, 9])).any():
                raise ValueError(f'{prefix}A: unexpected contact code')
            if (~difficulty.dropna().isin([-1, 1, 2, 3, 4, 7, 8, 9])).any():
                raise ValueError(f'{prefix}B: unexpected difficulty code')
            f[key+'_eligible'] = f.adult & contact.eq(1)
            f[key+'_response'] = difficulty.where(f[key+'_eligible'] & difficulty.isin([1, 2, 3, 4]))
            f[key+'_difficult'] = f[key+'_response'].map({1: 0., 2: 0., 3: 1., 4: 1.})
            f[key+'_routing_inconsistent'] = ~contact.eq(1) & difficulty.isin([1, 2, 3, 4])
        return f


class AfrobarometerServiceAnalyzer:
    GROUPS = ['sex_group', 'age_group', 'education_group', 'poverty_group', 'residence_group']

    def __init__(self, frame, min_subgroup_n=30, min_subgroup_neff=20):
        self.frame = frame
        self.min_n, self.min_neff = min_subgroup_n, min_subgroup_neff

    def estimate(self, key, mask, subgroup=False):
        f = self.frame
        domain = mask & f[key+'_eligible']
        valid = domain & f.valid_weight & f[key+'_response'].notna()
        w, y = f.loc[valid, 'weight'], f.loc[valid, key+'_difficult']
        neff = w.sum()**2/(w**2).sum() if len(w) else 0.
        reported = bool(len(w) and (not subgroup or (len(w)>=self.min_n and neff>=self.min_neff)))
        result = {'eligible_n': int(domain.sum()), 'valid_n': len(w), 'difficult_n': int(y.sum()),
                  'missing_response_n': int((domain & f.valid_weight & f[key+'_response'].isna()).sum()),
                  'invalid_weight_n': int((domain & ~f.valid_weight).sum()), 'effective_n': neff,
                  'weighted_difficult_percent': 100*np.average(y, weights=w) if reported else np.nan,
                  'reported': reported}
        for code, label in AfrobarometerServicePreparer.CATEGORIES.items():
            result[label] = 100*np.average(f.loc[valid, key+'_response'].eq(code), weights=w) if reported else np.nan
        return result

    def run(self):
        national, subgroups, contact = [], [], []
        f = self.frame
        for key, (prefix, label) in AfrobarometerServicePreparer.SERVICES.items():
            national.append(dict(service=key, label=label, **self.estimate(key, f.adult)))
            screening = f.adult & f.valid_weight & f[prefix+'A'].isin([0, 1])
            contact.append({'service': key, 'label': label, 'valid_screening_n': int(screening.sum()),
                'eligible_n': int(f[key+'_eligible'].sum()),
                'weighted_contact_percent': 100*np.average(f.loc[screening, prefix+'A'], weights=f.loc[screening, 'weight']) if screening.any() else np.nan,
                'routing_inconsistent_n': int((f.adult & f[key+'_routing_inconsistent']).sum())})
            for group in self.GROUPS:
                for level in f[group].dropna().unique():
                    subgroups.append(dict(service=key, label=label, group=group, category=str(level),
                        **self.estimate(key, f[group].eq(level), subgroup=True)))
        return {'national': pd.DataFrame(national), 'subgroups': pd.DataFrame(subgroups),
                'contact': pd.DataFrame(contact)}


class AfrobarometerServicePlotter:
    def __init__(self, output_directory):
        self.output = Path(output_directory)/'afrobarometer_2024'/'service_difficulties'

    @staticmethod
    def table(frame, columns, headers, path):
        fig, ax = plt.subplots(figsize=(12, max(3, len(frame)*.31+1)))
        ax.axis('off')
        table = ax.table(cellText=frame[columns].values, colLabels=headers, cellLoc='left', loc='center')
        table.auto_set_font_size(False); table.set_fontsize(8); table.scale(1, 1.4)
        table.auto_set_column_width(range(len(columns)))
        for (row, _), cell in table.get_celld().items():
            cell.set_edgecolor('.85')
            if row == 0: cell.set_facecolor('.93')
        fig.savefig(path, bbox_inches='tight'); plt.close(fig)

    def run(self, results):
        self.output.mkdir(parents=True, exist_ok=True)
        f = results['national'].iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(f.label, f.weighted_difficult_percent, color='#bc521d')
        for i, value in enumerate(f.weighted_difficult_percent):
            if np.isfinite(value): ax.text(value+1, i, f'{value:.1f}%', va='center')
        ax.set(xlim=(0, 105), xlabel='Difficult or very difficult among eligible valid respondents (%)')
        ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout(); fig.savefig(self.output/'service_difficulty.pdf', bbox_inches='tight'); plt.close(fig)
        fig, ax = plt.subplots(figsize=(9, 4.5)); left = np.zeros(len(f))
        for label, color in zip(AfrobarometerServicePreparer.CATEGORIES.values(), ['#fee8c8', '#fdbb84', '#e34a33', '#990000']):
            values = f[label].to_numpy()
            ax.barh(f.label, values, left=left, label=label, color=color, edgecolor='white')
            for i, (start, value) in enumerate(zip(left, values)):
                if value >= 8: ax.text(start+value/2, i, f'{value:.1f}', ha='center', va='center',
                                      color='white' if label in ['Difficult', 'Very difficult'] else 'black', fontsize=9)
            left += values
        ax.set(xlim=(0, 100), xlabel='Share of eligible respondents with a valid difficulty response (%)')
        ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, 1.16), ncol=4)
        ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout(); fig.savefig(self.output/'service_response_distribution.pdf', bbox_inches='tight'); plt.close(fig)
        display = results['national'].copy()
        display['effective_n'] = display.effective_n.map(lambda x: f'{x:.1f}')
        display['weighted_difficult_percent'] = display.weighted_difficult_percent.map(lambda x: f'{x:.1f}')
        self.table(display, ['label', 'eligible_n', 'valid_n', 'difficult_n', 'missing_response_n', 'effective_n', 'weighted_difficult_percent'],
            ['Service', 'Eligible n', 'Valid n', 'Difficult n', 'Missing response n', 'Kish effective n', 'Weighted % difficult'], self.output/'national_difficulty_table.pdf')
        display = results['contact'].copy()
        display['weighted_contact_percent'] = display.weighted_contact_percent.map(lambda x: f'{x:.1f}')
        self.table(display, ['label', 'valid_screening_n', 'eligible_n', 'weighted_contact_percent'],
            ['Service', 'Valid screening n', 'Contact/request n', 'Weighted contact/request %'], self.output/'service_contact_table.pdf')
        for dimension, group in results['subgroups'].groupby('group', sort=False):
            display = group.copy()
            display['weighted_difficult_percent'] = display.weighted_difficult_percent.map(lambda x: f'{x:.1f}' if pd.notna(x) else '—')
            self.table(display, ['label', 'category', 'eligible_n', 'valid_n', 'weighted_difficult_percent'],
                ['Service', dimension.replace('_group', '').title(), 'Eligible n', 'Valid n', 'Weighted % difficult'],
                self.output/f'difficulty_by_{dimension}.pdf')


class AfrobarometerServiceAnalysis:
    def __init__(self, survey, output_directory):
        self.survey, self.output_directory = survey, output_directory

    def run(self):
        frame = AfrobarometerServicePreparer(self.survey).run()
        result = AfrobarometerServiceAnalyzer(frame).run()
        AfrobarometerServicePlotter(self.output_directory).run(result)
        print('\nAfrobarometer Kenya 2024: public-service difficulties')
        print(result['national'][['label', 'eligible_n', 'valid_n', 'weighted_difficult_percent']].to_string(index=False))
        print('Difficulty = Difficult or Very difficult; each service has its own contact/request domain.')
        print('Past 12 months; general service experiences, not digital-channel barriers or causal effects.')
        print('Subgroups require n >= 30 and Kish effective n >= 20. No design-based CIs or tests are estimated.')
        print(f'PDF outputs: {Path(self.output_directory)/"afrobarometer_2024"/"service_difficulties"}')
        return dict(result, prepared=frame)
