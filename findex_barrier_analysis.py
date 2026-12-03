"""Findex 2024 resource barriers, with explicit conditional adult denominators.

No data loading, cross-survey merges, causal estimates or survey-design CIs.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class FindexBarrierPreparer:
    BLOCKS = {
        'no_phone': {'gate': 'con1', 'code': 2, 'prefix': 'con2',
            'population': 'Adults reporting no mobile phone',
            'labels': ['Insufficient money for a phone', 'Mobile minutes too expensive',
                       'Unreliable coverage', 'Reading or typing difficulties',
                       'Family/community disapproval', 'Safety/security concerns', 'Uses another person’s phone']},
        'basic_phone': {'gate': 'con9', 'code': 2, 'prefix': 'con31',
            'population': 'Adult basic-phone users: reasons for no smartphone',
            'labels': ['Insufficient money for a smartphone', 'Data plan too expensive',
                       'Unreliable Internet coverage', 'Reading or typing difficulties',
                       'Family/community disapproval', 'Safety/security concerns',
                       'Uses another person’s smartphone', 'No need for a smartphone']},
        'no_id': {'gate': 'fin46', 'code': 2, 'prefix': 'fin48',
            'population': 'Adults explicitly reporting no foundational ID',
            'labels': ['Has another government-issued ID', 'No need for an ID', 'ID too expensive',
                       'Lacks necessary documents', 'Application requires travel too far',
                       'Uncomfortable sharing personal information']}
    }

    def __init__(self, survey):
        self.raw = survey.frame if hasattr(survey, 'frame') else survey

    def run(self):
        f = self.raw.copy()
        f.columns = f.columns.str.lower()
        if 'economycode' in f and set(f.economycode.dropna().astype(str).str.upper()) != {'KEN'}:
            raise ValueError('Findex barrier analysis requires Kenya only')
        if 'year' in f and set(pd.to_numeric(f.year, errors='coerce').dropna()) != {2024}:
            raise ValueError('Expected Findex fieldwork year 2024')
        if not f.columns.is_unique:
            raise ValueError('Case-insensitive duplicate field names')
        required = ['age', 'wgt', 'female', 'educ', 'inc_q', 'urbanicity', 'con1', 'con9', 'fin46']
        for spec in self.BLOCKS.values():
            required += [spec['prefix'] + chr(97+i) for i in range(len(spec['labels']))]
        if set(required) - set(f):
            raise ValueError(f'Missing fields: {sorted(set(required)-set(f))}')
        # The existing DataLoader supplies numeric raw codes, not label strings.
        for c in required:
            original = f[c]
            f[c] = pd.to_numeric(original, errors='coerce')
            if (original.notna() & f[c].isna()).any():
                raise ValueError(f'{c}: expected source numeric codes, not formatted labels')
        f['source_row_index'] = np.arange(len(f))
        f['adult'] = f.age.ge(18)
        f['valid_weight'] = np.isfinite(f.wgt) & f.wgt.gt(0)
        f['sex_group'] = f.female.map({1: 'Women', 2: 'Men'})
        f['residence_group'] = f.urbanicity.map({1: 'Rural', 2: 'Urban'})
        f['age_group'] = pd.cut(f.age, [18, 35, 55, np.inf], right=False, labels=['18–34', '35–54', '55+'])
        f['education_group'] = f.educ.map({1: 'Primary or less', 2: 'Secondary', 3: 'Tertiary or more'})
        f['income_group'] = f.inc_q.map({1: 'Lowest 40%', 2: 'Lowest 40%', 3: 'Upper 60%', 4: 'Upper 60%', 5: 'Upper 60%'})
        for block, spec in self.BLOCKS.items():
            # Confirmed 'No' or basic phone only; unknown screening answers are not lack of resources.
            f[block+'_eligible'] = f.adult & f[spec['gate']].eq(spec['code'])
            if block == 'basic_phone':
                f[block+'_eligible'] &= f.con1.eq(1)
            for i in range(len(spec['labels'])):
                col = spec['prefix'] + chr(97+i)
                if (~f[col].dropna().isin([1, 2, 3, 4, 8, 9])).any():
                    raise ValueError(f'{col}: unexpected source response codes')
                f[col+'_binary'] = f[col].map({1: 1., 2: 0.})
        return f


class FindexBarrierAnalyzer:
    GROUPS = ['sex_group', 'age_group', 'education_group', 'income_group', 'residence_group']

    def __init__(self, frame, min_subgroup_n=30, min_subgroup_neff=20):
        self.frame = frame
        self.min_n = min_subgroup_n
        self.min_neff = min_subgroup_neff

    def estimate(self, mask, variable, subgroup=False):
        f = self.frame
        eligible = mask & f.valid_weight
        valid = eligible & f[variable+'_binary'].notna()
        w = f.loc[valid, 'wgt'].to_numpy()
        y = f.loc[valid, variable+'_binary'].to_numpy()
        neff = w.sum()**2/np.square(w).sum() if len(w) else 0.
        supported = bool(len(w) and (not subgroup or (len(w) >= self.min_n and neff >= self.min_neff)))
        return {'eligible_n': int(mask.sum()), 'valid_n': len(w),
                'invalid_weight_n': int((mask & ~f.valid_weight).sum()),
                'missing_response_n': int((eligible & f[variable+'_binary'].isna()).sum()),
                'yes_n': int(y.sum()), 'effective_n': neff,
                'weighted_percent': 100*np.average(y, weights=w) if supported else np.nan,
                'reported': supported}

    def run(self):
        national, subgroup = [], []
        for block, spec in FindexBarrierPreparer.BLOCKS.items():
            domain = self.frame[block+'_eligible']
            for i, label in enumerate(spec['labels']):
                variable = spec['prefix'] + chr(97+i)
                base = {'block': block, 'population': spec['population'], 'variable': variable, 'reason': label}
                national.append(dict(base, **self.estimate(domain, variable)))
                for group in self.GROUPS:
                    for level in self.frame[group].dropna().unique():
                        mask = domain & self.frame[group].eq(level)
                        subgroup.append(dict(base, group=group, category=str(level),
                                             **self.estimate(mask, variable, subgroup=True)))
        return {'national': pd.DataFrame(national), 'subgroups': pd.DataFrame(subgroup)}


class FindexBarrierPlotter:
    COLOR = '#B64D1B'
    DIMENSIONS = {
        'sex_group': ['Women', 'Men'], 'age_group': ['18–34', '35–54', '55+'],
        'education_group': ['Primary or less', 'Secondary', 'Tertiary or more'],
        'income_group': ['Lowest 40%', 'Upper 60%'], 'residence_group': ['Rural', 'Urban']}

    def __init__(self, output_directory):
        self.output = Path(output_directory)/'findex_2024'/'barriers'
        self.style = {'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': '#263238',
                      'pdf.fonttype': 42, 'ps.fonttype': 42}

    @staticmethod
    def table(frame, columns, headers, path):
        with plt.rc_context({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42}):
            fig, ax = plt.subplots(figsize=(12, max(3, len(frame)*.3+.8))); ax.axis('off')
            tab = ax.table(cellText=frame[columns].values, colLabels=headers, cellLoc='left', loc='center')
            tab.auto_set_font_size(False); tab.set_fontsize(9); tab.scale(1, 1.4)
            tab.auto_set_column_width(range(len(columns)))
            for (r, _), cell in tab.get_celld().items():
                cell.set_edgecolor('white'); cell.set_linewidth(.6)
                cell.set_facecolor('#EAEFF0' if r == 0 else ('#F6F7F7' if r % 2 == 0 else 'white'))
                if r == 0: cell.set_text_props(weight='bold')
            fig.savefig(path, bbox_inches='tight', facecolor='white'); plt.close(fig)

    def dotplot(self, frame, path):
        """Retain the caller API; render a ranked horizontal bar chart."""
        import textwrap
        from matplotlib.ticker import PercentFormatter
        f = frame.sort_values('weighted_percent', ascending=False, kind='stable')
        values = f.weighted_percent.to_numpy(dtype=float)
        finite = np.isfinite(values)
        if ((values[finite] < 0) | (values[finite] > 100)).any():
            raise ValueError('Barrier percentages must be within 0–100')
        with plt.rc_context(self.style):
            fig, ax = plt.subplots(figsize=(11.2, max(4.8, len(f)*.62+.8)))
            y = np.arange(len(f))
            ax.set_axisbelow(True)
            ax.grid(axis='x', color='#E8ECEF', linewidth=.7)
            # Every bar begins at zero. Colour is a design choice, not significance.
            ax.barh(y[finite], values[finite], height=.62,
                    color=self.COLOR, edgecolor='none', zorder=3)
            for i, value in enumerate(values):
                if np.isfinite(value):
                    ax.text(value+1.5, i, f'{value:.1f}%', ha='left', va='center',
                            fontsize=11, fontweight='bold', color='#7F3516')
                else:
                    ax.text(1.5, i, 'Not displayed', ha='left', va='center',
                            fontsize=10, color='#6C7680')
            ax.set_yticks(y, [textwrap.fill(str(reason), 34) for reason in f.reason])
            ax.set_ylim(len(f)-.45, -.6)
            ax.set_xlim(0, 100)
            ax.set_xticks([0, 20, 40, 60, 80, 100])
            ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            ax.tick_params(axis='y', length=0, pad=13, labelsize=10.5)
            ax.tick_params(axis='x', colors='#65727C', length=0, pad=9)
            ax.spines[['left', 'top', 'right']].set_visible(False)
            ax.spines['bottom'].set_color('#CFD6DB')
            ax.set_xlabel('Weighted share of valid eligible respondents', fontsize=11, labelpad=14)
            fig.subplots_adjust(left=.34, right=.96, bottom=.16, top=.98)
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, bbox_inches='tight', facecolor='white')
            plt.close(fig)

    def heatmap(self, frame, national, dimension, path):
        import textwrap
        from matplotlib.colors import LinearSegmentedColormap
        order = national.sort_values('weighted_percent', ascending=False).variable.tolist()
        matrix = frame.pivot(index='variable', columns='category', values='weighted_percent').reindex(order)
        cols = [c for c in self.DIMENSIONS[dimension] if c in matrix]
        cols += [c for c in matrix if c not in cols]
        matrix = matrix.reindex(columns=cols)
        # A comparison figure requires at least one reason with two supported groups.
        if not matrix.notna().sum(axis=1).ge(2).any(): return
        labels = national.set_index('variable').reason
        cmap = LinearSegmentedColormap.from_list('warm', ['#FFF8EF', '#F5C79D', '#D97B43', '#983712'])
        cmap.set_bad('#E8ECEE')
        with plt.rc_context(self.style):
            fig, ax = plt.subplots(figsize=(max(7.8, len(cols)*1.25+4.5), max(4.8, len(matrix)*.58+1)))
            im = ax.imshow(np.ma.masked_invalid(matrix.to_numpy()), vmin=0, vmax=100, cmap=cmap, aspect='auto')
            ax.set_yticks(range(len(matrix)), [textwrap.fill(labels[v], 40) for v in matrix.index])
            ax.set_xticks(range(len(cols)), [textwrap.fill(c, 16) for c in cols])
            ax.tick_params(axis='both', length=0, pad=10)
            for i in range(len(matrix)):
                for j in range(len(cols)):
                    v = matrix.iloc[i, j]
                    ax.text(j, i, f'{v:.1f}' if pd.notna(v) else '—', ha='center', va='center',
                            color='white' if pd.notna(v) and v >= 58 else '#263238', fontsize=11)
            ax.set_xticks(np.arange(-.5, len(cols), 1), minor=True)
            ax.set_yticks(np.arange(-.5, len(matrix), 1), minor=True)
            ax.grid(which='minor', color='white', linewidth=2)
            ax.tick_params(which='minor', bottom=False, left=False)
            for spine in ax.spines.values(): spine.set_visible(False)
            bar = fig.colorbar(im, ax=ax, fraction=.035, pad=.045, ticks=[0, 25, 50, 75, 100])
            bar.outline.set_visible(False); bar.set_label('Reported reason (%)', labelpad=10)
            fig.tight_layout(); fig.savefig(path, bbox_inches='tight', facecolor='white'); plt.close(fig)

    def combined_comparison(self, national, subgroups, path):
        """One shared-reason figure; independent percentages are never stacked."""
        import textwrap
        from matplotlib.ticker import PercentFormatter
        order = national.sort_values('weighted_percent', ascending=False,
                                     kind='stable').variable.tolist()
        labels = national.set_index('variable').reason
        panels = [('National', None)] + [
            ('Sex', 'sex_group'), ('Age', 'age_group'),
            ('Education', 'education_group'), ('Income', 'income_group'),
            ('Residence', 'residence_group')]
        palette = ['#B64D1B', '#256C7A', '#79668F']
        with plt.rc_context(self.style):
            fig, axes = plt.subplots(1, 6, figsize=(19.5, 9.2), sharey=True)
            y = np.arange(len(order), dtype=float)
            for panel_index, (ax, (heading, dimension)) in enumerate(zip(axes, panels)):
                if dimension is None:
                    matrix = national.set_index('variable')[['weighted_percent']].reindex(order)
                    matrix.columns = ['All eligible adults']
                else:
                    rows = subgroups.loc[subgroups['group'].eq(dimension)].copy()
                    if 'reported' in rows:
                        rows.loc[~rows['reported'].fillna(False).astype(bool), 'weighted_percent'] = np.nan
                    matrix = rows.pivot(index='variable', columns='category',
                                        values='weighted_percent').reindex(
                                            index=order, columns=self.DIMENSIONS[dimension])
                count = len(matrix.columns)
                step = .70 / count
                for j, category in enumerate(matrix.columns):
                    values = matrix[category].to_numpy(dtype=float)
                    valid = np.isfinite(values)
                    if ((values[valid] < 0) | (values[valid] > 100)).any():
                        raise ValueError('Barrier percentages must be within 0–100')
                    positions = y + (j-(count-1)/2)*step
                    ax.barh(positions[valid], values[valid], height=step*.80,
                            color=palette[j], label=textwrap.fill(category, 19), zorder=3)
                    for k, value in enumerate(values):
                        if np.isfinite(value):
                            ax.text(value+1.5, positions[k], f'{value:.1f}',
                                    va='center', fontsize=8, color=palette[j])
                        else:
                            ax.text(3, positions[k], '—', va='center', fontsize=10,
                                    color=palette[j])
                ax.set_xlim(0, 102)
                ax.set_xticks([0, 50, 100])
                ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
                ax.set_axisbelow(True)
                ax.grid(axis='x', color='#E5E9EC', linewidth=.7)
                for boundary in np.arange(.5, len(order)-.5, 1):
                    ax.axhline(boundary, color='#EEF0F2', linewidth=.7)
                ax.spines[['top', 'right', 'left']].set_visible(False)
                ax.spines['bottom'].set_color('#CCD3D8')
                ax.tick_params(axis='both', length=0, pad=8, labelsize=9)
                ax.set_title(heading, loc='left', fontsize=12, fontweight='bold', pad=78)
                ax.legend(loc='lower left', bbox_to_anchor=(0, 1.012), frameon=False,
                          fontsize=8.5, handlelength=1.2, labelspacing=.65, borderaxespad=0)
            axes[0].set_yticks(y, [textwrap.fill(str(labels[v]), 32) for v in order])
            axes[0].tick_params(axis='y', pad=15, labelsize=10)
            axes[0].set_ylim(len(order)-.5, -.5)
            fig.supxlabel('Weighted share reporting each reason (%)', y=.035, fontsize=11)
            fig.subplots_adjust(left=.19, right=.985, top=.79, bottom=.10, wspace=.16)
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, bbox_inches='tight', facecolor='white')
            plt.close(fig)

    def run(self, results):
        self.output.mkdir(parents=True, exist_ok=True)
        for block, group in results['national'].groupby('block', sort=False):
            if block == 'basic_phone':
                self.combined_comparison(group, results['subgroups'].loc[results['subgroups'].block.eq(block)],
                                         self.output/'basic_phone_combined_comparison.pdf')
            else:
                self.dotplot(group, self.output/f'{block}_reasons.pdf')
            display = group.sort_values('weighted_percent', ascending=False).copy()
            display['weighted_percent'] = display.weighted_percent.map(lambda v: f'{v:.1f}' if pd.notna(v) else '—')
            display['effective_n'] = display.effective_n.map(lambda v: f'{v:.1f}')
            self.table(display, ['reason', 'eligible_n', 'valid_n', 'yes_n', 'effective_n', 'weighted_percent'],
                ['Reason', 'Eligible n', 'Valid n', 'Yes n', 'Kish effective n', 'Weighted %'], self.output/f'{block}_national_table.pdf')
        for (block, dimension), group in results['subgroups'].groupby(['block', 'group'], sort=False):
            display = group.copy()
            display['weighted_percent'] = display.weighted_percent.map(lambda v: f'{v:.1f}' if pd.notna(v) else '—')
            self.table(display, ['reason', 'category', 'valid_n', 'weighted_percent'],
                ['Reason', dimension.replace('_group', '').title(), 'Valid n', 'Weighted %'],
                self.output/f'{block}_by_{dimension}_table.pdf')
            # Smartphone subgroup figures are consolidated in the combined comparison.
            if block != 'basic_phone':
                self.heatmap(group, results['national'].loc[results['national'].block.eq(block)], dimension,
                             self.output/f'{block}_by_{dimension}_heatmap.pdf')


class FindexBarrierAnalysis:
    def __init__(self, survey, output_directory):
        self.survey = survey
        self.output_directory = output_directory

    def run(self):
        frame = FindexBarrierPreparer(self.survey).run()
        results = FindexBarrierAnalyzer(frame).run()
        FindexBarrierPlotter(self.output_directory).run(results)
        print('\nFindex 2024: conditional adult resource barriers')
        for block, spec in FindexBarrierPreparer.BLOCKS.items():
            print(f"{spec['population']}: n={int(frame[block+'_eligible'].sum())}")
        print(results['national'][['variable', 'valid_n', 'weighted_percent']].to_string(index=False))
        print('Multiple reasons allowed; percentages need not sum to 100.')
        print('Subgroups require n >= 30 and Kish effective n >= 20; no design-based CIs are estimated.')
        print('These are resource barriers, not stated reasons for government-service non-use.')
        return dict(results, prepared=frame)
