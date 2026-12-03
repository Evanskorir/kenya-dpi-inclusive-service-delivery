"""Objective 1: digital access, capabilities and socioeconomic inequalities."""
from __future__ import annotations

from pathlib import Path
import textwrap

import numpy as np
import pandas as pd


class DescriptiveAnalyzer:
    """Weighted, source-specific point estimates; outputs are PDF only.

    Individual domains are adults aged 18+ with finite positive weights.
    Household indicators retain households as their unit. Nonresponse is not
    coded as No. No county estimates, survey variance estimates or models run.
    """

    # variable, display label, valid codes, positive codes, reference period
    FINACCESS = [
        ('phone_access', 'Owned or borrowed phone access', [0, 1], [1], 'Reported/current'),
        ('phone_owned', 'Personal phone ownership', [0, 1], [1], 'Reported/current'),
        ('internet_phone', 'Internet-capable phone access', [0, 1], [1], 'Reported/current'),
        ('touchscreen_phone', 'Touchscreen phone access', [0, 1], [1], 'Reported/current'),
        ('app_capable_phone', 'App-capable phone access', [0, 1], [1], 'Reported/current'),
        ('internet_user', 'Internet use', [0, 1], [1], 'No explicit recall period'),
        ('national_id', 'National-ID possession', [0, 1], [1], 'Reported/current'),
        ('mobile_money_current_own_name', 'Current mobile-money use in own name', [0, 1], [1], 'Current use'),
        ('online_transaction_skill', 'Can manage online transactions', [1, 2, 3, 4], [3, 4], 'Self-rated capability'),
        ('app_skill', 'Can manage app use', [1, 2, 3, 4], [3, 4], 'Self-rated capability'),
    ]
    KHS_INDIVIDUAL = [
        ('phone_owned', 'Personal phone ownership', [0, 1], [1], 'Preceding three months'),
        ('phone_used', 'Phone use among non-owners', [0, 1], [1], 'Preceding three months'),
        ('internet_use_3m', 'Internet use', [0, 1], [1], 'Preceding three months'),
        ('computer_use_3m', 'Computer use', [0, 1], [1], 'Preceding three months'),
    ]
    KHS_HOUSEHOLD = [
        ('fixed_internet', 'Fixed Internet connection', [0, 1], [1], 'Household availability'),
        ('mobile_internet', 'Mobile Internet connection', [0, 1], [1], 'Household availability'),
        ('any_internet', 'Fixed or mobile Internet connection', [0, 1], [1], 'Household availability'),
        ('computer_device', 'Computer, tablet or laptop', [0, 1], [1], 'Household availability'),
    ]
    COMPARISON = ['internet_phone', 'internet_user', 'national_id',
                  'mobile_money_current_own_name', 'online_transaction_skill', 'app_skill']
    SHORT_LABELS = ['Internet-capable\nphone', 'Internet\nuse', 'National\nID',
                    'Mobile-money\nuse', 'Online\ntransactions', 'App\nuse']
    GROUPS = {
        'Sex': ('female', {0: 'Male', 1: 'Female'}),
        'Education': ('education_category', {1: 'None', 2: 'Primary', 3: 'Secondary', 4: 'Tertiary', 5: 'Other'}),
        'Wealth': ('wealth_quintile', {1: 'Lowest', 2: 'Second', 3: 'Middle', 4: 'Fourth', 5: 'Highest'}),
        'Residence': ('urban', {0: 'Rural', 1: 'Urban'}),
        'Functional disability': ('functional_disability', {0: 'Without disability', 1: 'With disability'}),
    }
    AGE_LABELS = ['18–24', '25–34', '35–44', '45–54', '55–64', '65+']
    SKILLS = {
        'online_transaction_skill': 'Online transactions', 'mobile_money_skill': 'Mobile-money transactions',
        'sms_skill': 'SMS', 'ussd_skill': 'USSD', 'app_skill': 'Applications',
    }
    LEVELS = {1: 'No idea / do not know', 2: 'Manage with difficulty',
              3: 'Can manage', 4: 'Manage with ease'}

    def __init__(self, prepared: dict[str, pd.DataFrame], output_directory: str | Path):
        self.prepared = prepared
        self.output_directory = Path(output_directory)
        self.national = pd.DataFrame()
        self.groups = pd.DataFrame()
        self.gaps = pd.DataFrame()
        self.skills = pd.DataFrame()
        self.participation = pd.DataFrame()
        self._dimensions = {}

    @staticmethod
    def _base(frame: pd.DataFrame) -> pd.Series:
        weights = pd.to_numeric(frame.survey_weight, errors='coerce')
        domain = weights.gt(0) & np.isfinite(weights)
        if 'adult' in frame:
            if not frame.adult.dropna().isin([True, False]).all():
                raise ValueError('Adult flags must be Boolean, not text')
            domain &= frame.adult.eq(True)
        return domain

    @staticmethod
    def _estimate(frame: pd.DataFrame, domain: pd.Series, variable: str,
                  valid_codes: list[int], positive_codes: list[int]) -> dict:
        values = pd.to_numeric(frame[variable], errors='coerce')
        valid = domain & values.isin(valid_codes)
        weights = frame.loc[valid, 'survey_weight'].astype(float)
        total = float(weights.sum())
        n = int(valid.sum())
        effective = total**2 / float(np.square(weights).sum()) if total > 0 else np.nan
        rate = float(np.dot(weights, values.loc[valid].isin(positive_codes))) / total if total > 0 else np.nan
        return dict(domain_n=int(domain.sum()), valid_n=n,
                    missing_n=int(domain.sum())-n, weighted_percent=100*rate,
                    kish_effective_n=effective,
                    display_sample_ok=bool(n >= 30 and effective >= 30))

    def _build_estimates(self) -> None:
        if 'finaccess_2024' not in self.prepared:
            raise KeyError('Objective 1 comparison tables require prepared FinAccess 2024')
        specs = [('finaccess_2024', self.FINACCESS, 'Adults aged 18+'),
                 ('khs_individual_2023_24', self.KHS_INDIVIDUAL, 'Adults aged 18+'),
                 ('khs_household_2023_24', self.KHS_HOUSEHOLD, 'Households')]
        national = []
        for source, indicators, unit in specs:
            if source not in self.prepared:
                continue
            frame = self.prepared[source]
            base = self._base(frame)
            for variable, label, valid_codes, positive_codes, period in indicators:
                domain = base.copy()
                if source == 'khs_individual_2023_24' and variable == 'phone_used':
                    domain &= frame.phone_owned.eq(0)
                national.append(dict(source=source, indicator=variable, label=label, unit=unit,
                    reference_period=period, positive_codes=str(positive_codes),
                    **self._estimate(frame, domain, variable, valid_codes, positive_codes)))
        self.national = pd.DataFrame(national)
        frame = self.prepared['finaccess_2024']
        self._dimensions = {'Age': pd.cut(frame.age, [18, 25, 35, 45, 55, 65, np.inf],
            right=False, labels=self.AGE_LABELS).astype('string')}
        self._dimensions.update({name: frame[column].map(labels) for name, (column, labels) in self.GROUPS.items()})
        base = self._base(frame)
        rows = []
        for dimension, labels in self._dimensions.items():
            order = self.AGE_LABELS if dimension == 'Age' else list(self.GROUPS[dimension][1].values())
            for group in order:
                for variable, label, valid_codes, positive_codes, _ in self.FINACCESS:
                    if variable in self.COMPARISON:
                        rows.append(dict(source='finaccess_2024', dimension=dimension, group=group,
                            indicator=variable, label=label,
                            missing_group_n=int((base & labels.isna()).sum()),
                            **self._estimate(frame, base & labels.eq(group).fillna(False), variable, valid_codes, positive_codes)))
        self.groups = pd.DataFrame(rows)
        gap_specs = [('Sex', 'Female', 'Male'), ('Residence', 'Urban', 'Rural'),
                     ('Wealth', 'Highest', 'Lowest'), ('Functional disability', 'With disability', 'Without disability')]
        gaps = []
        for dimension, first, reference in gap_specs:
            subset = self.groups[self.groups.dimension.eq(dimension)]
            for variable in self.COMPARISON:
                a = subset[subset.group.eq(first) & subset.indicator.eq(variable)].iloc[0]
                b = subset[subset.group.eq(reference) & subset.indicator.eq(variable)].iloc[0]
                gaps.append(dict(dimension=dimension, first_group=first, reference_group=reference,
                    indicator=variable, first_percent=a.weighted_percent, reference_percent=b.weighted_percent,
                    gap_percentage_points=a.weighted_percent-b.weighted_percent,
                    display_sample_ok=bool(a.display_sample_ok and b.display_sample_ok)))
        self.gaps = pd.DataFrame(gaps)
        skills = []
        for variable, label in self.SKILLS.items():
            for code, level in self.LEVELS.items():
                skills.append(dict(indicator=variable, task=label, level_code=code, level=level,
                    **self._estimate(frame, base, variable, list(self.LEVELS), [code])))
        self.skills = pd.DataFrame(skills)

    def _dotplot(self, table, labels, values, path, xlabel):
        import matplotlib.pyplot as plt
        y = np.arange(len(table))
        fig, ax = plt.subplots(figsize=(9, max(4, len(table)*.43+1)))
        ax.hlines(y, 0, 100, color='#E7EBED', linewidth=2)
        ax.scatter(values, y, color='#B64D1B', s=42, zorder=3)
        for i, value in enumerate(values):
            if np.isfinite(value): ax.text(105, i, f'{value:.1f}%', ha='right', va='center', fontsize=9)
        ax.set_yticks(y, [textwrap.fill(str(x), 40) for x in labels])
        ax.set_ylim(len(table)-.5, -.5); ax.set_xlim(0,108); ax.set_xticks([0,20,40,60,80,100])
        ax.set_xlabel(xlabel); ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y',length=0); fig.tight_layout()
        path.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(path,bbox_inches='tight'); plt.close(fig)

    def _plot_internet_inclusion(self) -> Path:
        """Compare use/non-use within each group's valid binary-response domain."""
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
        from matplotlib.ticker import PercentFormatter

        panels = [
            ('Sex', ['Male', 'Female']),
            ('Age', self.AGE_LABELS),
            ('Education', ['None', 'Primary', 'Secondary', 'Tertiary', 'Other']),
            ('Wealth', ['Lowest', 'Second', 'Middle', 'Fourth', 'Highest']),
            ('Residence', ['Urban', 'Rural']),
            ('Functional disability', ['Without disability', 'With disability']),
        ]
        data = self.groups.loc[self.groups.indicator.eq('internet_user')].copy()
        if data.duplicated(['dimension', 'group']).any():
            raise ValueError('Duplicate Internet-use group estimates')
        supported = data.display_sample_ok.eq(True)
        if not data.loc[supported, 'weighted_percent'].between(0, 100).all():
            raise ValueError('Supported Internet-use percentages must be finite and within 0–100')
        orange, grey, ink = '#B95120', '#E2E6E9', '#263238'
        with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10,
                             'pdf.fonttype': 42, 'axes.labelcolor': ink,
                             'text.color': ink, 'xtick.color': ink, 'ytick.color': ink}):
            fig, axes = plt.subplots(3, 2, figsize=(12, 10.8),
                gridspec_kw={'height_ratios': [6, 5, 2.8]})
            for index, (ax, (dimension, order)) in enumerate(zip(axes.flat, panels)):
                table = data.loc[data.dimension.eq(dimension)].set_index('group')
                if not set(order).issubset(table.index):
                    raise ValueError(f'Missing Internet-use groups for {dimension}')
                table = table.reindex(order)
                slots = [6, 5, 2][index // 2]
                positions = np.arange(len(order)) + (slots - len(order)) / 2
                for y, (_, row) in zip(positions, table.iterrows()):
                    if not row.display_sample_ok:
                        ax.barh(y, 100, height=.58, facecolor='#F7F7F7',
                                edgecolor='#B8BFC3', hatch='///', linewidth=.4)
                        ax.text(50, y, 'Not displayed', ha='center', va='center', fontsize=9)
                        continue
                    users = float(row.weighted_percent)
                    nonusers = 100 - users
                    ax.barh(y, users, height=.58, color=orange, edgecolor='white', linewidth=.7)
                    ax.barh(y, nonusers, left=users, height=.58, color=grey,
                            edgecolor='white', linewidth=.7)
                    if users >= 14:
                        ax.text(users/2, y, f'{users:.1f}%', color='white',
                                ha='center', va='center', fontsize=9, fontweight='bold')
                    else:
                        ax.text(users+1.5, y, f'{users:.1f}%', color=orange,
                                ha='left', va='center', fontsize=9, fontweight='bold')
                    if nonusers >= 14:
                        ax.text(users+nonusers/2, y, f'{nonusers:.1f}%',
                                ha='center', va='center', fontsize=9, color='#56616A')
                labels = [f'{group}\nn = {int(n):,}' for group, n in zip(order, table.valid_n)]
                ax.set_yticks(positions, labels)
                ax.set_ylim(slots-.4, -.6)
                ax.set_xlim(0, 100)
                ax.set_xticks([0, 25, 50, 75, 100])
                ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
                ax.set_axisbelow(True)
                ax.grid(axis='x', color='#EDF0F2', linewidth=.6)
                ax.tick_params(axis='y', length=0, pad=8, labelsize=9)
                ax.tick_params(axis='x', length=3, labelsize=9)
                ax.spines[['top', 'right', 'left']].set_visible(False)
                ax.spines['bottom'].set_color('#C8CED2')
                ax.set_title(f'{chr(65+index)}  {dimension}', loc='left',
                             fontsize=11, fontweight='bold', pad=12)
                if index >= 4:
                    ax.set_xlabel('Weighted share of valid adult responses (%)', labelpad=9)
            handles = [Patch(facecolor=orange, label='Internet user'),
                       Patch(facecolor=grey, label='Non-user')]
            if not supported.all():
                handles.append(Patch(facecolor='#F7F7F7', edgecolor='#B8BFC3',
                                     hatch='///', label='Insufficient sample'))
            fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.57, .99),
                       ncol=len(handles), frameon=False, handlelength=1.5, columnspacing=2.5)
            fig.subplots_adjust(left=.17, right=.98, top=.92, bottom=.08,
                                wspace=.85, hspace=.6)
            path = (self.output_directory / 'finaccess_2024' / 'descriptive' /
                    'internet_use_inclusion_stacked.pdf')
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, format='pdf', bbox_inches='tight', facecolor='white')
            plt.close(fig)
        return path

    def _plot_government_participation(self) -> pd.DataFrame:
        """Weighted reported use within eligible adult Internet-user groups."""
        import matplotlib.pyplot as plt
        from matplotlib.ticker import PercentFormatter
        from paper_tables import PaperTables

        frame = self.prepared['finaccess_2024']
        required = {'government_service_use', 'outcome_eligible', 'adult', 'survey_weight'}
        if required.difference(frame):
            raise ValueError(f'Missing participation fields: {sorted(required.difference(frame))}')
        for field in ['adult', 'outcome_eligible']:
            if not frame[field].dropna().isin([True, False]).all():
                raise ValueError(f'{field} must contain Boolean flags')
        domain = self._base(frame) & frame.outcome_eligible.eq(True)
        panels = [
            ('Sex', ['Male', 'Female']), ('Age', self.AGE_LABELS),
            ('Education', ['None', 'Primary', 'Secondary', 'Tertiary', 'Other']),
            ('Wealth', ['Lowest', 'Second', 'Middle', 'Fourth', 'Highest']),
            ('Residence', ['Urban', 'Rural']),
            ('Functional disability', ['Without disability', 'With disability']),
        ]
        rows = []
        for dimension, order in panels:
            labels = self._dimensions[dimension]
            for group in order:
                rows.append(dict(
                    source='finaccess_2024', dimension=dimension, group=group,
                    indicator='government_service_use',
                    missing_group_n=int((domain & labels.isna()).sum()),
                    **self._estimate(frame, domain & labels.eq(group).fillna(False),
                                     'government_service_use', [0, 1], [1])))
        estimates = pd.DataFrame(rows)
        orange, ink, muted = '#B95120', '#263238', '#687680'
        grey = '#E2E6E9'
        with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10,
                             'pdf.fonttype': 42, 'text.color': ink,
                             'axes.labelcolor': ink, 'xtick.color': muted,
                             'ytick.color': ink}):
            fig, axes = plt.subplots(3, 2, figsize=(12.5, 10.8),
                                    gridspec_kw={'height_ratios': [6, 5, 2.8]})
            for index, (ax, (dimension, order)) in enumerate(zip(axes.flat, panels)):
                table = estimates.loc[estimates.dimension.eq(dimension)].set_index('group').reindex(order)
                slots = [6, 5, 2][index // 2]
                positions = np.arange(len(order)) + (slots-len(order))/2
                ax.set_axisbelow(True)
                ax.grid(axis='x', color='#E9EDF0', linewidth=.7)
                for y, (_, row) in zip(positions, table.iterrows()):
                    if not row.display_sample_ok:
                        ax.barh(y, 100, height=.58, facecolor='#F7F7F7',
                                edgecolor='#B8BFC3', hatch='///', linewidth=.4, zorder=3)
                        ax.text(50, y, 'Not displayed', ha='center', va='center',
                                fontsize=9, color=ink, zorder=4)
                        continue
                    value = float(row.weighted_percent)
                    if not np.isfinite(value) or not 0 <= value <= 100:
                        raise ValueError('Participation percentage outside 0–100')
                    nonuse = 100-value
                    ax.barh(y, value, height=.58, color=orange,
                            edgecolor='white', linewidth=.7, zorder=3)
                    ax.barh(y, nonuse, left=value, height=.58, color=grey,
                            edgecolor='white', linewidth=.7, zorder=3)
                    if value >= 12:
                        ax.text(value/2, y, f'{value:.1f}%', ha='center', va='center',
                                color='white', fontsize=9, fontweight='bold', zorder=4)
                    else:
                        ax.text(value+1.5, y, f'{value:.1f}%', ha='left', va='center',
                                color=orange, fontsize=9, fontweight='bold', zorder=4)
                    if nonuse >= 14:
                        ax.text(value+nonuse/2, y, f'{nonuse:.1f}%', ha='center',
                                va='center', color='#56616A', fontsize=9, zorder=4)
                ax.set_yticks(positions, [f'{group}\nn = {int(n):,}'
                                        for group, n in zip(order, table.valid_n)])
                ax.set_ylim(slots-.4, -.6)
                ax.set_xlim(0, 100)
                ax.set_xticks([0, 25, 50, 75, 100])
                ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
                ax.tick_params(axis='y', length=0, pad=9, labelsize=9)
                ax.tick_params(axis='x', length=0, pad=7, labelsize=9)
                ax.spines[['top', 'right', 'left']].set_visible(False)
                ax.spines['bottom'].set_color('#CFD6DB')
                ax.set_title(f'{chr(65+index)}  {dimension}', loc='left',
                             fontsize=11, fontweight='bold', pad=12)
                if index >= 4:
                    ax.set_xlabel('Weighted share of valid eligible responses (%)', labelpad=10)
            fig.subplots_adjust(left=.17, right=.98, top=.97, bottom=.08,
                                wspace=.85, hspace=.60)
            folder = self.output_directory/'finaccess_2024'/'participation'
            folder.mkdir(parents=True, exist_ok=True)
            caption = ('Reported online government-service use among eligible adult Internet users, '
                       'by selected population characteristics, Kenya, 2024.')
            fig.savefig(folder/'government_service_use_by_population.pdf', format='pdf',
                        bbox_inches='tight', facecolor='white', metadata={'Title': caption})
            plt.close(fig)
        PaperTables(self.output_directory).save(
            estimates, 'finaccess_2024', 'participation', 'government_service_use_by_population_table',
            ['dimension', 'group', 'domain_n', 'valid_n', 'missing_n', 'weighted_percent',
             'kish_effective_n', 'display_sample_ok'])
        return estimates

    def run(self) -> dict[str, pd.DataFrame]:
        from paper_tables import PaperTables
        import matplotlib.pyplot as plt
        self._build_estimates()
        self._plot_internet_inclusion()
        self.participation = self._plot_government_participation()
        extra = []
        catalogs = {
            'finaccess_2021': [(v,l,c,p,t,None) for v,l,c,p,t in self.FINACCESS]+[
                ('government_service_use','Reported online government-service use',[0,1],[1],'Conditional eligible adult Internet users','outcome_eligible')],
            'findex_2024': [
                ('phone_access','Reported mobile-phone availability',[0,1],[1],'Current',None),
                ('internet_use_3m','Internet use in preceding three months',[0,1],[1],'Preceding three months',None),
                ('government_online_engagement','Online government services or information',[0,1],[1],'Preceding three months; conditional eligible domain','outcome_eligible')],
            'afrobarometer_2024': [
                ('phone_owned','Personal phone ownership',[0,1],[1],'Current',None),
                ('computer_owned','Personal computer ownership',[0,1],[1],'Current',None),
                ('mobile_money_account','Personal mobile-money account',[0,1],[1],'Current',None)],
            'finaccess_2024': [('government_service_use','Reported online government-service use',[0,1],[1],
                                'Conditional eligible adult Internet users','outcome_eligible')]}
        for source,specs in catalogs.items():
            if source not in self.prepared: continue
            frame=self.prepared[source]; base=self._base(frame)
            for variable,label,valid,positive,period,gate in specs:
                if variable not in frame: continue
                if source=='finaccess_2021' and variable=='internet_user': period='Source item: preceding four weeks'
                domain=base & frame[gate].eq(True) if gate else base
                extra.append(dict(source=source,indicator=variable,label=label,unit='Adults aged 18+',
                    reference_period=period,positive_codes=str(positive),**self._estimate(frame,domain,variable,valid,positive)))
        self.national=pd.concat([self.national,pd.DataFrame(extra)],ignore_index=True)
        writer=PaperTables(self.output_directory)
        for source,table in self.national.groupby('source',sort=False):
            writer.save(table,source,'descriptive','national_estimates',
                        ['label','unit','reference_period','valid_n','missing_n','weighted_percent'])
            self._dotplot(table,table.label,table.weighted_percent.to_numpy(),
                self.output_directory/source/'descriptive'/'national_capabilities.pdf','Weighted percentage of valid respondents')
        for dimension,table in self.groups.groupby('dimension',sort=False):
            writer.save(table,'finaccess_2024','descriptive','capabilities_by_'+dimension.lower().replace(' ','_'),
                        ['group','label','valid_n','weighted_percent','display_sample_ok'])
            use=table.loc[table.indicator.eq('internet_user')]
            self._dotplot(use,use.group,use.weighted_percent.where(use.display_sample_ok).to_numpy(),
                self.output_directory/'finaccess_2024'/'descriptive'/('internet_use_by_'+dimension.lower().replace(' ','_')+'.pdf'),
                'Internet use among adults with valid responses (%)')
        writer.save(self.gaps,'finaccess_2024','descriptive','capability_gaps')
        writer.save(self.skills,'finaccess_2024','descriptive','skill_distribution_table',
                    ['task','level','valid_n','weighted_percent'])
        pivot=self.skills.pivot(index='task',columns='level_code',values='weighted_percent').reindex(self.SKILLS.values())
        fig,ax=plt.subplots(figsize=(10,5)); left=np.zeros(len(pivot))
        for code,color in zip(self.LEVELS,['#FEE8C8','#FDBB84','#E34A33','#990000']):
            v=pivot[code].to_numpy(); ax.barh(pivot.index,v,left=left,color=color,label=self.LEVELS[code],edgecolor='white')
            left+=v
        ax.invert_yaxis();ax.set(xlim=(0,100),xlabel='Share of valid adult responses (%)')
        ax.legend(loc='upper center',bbox_to_anchor=(.5,1.18),ncol=2,frameon=False)
        ax.spines[['top','right']].set_visible(False);fig.tight_layout()
        path=self.output_directory/'finaccess_2024'/'descriptive'/'reported_skill_distribution.pdf'
        fig.savefig(path,bbox_inches='tight');plt.close(fig)
        return {'national_estimates':self.national.copy(),'group_estimates':self.groups.copy(),
                'percentage_point_gaps':self.gaps.copy(),'capability_distribution':self.skills.copy(),
                'participation_estimates':self.participation.copy()}
