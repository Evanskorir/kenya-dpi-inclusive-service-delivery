"""Publication-oriented FinAccess association figures; estimation is unchanged."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, LogLocator, FuncFormatter


class RegressionPlotter:
    COLOR = '#B64D1B'
    INK = '#263238'
    NAMES = {'age': 'Age', 'female': 'Sex', 'age_group': 'Age', 'education_category': 'Education',
        'wealth_quintile': 'Wealth quintile', 'urban': 'Residence', 'functional_disability': 'Functional disability',
        'phone_access_category': 'Phone ownership/access', 'internet_phone': 'Internet-capable phone',
        'internet_frequency_category': 'Internet-use frequency', 'network_quality_category': 'Perceived network quality',
        'national_id': 'National ID', 'mobile_money_current_own_name': 'Own-name mobile-money use',
        'online_transaction_skill': 'Online-transaction skills', 'mobile_money_skill': 'Mobile-money skills',
        'sms_skill': 'SMS skills', 'ussd_skill': 'USSD skills', 'app_skill': 'App skills'}
    BLOCKS = {
        'socioeconomic': ['age', 'age_group', 'female', 'education_category', 'wealth_quintile', 'urban', 'functional_disability'],
        'resources_and_access': ['phone_access_category', 'internet_phone', 'internet_frequency_category',
                                 'network_quality_category', 'national_id', 'mobile_money_current_own_name'],
        'reported_skills': ['online_transaction_skill', 'mobile_money_skill', 'sms_skill', 'ussd_skill', 'app_skill']}

    def __init__(self, output_directory):
        self.root = Path(output_directory)/'finaccess_2024'
        self.style = {'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelcolor': self.INK,
                      'text.color': self.INK, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                      'axes.spines.top': False, 'axes.spines.right': False}

    def forest(self, frame, value, reference, path, xlabel, references, multiplier=1):
        f = frame.loc[frame.term.ne('Intercept')].copy()
        if f.empty: return
        f['factor'] = f.term.str.split(': ', n=1).str[0]
        order = [v for block in self.BLOCKS.values() for v in block]
        f['_order'] = f.factor.map({v: i for i, v in enumerate(order)}).fillna(len(order))
        f = f.sort_values('_order', kind='stable')
        rows = []
        for factor, block in f.groupby('factor', sort=False):
            ref = references.get(factor, '')
            header = self.NAMES.get(factor, factor)
            if factor != 'age': header += f'  ·  reference: {ref}'
            rows.append(('header', header, None))
            for _, record in block.iterrows():
                label = 'Per additional year' if factor == 'age' else record.term.split(': ', 1)[-1]
                rows.append(('estimate', label, record))
            rows.append(('gap', '', None))
        with plt.rc_context(self.style):
            fig = plt.figure(figsize=(11.5, max(4, len(rows)*.27+.7)))
            gs = fig.add_gridspec(1, 3, width_ratios=[4.5, 3.6, 2.4], wspace=.06)
            labels, ax, numbers = [fig.add_subplot(gs[0, i]) for i in range(3)]
            for panel in [labels, ax, numbers]:
                panel.set_ylim(len(rows)-.3, -1)
                panel.set_yticks([])
            labels.axis('off'); numbers.axis('off')
            for i, (kind, label, record) in enumerate(rows):
                if kind == 'header':
                    labels.text(0, i, label, fontsize=9, fontweight='bold', va='center')
                elif kind == 'estimate':
                    labels.text(.025, i, label, fontsize=9.5, va='center')
                    c, lo, hi = [float(record[z])*multiplier for z in [value, 'lower', 'upper']]
                    if not np.isfinite([c, lo, hi]).all():
                        raise ValueError('Nonfinite estimate or interval; inspect model before plotting')
                    if value == 'odds_ratio' and lo <= 0:
                        raise ValueError('Odds-ratio interval must be strictly positive')
                    ax.errorbar(c, i, xerr=[[c-lo], [hi-c]], fmt='o', markersize=4.5,
                                color=self.COLOR, ecolor=self.COLOR, elinewidth=1.4, capsize=2)
                    if value == 'odds_ratio':
                        fmt = lambda x: f'{x:.3f}' if abs(x-1) < .02 else f'{x:.2f}'
                    else:
                        # Preserve the sign of small nonzero estimates/limits instead of printing -0.0.
                        fmt = lambda x: (f'{x:+.3f}' if 0 < abs(x) < .005 else
                                         f'{x:+.2f}' if 0 < abs(x) < .1 else f'{x:+.1f}')
                    numbers.text(.01, i, f'{fmt(c)}  [{fmt(lo)}, {fmt(hi)}]', fontsize=9, va='center')
                    if i % 2 == 0:
                        for panel in [labels, ax, numbers]: panel.axhspan(i-.43, i+.43, color='#F6F7F7', zorder=-2)
            ax.axvline(reference, color='#6F777B', linestyle=(0, (3, 3)), linewidth=.9)
            ax.spines[['left', 'top', 'right']].set_visible(False)
            ax.grid(axis='x', color='#E8EBEC', linewidth=.6)
            ax.set_axisbelow(True)
            if value == 'odds_ratio':
                ax.set_xscale('log')
                ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
                ax.tick_params(which='minor', bottom=False, labelbottom=False)
            else:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.set_xlabel(xlabel, fontsize=9, labelpad=9)
            ax.margins(x=.12)
            fig.subplots_adjust(left=.025, right=.99, bottom=.1, top=.98)
            fig.savefig(path, bbox_inches='tight', facecolor='white')
            plt.close(fig)

    def probability_panels(self, frame, path, references):
        """Small-multiple forest panels; original AMEs and intervals in pp."""
        import textwrap
        from matplotlib.ticker import MultipleLocator
        f = frame.loc[frame.term.ne('Intercept')].copy()
        if f.empty:
            return
        f['factor'] = f.term.str.split(': ', n=1).str[0]
        order = [factor for factors in self.BLOCKS.values() for factor in factors]
        factors = [factor for factor in order if factor in set(f.factor)]
        factors += [factor for factor in f.factor.unique() if factor not in factors]
        values = f[['AME', 'lower', 'upper']].to_numpy(dtype=float)*100
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite marginal effect or confidence interval')
        if ((values[:, 1] > values[:, 0]) | (values[:, 2] < values[:, 0])).any():
            raise ValueError('Confidence intervals must contain their point estimates')
        # Identical x-limits across panels allow direct comparisons of magnitudes.
        extent = max(abs(values[:, 1:]).max(), 5)
        step = 5 if extent <= 20 else 10 if extent <= 50 else 20
        limit = np.ceil(extent/step)*step
        nrows = (len(factors)+1)//2
        def number(value):
            if 0 < abs(value) < .1:
                return f'{value:+.2f}'
            return f'{value:+.1f}'
        with plt.rc_context(self.style):
            fig = plt.figure(figsize=(15.4, max(3.4, nrows*3.0)))
            outer = fig.add_gridspec(nrows, 2, wspace=.15, hspace=.4,
                                    left=.025, right=.985, top=.96, bottom=.09)
            for index, factor in enumerate(factors):
                block = f.loc[f.factor.eq(factor)]
                grid = outer[index//2, index%2].subgridspec(
                    2, 3, height_ratios=[1, 4], width_ratios=[2.5, 3.3, 2.6],
                    hspace=.1, wspace=.06)
                heading = fig.add_subplot(grid[0, :])
                heading.set_facecolor('#F4E6DB')
                heading.set_xticks([]); heading.set_yticks([])
                for spine in heading.spines.values():
                    spine.set_visible(False)
                heading.text(.025, .63, self.NAMES.get(factor, factor),
                             transform=heading.transAxes, fontsize=11, fontweight='bold', va='center')
                reference = references.get(factor, '')
                heading.text(.025, .2, 'Per additional year' if factor == 'age' else f'Reference: {reference}',
                             transform=heading.transAxes, fontsize=8.5, color='#64717A', va='center')
                labels, ax, numbers = [fig.add_subplot(grid[1, i]) for i in range(3)]
                for panel in (labels, ax, numbers):
                    panel.set_ylim(len(block)-.4, -.65)
                    panel.set_yticks([])
                labels.axis('off'); numbers.axis('off')
                for y, row in enumerate(block.itertuples()):
                    label = 'Per year' if factor == 'age' else row.term.split(': ', 1)[-1]
                    labels.text(.035, y, textwrap.fill(label, 22), va='center', fontsize=9)
                    point, lo, hi = np.array([row.AME, row.lower, row.upper])*100
                    ax.hlines(y, lo, hi, color='#A65A32', linewidth=2.2, zorder=3)
                    ax.plot([lo, hi], [y, y], '|', color='#A65A32', markersize=7, zorder=3)
                    ax.scatter(point, y, s=65, color=self.COLOR, edgecolor='white',
                               linewidth=1.1, zorder=4)
                    numbers.annotate(number(point), (.04, y), xytext=(0, 5),
                                     textcoords='offset points', fontsize=10,
                                     fontweight='bold', color=self.COLOR, va='center')
                    numbers.annotate(f'[{number(lo)}, {number(hi)}]', (.04, y),
                                     xytext=(0, -7), textcoords='offset points',
                                     fontsize=8.5, color='#64717A', va='center')
                ax.axvline(0, color='#53616D', linewidth=1, linestyle=(0, (3, 3)), zorder=2)
                ax.set_xlim(-limit, limit)
                ax.xaxis.set_major_locator(MultipleLocator(step))
                ax.tick_params(axis='x', length=0, pad=7, labelsize=8.5)
                ax.set_axisbelow(True)
                ax.grid(axis='x', color='#EDF0F2', linewidth=.7)
                ax.spines[['left', 'right', 'top']].set_visible(False)
                ax.spines['bottom'].set_color('#CFD6DB')
                ax.set_xlabel('Difference (percentage points)', fontsize=8.5, labelpad=8)
                numbers.text(.04, 1.025, 'Estimate [95% CI]', transform=numbers.transAxes,
                             fontsize=8, color='#64717A', va='bottom')
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, bbox_inches='tight', facecolor='white')
            plt.close(fig)

    def table(self, frame, headers, path):
        with plt.rc_context(self.style):
            fig, ax = plt.subplots(figsize=(10, max(3, len(frame)*.29+.8))); ax.axis('off')
            table = ax.table(cellText=frame.values, colLabels=headers, cellLoc='left', loc='center')
            table.auto_set_font_size(False); table.set_fontsize(9); table.scale(1, 1.4)
            table.auto_set_column_width(range(len(headers)))
            for (r, _), cell in table.get_celld().items():
                cell.set_edgecolor('white'); cell.set_linewidth(.6)
                cell.set_facecolor('#EAEFF0' if r == 0 else ('#F6F7F7' if r % 2 == 0 else 'white'))
                if r == 0: cell.set_text_props(weight='bold')
            fig.savefig(path, bbox_inches='tight', facecolor='white'); plt.close(fig)

    def run(self, models, vif, references, grouped_vif):
        logistic, diagnostic = self.root/'logistic', self.root/'vif'
        participation = self.root/'participation'
        for path in [logistic, diagnostic, participation]: path.mkdir(parents=True, exist_ok=True)
        for name, result in models.items():
            self.forest(result.coefficients, 'odds_ratio', 1, logistic/f'{name}_odds_ratios.pdf',
                        'Adjusted odds ratio (95% CI)', references)
            self.forest(result.effects, 'AME', 0, logistic/f'{name}_average_discrete_changes.pdf',
                        'Average marginal effect / discrete change\n(percentage points; 95% CI)', references, 100)
        # Split the complete full model into pre-defined blocks, without p-value filtering.
        full_name = 'M4' if 'M4' in models else list(models)[-1]
        full = models[full_name]
        for block, factors in self.BLOCKS.items():
            for frame, value, reference, scale, suffix, xlabel in [
                (full.effects, 'AME', 0, 100, 'probability_changes', 'Participation difference\n(percentage points; 95% CI)'),
                (full.coefficients, 'odds_ratio', 1, 1, 'odds_ratios', 'Adjusted odds ratio (95% CI)')]:
                selected = frame.loc[frame.term.str.split(': ', n=1).str[0].isin(factors)]
                target = participation/f'{full_name}_{block}_{suffix}.pdf'
                if value == 'AME':
                    self.probability_panels(selected, target, references)
                else:
                    self.forest(selected, value, reference, target, xlabel, references, scale)
        table = vif.copy()
        table['term'] = table.term.map(lambda z: self.NAMES.get(z.split(': ', 1)[0], z.split(': ', 1)[0])
                                     + (': '+z.split(': ', 1)[1] if ': ' in z else ''))
        for col in ['VIF', 'weighted_VIF']: table[col] = table[col].map(lambda z: f'{z:.2f}')
        self.table(table, ['Contrast', 'VIF', 'Weighted VIF', 'Flag > 5'], diagnostic/'vif.pdf')
        table = grouped_vif.copy(); table['factor'] = table.factor.map(lambda z: self.NAMES.get(z, z))
        for col in ['GVIF', 'adjusted_GVIF']: table[col] = table[col].map(lambda z: f'{z:.2f}')
        self.table(table, ['Factor', 'df', 'Weighted GVIF', 'GVIF^(1/(2df))'], diagnostic/'grouped_vif.pdf')
