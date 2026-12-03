"""Paginated PDF tables only. No raw-data or audit exports."""
from pathlib import Path
import textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


class PaperTables:
    def __init__(self, output_directory):
        self.root = Path(output_directory)

    @staticmethod
    def display(value):
        if pd.isna(value): return '—'
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(value): return str(value)
            return f'{value:,.0f}' if value == int(value) else f'{value:,.3f}'
        return str(value)

    def save(self, frame, source, method, name, columns=None):
        path = self.root/source/method/f'{name}.pdf'
        path.parent.mkdir(parents=True, exist_ok=True)
        data = frame.copy()
        if columns is not None: data = data[columns]
        if data.empty:
            data = pd.DataFrame({'Status': ['No eligible or supported estimates']})
        # Wider tables split by columns, always repeating the first identifier.
        panels = [list(data.columns)] if len(data.columns)<=7 else [
            [data.columns[0]]+list(data.columns)[j:j+6] for j in range(1,len(data.columns),6)]
        with plt.rc_context({'font.family':'DejaVu Sans','pdf.fonttype':42}), PdfPages(path) as pdf:
            for cols in panels:
                for start in range(0,len(data),12):
                    chunk = data.iloc[start:start+12][cols]
                    rows = [[textwrap.fill(self.display(v), 110 if len(cols)==1 else 42 if j==0 else 26) for j,v in enumerate(row)] for row in chunk.itertuples(index=False,name=None)]
                    fig,ax=plt.subplots(figsize=(13,8.5)); ax.axis('off')
                    widths=[.34]+[.66/(len(cols)-1)]*(len(cols)-1) if len(cols)>1 else [1]
                    table=ax.table(cellText=rows,colLabels=[textwrap.fill(str(c).replace('_',' '),24) for c in cols],
                        cellLoc='left',loc='center',colWidths=widths)
                    table.auto_set_font_size(False); table.set_fontsize(8)
                    for (r,c),cell in table.get_celld().items():
                        cell.set_edgecolor('white')
                        cell.set_facecolor('#EAEFF0' if r==0 else '#F6F7F7' if r%2==0 else 'white')
                        if r==0: cell.set_text_props(weight='bold')
                        cell.set_height(max(.042, .018*max(len(str(table[(r,j)].get_text().get_text()).splitlines()) for j in range(len(cols)))+.02))
                    fig.tight_layout(); pdf.savefig(fig,bbox_inches='tight'); plt.close(fig)
        return path

    def regression(self, results):
        models=results['models']; merged=None
        for name,result in models.items():
            f=result.coefficients.loc[result.coefficients.term.ne('Intercept')].copy()
            f[name]=f.apply(lambda r:f'{r.odds_ratio:.3f} [{r.lower:.3f}, {r.upper:.3f}]',axis=1)
            merged=f[['term',name]] if merged is None else merged.merge(f[['term',name]],on='term',how='outer',sort=False)
            self.save(result.coefficients,'finaccess_2024','logistic',name+'_coefficient_table')
            self.save(result.effects,'finaccess_2024','participation',name+'_effect_table')
        from regression_plotter import RegressionPlotter
        merged['term']=merged.term.map(lambda x: RegressionPlotter.NAMES.get(x.split(': ',1)[0],x.split(': ',1)[0])
                                       + (': '+x.split(': ',1)[1] if ': ' in x else ' (per year)'))
        self.save(merged,'finaccess_2024','logistic','nested_models_odds_ratio_table')
        references=pd.DataFrame({'Factor':[RegressionPlotter.NAMES.get(k,k) for k in results['data'].references],
                                 'Reference':list(results['data'].references.values())})
        self.save(references,'finaccess_2024','logistic','model_reference_categories')
        self.save(results['data'].flow.rename('Count').rename_axis('Stage').reset_index(),
                  'finaccess_2024','logistic','model_sample')
