"""Parse CA Table 4-5, preserving reported inconsistencies and unlisted counties."""
from io import BytesIO
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from dpi_county_map_plotter import _CountyMapStyle
from pypdf import PdfReader
from geographic_loader import GeographicDataLoader
from paper_tables import PaperTables


class CAAccessGapAnalysis:
    def __init__(self, report_bytes, population, boundaries, output_directory):
        self.report=report_bytes;self.population=population;self.boundaries=boundaries
        self.root=Path(output_directory)

    def run(self):
        rows=[];printed_total=None
        pattern=re.compile(r'^\s*(\d{1,2})\s+(.+?)\s+([\d,]+)\s+([\d,]+)\s+([\d,-]+)\s+([\d,-]+)\s+([\d,-]+)\s+([\d,]+)\s*$')
        for page in PdfReader(BytesIO(self.report)).pages:
            text=page.extract_text(extraction_mode='layout') or ''
            if not ('Baringo' in text and '635,111' in text and 'Phase 3' in text): continue
            for line in text.splitlines():
                match=pattern.match(line)
                if match:
                    no,name,*values=match.groups()
                    values=[0 if x=='-' else int(x.replace(',','')) for x in values]
                    rows.append([int(no),GeographicDataLoader._name(name),*values])
            printed_total=635111
        f=pd.DataFrame(rows,columns=['row','county','candidate_locations','estimated_unserved','micro','small','macro','max_subsidy_usd'])
        if len(f)!=25 or f.county.nunique()!=25 or f.candidate_locations.sum()!=274:
            raise ValueError('Could not verify the 25 county entries and 274 locations in CA Table 4-5')
        f['classification_difference']=f.candidate_locations-f[['micro','small','macro']].sum(axis=1)
        f=f.merge(self.population[['county','population_2019']],on='county',validate='one_to_one')
        f['burden_per_1000']=1000*f.estimated_unserved/f.population_2019
        writer=PaperTables(self.root)
        writer.save(f,'ca_2021','access_gaps','candidate_county_burden',
            ['county','candidate_locations','estimated_unserved','population_2019','burden_per_1000'])
        self.plot(f)
        quality=pd.DataFrame({'Measure':['County entries','Candidate locations','Sum of county unserved entries',
            'Printed unserved total','Sum of listed micro/small/macro','Counties with classification mismatch'],
            'Value':[len(f),int(f.candidate_locations.sum()),int(f.estimated_unserved.sum()),printed_total,
            str(f[['micro','small','macro']].sum().to_dict()),int(f.classification_difference.ne(0).sum())]})
        print('\nCA Table 4-5: 25 listed counties; 22 counties not listed, not zero-gap.')
        print('County unserved sum:',int(f.estimated_unserved.sum()),'; printed total:',printed_total)
        print('Burden uses a 2019 population denominator and is not an official coverage statistic.')
        return {'county_burden':f,'source_consistency':quality,
                'unlisted_counties':pd.DataFrame({'county':sorted(set(self.boundaries.county)-set(f.county))})}

    def plot(self,f):
        path=self.root/'ca_2021'/'access_gaps';path.mkdir(parents=True,exist_ok=True)
        rank=f.sort_values('estimated_unserved')
        fig,ax=plt.subplots(figsize=(8,10));ax.barh(rank.county,rank.estimated_unserved,color='#B64D1B')
        ax.set_xlabel('Estimated addressable unserved population (CA candidate entries)')
        ax.spines[['top','right']].set_visible(False);fig.tight_layout()
        fig.savefig(path/'candidate_unserved_population.pdf',bbox_inches='tight');plt.close(fig)
        # Reuse the exact cartographic helpers used by the KHS county maps.
        mapped = self.boundaries.to_crs(4326).merge(
            f, on='county', how='left', validate='one_to_one')
        mapped['County'] = mapped['county']
        mapped['_class'] = pd.cut(
            mapped.burden_per_1000, [0, 10, 25, 50, 100, np.inf],
            right=False, labels=False)
        # These are persons per 1,000, not percentages. Unlisted counties
        # retain their missing values and are never assigned to the lowest bin.
        mapped['_label_value'] = mapped.burden_per_1000.map(
            lambda value: f'{value:.1f}' if pd.notna(value) else 'Not listed')
        style = _CountyMapStyle()
        colors = list(style.COVARIATE_CLASS_COLORS)
        labels = ['0–<10', '10–<25', '25–<50', '50–<100', '100+']
        fig, ax = plt.subplots(figsize=(10.5, 10.5))
        style._add_indian_ocean(ax, mapped)
        mapped.plot(
            ax=ax, column='_class', cmap=ListedColormap(colors),
            vmin=-.5, vmax=4.5, linewidth=.55, edgecolor='0.52',
            missing_kwds={'color': '#EEEEEE', 'hatch': '///',
                          'edgecolor': '0.5'}, zorder=10)
        style._plot_national_outline(ax, mapped, linewidth=1.05)
        # Include the unlisted category in the same lower-left legend.
        style.COVARIATE_CLASS_COLORS = colors + ['#EEEEEE']
        style._finish_covariate_figure(
            fig, ax, mapped, labels + ['Not listed'])
        legend = fig.legends[-1]
        legend.set_title('Persons per 1,000\n(2019 population)', prop={'size': 9})
        # Matplotlib versions differ in the name of this public attribute.
        handles = getattr(legend, 'legend_handles', None)
        if handles is None:
            handles = legend.legendHandles
        handles[-1].set_hatch('///')
        style._annotate_covariate_values(
            fig, ax, mapped, 'burden_per_1000', True)
        fig.savefig(path / 'candidate_burden_county_map.pdf',
                    bbox_inches='tight', facecolor='white', dpi=300)
        plt.close(fig)
