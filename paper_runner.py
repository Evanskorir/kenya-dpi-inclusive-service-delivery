"""One explicit orchestration layer for every implemented paper analysis."""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from dataloader import DataLoader
from data_preparation import DataPreparer
from paper_tables import PaperTables


class PaperRunner:
    STAGES = ('descriptive','spatial','ca','logistic','randomforest','barriers','services','sensitivity')

    def __init__(self, project_root, output_directory=None, stages=None, permutations=9999,
                 seed=20261121, input_paths=None):
        self.project_root=Path(project_root).expanduser().resolve()
        self.output=Path(output_directory).expanduser().resolve() if output_directory else self.project_root/'output'
        selected=list(stages or ['all'])
        self.stages=list(self.STAGES) if 'all' in selected else [x for x in self.STAGES if x in selected]
        if set(selected)-set(self.STAGES)-{'all'}: raise ValueError('Unknown analysis stage')
        self.permutations,self.seed=int(permutations),int(seed)
        self.loader=DataLoader(self.project_root,paths=input_paths)
        self.tables=PaperTables(self.output)
        self.results={};self.status=[]

    def load(self):
        surveys=self.loader.load_all()
        required={'finaccess_2024','khs_household_2023_24','khs_individual_2023_24','afrobarometer_2024','findex_2024'}
        if required-set(surveys): raise FileNotFoundError(f'Required study inputs absent: {sorted(required-set(surveys))}')
        print('\nLoaded study surveys')
        for name,survey in surveys.items():
            if survey.frame.empty or not survey.frame.columns.is_unique: raise ValueError(f'{name}: invalid table')
            print(f'  {name}: {len(survey.frame):,} rows, {len(survey.frame.columns):,} columns')
        preparer=DataPreparer(surveys)  # no preparation-file exports
        prepared=preparer.run()
        for name,frame in prepared.items():
            if not frame.valid_weight.any(): raise ValueError(f'{name}: no valid positive weights')
        fx=surveys['findex_2024'].frame
        fxcols={str(c).lower():c for c in fx.columns}
        if 'economycode' in fxcols and set(fx[fxcols['economycode']].dropna().astype(str).str.upper())!={'KEN'}:
            raise ValueError('Findex input must contain Kenya only')
        if 'year' in fxcols and set(pd.to_numeric(fx[fxcols['year']],errors='coerce').dropna())!={2024}:
            raise ValueError('Expected Findex 2024 fieldwork')
        self.results.update(surveys=surveys,prepared=prepared,preparer=preparer)
        if {'spatial','ca'} & set(self.stages):
            from geographic_loader import GeographicDataLoader
            geography=GeographicDataLoader(self.project_root).load_all()
            self.results['geography']=geography
            self.results['boundaries']=preparer.prepare_boundaries(geography['counties'])
            print(f"Geography: 47 polygons; {len(geography['coordinates'])} county coordinate files loaded")
        if 'ca' in self.stages:
            population=self.loader.load_county_population();report=self.loader.load_ca_report()
            if population is None or report is None: raise FileNotFoundError('CA stage requires county_pop.xlsx and original CA PDF')
            self.results['population']=preparer.prepare_population(population)
            self.results['ca_report']=report
        return surveys,prepared

    def descriptive(self):
        from descriptive_analysis import DescriptiveAnalyzer
        self.results['descriptive']=DescriptiveAnalyzer(self.results['prepared'],self.output).run()

    def spatial(self):
        from county_spatial_analysis import CountySpatialAnalyzer
        from spatial_autocorrelation import MoranLISAAnalyzer
        from dpi_county_map_plotter import DPICountyMapPlotter
        boundaries=self.results['boundaries']
        county=CountySpatialAnalyzer(self.results['prepared'],boundaries).run()
        analyzer=MoranLISAAnalyzer(boundaries,permutations=self.permutations,seed=self.seed)
        result=analyzer.run(county)
        DPICountyMapPlotter(self.output,alpha=analyzer.alpha).plot_all(boundaries,county,result)
        for source,frame in county.groupby('source'):
            self.tables.save(frame,source,'county_maps','county_estimates',
                ['county','label','valid_n','kish_effective_n','weighted_percent','screen_pass'])
        for source,frame in result['global_moran'].groupby('source'):
            self.tables.save(frame,source,'moran','global_moran_table')
        if not result['local_moran'].empty:
            for source,frame in result['local_moran'].groupby('source'):
                self.tables.save(frame,source,'lisa','local_moran_table')
        self.results.update(county_estimates=county,spatial=result)

    def ca(self):
        from ca_access_gap_analysis import CAAccessGapAnalysis
        result=CAAccessGapAnalysis(self.results['ca_report'],self.results['population'],
                                  self.results['boundaries'],self.output).run()
        self.tables.save(result['unlisted_counties'],'ca_2021','access_gaps','counties_not_listed')
        self.results['ca']=result

    def logistic(self):
        from regression_stage import RegressionStage
        result=RegressionStage(self.results['prepared'],self.output).run()
        self.tables.regression(result)
        self.results['regression']=result

    def randomforest(self):
        from random_forest_analysis import ComplementaryRandomForest
        from regression_preparation import FinAccessRegressionPreparer
        data=(self.results['regression']['data'] if 'regression' in self.results else
              FinAccessRegressionPreparer(self.results['prepared']).run())
        result=ComplementaryRandomForest(self.output,seed=self.seed).run(data)
        for key in ['metrics','importance','tuning']:
            self.tables.save(result[key],'finaccess_2024','random_forest',key+'_table')
        self.results['random_forest']=result

    def barriers(self):
        from findex_barrier_analysis import FindexBarrierAnalysis
        self.results['barriers']=FindexBarrierAnalysis(self.results['surveys']['findex_2024'],self.output).run()

    def services(self):
        from afrobarometer_service_analysis import AfrobarometerServiceAnalysis
        self.results['services']=AfrobarometerServiceAnalysis(self.results['surveys']['afrobarometer_2024'],self.output).run()

    def sensitivity(self):
        from regression_sensitivity import RegressionSensitivityAnalysis
        from regression_preparation import FinAccessRegressionPreparer
        data=(self.results['regression']['data'] if 'regression' in self.results else
              FinAccessRegressionPreparer(self.results['prepared']).run())
        self.results['sensitivity']=RegressionSensitivityAnalysis(data,self.output).run()

    def run(self):
        started=time.time_ns();self.output.mkdir(parents=True,exist_ok=True)
        self.load()
        for index,stage in enumerate(self.stages,start=1):
            print(f'\n[{index}/{len(self.stages)}] Running {stage}',flush=True)
            try: getattr(self,stage)()
            except Exception as error:
                raise RuntimeError(f'Stage {stage} failed; earlier stages may have written PDFs: {error}') from error
            self.status.append({'Stage':stage,'Status':'Completed'})
        self.tables.save(pd.DataFrame(self.status),'paper','summary','completed_stages')
        files=[{'File':str(p.relative_to(self.output))} for p in sorted(self.output.rglob('*.pdf')) if p.stat().st_mtime_ns>=started]
        self.tables.save(pd.DataFrame(files),'paper','summary','paper_output_index')
        limitations=pd.DataFrame({'Scope':[
            'Institutional interoperability, system performance, service completion and causal effects are not estimated.',
            'Findex complementary government-engagement logistic model from the draft is not implemented in these classes.',
            'Descriptive and barrier percentages do not have full survey-design confidence intervals.',
            'CA row sums and printed totals/classification columns differ; no silent reconciliation is applied.',
            'LISA uses exploratory unadjusted two-sided p<=0.05; BH results are retained in returned spatial tables.',
            'Final selection of figures, interpretation and policy discussion must follow the source-specific populations.']})
        self.tables.save(limitations,'paper','summary','scope_and_remaining_work')
        self.results['output_index']=pd.DataFrame(files)
        print(f'\nCompleted {len(self.stages)} stages. PDF output root: {self.output}')
        print('See paper/summary/paper_output_index.pdf and scope_and_remaining_work.pdf.')
        return self.results
