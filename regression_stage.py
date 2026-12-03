"""Run Objective 2 preparation, VIF diagnostics, models and PDF plots."""
from regression_preparation import FinAccessRegressionPreparer
from vif_analysis import VIFAnalyzer
from logistic_regression import SurveyWeightedLogisticRegression
from regression_plotter import RegressionPlotter


class RegressionStage:
    def __init__(self, prepared, output_directory):
        self.prepared = prepared
        self.output_directory = output_directory

    def run(self):
        data = FinAccessRegressionPreparer(self.prepared).run()
        diagnostic = VIFAnalyzer()
        vif = diagnostic.run(data)
        models = SurveyWeightedLogisticRegression().run(data)
        RegressionPlotter(self.output_directory).run(models, vif, data.references, diagnostic.grouped)
        print('\nFinAccess 2024 regression sample')
        print(data.flow.to_string())
        print(f'\nMaximum weighted column VIF: {vif.weighted_VIF.max():.2f}')
        print('\nWeighted grouped GVIF (adjusted values are on a standard-error scale)')
        print(diagnostic.grouped.to_string(index=False))
        print('VIF flags are diagnostic; predictors are not automatically removed.')
        print('\nFull model: survey-adjusted odds ratios')
        print(models['M4'].coefficients.to_string(index=False))
        print(f'\nPDF plots saved under: {self.output_directory}/finaccess_2024')
        return {'data': data, 'vif': vif, 'grouped_vif': diagnostic.grouped, 'models': models}
