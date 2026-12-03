"""Common-sample skill sensitivity and joint survey Wald tests."""
from dataclasses import replace
import numpy as np
import pandas as pd
from scipy.stats import f as f_distribution
from logistic_regression import SurveyWeightedLogisticRegression
from paper_tables import PaperTables


class RegressionSensitivityAnalysis:
    def __init__(self,data,output_directory):self.data=data;self.writer=PaperTables(output_directory)

    @staticmethod
    def wald(result,terms,label):
        terms=[x for x in terms if x in result.covariance.index]
        table=result.coefficients.set_index('term');b=table.loc[terms,'coefficient'].to_numpy()
        v=result.covariance.loc[terms,terms].to_numpy();q=len(terms)
        value=float(b@np.linalg.solve(v,b)/q)
        return {'Test':label,'Wald_F':value,'numerator_df':q,'denominator_df':result.design_df,
                'p_value':float(f_distribution.sf(value,q,result.design_df))}

    def run(self):
        data=self.data;model=SurveyWeightedLogisticRegression();cols=data.stages['M4']
        full=model.fit(data,cols)
        tests=[self.wald(full,terms,var) for var,terms in data.groups.items()]
        for name,variables in [('Resources', ['phone_access_category','internet_phone','internet_frequency_category','network_quality_category']),
                               ('Identification/payment',['national_id','mobile_money_current_own_name']),
                               ('Skills',['online_transaction_skill','mobile_money_skill','sms_skill','ussd_skill','app_skill'])]:
            tests.append(self.wald(full,[x for v in variables for x in data.groups[v]],name))
        drop=[x for v in ['mobile_money_skill','sms_skill','ussd_skill'] for x in data.groups[v]]
        reduced=model.fit(data,[x for x in cols if x not in drop])
        a=full.coefficients[['term','odds_ratio','lower','upper']]
        b=reduced.coefficients[['term','odds_ratio','lower','upper']]
        comparison=a.merge(b,on='term',suffixes=('_full','_reduced'),how='inner')
        self.writer.save(comparison,'finaccess_2024','sensitivity','full_vs_reduced_skills')
        # Three-knot restricted cubic spline: linear age plus one nonlinear basis.
        age=data.sample.age.to_numpy(float);w=data.sample.survey_weight.to_numpy(float)
        order=np.argsort(age);x=age[order];ww=w[order]
        c=(np.cumsum(ww)-.5*ww)/ww.sum();knots=np.interp([.1,.5,.9],c,x)
        if len(np.unique(knots))!=3:raise ValueError('Age spline knots are not distinct')
        h=lambda k:np.maximum(age-k,0)**3
        k1,k2,k3=knots
        basis=((h(k1)-h(k3))/(k3-k1)-(h(k2)-h(k3))/(k3-k2))/(k3-k1)
        X=data.X.copy();X['age_nonlinear']=basis
        groups={k:v for k,v in data.groups.items() if k!='age'}
        spline_data=replace(data,X=X,groups=groups)
        spline=model.fit(spline_data,cols+['age_nonlinear'])
        tests.append(self.wald(spline,['age_nonlinear'],'Age nonlinearity: restricted cubic spline'))
        tests=pd.DataFrame(tests)
        self.writer.save(tests,'finaccess_2024','sensitivity','joint_wald_tests')
        self.writer.save(spline.coefficients,'finaccess_2024','sensitivity','age_spline_coefficients')
        self.writer.save(pd.DataFrame({'Quantile':[.1,.5,.9],'Age knot':knots}),
                         'finaccess_2024','sensitivity','age_spline_knots')
        print('Sensitivity uses the same complete cases; reduced skills and age spline fitted.')
        return {'full':full,'reduced_skills':reduced,'age_spline':spline,'comparison':comparison,'joint_tests':tests,'age_knots':knots}
