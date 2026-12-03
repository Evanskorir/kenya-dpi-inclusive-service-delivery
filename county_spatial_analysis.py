"""Prepare survey-weighted county estimates; no spatial tests or plotting."""
import pandas as pd
from descriptive_analysis import DescriptiveAnalyzer


class CountySpatialAnalyzer:
    """County capability estimates and sample-size screens only."""
    INDICATORS = {
        'finaccess_2024': ['internet_phone', 'internet_user', 'national_id',
                          'mobile_money_current_own_name', 'online_transaction_skill', 'app_skill'],
        'khs_individual_2023_24': ['internet_use_3m', 'computer_use_3m'],
        'khs_household_2023_24': ['any_internet'],
    }

    def __init__(self, prepared, boundaries, min_n=30, min_effective_n=30):
        self.prepared = prepared
        self.boundaries = boundaries.sort_values('county').reset_index(drop=True).copy()
        if len(boundaries) != 47 or boundaries.county.nunique() != 47:
            raise ValueError('Require 47 unique county polygons')
        self.min_n, self.min_effective_n = min_n, min_effective_n
        self.estimates = pd.DataFrame()

    def run(self):
        specs = {'finaccess_2024': DescriptiveAnalyzer.FINACCESS,
                 'khs_individual_2023_24': DescriptiveAnalyzer.KHS_INDIVIDUAL,
                 'khs_household_2023_24': DescriptiveAnalyzer.KHS_HOUSEHOLD}
        records = []
        for source, variables in self.INDICATORS.items():
            if source not in self.prepared:
                continue
            frame = self.prepared[source]
            base = DescriptiveAnalyzer._base(frame)
            if (base & frame.county.isna()).any():
                raise ValueError(f'{source}: adult/household county is missing')
            unmatched = set(frame.loc[base,'county']) - set(self.boundaries.county)
            if unmatched:
                raise ValueError(f'{source}: unmatched county names: {sorted(unmatched)}')
            for variable, label, valid_codes, positive_codes, period in specs[source]:
                if variable not in variables:
                    continue
                national = DescriptiveAnalyzer._estimate(frame, base, variable, valid_codes, positive_codes)
                for county in self.boundaries.county:
                    estimate = DescriptiveAnalyzer._estimate(frame, base & frame.county.eq(county),
                                                              variable, valid_codes, positive_codes)
                    ok = (estimate['valid_n'] >= self.min_n and
                          estimate['kish_effective_n'] >= self.min_effective_n)
                    records.append(dict(source=source, indicator=variable, label=label, county=county,
                        reference_period=period, national_percent=national['weighted_percent'],
                        gap_pp=estimate['weighted_percent']-national['weighted_percent'],
                        screen_pass=ok, **estimate))
        self.estimates = pd.DataFrame(records)
        return self.estimates.copy()
