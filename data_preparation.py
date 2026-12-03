"""Prepare source-specific DPI variables; no estimation or cross-survey merging."""
from __future__ import annotations

from pathlib import Path
import json
import re

import numpy as np
import pandas as pd

from dataloader import SurveyData


class DataPreparer:
    """Keep all source rows, selected raw codes, derived variables and audit flags.

    No global missing-code rule is used: e.g. FinAccess S7=1 and Afrobarometer
    education=9 are substantive responses. Each field has its own valid codes.
    The primary adult domain is age >=18. Outcome eligibility is source-specific.
    """

    COUNTIES = (
        'Mombasa', 'Kwale', 'Kilifi', 'Tana River', 'Lamu', 'Taita Taveta',
        'Garissa', 'Wajir', 'Mandera', 'Marsabit', 'Isiolo', 'Meru',
        'Tharaka Nithi', 'Embu', 'Kitui', 'Machakos', 'Makueni', 'Nyandarua',
        'Nyeri', 'Kirinyaga', "Murang'a", 'Kiambu', 'Turkana', 'West Pokot',
        'Samburu', 'Trans Nzoia', 'Uasin Gishu', 'Elgeyo Marakwet', 'Nandi',
        'Baringo', 'Laikipia', 'Nakuru', 'Narok', 'Kajiado', 'Kericho', 'Bomet',
        'Kakamega', 'Vihiga', 'Bungoma', 'Busia', 'Siaya', 'Kisumu', 'Homa Bay',
        'Migori', 'Kisii', 'Nyamira', 'Nairobi City',
    )

    def __init__(self, surveys: dict[str, SurveyData],
                 output_directory: str | Path | None = None) -> None:
        self.surveys = surveys
        self.output_directory = Path(output_directory) if output_directory else None
        self.tables: dict[str, pd.DataFrame] = {}
        self._dictionary: list[dict] = []
        self._coding: list[dict] = []
        self.summary = pd.DataFrame()
        self.missingness = pd.DataFrame()
        self.variable_dictionary = pd.DataFrame()
        self.coding_audit = pd.DataFrame()

    @staticmethod
    def _key(value) -> str:
        key = re.sub(r'[^a-z0-9]', '', str(value).casefold())
        if key.endswith('county'):
            key = key[:-6]
        return {'nairobi': 'nairobicity', 'homabay': 'homabay',
                'wpokot': 'westpokot', 'makweni': 'makueni', 'transzoia': 'transnzoia'}.get(key, key)

    @classmethod
    def county_names(cls, values: pd.Series) -> pd.Series:
        lookup = {cls._key(c): c for c in cls.COUNTIES}
        return values.map(lambda v: lookup.get(cls._key(v), pd.NA) if pd.notna(v) else pd.NA).astype('string')

    def _start(self, name: str) -> None:
        self.name = name
        self.survey = self.surveys[name]
        self.columns = {str(c).casefold(): c for c in self.survey.frame}
        self.frame = pd.DataFrame(index=self.survey.frame.index)
        self.frame['source_row_index'] = np.arange(len(self.frame))

    def _raw(self, source: str) -> pd.Series:
        col = self.columns.get(source.casefold())
        if col is None:
            raise KeyError(f'{self.name}: required variable {source!r} is absent')
        raw = self.survey.frame[col]
        self.frame['raw__' + col] = raw.copy()
        return raw

    def _add(self, target: str, source: str, valid=None, mapping=None,
             note: str = '') -> pd.Series:
        raw = self._raw(source)
        numeric = pd.to_numeric(raw, errors='coerce').replace([np.inf, -np.inf], np.nan)
        clean = numeric.where(numeric.isin(valid)) if valid is not None else numeric
        if mapping is not None:
            clean = clean.map(mapping)
        self.frame[target] = clean
        col = self.columns[source.casefold()]
        self._dictionary.append(dict(source=self.name, variable=target, source_variable=col,
            source_label=self.survey.variable_labels.get(col, ''),
            valid_codes=json.dumps(list(valid)) if valid is not None else '',
            mapping=json.dumps(mapping) if mapping is not None else '', note=note))
        self._coding.append(dict(source=self.name, source_variable=col, variable=target,
            source_nonmissing=int(raw.notna().sum()), prepared_nonmissing=int(clean.notna().sum()),
            audit_note='Code exclusions may include structural not-applicable, nonresponse or out-of-range codes; not necessarily errors',
            excluded_by_code_rule=int((raw.notna() & clean.isna()).sum())))
        return clean

    def _derived(self, target: str, values: pd.Series, sources: str, note: str) -> None:
        self.frame[target] = values
        self._dictionary.append(dict(source=self.name, variable=target,
            source_variable=sources, source_label='', valid_codes='', mapping='', note=note))

    def _base(self, age: str, weight: str, county: str | None = None,
              sex: str | None = None, urban: str | None = None,
              female_code: int = 2, urban_code: int = 2) -> None:
        age_values = self._add('age', age, range(0, 121), note='Age in completed years; other codes missing')
        self._derived('adult', age_values.ge(18), age, 'Age 18+; unknown ages are not in adult domain')
        weights = self._add('survey_weight', weight)
        self._derived('valid_weight', weights.gt(0) & np.isfinite(weights), weight,
                      'Finite positive weight; original raw weight retained')
        if sex:
            self._add('female', sex, [1, 2], {1: float(female_code == 1), 2: float(female_code == 2)})
        if urban:
            self._add('urban', urban, [1, 2], {1: float(urban_code == 1), 2: float(urban_code == 2)})
        if county:
            raw = self._raw(county)
            col = self.columns[county.casefold()]
            labels = self.survey.value_labels.get(col, {})
            codes = pd.to_numeric(raw, errors='coerce')
            if labels:
                names = raw.map(labels)
            elif codes.notna().all():
                names = codes.map(dict(enumerate(self.COUNTIES, start=1)))
            else:
                names = raw
            self._derived('county', self.county_names(names), county,
                'County names standardised; numeric KHS codes follow KNBS county order 1–47')
            if (raw.notna() & self.frame.county.isna()).any():
                raise ValueError(f'{self.name}: unrecognised county codes/names')

    def _disability(self, fields: list[str]) -> None:
        domains = pd.concat([self._add('difficulty_' + str(i+1), v, [1, 2, 3, 4])
                             for i, v in enumerate(fields)], axis=1)
        result = pd.Series(np.nan, index=self.frame.index)
        result.loc[domains.notna().all(axis=1)] = 0.
        result.loc[domains.ge(3).any(axis=1)] = 1.
        self._derived('functional_disability', result, ', '.join(fields),
            'At least one domain at 3/4; zero requires all six domains observed below 3')

    def _finaccess(self, year: int) -> None:
        current = year == 2024
        self._base('A18' if current else 'A19', 'indWeight' if current else 'IndWeight',
                   'county', 'Sex' if current else 'gender', 'A08' if current else 'A9')
        self._add('cluster_id', 'A07' if current else 'ClusterNo')
        self._add('education_category', 'Education' if current else 'education', [1, 2, 3, 4, 5],
                  note='Nominal category; retains Other=5; no linear trend imposed')
        self._add('wealth_quintile', 'Quintiles' if current else 'quintile', range(1, 6))
        phone = self._add('phone_access_category', 'S1', [1, 2, 3, 4])
        self._derived('phone_access', phone.map({1: 1., 2: 1., 3: 1., 4: 0.}), 'S1', 'Owned or borrowed phone access')
        self._derived('phone_owned', phone.map({1: 1., 2: 1., 3: 0., 4: 0.}), 'S1', 'Personal ownership, including shared use')
        self._add('internet_phone', 'S2__1', [0, 1], note='Feature of available phone; no phone access (S1=4) is coded 0; unknown stays missing')
        self.frame.loc[phone.eq(4), 'internet_phone'] = 0.
        freq = self._add('internet_frequency_category', 'S3', range(1, 7),
                         note='Nominal; code 6 Other is not placed on an ordered scale')
        internet = freq.isin([1, 2, 3, 4, 6])
        self._derived('internet_user', freq.map({1: 1., 2: 1., 3: 1., 4: 1., 5: 0., 6: 1.}), 'S3',
            '2024 has no explicit recall period here; 2021 source label references four weeks')
        source = 'S5__4' if current else 'S5__6'
        response = self._add('government_service_response', source, [0, 1])
        self._derived('routing_inconsistency', freq.eq(5) & response.notna(), 'S3, ' + source,
                      'Never Internet users with an S5 response; excluded from conditional outcome')
        eligible = self.frame.adult & internet
        self._derived('outcome_eligible', eligible, 'age, S3', 'Adult Internet-user routing domain; independent of response validity')
        self._derived('government_service_use', response.where(eligible), source,
            'Reported government-service use among routed adults; not successful completion')
        self._add('mobile_money_current_own_name', 'C1_10' if current else 'C1_9', [1, 2, 3],
                  {1: 1., 2: 0., 3: 0.}, note='Current use in own name, not merely registration')
        if current:
            for target, src in [('touchscreen_phone', 'S2__2'), ('app_capable_phone', 'S2__3')]:
                self._add(target, src, [0, 1], note='No phone access (S1=4) is coded 0; unknown stays missing')
                self.frame.loc[phone.eq(4), target] = 0.
            self._add('network_quality_category', 'S6', [1, 2, 3], note='Reported coverage quality, not measured coverage')
            for i, target in enumerate(['online_transaction_skill', 'mobile_money_skill', 'sms_skill', 'ussd_skill', 'app_skill'], start=1):
                self._add(target, f'S7_{i}', [1, 2, 3, 4], note='Self-report; code 1 is substantive lack of capability')
            self._add('national_id', 'U22__1', [0, 1], note='ID possession, not digital authentication')
            self._add('scam_contact_frequency', 'S8', [1, 2, 3], note='Past 12 months; not platform security performance')
            self._disability(['A24i', 'A24ii', 'A24iii', 'A24iv', 'A24v', 'A24vi'])

    def _khs_individual(self) -> None:
        self._base('b05_years', 'inw', 'a01', 'b04')
        self._add('residence_code', 'resid', [1, 2], note='Unlabelled public-use codes retained; no residence labels inferred')
        for src, target in [('b14_1', 'phone_owned'), ('b14_2', 'phone_used'),
                            ('b14_3', 'internet_use_3m'), ('b14_4', 'computer_use_3m')]:
            self._add(target, src, [0, 1], note='Preceding three months; adult comparisons use adult flag')
        self._derived('phone_use_nonowner_eligible', self.frame.phone_owned.eq(0),
                      'b14_1', 'Observed follow-up routing: b14_2 applies to non-owners; missing owner responses are not No')
        self._add('education_detail_code', 'b13', list(range(1, 46)) + [96, 98, 99],
                  note='Preserve grade categories; 98=None, 99=Never attended, 97=unknown excluded')
        self._disability([f'b08_{i}' for i in range(1, 7)])
        self._derived('analysis_domain', self.frame.adult & self.frame.valid_weight,
                      'age, inw', 'Adult individual domain; each indicator retains own nonresponse')

    def _khs_household(self) -> None:
        self._add('survey_weight', 'hhweight')
        self._derived('valid_weight', self.frame.survey_weight.gt(0) & np.isfinite(self.frame.survey_weight),
                      'hhweight', 'Household weight; no adult age restriction')
        codes = pd.to_numeric(self._raw('a01'), errors='coerce')
        self._derived('county', codes.map(dict(enumerate(self.COUNTIES, start=1))).astype('string'),
                      'a01', 'KNBS county code order 1–47')
        if self.frame.county.isna().any():
            raise ValueError('KHS household county code not recognised')
        for src, target in [('c13__1', 'fixed_internet'), ('c13__2', 'mobile_internet'), ('c13__3', 'computer_device')]:
            self._add(target, src, [0, 1], note='Household indicator, not individual use')
        pair = self.frame[['fixed_internet', 'mobile_internet']]
        any_internet = pd.Series(np.nan, index=self.frame.index)
        any_internet.loc[pair.notna().all(axis=1)] = 0.
        any_internet.loc[pair.eq(1).any(axis=1)] = 1.
        self._derived('any_internet', any_internet, 'c13__1, c13__2',
                      'Either fixed or mobile Internet; do not use missing values in derived source internet field as No')

    def _afrobarometer(self) -> None:
        self._base('Q1', 'withinwt_hh', 'REGION', 'Q101', 'URBRUR', urban_code=1)
        self._add('education_category', 'Q96', range(10), note='Postgraduate=9 is substantive; 98/99 missing')
        for src, target in [('Q90D', 'computer_owned'), ('Q90F', 'phone_owned'), ('Q90G', 'mobile_money_account')]:
            self._add(target, src, [0, 1, 2], {0: 0., 1: 0., 2: 1.}, note='Personal ownership; household-only ownership is separate in raw code')
        self._add('own_phone_internet', 'Q90H', [0, 1], note='Not applicable for non-owners stays missing')
        for src, target in [('Q90I', 'phone_frequency'), ('Q90J', 'internet_frequency')]:
            self._add(target, src, range(5))
        main_use = self._add('main_phone_activity', 'Q90H1_KEN', range(6))
        self._derived('egovernment_main_phone_activity', main_use.map({0: 0., 1: 0., 2: 0., 3: 0., 4: 1., 5: 0.}),
                      'Q90H1_KEN', 'Government service is MAIN activity; zero does not mean never uses it')
        self._add('main_phone_challenge', 'Q90H2_KEN', range(1, 7),
                  note='Single main challenge; not a multiple-response inventory of all barriers')
        for prefix, target in [('Q40', 'health'), ('Q44', 'identity_document'), ('Q45', 'police')]:
            contact = self._add(target + '_contact', prefix + 'A', [0, 1])
            difficulty = self._add(target + '_difficulty', prefix + 'B', [1, 2, 3, 4])
            self.frame[target + '_difficulty'] = difficulty.where(contact.eq(1))
        for src, target in [('EA_SVC_A', 'area_electricity'), ('EA_SVC_D', 'area_mobile_service')]:
            self._add(target, src, [0, 1], note='Field-team area observation; not national platform performance')
        poverty = pd.concat([self._add('deprivation_' + x, 'Q7' + x, range(5)) for x in 'ABCDE'], axis=1)
        self._derived('lived_poverty_index', poverty.mean(axis=1).where(poverty.notna().all(axis=1)),
                      'Q7A–Q7E', 'Mean 0–4; all five valid responses required')
        self._derived('analysis_domain', self.frame.adult & self.frame.valid_weight,
                      'Q1, withinwt_hh', 'Adult descriptive domain; service difficulty additionally requires contact')

    def _findex(self) -> None:
        self._base('age', 'wgt', sex='female', female_code=1)
        self._add('education_category', 'educ', [1, 2, 3])
        self._add('income_quintile', 'inc_q', range(1, 6), note='Household income quintile; not FinAccess wealth quintile')
        self._add('phone_access', 'con1', [1, 2], {1: 1., 2: 0.})
        phone = self._add('phone_type', 'con9', [1, 2], note='1 smartphone; 2 basic phone; routing to phone users')
        recent7 = self._add('internet_last_7d', 'con24', [1, 2], {1: 1., 2: 0.})
        recent3 = self._add('internet_last_3m_followup', 'con25', [1, 2], {1: 1., 2: 0.},
                            note='Skipped when CON24=Yes; missing follow-up is not No')
        recent = pd.Series(np.nan, index=self.frame.index)
        recent.loc[recent7.eq(0) & recent3.eq(0)] = 0.
        recent.loc[recent7.eq(1) | recent3.eq(1)] = 1.
        self._derived('internet_use_3m', recent, 'con24, con25', 'Combined routing-aware Internet indicator; DK/refusal stay missing')
        eligible = self.frame.adult & (phone.eq(1) | recent.eq(1))
        response = self._add('government_online_response', 'con30g', [1, 2], {1: 1., 2: 0.})
        self._derived('outcome_eligible', eligible, 'age, con9, con24, con25', 'Adult smartphone users OR recent Internet users')
        self._derived('government_online_engagement', response.where(eligible), 'con30g',
                      'Past 3 months: services OR information search; separate from FinAccess outcome')
        self._derived('routing_inconsistency', response.notna() & ~(phone.eq(1) | recent.eq(1)),
                      'con30g, con9, con24, con25', 'Recorded outcome outside documented routing domain')
        for prefix in ['con2', 'con31']:
            letters = 'ABCDEFG' if prefix == 'con2' else 'ABCDEFGH'
            for letter in letters:
                self._add(prefix + letter.lower(), prefix + letter.lower(), [1, 2], {1: 1., 2: 0.},
                          note='Reason for no phone (CON2) or no smartphone (CON31); conditional on source routing')

    def run(self) -> dict[str, pd.DataFrame]:
        self.tables, self._dictionary, self._coding = {}, [], []
        handlers = {'finaccess_2024': lambda: self._finaccess(2024),
                    'finaccess_2021': lambda: self._finaccess(2021),
                    'khs_individual_2023_24': self._khs_individual,
                    'khs_household_2023_24': self._khs_household,
                    'afrobarometer_2024': self._afrobarometer, 'findex_2024': self._findex}
        summaries, missing = [], []
        for name in self.surveys:
            if name not in handlers:
                raise KeyError(f'No preparation rules for {name}')
            self._start(name)
            handlers[name]()
            if 'adult' in self.frame:
                self._derived('adult_weight_domain', self.frame.adult & self.frame.valid_weight,
                    'age, survey_weight', 'Adult domain with valid weight; not a complete-case model sample')
            self.tables[name] = self.frame.copy()
            record = dict(source=name, source_rows=len(self.survey.frame), prepared_rows=len(self.frame),
                          valid_weight_rows=int(self.frame.valid_weight.sum()))
            for flag in ['adult', 'outcome_eligible', 'routing_inconsistency']:
                if flag in self.frame:
                    record[flag + '_rows'] = int(self.frame[flag].sum())
            if 'outcome_eligible' in self.frame:
                outcome = 'government_service_use' if name.startswith('finaccess') else 'government_online_engagement'
                record['valid_outcome_adult_weight_rows'] = int((self.frame[outcome].notna() & self.frame.valid_weight).sum())
            summaries.append(record)
            domains = {'all_records': pd.Series(True, index=self.frame.index)}
            if 'adult' in self.frame:
                domains['adults'] = self.frame.adult
            if 'outcome_eligible' in self.frame:
                domains['outcome_eligible'] = self.frame.outcome_eligible
            for domain, mask in domains.items():
                subset = self.frame.loc[mask]
                for c in subset:
                    if not c.startswith('raw__'):
                        missing.append(dict(source=name, domain=domain, variable=c, rows=len(subset),
                            missing_rows=int(subset[c].isna().sum()),
                            missing_percent=100*subset[c].isna().mean()))
        self.summary = pd.DataFrame(summaries)
        self.missingness = pd.DataFrame(missing)
        self.variable_dictionary = pd.DataFrame(self._dictionary)
        self.coding_audit = pd.DataFrame(self._coding)
        if self.output_directory:
            self.output_directory.mkdir(parents=True, exist_ok=True)
            for name, frame in self.tables.items():
                frame.to_csv(self.output_directory / f'{name}_prepared.csv', index=False)
            for name, table in [('sample_audit', self.summary), ('missingness', self.missingness),
                                ('variable_dictionary', self.variable_dictionary), ('coding_audit', self.coding_audit)]:
                table.to_csv(self.output_directory / f'{name}.csv', index=False)
        return dict(self.tables)

    def prepare_population(self, population: pd.DataFrame) -> pd.DataFrame:
        """Standardise county keys; retain source columns and both census years."""
        if 'County' not in population or 2019 not in population:
            raise ValueError('Expected County and numeric 2019 column from county_pop.xlsx')
        result = population.copy()
        result['county'] = self.county_names(result['County'])
        result['population_2019'] = pd.to_numeric(result[2019], errors='coerce')
        if len(result) != 47 or result.county.isna().any() or result.county.duplicated().any():
            raise ValueError('County population must have 47 unique recognised counties')
        if not np.isfinite(result.population_2019).all() or not result.population_2019.gt(0).all():
            raise ValueError('Invalid 2019 county population')
        return result

    def prepare_boundaries(self, boundaries, name_column: str | None = None):
        """Add standard county names without changing geometry or projection."""
        if name_column is None:
            fields = {str(c).casefold(): c for c in boundaries.columns}
            name_column = next((fields[c] for c in ('county', 'county_name', 'county_nam',
                'name_1', 'adm1_en', 'shapename', 'name') if c in fields), None)
        if name_column not in boundaries.columns:
            raise ValueError(f'County name column required; available: {list(boundaries.columns)}')
        result = boundaries.copy()
        original = result[name_column].copy()
        result['county'] = self.county_names(original)
        if len(result) != 47 or result.county.isna().any() or result.county.duplicated().any():
            raise ValueError('Boundaries must contain 47 unique recognised county names')
        if self.output_directory:
            pd.DataFrame({'county_source': original, 'county': result.county}).to_csv(
                self.output_directory / 'boundary_county_crosswalk.csv', index=False)
        return result
