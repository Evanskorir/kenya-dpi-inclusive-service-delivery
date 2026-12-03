# Kenya DPI paper: complete runner for implemented analyses

Extract all Python files from this ZIP into the project root, alongside the existing `data` folder. Replace same-named earlier versions; the bundle supplies a consistent set of connected classes. No source data are included.

```bash
python -m pip install -r requirements.txt
python main.py
```

The default is the full workflow, not the most recently discussed individual stage. All generated files are PDFs under `output/<source>/<method>/`. No PNG, CSV, Excel, raw-data, audit or fitted-model files are exported. Numerical frames and fitted objects remain in the dictionary returned by `main()` / `PaperRunner.run()`.

## Architecture

- `dataloader.py`: source-file loading only; original tables/codes and metadata retained.
- `geographic_loader.py`: loads county polygons, county registry and available per-county JSON coordinate records. Polygons construct spatial weights; supporting JSON records do not replace them.
- `data_preparation.py`: source-specific preparation, called once with no export directory.
- `paper_runner.py`: calls the implemented classes in order, reusing loaded/prepared data and the common regression sample.
- `main.py`: argument parsing, creates the runner and calls `run()`; only `main()` and its execution guard.
- `paper_tables.py`: paginated PDF export of numerical result frames.

Existing survey, regression, RF, spatial, Findex barrier and Afrobarometer service classes are included. Their denominator definitions and principal model specification are retained. The descriptive renderer now exports source-organised PDFs rather than the old mixed PNG/PDF folder.

## Eight connected stages

| Stage | Source/classes | What is generated |
|---|---|---|
| `descriptive` | All loaded surveys; `DescriptiveAnalyzer` | Source-specific national capability/use tables and figures; FinAccess group comparisons, gaps and reported skills |
| `spatial` | FinAccess 2024 and KHS; `CountySpatialAnalyzer`, `MoranLISAAnalyzer`, `DPICountyMapPlotter` | County capability maps, Global Moran figures/tables, exploratory LISA maps/tables and screened county estimates |
| `ca` | CA PDF and KNBS 2019 population; `CAAccessGapAnalysis` | Extracted Table 4-5 county-burden table, ranked unserved population, county burden map and list of non-listed counties |
| `logistic` | FinAccess 2024; `RegressionStage` and its preparation/VIF/model/plot classes | M1–M4 plots, exact coefficient/effect tables, combined nested-model table, common-sample counts, VIF/GVIF and publication panels |
| `randomforest` | Same full FinAccess predictor/sample definition; `ComplementaryRandomForest` | Held-out ROC and comparison table, permutation importance, exact metrics, importance and tuning tables |
| `barriers` | Updated Findex; `FindexBarrierAnalysis` | Phone/smartphone/ID resource-reason plots, source-specific denominators, subgroup tables and supported comparison heatmaps |
| `services` | Afrobarometer; `AfrobarometerServiceAnalysis` | Contact/request table, conditional difficulty table/plots, response distribution and subgroup tables |
| `sensitivity` | FinAccess; `RegressionSensitivityAnalysis` | Same-sample reduced-skills comparison, factor/block joint Wald tests, three-knot restricted age spline and its nonlinearity test |

The runner defaults to all eight stages. It does not silently report completion when a class fails; it identifies the failed stage, and previously generated PDFs may remain. Fix the input/problem and rerun the stage as needed. Spatial indicators failing sample/network requirements remain explicitly untested in the numerical output, rather than being assigned nonsignificant results.

## Commands

```bash
# Full paper run, default 9,999 spatial permutations
python main.py

# Explicit full run with reproducible seed
python main.py --stages all --permutations 9999 --seed 20261121

# Selected stages, still using the same loading/preparation workflow
python main.py --stages descriptive barriers services
python main.py --stages logistic randomforest sensitivity
python main.py --stages spatial ca

# Different project/output directories
python main.py --project-root /path/to/project --output-directory /path/to/project/output
```

A 99-permutation run is suitable for testing wiring and generating draft checks only. Use the default 9,999 permutations for paper spatial results. Local p-values remain exploratory/unadjusted at 0.05; BH-adjusted results are retained in returned spatial frames for sensitivity. Do not relax significance thresholds to obtain more clusters.

The default expects the five core surveys: FinAccess 2024, KHS household and individual files, Afrobarometer and updated Kenya Findex. FinAccess 2021 is an optional historical descriptive source and is included when available. A missing updated Findex file fails early rather than silently skipping a requested source. All source files are loaded once; rerunning selected stages still uses the shared study-loading pipeline.

## Expected input layout

```text
data/
  raw/
    afrobarometer_2024/afrobarometer_kenya_r10_2024.sav
    finaccess_2024/2024_Finaccess_Publicdata.dta
    finaccess_2021/finaccess_2021_weighted.sav
    khs_2023_24/Household_Information_Data.dta
    khs_2023_24/Individual_Data.dta
    findex_2024/Findex_Microdata_2025_updateKenya.dta
    kenya_counties.geojson
    counties.json
    county_pop.xlsx
    Voice and Data Access Gap Report 2021.pdf
  coordinates/
    baringo.json
    bomet.json
    ...
```

The included DataLoader retains its existing supported filename alternatives. GeographicDataLoader also accepts the documented alternative county-boundary/registry locations. If files differ, use its constructor paths or the runner's `input_paths` mapping through Python, rather than altering analytical code.

## Output organisation and paper selection

```text
output/
  finaccess_2024/
    descriptive/       # national capabilities, inclusion-group differences, skills
    county_maps/       # mapped values and county estimate tables
    moran/             # global plots and numerical tables
    lisa/              # exploratory maps and local numerical tables
    logistic/          # M1–M4, common-sample counts, combined OR table
    participation/     # full-model panels and marginal-effect tables
    vif/               # collinearity diagnostics
    random_forest/     # predictive comparison, ROC, importance and tuning tables
    sensitivity/       # reduced skills, joint tests, age spline
  finaccess_2021/descriptive/
  khs_individual_2023_24/{descriptive,county_maps,moran,lisa}/
  khs_household_2023_24/{descriptive,county_maps,moran,lisa}/
  findex_2024/{descriptive,barriers}/
  afrobarometer_2024/{descriptive,service_difficulties}/
  ca_2021/access_gaps/
  paper/summary/
```

`paper/summary/paper_output_index.pdf` lists PDFs touched by that run, not every stale file already present in the output folder. `completed_stages.pdf` records successful stages. `scope_and_remaining_work.pdf` identifies analytical limits and requirements not implemented in the supplied classes. Rerunning subsets can replace this last-run index; existing source PDFs are not deleted.

For Objective 1, select national capability/group tables, KHS Internet county maps and principal Global Moran results; CA burden offers separate infrastructure evidence. For Objective 2, use the combined M1–M4 table, selected full-model participation panels and RF comparison. For Objective 3, select Findex resource-reason figures and the Afrobarometer four-category service-experience chart, discussing these as distinct evidence streams. Put detailed county/local tables, VIF and sensitivity outputs in the appendix. Generating an output does not imply every output belongs in the paper.

Plot titles, source statements and denominator notes should be placed in manuscript captions; the figures do not insert generic top/bottom statements. Internal headings, legends, colour bars, county keys and axis labels remain for interpretation.

## Important measurement boundaries

- KHS households and individuals retain different units. Individual estimates concern adults 18+; household estimates are not adult participation rates. Phone use follow-up is conditional on non-ownership.
- FinAccess government-service use is conditional on eligible adult Internet users, not all adults; reported use is not service completion. M1–M4 use the same full-model complete cases.
- Findex government engagement includes government information search, has a three-month reference period and a different eligible population. It is not numerically interchangeable with FinAccess. Findex resource reasons do not establish government-service non-use causes.
- Afrobarometer public-service difficulty is conditional on service contact/seeking. Different services have different eligible populations; there is no direct digital-channel identification or measure of unmet need among non-seekers.
- Most descriptive/barrier tables provide weighted point estimates, without full survey-design uncertainty. Kish effective n is not a full design effect; subgroup screens are presentation rules, not significance tests.
- Institutional interoperability, system reliability, successful transactions and causal impacts are not measured by these household indicators. They remain contextual concepts.

## CA source treatment

The CA class parses the original Table 4-5, verifies 25 county rows and 274 candidate locations, and uses county row values without silent correction. The row unserved-population sum is 635,114, whereas the printed total is 635,111. Listed classification columns sum to 206 micro, 23 small and 35 macro entries; Garissa's classification sum differs from its candidate count. These differ from the printed totals and other parts of the report. The pipeline does not manufacture a corrected classification or plot a reconciled micro/small/macro breakdown.

The burden indicator is reported addressable unserved persons per 1,000 KNBS 2019 county residents. It combines 2021 report counts with a 2019 denominator and is not an official coverage percentage. Counties absent from the table are labelled Not listed, never zero gap. The map uses fixed bins 0–<10, 10–<25, 25–<50, 50–<100 and 100+ persons per 1,000, and a 47-county numeric name key. These are explicitly chosen presentation bins, not an assertion that the old QGIS project used those classes.

## Sensitivity implementation

The reduced-skills model retains the original complete-case sample while excluding mobile-money/SMS/USSD task indicators and keeping online-transaction/app tasks. Changes in common-term ORs are descriptive specification checks, not formal tests of mediation or model-to-model coefficient differences. The full specification is not overwritten by this check.

Joint Wald tests use the existing stratified PSU coefficient covariance and its design degrees of freedom. They cover each factor and the resources, identification/payment and skills blocks. The three-knot restricted cubic spline adds one nonlinear basis to linear age, using survey-weighted 10th/50th/90th-percentile knots; it tests that nonlinear coefficient jointly against zero. Age basis coefficients are not stand-alone age effects, and no linear-age AME is produced for the spline fit. These checks do not prove absence of unmeasured confounding or validate all model assumptions.

## Scope of completion

This runner connects every analysis class implemented in this conversation and adds the CA and sensitivity stages described above. It is not a claim that every proposed analysis in every draft version is already implemented. In particular, the draft's separate complementary Findex government-engagement logistic model is not among the supplied model classes; Findex is included here through descriptives and resource barriers. Final source-specific inference, figure selection and institutional/policy interpretation remain part of writing and review. The scope PDF makes this visible instead of silently reporting all draft requirements as complete.

## Validation

The bundle was checked with the supplied six surveys, the 47-county polygons/registry, population workbook and original CA PDF. The full end-to-end wiring check used 99 spatial permutations. Separate checks verified CA row extraction, non-listed counties and common-sample reduced-skills/age-spline fits. The production default remains 9,999 permutations. No per-county coordinate JSON files were attached in the test workspace; their available-file loading path remains connected and the test used the original national polygon geometry for spatial weights.
