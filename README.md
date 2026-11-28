# Treatment records and postprandial glucose forecasting in insulin-treated type 2 diabetes

Research software, analysis settings and aggregate results for the study of treatment records and postprandial glucose forecasting. The historical analysis code and results are in `historical/`. The exploratory record-availability and regimen analyses are in `followup/`. The historical hypothesis labels H5–H8 correspond to H1–H4 in the article. Scenario S1 evaluates new participants and S2 uses first-day personalisation.

## Data sources

- [ShanghaiT2DM and ShanghaiT1DM, figshare version 5](https://doi.org/10.6084/m9.figshare.21600933.v5), released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). MD5 `4bfb61cfa506b48155fd9e841ee48e21`.
- [USDA FoodData Central FNDDS, October 2024 CSV archive](https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_survey_food_csv_2024-10-31.zip). SHA-256 `5ccc25ec2777a8982fbb61378a42f415316173eb11e48c9a8ba4cb19f5a4f29c`.

Download the source archives independently into a local `inputs/` directory. During reproduction, keep source records, generated fold assignments, predictions and other participant-level outputs in the local working directories.

## Reproduce the follow-up

Use Python 3.12 and the dependencies in `historical/requirements.txt` plus `pyarrow`, `openpyxl` and `xlrd`. Install `pytest` to run the tests. The fitted follow-up used the versions listed in `followup/results/environment.json`. The commands below are for PowerShell from the repository root.

```powershell
python ./historical/prepare_m2_public_inputs.py --shanghai ./inputs/diabetes_datasets.zip --fndds ./inputs/FoodData_Central_survey_food_csv_2024-10-31.zip --with-transfer
python -m pytest ./historical/tests/test_m2_insulin.py
./followup/run_m2_followup.ps1 -Repo ./historical -Processed ./historical/data/processed -Archive ./inputs/diabetes_datasets.zip -RunFolder ./local_run
python ./followup/audit_regimen.py --repo ./historical --scratch ./local_run/data/processed --events ./historical/data/processed/shanghai_insulin_events.parquet --tabular-results ./local_run/aggregate/tabular_effects.csv --output ./local_run/aggregate
```

## Results

- The primary comparison is the 60-minute H5 row in `historical/results/m2/m2_tests.csv`.
- Follow-up estimates and confidence intervals are in `followup/results/tabular_effects.csv`, `ode_effects.csv` and `weight_matched_effects.csv`.
- Table S11 was aggregated from archived held-out errors in the same five folds. Its release tables are `followup/results/archived_regimen_crosscheck.csv` and `archived_regimen_heterogeneity.json`.

## License and citation

See [LICENSE](LICENSE) for the MIT license applicable to this software and associated documentation. The original datasets have their own terms as identified above. Cite release v1.0.1 using [CITATION.cff](CITATION.cff). `SHA256SUMS.json` lists each file digest in the release.
