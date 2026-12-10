# British Columbia distributed AI / Wonder Valley — V5 flat reproduction update

**Additive, namespaced patch.** All files in this ZIP belong directly in the repository root; no folder structure or previous commit is required to run this V5 model. Existing historical files need not be renamed, deleted or restored. The V5 prefix prevents collisions with the earlier flat numbered research files. This is a fixed-build replay of prepared research inputs, not a fresh raw-data download, optimisation, AC network study or complete lifecycle assessment.

## Run (Windows PowerShell / Command Prompt)

Extract all files into the existing repository root, not into a new subdirectory. With Python installed, run:

```
python -m pip install -r V5_requirements.txt
python V5_verify.py
python V5_run_all.py
```

On systems where Python 3 is named `python3`, substitute that executable. All stages resolve paths relative to their own file location. `V5_run_all.py` sequentially executes the commercial model, population ledger, four inherited unit tests, detailed hourly replay, 30 other scenarios, economic reconciliation, new comparator sensitivities, eight figures and final validation. It writes namespaced V5 outputs only. No network access is needed. The detailed hourly CSV generation can be the slowest step. Allow enough disk space for generated files. Tested individually on Python 3.13, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, Numba 0.65.1, Matplotlib 3.10.8, Pillow 12.3.0 and pyproj (see validation record). Install compatible dependencies as a set; package resolution varies by Python/platform.

`V5_verify.py` checks the distribution's SHA-256 manifest before execution. Generated CSVs/TIFFs may not be byte-identical across scientific library versions; `V5_validate.py` checks model invariants and historical numerical regression after execution. Do not treat an output hash difference alone after replay as a failed numerical replication.

## Inputs and outputs

- V5_model_inputs.npz, V5_grid_access.npz and V5_weather_qc_hourly.csv.gz are copied unchanged from the recovered prepared NOV8_06 input archive. Bus/branch CSVs and reference build JSON likewise use recovered source bytes. The population ledger and municipal proxy coordinates are extracted from original baseline source. V5_evidence_model.py adapts the original dispatch kernel for flat root paths and retains its exact fuel constants; the unused historical optimiser is not part of this adapter. Original tests are adapted for the flat paths. The original source archive is retained separately in the unchanged V4 archive, not replaced by this patch.
- V5_hourly_*.csv.gz: eight detailed 140,160-hour replays over 2010–2025; V5_hourly_summary.csv and V5_hourly_annual.csv summarise them. V5_historical_and_map_*.csv: 30 additional fixed-build runs.
- V5_integrated_cost_carbon_sensitivity.csv, V5_map_sizing_economic_sensitivity.csv: unchanged numerical V4 reconciliation logic, re-executed from flat paths.
- V5_capture_sensitivity.csv: hypothetical 100% direct-stack CCS endpoint from the same 90%/95% linear penalty/methane convention; 7 matched scenarios including mapped size. Upstream methane remains, and no new avoided heat credit is added.
- V5_firming_cost_sensitivity.csv: 144 combinations (6 portfolio/size cases × 2 peak bases × 4 utilisations × 3 capex cases); additional capital only, not an engineering adequacy or total cost calculation. V5_water_sensitivity.csv: generation-only conditional water screens against stated licensed supply, not measured withdrawals or consumption.
- V5_Figure_*.tif: eight 600-dpi journal images. Figure 8 uses WGS84 town-centre proxies, projected to a local azimuthal equidistant grid. The nominal 100-km scale is checked against an ellipsoidal geodesic. Conceptual links are not surveyed routes; hydro anchor locations are omitted rather than invented.

## Data availability / redistribution

Prepared inputs originate in earlier author research (2010–2025 weather, grid and modeled arrays). This candidate reproducibility bundle omits the original raw-source download archive, identifying correspondence, branded marks and author title page. The author must confirm underlying provider licences, repository redistribution permissions and reviewer anonymity before any public or reviewer upload. No licence is granted here on third-party material, no DOI or new Git commit is asserted, and this distribution does not establish operational reliability, achieved CCS or commercial profitability. All original source documents and history remain in the original unchanged author-only V4 archive. Original Document S1 remains unavailable; reconstructed S1 is labelled accordingly.

Comparator sources (accessed 10 December 2026): O’Leary Digital FAQ, https://www.olearydigital.ai/faq (developer-stated licensed supply up to six million m³/year); Gensler, https://www.gensler.com/projects/wonder-valley-data-centre-park (100% capture design objective). Neither is measured operating performance. Historical carbon and heat-service ledgers and the NREL water-factor source are described in the manuscript/addendum.
