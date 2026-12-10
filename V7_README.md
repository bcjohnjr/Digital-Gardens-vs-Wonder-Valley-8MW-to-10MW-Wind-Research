# Digital Gardens BC vs Wonder Valley — V7

## Reproduction (flat repository root)

Install Python 3.11+ and the pinned range requirements in `V5_requirements.txt`. All paths are relative to the script directory; no nested directories or network access required for the replay. On the existing public repository, extract the V7 patch directly into the root. It contains only V7-prefixed additions and the previously missing original `V6_Figure_09_community_carbon.tif`. Do not remove any V5/V6 files. For an empty directory, extract `V7_Standalone_Reproduction_FLAT.zip` instead. It includes all 70 V5, all 22 V6, and the new V7 files.

```bat
python -m pip install -r V5_requirements.txt
python V7_verify.py
python V7_run_all.py
```

Run the verifier before regeneration. Figures or floating-point serialization can vary by dependency version; the numerical test verifies identities and baseline regressions after replay. V5/V6 files are read-only to the V7 model. To replay earlier versions separately, first keep an unmodified distribution for hash checks.

## Key results

310,539 occupied dwellings (2021 census) define the household target. The illustrative 10% already-low-carbon share leaves 279,485.1 incremental EV-equivalents; 332.587 ML annual gasoline and 860.814 GWh charging. The archived drying service displaces 3.389 PJ gas and 186,031 t CO2e/year, already included in the old heat credit. Full modelled residential heat coverage raises total heat/drying credit to 703,792 t/year; additional disjoint heat sensitivity is separate. Farm HVO is the already-reserved 23.5484 ML/year livestock proxy, worth 58,463 t/year in the favourable lifecycle pathway. More fuel is tested as separate external purchases. Food 80% substitution credit is 10,732 t/year net; 100% yields 72,884 t/year. Cannabis displacement is a separate conditional licensed-procurement screen; at 5 t/year and the illustrative reference/residual assumptions, it avoids 6,632 t/year. No verified regional demand or product LCA is claimed.

At full target and managed charging, central/adverse gas-firmed conditional DBC emissions are 0.570/0.970 Mt/y. Matched WV 100% CCS is 0.304, so it remains lower. With equal expanded heat but without a parallel additional community programme, WV is 1.005, so DBC is lower in both supply cases. With 50% independent additional benefits WV is 0.679, which is below adverse DBC. These counterfactuals are not interchangeable. Funding C$3.297–4.007bn/y in central and C$3.804–4.527bn/y in adverse, including reserve capital and O&M; at 70% utilisation C$0.223–0.270 and C$0.257–0.306 per paid GPU-equivalent hour respectively. Gross planning envelope, not complete tariff; overlap/unpriced costs remain.

## Outputs

`V7_households.csv` is the new municipal target ledger. Blank current data fields are unverified, not zero; they are reserved for later empirical reconciliation, not used as caps. `V7_assumptions.json` specifies model parameters. `V7_sources.md` records provenance, scope and limitations; `V7_recovered_heat_ledger.json` contains archived dryer/heat evidence with source hashes. `V7_dispatch_annual.csv` and `V7_dispatch_summary.csv` cover 18 covenant cases; the replay also verifies two V5 cases and runs four extra-heat cases (`V7_extra_heat_dispatch.csv`). `V7_comparisons.csv` contains 288 comparisons; `V7_uptake_break_even.csv` gives tested uptake brackets and approximate interpolations (no continuous optimisation claimed). `V7_economics.csv` contains four utilisation levels and two firming-cost bounds. `V7_optional_sensitivity.csv` varies independent assumptions. `V7_expanded_conditional.csv` reports fully substituted food plus separately conditional licensed cannabis and extra farm fuel; matched comparator receives identical additional credits. `V7_Figure_03_native`, `V7_Figure_08_network_map` and `V7_Figure_09_community_carbon` replace journal figure versions without overwriting V5/V6. `V7_validation.json` and `V7_run_record.txt` document reproducibility. No project construction, contract or data-rights validation is implied.

## Public repository and rights

Public V5 base verified: `698f2b1d6987ba7c045eec6801b039f0c95e0dfa`; V6 partial head checked `aee217f2c1f8e21ddf7b8e21977ff0e9831bee77` (missing V6 TIFF), at https://github.com/bcjohnjr/Digital-Gardens-vs-Wonder-Valley-8MW-to-10MW-Wind-Research . The missing original TIFF is in the update patch. V7 is not yet committed. After upload, pin the complete V7 commit in manuscript and title page, obtain redistribution permission for third-party inputs and consider an immutable archive DOI. Retain the original V4 restored research archive separately; it is not redistributed again in this release.
