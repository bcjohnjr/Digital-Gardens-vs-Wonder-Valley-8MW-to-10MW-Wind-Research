# V8 24,000-km midsize gasoline benchmark — flat reproduction

This version adds V8-prefixed files; V5–V7 are retained byte-for-byte. The cumulative patch is relative to the verified public repository main commit aee217f2c1f8e21ddf7b8e21977ff0e9831bee77 (V5 complete; V6 missing one TIFF; no V7 or V8). Extract every file in the patch directly into the repository root, or extract the standalone archive into an empty flat directory. No nested data directories are required. No public commit or DOI has been minted for V8. Check source permissions before public upload (V8_sources.md).

```
python -m pip install -r V5_requirements.txt
python V8_verify.py
python V8_run_all.py
```

All paths are resolved relative to the scripts. V8 dispatch replays 18 core scenarios plus two V5 baseline regression runs and four extra-heat cases (3,363,840 hourly steps); V8_abatement.py adds the household/covenant gross and combined expenditure screens. V8_figures.py generates the updated 600-dpi Figure 9 with the full negative matched-service range. V8_test.py checks physical balance, comparison and funding invariants. Checksums describe distributed bytes before execution; regenerated outputs can differ at floating point/rendering precision across environments. V7 remains the earlier 14,000-km comparison. V8 uses 24,000 km as a high-distance policy scenario, not an observed national average. All benefits remain conditional on additionality and verified local inventories; negative partial net accounting does not represent atmospheric removal.
