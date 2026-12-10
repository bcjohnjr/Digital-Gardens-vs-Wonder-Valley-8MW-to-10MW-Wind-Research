# V8.2 presentation and provenance update

Numerical model: immutable public V8.1 commit `e3731a1435e797faf27977a8b0c1c9b5abf710b8`.
https://github.com/bcjohnjr/Digital-Gardens-vs-Wonder-Valley-8MW-to-10MW-Wind-Research/tree/e3731a1435e797faf27977a8b0c1c9b5abf710b8
All 36 V81_ distribution files match the public Git blob hashes. V8.2 changes no assumptions, dispatch results, comparisons, financing, or algae mass/energy tables. The corrected Figure 9 starts at zero.

Flat execution: extract V82_ files directly into the pinned repository root. `python -m pip install -r V5_requirements.txt`; `python V82_verify.py` before regeneration. `python V82_run_all.py` reruns V81 and then generates V82 Figure 9. For the presentation update alone run `python V82_figures.py`. Historical V81_ files are preserved as distributed before regeneration; existing upstream scripts regenerate their own named outputs. Original distribution hashes are checked before running, not after platform-dependent figure or CSV regeneration. The 24,000-km V8 sensitivity remains separate.

V8.2 central scenario: 14,000 km/year; matched DBC 0.597 Mt/year versus WV 1.059 at 95% CCS and 0.331 at idealised 100% CCS. No-parallel-programme WV 1.005 versus adverse DBC 0.997 are approximately equal. Conditional onsite Asparagopsis (26.7 kt/year) remains excluded from baseline and abstract; approval and production/potency validation remain essential. No purchased-feed double counting.

See V82_grid_provenance.md for attribution, transformation and reuse boundaries. No new inherited arrays are included in this incremental patch. The pinned public model already contains the prepared input arrays. The standalone archive is supplied for author preservation, not a blanket licence to redistribute original third-party material. No DOI is asserted.
