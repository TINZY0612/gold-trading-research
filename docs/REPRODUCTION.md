# Reproduction

## Verify this publication without market data

Run `python tools/verify_release.py` from the repository root. This checks the release manifest, file hashes, CSV structure, Python syntax and absence of prohibited file classes. It does not rerun regressions or certify data licensing.

## Reproduce the empirical analysis

Use Python with the pinned analysis requirements in a separate environment. Workspace acquisition has its own requirements file. The portable workspace_access.py reads LSEG_APP_KEY from the process environment or a hidden prompt. It contains no saved key or connection to the author's private credential provider.

The analysis scripts retain their original research/gold_001 and research/gold_002 relative layout. Populate research/gold_002/raw using the source manifest and acquisition request files. Licensed raw data requires your own authorised access. Earlier accounting modules can require the documented source files under research/gold_001/raw. Current downloads can differ from the archived bytes because providers revise values and coverage. Exact reproduction requires the stated snapshot hashes and original raw source bytes.

The BLS release calendar is metadata, not a vintage-value archive. Retain or reconstruct it from the documented official archive and verify its hash. Provider URLs and historical entitlements can change. The original protocol and later addenda are retrospective records and should not be rewritten as a preregistration.

Run from research/gold_002 after assembling the documented inputs:

```bash
python data_audit.py
python individual_study.py
python forecast_study.py
python trading_study.py
python macro_alpha_secondary.py
python monitoring_study.py
python subperiod_study.py
python horizon_study.py
python implied_volatility_study.py
python joint_horizon_study.py
python phase_small_sample_diagnostics.py
python tenor_horizon_study.py
python pair_completion_study.py
python strategy_comparison.py
python implied_sizing_study.py
python focused_revision_study.py
```

Some scripts require earlier acquisition, parsing and verification stages. Their dated request files and addenda document these dependencies. This is an empirical research pipeline, not a clean-room download shortcut or a running live strategy.

After the necessary raw inputs are available:

```bash
python -m unittest test_research test_monitoring test_horizon test_implied_volatility test_joint_horizon test_tenor_horizon
python verify_strategy_comparison.py
python verify_pair_completion.py
python verify_tenor_horizon.py
```

The research includes independent accounting, HAC and Holm checks and tests of information boundaries. Some tests require licensed data and are not expected to run from this public package alone. The final concise paper was edited in Word. These scripts reproduce its empirical sources, not every editorial layout choice.
