# B16 champion bundle

This directory is a copy of the completed B16 experiment and its direct model sources. The original files remain in place. B16 is a fixed ensemble: average the B9* and B14 ET sigmoid probability maps with weights 0.5 and 0.5, then threshold at 0.5. TC and WT come from B9*. B16 has no separately trained checkpoint.

## Results and logs

- `results/proposed_method/b16_b9star_b14_ensemble/run_001/`: B16 configuration, console log, final report, summary, per-case metrics, disagreement and oracle analyses, reproduction checks, provenance, and integrity records.
- `results/proposed_method/b9_hpo/b9_hpo_final/`: B9* checkpoint, configuration, console log, training history, and summary. The B9 HPO root also contains the campaign log and selection records. Trial checkpoints are excluded because B16 uses only the frozen B9* final checkpoint.
- `results/proposed_method/b14_et_specialist/run_001/`: B14 configuration, console/process logs, epoch metrics, final report, summary, provenance, and validation records.
- `results/proposed_method/b9_regional_et/run_001/`: B9 development records, including the validation case categories used by B16.
- `checkpoints/proposed_method/b14_et_specialist/run_001/best_et.pth`: B14 epoch-20 checkpoint. The later `last.pth` is excluded because B16 uses `best_et.pth`.

## Code and data references

- `experiments/` and `src/`: complete project Python source snapshot, including the B16 evaluator and its B9/B14 model dependencies.
- `official_src/`: copied official baseline source modules imported by the project.
- `data/splits/`: the train/validation split files and split metadata used for the experiment. The raw MRI dataset is **not** copied into this bundle; split CSVs retain their original dataset paths. Test scans were not opened for B16.
- `docs/`: B16 method/source mapping and B9 architecture/HPO context.
- `tests/test_b16_probability_ensemble.py`: B16 unit tests.

The main result is `results/proposed_method/b16_b9star_b14_ensemble/run_001/final_report.md`: development ET Dice **0.8992948532104492** on 204 scans. This is a validation result, not a sealed-test score.

## Checkpoint identity

| Model | Relative path | SHA-256 |
|---|---|---|
| B9* | `results/proposed_method/b9_hpo/b9_hpo_final/best.pth` | `c9b6c3c63e878e730c3fd2df7776739120a85427e753f3bb25d293da9566b253` |
| B14 | `checkpoints/proposed_method/b14_et_specialist/run_001/best_et.pth` | `8d336722215c9adba5acc2502f08178744d2477f53b9a7841a18f944754c00d0` |

The B16 evaluator's source and split integrity checks pass from this copied directory when `LETR_OFFICIAL_SRC` points to this bundle's `official_src`. The supplied split metadata maps to SHA-256 `3f4d71aacaf97b68a4d75bfde213ccd283e1e5c7f59d5d6fd5128dec4f29acb0`.

To view the B16 log from the project directory:

```bash
tail -n 30 -F artifacts/b16_champion/results/proposed_method/b16_b9star_b14_ensemble/run_001/console.log
```

The copied records are an archive. Running the evaluator writes to its `results/` directory, and a full evaluation also requires access to the raw MRI files at the paths in `data/splits/val.csv`.
