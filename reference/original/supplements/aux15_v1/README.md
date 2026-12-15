# Aux-15 sensitivity experiment

`aux15_experiment.py` is a development-only, matched comparison of the current
10-class auxiliary pool and the same pool plus five screening-only classes.
Classes are selected before any score is read: candidates must have 150--1000
images, must not occur in v23/v24 manifests, must not be the known
byte-overlapping `Phlogopite` screening class, and are sorted by a fixed
SHA-256 namespace. Every selected class contributes exactly 150 images (when
available; the candidate lower bound guarantees this). With
the current inventory this deterministically selects five classes (the exact
list, complete candidate list, counts, and exclusion reason are written to the
protocol).

The script reuses the locked two DINOv2-B/14 + ID-LoRA development feature
banks for existing roles and extracts only the five new screening classes. It
trains the same `sum_uniform` OvR head for Aux-10 and Aux-15 and evaluates only
`dev_threshold`, `dev_id`, and the fold's held-out `dev_ood`. It never reads
formal Test-OOD, Test-ID, or v24, and it does not alter the locked main result.

Run a cheap plumbing check first:

```bash
bash mineral_ftof/scripts/run_aux15.sh --smoke
```

Then inspect `mineral_ftof/results/aux15_dev_v1/<token>/REPORT.md` and, only if
the smoke run passes, start the full two-seed/three-fold/25-epoch run:

```bash
nohup bash mineral_ftof/scripts/run_aux15.sh > aux15.log 2>&1 &
tail -f aux15.log
```

Status can be queried without touching the running process:

```bash
bash mineral_ftof/scripts/run_aux15.sh --status
```
