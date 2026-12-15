# Aux-15 versus Aux-20

This is an incremental development-only test. The five Aux-15 classes are
kept unchanged at 150 images/class. Five additional screening-only classes
are selected from the remaining safe pool by the same SHA-256 metadata rule;
because their available counts are between 120 and 149, they contribute 120
images/class. The known byte-overlapping Phlogopite class and every v23/v24
manifest class are excluded.

Run the plumbing check first:

```bash
bash mineral_ftof/scripts/run_aux20.sh --smoke
```

After smoke succeeds, run the full two-seed/three-fold/25-epoch development
comparison:

```bash
nohup bash mineral_ftof/scripts/run_aux20.sh > aux20_full.log 2>&1 &
tail -f aux20_full.log
```

The run never opens formal Test-OOD, Test-ID, or v24 images.
