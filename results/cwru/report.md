# Results: CWRU data, target = fault

40 recordings, 2291 windows of 4096 samples (0.34 s at 12 kHz), 50% overlap.

| Evaluation | Window accuracy | Macro F1 | Recording accuracy (majority vote) |
|---|---:|---:|---:|
| Leave-one-load-out (unseen recordings) | 0.999 | 0.999 | 1.000 |
| Leave-one-fault-size-out (unseen bearings) | 0.604 | 0.682 | 0.590 |
| Random window split (leaky, for comparison) | 1.000 | 1.000 | 1.000 |

Leave-one-load-out (unseen recordings), per fold:

- test on 0 hp: 1.000
- test on 1 hp: 1.000
- test on 2 hp: 1.000
- test on 3 hp: 0.995

Leave-one-fault-size-out (unseen bearings), per fold:

- test on size 0.007 faults: 1.000
- test on size 0.014 faults: 0.383
- test on size 0.021 faults: 0.444

Envelope-analysis rule (no training), accuracy on faulty windows:

| Fault | size 0.007 | size 0.014 | size 0.021 | all sizes |
|---|---:|---:|---:|---:|
| inner | 1.00 | 0.83 | 1.00 | 0.94 |
| ball | 0.11 | 0.69 | 0.07 | 0.29 |
| outer | 1.00 | 0.24 | 1.00 | 0.75 |
| all types | 0.70 | 0.59 | 0.69 | 0.66 |
