# Demo signals

Original measurements from the Case Western Reserve University Bearing Data Center,
https://engineering.case.edu/bearingdatacenter. Each file is the first 0.5 s of the drive-end
accelerometer signal, sampled at 48 kHz, with a 3 HP motor load (about 1730 rpm).

| File | Original recording | Condition |
|---|---|---|
| cwru_outer_race_3hp.csv | 138.mat | Outer race fault, 0.007 in, at 6 o'clock |
| cwru_inner_race_3hp.csv | 112.mat | Inner race fault, 0.007 in |
| cwru_ball_3hp.csv | 125.mat | Ball fault, 0.007 in |
| cwru_normal_3hp.csv | 100.mat | Healthy bearing |

Recreate them with `python -m ml.download_cwru` and `python -m ml.make_samples`. The copies here
were cut from https://github.com/srigas/CWRU_Bearing_NumPy, a cleaned copy of the same recordings.
