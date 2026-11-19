# Phase R: INTERIM table (n = 1, train-seed 0, descriptive; no test, no reading)

Generated when every seed-0 run had finished; the runs continue (seeds 1-3). Macro / micro mAP x100, epoch-49 block, all closed queries.

| arm | macro | micro | pairs used | N_s (cap) | merge questions | cut | attempts | compute h |
|---|---|---|---|---|---|---|---|---|
| C0 | 56.205 | 58.860 | 67358 | 67358 | 0 | - | 3 | 16.7 |
| C0-cut30 | 54.906 | 57.653 | 51579 | 67358 | 0 | 20207 | 1 | 20.1 |
| Q30 | 59.883 | 64.890 | 67273 | 67358 | 20207 | 20207 | 2 | 34.1 |
| Q45 | 60.234 | 65.397 | 64201 | 67358 | 30311 | 30311 | 3 | 24.9 |
| FRONT30 | 59.899 | 65.426 | 62609 | 67358 | 20207 | 20207 | 1 | 22.3 |
| SKY-256 | 63.061 | 68.990 | - | - | 0 | - | - | - |
| C0-SQ | 60.723 | 65.090 | 64391 | 64391 | 0 | - | 3 | 19.0 |
| Q30-SQ | 65.611 | 72.958 | 64278 | 64391 | 19317 | 19317 | 1 | 11.8 |
| SKY-SQ | 69.466 | 78.027 | - | - | 0 | - | 1 | 17.7 |
| G-sup run (SKY-256 s0 rerun) | 63.061 | 68.992 | - | - | 0 | - | 1 | 19.0 |

C0, Q30 (Phase W / Phase Q figures) and the SKY-256 seed-0 row (the existing 63.06 run) are the comparators; every other row is a Phase R run at train-seed 0.
