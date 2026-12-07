### E9: Emergency vehicles

| Condition | Controller | mean_delay | mean_wait | max_wait | mean_queue | arrived | emergency_travel_time | emergency_delay | Runs |
|---|---|---|---|---|---|---|---|---|---|
| emergency_30 | fixed_time | 28.7 ± 0.7 | 17.8 ± 0.5 | 253.4 ± 61.7 | 8.8 ± 0.2 | 1719.4 ± 7.3 | 39.9 ± 9.1 | 24.7 ± 9.1 | 5 |
| emergency_30 | actuated_30 | 20.3 ± 1.6 | 11.3 ± 1.1 | 220.2 ± 28.2 | 5.4 ± 0.6 | 1727.8 ± 5.0 | 41.5 ± 17.2 | 25.4 ± 16.3 | 5 |
| emergency_30 | max_pressure | 14.5 ± 1.9 | 5.9 ± 1.8 | 188.6 ± 158.5 | 2.8 ± 0.9 | 1728.4 ± 4.4 | 35.1 ± 10.2 | 19.4 ± 9.4 | 5 |
| emergency_30 | emergency_aware | 15.1 ± 5.3 | 6.7 ± 4.7 | 216.1 ± 274.3 | 3.1 ± 2.3 | 1728.8 ± 5.1 | 36.8 ± 10.7 | 21.0 ± 10.3 | 25 |
| emergency_30 | ppo | 14.9 ± 2.8 | 6.3 ± 2.6 | 198.2 ± 164.6 | 3.0 ± 1.2 | 1728.6 ± 5.4 | 35.4 ± 9.4 | 19.6 ± 9.0 | 25 |
