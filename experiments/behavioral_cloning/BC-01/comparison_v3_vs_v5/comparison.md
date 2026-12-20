# BC-01 V5 — avaliação física, seed 42

Pendentes: nenhuma

| População | Variante | N | Macro MAE | Macro RMSE | Active F1 | Event F1 |
|---|---|---:|---:|---:|---:|---:|
| i5_c_controlled_602 | V3 | 602 | 0.1239 | 0.2309 | 0.2328 | 0.0508 |
| i5_c_controlled_602 | V4-A | 602 | 0.1308 | 0.2389 | 0.4136 | 0.1437 |
| i5_c_controlled_602 | V4-B | 602 | 0.1270 | 0.2320 | 0.2151 | 0.0626 |
| i5_c_controlled_602 | V4-C | 602 | 0.1337 | 0.2365 | 0.4382 | 0.1752 |
| i5_c_controlled_602 | V5-A | 602 | 0.1241 | 0.2307 | 0.2144 | 0.0739 |
| i5_c_controlled_602 | V5-B | 602 | 0.1250 | 0.2335 | 0.4497 | 0.1767 |
| i5_c_controlled_595 | V3 | 595 | 0.1244 | 0.2316 | 0.2336 | 0.0673 |
| i5_c_controlled_595 | V4-A | 595 | 0.1315 | 0.2401 | 0.4136 | 0.1625 |
| i5_c_controlled_595 | V4-B | 595 | 0.1275 | 0.2327 | 0.2157 | 0.0801 |
| i5_c_controlled_595 | V4-C | 595 | 0.1344 | 0.2374 | 0.4381 | 0.1771 |
| i5_c_controlled_595 | V5-A | 595 | 0.1246 | 0.2313 | 0.2151 | 0.0881 |
| i5_c_controlled_595 | V5-B | 595 | 0.1260 | 0.2346 | 0.4506 | 0.1771 |
| val_takeoff_landing_01 | V3 | 3604 | 0.1044 | 0.1957 | 0.2456 | 0.0692 |
| val_takeoff_landing_01 | V4-A | 3604 | 0.1278 | 0.2120 | 0.3651 | 0.1200 |
| val_takeoff_landing_01 | V4-B | 3604 | 0.1049 | 0.1966 | 0.2281 | 0.0609 |
| val_takeoff_landing_01 | V4-C | 3604 | 0.1273 | 0.2100 | 0.3691 | 0.1209 |
| val_takeoff_landing_01 | V5-A | 3604 | 0.1033 | 0.1965 | 0.2388 | 0.0568 |
| val_takeoff_landing_01 | V5-B | 3604 | 0.1186 | 0.2107 | 0.3384 | 0.1517 |
| val_obstacles_01 | V3 | 3603 | 0.1392 | 0.2562 | 0.2754 | 0.1119 |
| val_obstacles_01 | V4-A | 3603 | 0.1585 | 0.2666 | 0.4296 | 0.1517 |
| val_obstacles_01 | V4-B | 3603 | 0.1402 | 0.2572 | 0.2608 | 0.0893 |
| val_obstacles_01 | V4-C | 3603 | 0.1597 | 0.2665 | 0.4414 | 0.1676 |
| val_obstacles_01 | V5-A | 3603 | 0.1402 | 0.2591 | 0.2525 | 0.0971 |
| val_obstacles_01 | V5-B | 3603 | 0.1532 | 0.2677 | 0.3793 | 0.2043 |
| complementares_global | V3 | 7207 | 0.1218 | 0.2289 | 0.2619 | 0.0934 |
| complementares_global | V4-A | 7207 | 0.1431 | 0.2420 | 0.4015 | 0.1379 |
| complementares_global | V4-B | 7207 | 0.1225 | 0.2300 | 0.2463 | 0.0769 |
| complementares_global | V4-C | 7207 | 0.1435 | 0.2412 | 0.4104 | 0.1500 |
| complementares_global | V5-A | 7207 | 0.1218 | 0.2308 | 0.2463 | 0.0799 |
| complementares_global | V5-B | 7207 | 0.1359 | 0.2416 | 0.3611 | 0.1825 |

## Throttle por sessão

| População | Variante | MAE intermediário | Acerto de direção nas subidas | Acerto nas descidas | Saturação baixa / alta (fração prevista) |
|---|---|---:|---:|---:|---|
| i5_c_controlled_602 | V3 | 0.2948 | 0.4706 | 0.4186 | 0.0000 / 0.1927 |
| i5_c_controlled_602 | V4-A | 0.4094 | 0.3137 | 0.4419 | 0.0000 / 0.7392 |
| i5_c_controlled_602 | V4-B | 0.2913 | 0.4510 | 0.5349 | 0.0000 / 0.1512 |
| i5_c_controlled_602 | V4-C | 0.4114 | 0.4706 | 0.3953 | 0.0000 / 0.7110 |
| i5_c_controlled_602 | V5-A | 0.2513 | 0.4706 | 0.4419 | 0.0000 / 0.2076 |
| i5_c_controlled_602 | V5-B | 0.2406 | 0.5098 | 0.4651 | 0.0000 / 0.4618 |
| i5_c_controlled_595 | V3 | 0.2998 | 0.4694 | 0.4186 | 0.0000 / 0.1950 |
| i5_c_controlled_595 | V4-A | 0.4153 | 0.2857 | 0.4419 | 0.0000 / 0.7479 |
| i5_c_controlled_595 | V4-B | 0.2960 | 0.4490 | 0.5349 | 0.0000 / 0.1529 |
| i5_c_controlled_595 | V4-C | 0.4191 | 0.4694 | 0.3953 | 0.0000 / 0.7193 |
| i5_c_controlled_595 | V5-A | 0.2555 | 0.4694 | 0.4419 | 0.0000 / 0.2101 |
| i5_c_controlled_595 | V5-B | 0.2453 | 0.4898 | 0.4651 | 0.0000 / 0.4655 |
| val_takeoff_landing_01 | V3 | 0.1792 | 0.4646 | 0.4969 | 0.0000 / 0.0974 |
| val_takeoff_landing_01 | V4-A | 0.2886 | 0.4674 | 0.5500 | 0.0000 / 0.2769 |
| val_takeoff_landing_01 | V4-B | 0.1771 | 0.4419 | 0.4906 | 0.0000 / 0.1007 |
| val_takeoff_landing_01 | V4-C | 0.2866 | 0.4731 | 0.4562 | 0.0000 / 0.2650 |
| val_takeoff_landing_01 | V5-A | 0.1653 | 0.4958 | 0.5156 | 0.0000 / 0.0960 |
| val_takeoff_landing_01 | V5-B | 0.1695 | 0.5071 | 0.4969 | 0.0003 / 0.1956 |
| val_obstacles_01 | V3 | 0.2119 | 0.4658 | 0.5372 | 0.0000 / 0.1535 |
| val_obstacles_01 | V4-A | 0.3621 | 0.4877 | 0.5016 | 0.0000 / 0.4532 |
| val_obstacles_01 | V4-B | 0.2144 | 0.5096 | 0.4822 | 0.0000 / 0.1513 |
| val_obstacles_01 | V4-C | 0.3486 | 0.4932 | 0.5437 | 0.0000 / 0.4013 |
| val_obstacles_01 | V5-A | 0.1913 | 0.4822 | 0.4628 | 0.0000 / 0.1596 |
| val_obstacles_01 | V5-B | 0.1861 | 0.4521 | 0.4887 | 0.0000 / 0.2268 |

## Evolução após a época selecionada

| Variante | Melhor época | Épocas adicionais | Δ loss física de validação | Δ loss de treino na própria variante |
|---|---:|---:|---:|---:|
| V3 | 1 | 15 | +0.01650 | -0.07497 |
| V4-A | 2 | 15 | +0.03030 | -0.10680 |
| V4-B | 1 | 15 | +0.02358 | -0.06689 |
| V4-C | 2 | 15 | +0.03746 | -0.11451 |
| V5-A | 1 | 15 | +0.01148 | -0.11001 |
| V5-B | 11 | 15 | +0.02732 | -0.03517 |
