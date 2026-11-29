| split | method | queries | references | extract_ms | search_ms | verify_ms | total_ms | index_s | machine | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| nordland_val | random | 276 | 2753 | 0.0 | 0.1 | 0.0 | 0.1 | 0.0 | Satyas-MacBook-Air.local (CPU) |  |
| nordland_val | salad | 276 | 2753 | 46.6 | 8.4 | 0.0 | 55.0 | 153.7 | 5f62c4c7bd0a (Tesla T4) | cached=0 |
| nordland_val | hybrid (K=5) | 276 | 2753 | 64.2 | 8.5 | 11.6 | 84.3 | 198.2 | 5f62c4c7bd0a (Tesla T4) + Satyas-MacBook-Air.local (CPU) | sift_cached=0; applies to standard, fixed-w, and adaptive hybrid |
| nordland_val | hybrid (K=10) | 276 | 2753 | 64.2 | 8.4 | 24.6 | 97.2 | 198.2 | 5f62c4c7bd0a (Tesla T4) + Satyas-MacBook-Air.local (CPU) | sift_cached=0; applies to standard, fixed-w, and adaptive hybrid |
| nordland_val | hybrid (K=20) | 276 | 2753 | 64.2 | 8.4 | 52.8 | 125.4 | 198.2 | 5f62c4c7bd0a (Tesla T4) + Satyas-MacBook-Air.local (CPU) | sift_cached=0; applies to standard, fixed-w, and adaptive hybrid |
| nordland_val | hybrid (K=50) | 276 | 2753 | 64.2 | 8.5 | 134.3 | 207.0 | 198.2 | 5f62c4c7bd0a (Tesla T4) + Satyas-MacBook-Air.local (CPU) | sift_cached=0; applies to standard, fixed-w, and adaptive hybrid |
| nordland_val | hybrid (K=100) | 276 | 2753 | 64.2 | 8.5 | 271.6 | 344.3 | 198.2 | 5f62c4c7bd0a (Tesla T4) + Satyas-MacBook-Air.local (CPU) | sift_cached=0; applies to standard, fixed-w, and adaptive hybrid |
| nordland_dev1 | random | 276 | 2753 | 0.0 | 0.1 | 0.0 | 0.1 | 0.0 | Satyas-MacBook-Air.local (CPU) |  |
| nordland_dev1 | sift_ransac | 276 | 2753 | 35.4 | 0.6 | 7143.0 | 7178.9 | 41.6 | Satyas-MacBook-Air.local (CPU) | cached=0 |
| nordland_dev1 | salad | 276 | 2753 | 47.7 | 8.3 | 0.0 | 56.1 | 113.3 | 9492d10116e9 (Tesla T4) | cached=0 |
| nordland_dev1 | hybrid (K=5) | 276 | 2753 | 67.9 | 8.3 | 11.9 | 88.1 | 115.0 | 9492d10116e9 (Tesla T4) + Satyas-MacBook-Air.local (CPU) | sift_cached=2753; applies to standard, fixed-w, and adaptive hybrid |
| nordland_dev1 | hybrid (K=10) | 276 | 2753 | 67.9 | 8.3 | 24.3 | 100.5 | 115.0 | 9492d10116e9 (Tesla T4) + Satyas-MacBook-Air.local (CPU) | sift_cached=2753; applies to standard, fixed-w, and adaptive hybrid |
| nordland_dev1 | hybrid (K=20) | 276 | 2753 | 67.9 | 8.3 | 49.3 | 125.5 | 115.0 | 9492d10116e9 (Tesla T4) + Satyas-MacBook-Air.local (CPU) | sift_cached=2753; applies to standard, fixed-w, and adaptive hybrid |
| nordland_dev1 | hybrid (K=50) | 276 | 2753 | 67.9 | 8.4 | 125.7 | 202.0 | 115.0 | 9492d10116e9 (Tesla T4) + Satyas-MacBook-Air.local (CPU) | sift_cached=2753; applies to standard, fixed-w, and adaptive hybrid |
| nordland_dev1 | hybrid (K=100) | 276 | 2753 | 67.9 | 8.4 | 248.5 | 324.8 | 115.0 | 9492d10116e9 (Tesla T4) + Satyas-MacBook-Air.local (CPU) | sift_cached=2753; applies to standard, fixed-w, and adaptive hybrid |
| nordland_full | random | 2760 | 27592 | 0.0 | 1.3 | 0.0 | 1.3 | 0.0 | Satyas-MacBook-Air.local (CPU) |  |
| nordland_full | sift_ransac (projected) | 2760 | 27592 | 35.4 | 6.2 | 71590.4 | 71632.0 | 386.2 | Satyas-MacBook-Air.local (CPU) | projected from dev1 (2.59 ms/pair => ~54.9 h total; infeasible) |
| nordland_full | salad | 2760 | 27592 | 52.8 | 80.8 | 0.0 | 133.6 | 1179.6 | 9492d10116e9 (Tesla T4) | cached=0 |
| nordland_full | hybrid (K=5) | 2760 | 27592 | 68.3 | 80.8 | 11.5 | 160.6 | 1487.3 | 9492d10116e9 (Tesla T4) + Satyas-MacBook-Air.local (CPU) | sift_cached=5606; applies to standard, fixed-w, and adaptive hybrid |
| nordland_full | hybrid (K=10) | 2760 | 27592 | 68.3 | 80.8 | 23.3 | 172.4 | 1487.3 | 9492d10116e9 (Tesla T4) + Satyas-MacBook-Air.local (CPU) | sift_cached=5606; applies to standard, fixed-w, and adaptive hybrid |
| nordland_full | hybrid (K=20) | 2760 | 27592 | 68.3 | 80.8 | 47.1 | 196.2 | 1487.3 | 9492d10116e9 (Tesla T4) + Satyas-MacBook-Air.local (CPU) | sift_cached=5606; applies to standard, fixed-w, and adaptive hybrid |
| nordland_full | hybrid (K=50) | 2760 | 27592 | 68.3 | 80.8 | 118.8 | 267.9 | 1487.3 | 9492d10116e9 (Tesla T4) + Satyas-MacBook-Air.local (CPU) | sift_cached=5606; applies to standard, fixed-w, and adaptive hybrid |
| nordland_full | hybrid (K=100) | 2760 | 27592 | 68.3 | 80.8 | 240.0 | 389.1 | 1487.3 | 9492d10116e9 (Tesla T4) + Satyas-MacBook-Air.local (CPU) | sift_cached=5606; applies to standard, fixed-w, and adaptive hybrid |
