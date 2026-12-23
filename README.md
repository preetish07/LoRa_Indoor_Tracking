# Indoor / Outdoor Localization from Signal Fingerprints

Predicts where a device is inside a multi-building campus (building, floor and coordinates) from the signal strengths it receives from 520 access points. Built as the localization model behind an indoor tracking system.

## Results (from the saved notebook run)
| Task | Model | Result |
|---|---|---|
| Building and floor (multi-label) | PCA (95% variance, 258 components) + ML-kNN | Accuracy 98.7% |
| Building | PCA + Random Forest classifier | F1 0.99 |
| Position | PCA + Random Forest regressor | RMSE ≈ 19 m longitude, ≈ 16 m latitude |

The train/test split has no fixed seed, so a re-run gives slightly different numbers.

## Dataset
UJIIndoorLoc ([UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/310/ujiindoorloc)): 19,937 training and 1,111 validation fingerprints across 3 buildings. Both CSVs are included (`trainingData.csv`, `ValidationData.csv`).

## Approach
1. Treat "no signal" (value 100) as missing, drop empty access points, convert dBm to linear power and standardise
2. Reduce dimensions with PCA
3. Classify building and floor (ML-kNN, Random Forest) and regress coordinates (Random Forest)
4. Plot predicted vs true positions and confusion matrices (Plotly / Matplotlib)

## How to run
```bash
pip install -r requirements.txt
jupyter notebook indoor_outdoor_localization.ipynb
```
`scikit-multilearn` 0.2.0 is not compatible with recent scikit-learn out of the box; the notebook includes a small fix, so it runs on scikit-learn 1.7.
