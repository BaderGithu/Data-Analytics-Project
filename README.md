# Reading handwritten digits

Can an 8 by 8 grid identify a handwritten digit? A radial support vector classifier got 354 of 360 held-out digits right. See results/errors.png for the six mistakes.

## Reproduce the analysis

Use Python 3.12 in a clean virtual environment. From the repository root run

```sh
python -m pip install -r requirements.txt
python analysis.py
```

The script reads the included CSV offline and regenerates results/. Seed 42 determines the stratified 80/20 split and shuffled five-fold validation. No writer IDs are available in this copy. Images by one person may occur in both partitions.

## Data and attribution

E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data and derived image galleries retain this attribution. We use the 1,797-image test portion distributed by scikit-learn, with CSV headers and a renamed target. Recreate digits.csv with

```python
from sklearn.datasets import load_digits
frame = load_digits(as_frame=True).frame.astype(int)
frame.rename(columns={"target": "digit"}).to_csv("digits.csv", index=False)
```

Each pixel_r_c contains the count of dark pixels in a 4 by 4 block, indexed from 0 to 7 by row and column. The final digit column identifies the class from 0 to 9. Training summaries use ink (sum), active (nonzero cell count) and center (sum over rows and columns 3 and 4). Only the original 64 cells enter the classifier.

## Checking results

- training.csv and predictions.csv use zero-based source row numbers. They cover disjoint sets of 1,437 and 360 images.
- summary.csv and analysis.txt include class summaries, Welch's test, regression, the baseline and classification metrics.
- cv.csv lists all nine parameter combinations. Select the largest mean macro F1 and take the first tie.
- confusion.csv has actual digits down rows and predictions across columns, both ordered 0 to 9.
- The five PNG figures show training examples, ink distribution, center counts, the fitted line and every test error.
