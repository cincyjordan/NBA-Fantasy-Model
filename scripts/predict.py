"""Thin CLI wrapper: RF predictions with post-hoc injury FOPC (the paper's best model).

Equivalent to `nbafantasy predict --posthoc-injury`. Kept as a script for people
who have the repo checked out but have not installed the console entry point.

    python scripts/predict.py
    python scripts/predict.py --no-posthoc-injury
"""

from nbafantasy.modeling.predict_posthoc import main

if __name__ == "__main__":
    main()
