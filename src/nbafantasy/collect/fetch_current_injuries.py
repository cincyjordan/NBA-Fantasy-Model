# nbafantasy/collect/fetch_current_injuries.py

import pandas as pd
from nbainjuries import get_injury_report

def main():
    report = get_injury_report()
    df = pd.DataFrame(report)
    df = df[["player", "team", "status", "injury", "expected_return"]]
    df.to_csv("data/raw/current_injury_status.csv", index=False)
    print("Saved current_injury_status.csv")

if __name__ == "__main__":
    main()
