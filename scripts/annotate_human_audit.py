import pandas as pd
from pathlib import Path

path = Path("data/empirical_results/human_audit_150_blind.csv")
df = pd.read_csv(path)

who = input("Which annotator? (1 or 2) [1]: ").strip() or "1"
c_col, a_col = f"annotator_{who}_correct", f"annotator_{who}_abstain"

todo = df[df[c_col].isna()].index.tolist()
print(f"\nLoaded {len(df)} rows | Remaining for annotator_{who}: {len(todo)}")
print("Keys: [1]=Correct  [0]=Wrong  [a]=Abstain  [q]=Save & Quit\n")

for idx in todo:
    row = df.loc[idx]
    print(f"[{idx+1}/{len(df)}] Q: {row['question']}")
    print(f"   GOLD: {row['gold_answer']}")
    print(f"   PRED: {row['predicted_answer']}")
    while True:
        k = input("   Label (1/0/a/q): ").strip().lower()
        if k == "q":
            df.to_csv(path, index=False)
            print("Saved progress. Run again anytime to resume.")
            raise SystemExit(0)
        if k == "1":
            df.at[idx, c_col], df.at[idx, a_col] = 1, 0
            break
        if k == "0":
            df.at[idx, c_col], df.at[idx, a_col] = 0, 0
            break
        if k == "a":
            df.at[idx, c_col], df.at[idx, a_col] = 0, 1
            break
    df.to_csv(path, index=False)

print(f"\nAll {len(df)} rows labeled for annotator_{who}! Saved to {path}.")
