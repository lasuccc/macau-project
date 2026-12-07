"""Prints the key numbers for the Week 7 report from your saved files. Read-only. Missing files are reported, not fatal."""
import json
import os
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

def show(title, fn, how="csv"):
    print(f"\n===== {title}  ({fn})")
    if not os.path.exists(fn):
        print("MISSING")
        return
    try:
        if how == "csv":
            print(pd.read_csv(fn).to_string(index=False))
        elif how == "json":
            print(json.dumps(json.load(open(fn)), indent=1)[:3000])
        else:
            print(open(fn).read()[:3000])
    except Exception as e:
        print("could not read:", e)

show("Week 5 frozen settings", "frozen_config.json", "json")
show("Week 5 main comparison", "main_results.csv")
show("Natural versus mixed clients", "natural_vs_mixed.csv")
show("Centralized validation selection", "mlp_selection.json", "json")
show("Runtime and budget", "runtime_budget.md", "text")
show("Week 6 validation search", "personalization_validation_search.csv")
show("Week 6 test summary", "personalization_test_summary.csv")

print("\n===== Users per split  (split_manifest.csv)")
if os.path.exists("split_manifest.csv"):
    print(pd.read_csv("split_manifest.csv").groupby("split").user.nunique().to_string())
else:
    print("MISSING")

print("\n===== Windows per split and status  (window_manifest.csv.gz + split_manifest.csv)")
if os.path.exists("window_manifest.csv.gz") and os.path.exists("split_manifest.csv"):
    w = pd.read_csv("window_manifest.csv.gz", usecols=["user", "status"])
    s = pd.read_csv("split_manifest.csv")[["user", "split"]]
    w = w.merge(s, on="user", how="left")
    w["split"] = w.split.fillna("not in cohort")
    print(pd.crosstab(w.split, w.status).to_string())
else:
    print("MISSING")
print("\nDone. Paste this whole output back to Claude.")
