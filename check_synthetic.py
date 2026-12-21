# Run from the run folder: python check_synthetic.py

# Count synthetic days that could never occur in the real data. Compare how often each label appear.
import pickle

index_to_code = pickle.load(open("data/insider/indexToCode.pkl", "rb"))
id_to_label = pickle.load(open("data/insider/idToLabel.pkl", "rb"))
real = pickle.load(open("data/insider/trainDataset.pkl", "rb"))
synthetic = pickle.load(open("results/datasets/haloDataset.pkl", "rb"))

# Tags that describe the day itself, so they are allowed next to NO_ACTIVITY.
CONTEXT_TAGS = ["NO_ACTIVITY", "DAY_WEEKEND", "LEAVING_WITHIN_30_DAYS"]

def two_levels_of_same_category(tags):
    # Example: EMAIL_VOL=1 and EMAIL_VOL=6-20 on the same day.
    categories = [t.split("=")[0] for t in tags if "_VOL=" in t]
    return len(categories) != len(set(categories))

def activity_on_no_activity_day(tags):
    # Ecample: LOGON_VOL=1 and NO_ACTIVITY on the same day.
    if "NO_ACTIVITY" not in tags:
        return False
    for t in tags:
        if t not in CONTEXT_TAGS:
            return True
    return False

def check(name, dataset):
    total_days = 0
    bad_levels = 0
    bad_no_activity = 0
    bad_units = 0

    for record in dataset:
        for day in record["visits"]:
            tags = [index_to_code[c] for c in day]
            total_days += 1
            if two_levels_of_same_category(tags):
                bad_levels += 1
            if activity_on_no_activity_day(tags):
                bad_no_activity += 1

        # Labels 3 and up are the functional units; every real record has exactly one.
        if sum(record["labels"][3:]) != 1:
            bad_units += 1

    print(f"\n[{name}] {len(dataset)} records, {total_days} days")
    print(f"  Days with two levels of the same category: {bad_levels} ({bad_levels / total_days:.2%})")
    print(f"  NO_ACTIVITY days that have activity:       {bad_no_activity} ({bad_no_activity / total_days:.2%})")
    print(f"  Records without exactly one unit:          {bad_units} ({bad_units / len(dataset):.2%})")

check("Real", real)
check("Synthetic", synthetic)

# How many records have each label.
print(f"\n{'Label':45s}{'Real':>8s}{'Synthetic':>11s}")
for i, label in enumerate(id_to_label):
    real_count = sum(1 for r in real if r["labels"][i] == 1)
    synthetic_count = sum(1 for r in synthetic if r["labels"][i] == 1)
    print(f"{label:45s}{real_count:8d}{synthetic_count:11d}")
