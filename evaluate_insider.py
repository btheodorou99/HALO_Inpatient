# Run from the run folder: python evaluate_insider.py

import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import r2_score, roc_auc_score, average_precision_score
from sklearn.neighbors import NearestNeighbors

N_CODES = 50 # Number of activity tags.

index_to_code = pickle.load(open("data/insider/indexToCode.pkl", "rb"))
train = pickle.load(open("data/insider/trainDataset.pkl", "rb"))
test = pickle.load(open("data/insider/testDataset.pkl", "rb"))
synthetic = pickle.load(open("results/datasets/haloDataset.pkl", "rb"))
synthetic = [r for r in synthetic if len(r["visits"]) > 0] # Dropping empty records.

def tag_counts(record):
    # For one record: on how many days each of the 50 tags appears.
    counts = np.zeros(N_CODES)
    for day in record["visits"]:
        for code in day:
            counts[code] += 1
    return counts

def is_insider(record):
    # Labels 0, 1, 2 are the three insider scenarios.
    return int(sum(record["labels"][:3]) > 0)

X_train = np.array([tag_counts(r) for r in train])
X_test = np.array([tag_counts(r) for r in test])
X_synthetic = np.array([tag_counts(r) for r in synthetic])
y_train = np.array([is_insider(r) for r in train])
y_test = np.array([is_insider(r) for r in test])
y_synthetic = np.array([is_insider(r) for r in synthetic])

# 1. Fidelity: Do the tags show up about as often as in the real data?
print("=== 1. Fidelity ===")
# Average number of days per record that each tag appears, real vs synthetic.
real_avg = X_train.mean(axis=0)
synthetic_avg = X_synthetic.mean(axis=0)
print(f"{'Tag':30s}{'Real':>8s}{'Synthetic':>11s}")
for i in range(N_CODES):
    print(f"{index_to_code[i]:30s}{real_avg[i]:8.2f}{synthetic_avg[i]:11.2f}")
print(f"R^2 between real and synthetic tag averages: {r2_score(real_avg, synthetic_avg):.4f}  (1.0 = identical)")

# 2. Utility: Can a detector trained on synthetic data find insiders in the real test data?
print("\n=== 2. Utility (Insider detection, tested on real test data.) ===")
print(f"Insider Records: Real Train {y_train.sum()}, Synthetic {y_synthetic.sum()}, Real test {y_test.sum()}")

def train_and_test(X, y, name):
    if y.sum() == 0:
        print(f"{name}: No insider records, so a detector cant be trained.")
        return
    model = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=4)
    model.fit(X, y)
    scores = model.predict_proba(X_test)[:, 1]
    print(f"{name}: AUROC {roc_auc_score(y_test, scores):.4f}, AUPRC {average_precision_score(y_test, scores):.4f}")

train_and_test(X_train, y_train, "Trained on real data     ")
train_and_test(X_synthetic, y_synthetic, "Trained on synthetic data")
print(f"(AUPRC of random guessing = {y_test.mean():.4f})")

# 3. Privacy: Does the synthetic data copy real peoples records?
print("\n=== 3. Privacy ===")
# a) Exact Copies -> Synthetic records identical to a training record.
def as_text(record):
    # Write a record as plain text, e.g. "[[13, 42, 46], [0, 49], ...]", so records can be compared.
    return str([sorted(int(c) for c in day) for day in record["visits"]])


train_records = set(as_text(r) for r in train)
copies = sum(1 for r in synthetic if as_text(r) in train_records)
print(f"Synthetic records that exactly copy a training record: {copies} of {len(synthetic)}")

# b) Membership Inference -> An attacker guesses a record was used for training if it has a
#    very close match in the synthetic data. If training records are not closer than unseen
#    test records, the attacker can't tell them apart (AUC near 0.5 = good).
nearest = NearestNeighbors(n_neighbors=1).fit(X_synthetic)
train_distance = nearest.kneighbors(X_train[:5000])[0][:, 0]
test_distance = nearest.kneighbors(X_test[:5000])[0][:, 0]
was_in_training = np.concatenate([np.ones(len(train_distance)), np.zeros(len(test_distance))])
closeness = -np.concatenate([train_distance, test_distance])
print(f"Membership inference AUC: {roc_auc_score(was_in_training, closeness):.4f}  (0.5 = attacker is guessing = good)")
