import os
import bz2
import json
import pickle
import tarfile
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# SETTINGS ==================================================
INPUT   = "r4.2.tar.bz2"    # Compressed CMU CERT r4.2 archive 
ANSWERS = "answers.tar.bz2" # Compressed ground-truth insider labels archive
OUT     = "./data/insider/" # Output directory for .pkl and halo_config.json

WINDOW_DAYS = 28        # A window cover 28 consecutive days
STRIDE_DAYS = 7         # A new window starts every 7 days.
MIN_ACTIVE  = 12        # Minimum active days required per window, skip windows with fewer active days.
MIN_SPAN    = 16        # Minimum days between first and last active days, skip windows with shorter span.

OVERSAMPLE         = False         # If set to True, repeat insider windows in the TRAINING set only
OVERSAMPLE_FACTORS = [10, 10, 30]  # Scenario 1, 2, 3 (Only when OVERSAMPLE = True.)

SEED = 4 # Seed for the same split/shuffle per run.
# ============================================================

DATASET_VERSION = "4.2"
DATE_FMT = "%m/%d/%Y %H:%M:%S"
COMPANY_DOMAIN = "dtaa.com" # Not this domain = external.
CHUNK = 500_000 # Read 500000 rows at a time.
N_SCENARIOS = 3
FILE_EXTS = ["doc", "pdf", "txt", "jpg", "zip", "exe"]
USUAL_LOW, USUAL_HIGH = 0.05, 0.95      # Usual hours.
FALLBACK_START, FALLBACK_END = 8, 17    # For employees with no logon/logoff history (8:00 to 17:59).

# Website categories used to flag suspicious or notable HTTP traffic
HTTP_CATEGORIES = {
    # Job Hunting (Scenario 2) / Tagged by amount as common for everyone.
    "JOB_SEARCH": {"monster.com", "careerbuilder.com", "indeed.com", "simplyhired.com", "linkedin.com",
                   "job-hunt.org", "jobhuntersbible.com"},
    # Leak Site (Scenario 1)
    "LEAK_SITE": {"wikileaks.org"},
    # Cloud/file-sharing sites.
    "CLOUD_STORAGE": {"dropbox.com", "mediafire.com", "4shared.com"},
    # Keylogger (Scenario 3)
    "KEYLOGGER": {"dailykeylogger.com", "keylogpc.com", "actualkeylogger.com", "refog.com", "webwatchernow.com"},
}
URL_KEYWORDS = {"KEYLOGGER": ["keylog"]}
VOLUME_CATEGORIES = {"JOB_SEARCH"} # Categories tagged by amount instead of yes/no.

# ============= READING DATA =============
def iter_sources(path):
    with bz2.open(path, "rb") as raw, tarfile.open(fileobj=raw, mode="r") as tar:
        for m in tar:
            if m.isfile() and m.name.endswith(".csv"):
                yield os.path.basename(m.name), m.name, tar.extractfile(m)

hour_parts = defaultdict(list)

def add_hours(df, src):
    hour_parts[src].append(df.groupby(["user", "day", "hour"]).size())

def prep(df):
    df = df.dropna(subset=["date", "user"]).copy()
    df["date"] = pd.to_datetime(df["date"], format=DATE_FMT)
    df["day"] = df["date"].dt.normalize()
    df["hour"] = df["date"].dt.hour
    return df

count_parts = []        # DataFrames indexed by (user, day) with count columns
pc_parts = []           # (user, day, pc, n, src) rows - resolved once primary PCs are known
email_sizes = []        # all email sizes, for a global "large email" threshold
ldap = {}               # user -> (month, row dict)
ldap_months = set()
row_report = {}         # file -> {"read": n, "used": n, "not_used": n}

def add_counts(df, cols):
    count_parts.append(df.groupby(["user", "day"])[cols].sum())

def add_pcs(df, src):
    pc_parts.append(df.groupby(["user", "day", "pc"]).size().rename("n").reset_index().assign(src=src))

# ============= PER-FILE EVENT PROCESSORS =============

def proc_logon(df):
    act = df["activity"].str.lower()
    on, off = act == "logon", act == "logoff"
    add_counts(df.assign(logon=on.astype(int)), ["logon"])
    add_pcs(df[on], "logon")
    add_hours(df[on], "logon")
    add_hours(df[off], "logoff")
    return int(on.sum() + off.sum())

def proc_device(df):
    # Only USB Connect events are counted; Disconnects are excluded
    con = df["activity"].str.lower() == "connect"
    add_counts(df.assign(device=con.astype(int)), ["device"])
    add_pcs(df[con], "device")
    add_hours(df[con], "device")
    return int(con.sum())

def proc_file(df):
    ext = df["filename"].str.extract(r"\.([A-Za-z0-9]{1,5})$")[0].str.lower()
    cols = {"file": 1}
    for e in FILE_EXTS:
        cols[f"file_{e}"] = (ext == e).astype(int)
    add_counts(df.assign(**cols), list(cols))
    add_pcs(df.dropna(subset=["pc"]), "file")
    add_hours(df, "file")
    return len(df)

def proc_email(df):
    to, cc, bcc = df["to"].fillna(""), df["cc"].fillna(""), df["bcc"].fillna("")
    addrs = (to + ";" + cc + ";" + bcc).str.split(";")
    n_rec = addrs.apply(lambda a: sum(1 for x in a if x))
    n_ext = addrs.apply(lambda a: sum(1 for x in a if x and not x.endswith("@" + COMPANY_DOMAIN)))
    att = pd.to_numeric(df["attachments"], errors="coerce").fillna(0)
    size = pd.to_numeric(df["size"], errors="coerce").fillna(0)
    email_sizes.append(size.to_numpy())
    df = df.assign(email=1,
                   email_ext_recipient=(n_ext > 0).astype(int),
                   email_attach=(att > 0).astype(int),
                   email_ext_attach=((att > 0) & (n_ext > 0)).astype(int),
                   email_bcc=(bcc != "").astype(int),
                   email_many=(n_rec > 5).astype(int),
                   email_max_size=size)
    cols = ["email", "email_ext_recipient", "email_attach", "email_ext_attach", "email_bcc", "email_many"]
    g = df.groupby(["user", "day"])
    count_parts.append(g[cols].sum().join(g["email_max_size"].max()))
    add_pcs(df.dropna(subset=["pc"]), "email")
    add_hours(df, "email")
    return len(df)

def proc_http(df):
    url = df["url"].str.lower()
    host = url.str.extract(r"^(?:https?://)?([^/:]+)")[0].str.replace(r"^www\.", "", regex=True)
    cols = {"http": 1}
    for c, hosts in HTTP_CATEGORIES.items():
        hit = host.isin(hosts)
        for kw in URL_KEYWORDS.get(c, []):
            hit |= url.str.contains(kw, regex=False)
        cols[f"http_{c}"] = hit.astype(int)
    add_counts(df.assign(**cols), list(cols))
    add_pcs(df.dropna(subset=["pc"]), "http")
    add_hours(df, "http")
    return len(df)

PROCESSORS = {"logon.csv": proc_logon, "device.csv": proc_device, "file.csv": proc_file,
              "email.csv": proc_email, "http.csv": proc_http}
USECOLS = {"logon.csv": ["date", "user", "pc", "activity"], "device.csv": ["date", "user", "pc", "activity"],
           "file.csv": ["date", "user", "pc", "filename"], "email.csv": ["date", "user", "pc", "to", "cc", "bcc", "size", "attachments"], "http.csv": ["date", "user", "pc", "url"]}

# ============= STREAM AND AGGREGATE RAW CSVs =============

print(f"Reading {INPUT}")
for base, name, fh in iter_sources(INPUT):
    if "/LDAP/" in "/" + name:
        month = os.path.splitext(base)[0]
        ldap_months.add(month)
        for r in pd.read_csv(fh, dtype=str).itertuples(index=False):
            if r.user_id not in ldap or month >= ldap[r.user_id][0]:
                ldap[r.user_id] = (month, r._asdict())
        continue
    if base not in PROCESSORS:
        continue
    print(f"  Processing {name}")
    n_read = n_used = 0
    for chunk in tqdm(pd.read_csv(fh, dtype=str, usecols=USECOLS[base], chunksize=CHUNK, on_bad_lines="skip"), unit="chunk"):
        n_read += len(chunk)
        chunk = prep(chunk)
        if len(chunk):
            n_used += PROCESSORS[base](chunk)
    row_report[base] = {"read": n_read, "used": n_used, "not_used": n_read - n_used}

if not count_parts:
    raise SystemExit(f"No events found in {INPUT}.")

print("Row counts per file ('not used' = disconnects or rows with a missing date/user).:")
for f, r in row_report.items():
    print(f"  {f:11s} Read {r['read']:>12,}  Used {r['used']:>12,}  Not Used {r['not_used']:>10,}")

# Combining into one table. (One row per (user, day), one column per raw count.)
print("Combining Daily Counts")
daily = pd.concat(count_parts).groupby(level=[0, 1]).agg(
    lambda s: s.max() if s.name == "email_max_size" else s.sum())
del count_parts

# Other PC -> Non primary PC that employee logs into.
pcs = pd.concat(pc_parts)
primary_pc = pcs[pcs.src == "logon"].groupby(["user", "pc"])["n"].sum().reset_index() \
    .sort_values("n", ascending=False).drop_duplicates("user").set_index("user")["pc"]
pcs = pcs.assign(other=(pcs["pc"] != pcs["user"].map(primary_pc)).astype(int) * pcs["n"])
other = pcs.groupby(["user", "day", "src"])["other"].sum().unstack("src", fill_value=0)
other.columns = [f"{c}_other_pc" for c in other.columns]
daily = daily.join(other, how="outer")
del pcs, pc_parts

# Each employees usual hours + count weekday events outside them.
hours = {src: pd.concat(parts).groupby(level=[0, 1, 2]).sum().rename("n").reset_index()
         for src, parts in hour_parts.items()}
del hour_parts
for h in hours.values():
    h.drop(h.index[h["day"].dt.day_of_week >= 5], inplace=True)   # After hours only on weekdays.

def percentile_hour(src, q):
    h = hours[src].groupby(["user", "hour"])["n"].sum().unstack(fill_value=0)
    cdf = h.cumsum(axis=1).div(h.sum(axis=1), axis=0)
    return (cdf >= q).idxmax(axis=1)

start = percentile_hour("logon", USUAL_LOW)
end = percentile_hour("logoff", USUAL_HIGH)
print(f"Usual Hours: Start Median {int(start.median())}, End Median {int(end.median())} "
      f"(Employees with no logon/logoff history use {FALLBACK_START}-{FALLBACK_END}.)")

for src in ("logon", "device", "file", "email", "http"):
    h = hours[src]
    st = h["user"].map(start).fillna(FALLBACK_START)
    en = h["user"].map(end).fillna(FALLBACK_END)
    ah = h[(h["hour"] < st) | (h["hour"] > en)].groupby(["user", "day"])["n"].sum()
    daily = daily.join(ah.rename(f"{src}_afterhours"), how="left")
daily = daily.fillna(0)
del hours
large_email = np.quantile(np.concatenate(email_sizes), 0.95)

# ============= CONVERT DAY'S COUNTS INTO DISCRETE TAGS =============
def bucket(n):
    if n <= 1: return "1"
    if n <= 5: return "2-5"
    if n <= 20: return "6-20"
    if n <= 100: return "21-100"
    return "100+"

def day_tags(r):
    get = lambda col: r.get(col, 0) or 0
    tags = set()
    if get("logon"):
        tags.add(f"LOGON_VOL={bucket(get('logon'))}")
    for src, base in (("logon", "LOGON"), ("device", "DEVICE"), ("file", "FILE"), ("email", "EMAIL"), ("http", "HTTP")):
        if get(f"{src}_afterhours"): tags.add(f"{base}_AFTERHOURS")
        if get(f"{src}_other_pc"): tags.add(f"{base}_OTHER_PC")
    if get("device"):
        tags.add(f"DEVICE_VOL={bucket(get('device'))}")
    if get("file"):
        tags.add(f"FILE_VOL={bucket(get('file'))}")
        for e in FILE_EXTS:
            if get(f"file_{e}"): tags.add(f"FILE_EXT={e}")
    if get("email"):
        tags.add(f"EMAIL_VOL={bucket(get('email'))}")
        for col, tag in (("email_ext_recipient", "EMAIL_EXTERNAL"), ("email_ext_attach", "EMAIL_EXTERNAL_ATTACHMENT"),
                         ("email_attach", "EMAIL_ATTACHMENT"), ("email_bcc", "EMAIL_BCC"),
                         ("email_many", "EMAIL_MANY_RECIPIENTS")):
            if get(col): tags.add(tag)
        if get("email_max_size") > large_email: tags.add("EMAIL_LARGE")
    if get("http"):
        tags.add(f"HTTP_VOL={bucket(get('http'))}")
        for c in HTTP_CATEGORIES:
            n = get(f"http_{c}")
            if n and c in VOLUME_CATEGORIES:
                tags.add(f"HTTP_{c}_VOL={bucket(n)}")
            elif n:
                tags.add(f"HTTP_{c}")
    return tags

# Employee leaving soon if disappears from LDAP history before last month.
last_month = max(ldap_months)
leave_date = {u: pd.Timestamp(m + "-01") + pd.offsets.MonthEnd(0) for u, (m, _) in ldap.items() if m < last_month}

# Labels: Insider Scenario (Answers) + Funcitonal Unit (LDAP)
with tarfile.open(ANSWERS, "r:*") as tar:
    member = next(m for m in tar.getmembers() if os.path.basename(m.name) == "insiders.csv")
    ans = pd.read_csv(tar.extractfile(member), dtype=str)
ans = ans[ans["dataset"].astype(str).str.strip() == DATASET_VERSION]
insiders = [(r.user, int(float(r.scenario)), pd.to_datetime(r.start).normalize(), pd.to_datetime(r.end).normalize())
            for r in ans.itertuples(index=False)]
print(f"Loaded {len(insiders)} insiders for dataset {DATASET_VERSION}.")
insider_by_user = defaultdict(list)
for u, s, st, en in insiders:
    insider_by_user[u].append((s, st, en))

def unit_of(user):
    v = ldap[user][1].get("functional_unit")
    return "none" if v is None or pd.isna(v) or str(v).strip() in ("", "nan") else str(v)

id_to_label = [f"INSIDER_SCENARIO_{i}" for i in range(1, N_SCENARIOS + 1)]
id_to_label += [f"FUNCTIONAL_UNIT={x}" for x in sorted({unit_of(u) for u in ldap})]
label_to_id = {l: i for i, l in enumerate(id_to_label)}

# ============= BUILD 28-DAY SLIDING WINDOWS =============
# One day = one visit
print("Building windows...")
data = []
for user, g in tqdm(daily.groupby(level=0), unit="user"):
    g = g.droplevel(0)
    rows = g.to_dict("index")
    start_day, last = g.index.min(), g.index.max()
    while start_day <= last:
        days = pd.date_range(start_day, periods=WINDOW_DAYS, freq="D")
        active = [d for d in days if d in rows]
        if len(active) >= MIN_ACTIVE and (active[-1] - active[0]).days + 1 >= MIN_SPAN:
            visits = []
            for d in days:
                t = day_tags(rows[d]) if d in rows else set()
                if not t: t.add("NO_ACTIVITY")
                if d.day_of_week >= 5: t.add("DAY_WEEKEND")
                if user in leave_date and 0 <= (leave_date[user] - d).days <= 30:
                    t.add("LEAVING_WITHIN_30_DAYS")
                visits.append(t)
            label = np.zeros(len(id_to_label))
            for s, st, en in insider_by_user.get(user, []):
                if st <= days[-1] and en >= days[0] and s <= N_SCENARIOS:
                    label[s - 1] = 1
            if user in ldap:
                label[label_to_id[f"FUNCTIONAL_UNIT={unit_of(user)}"]] = 1
            data.append({"user": user, "window": str(days[0].date()), "window_end": str(days[-1].date()),
                         "visits": visits, "labels": label})
        start_day += pd.Timedelta(days=STRIDE_DAYS)

if not data:
    raise SystemExit("No windows passed the filters - try lowering MIN_ACTIVE / MIN_SPAN")

# ============= VOCABULARY AND DIMENSIONS =============
all_codes = sorted({c for p in data for v in p["visits"] for c in v})
code_to_index = {c: i for i, c in enumerate(all_codes)}
index_to_code = {i: c for c, i in code_to_index.items()}
for p in data:
    p["visits"] = [sorted(code_to_index[c] for c in v) for v in p["visits"]]

n_ctx = WINDOW_DAYS + 3     # START row + label row + one row per day (END shares the last day row) + 1 spare.
halo_sizes = {"total_vocab_size": len(all_codes) + len(id_to_label) + 3, "code_vocab_size": len(all_codes),
              "label_vocab_size": len(id_to_label), "special_vocab_size": 3,
              "n_positions": n_ctx + 8, "n_ctx": n_ctx}

def scenarios_of(p): return [s + 1 for s in range(N_SCENARIOS) if p["labels"][s]]
users_kept = {p["user"] for p in data}
print(f"TAGS: {len(all_codes)}")
print(f"LABELS: {len(id_to_label)}: {id_to_label}")
print(f"AVG TAGS PER DAY: {np.mean([len(v) for p in data for v in p['visits']]):.2f}")
print(f"NUM RECORDS (Windows): {len(data)}")
print(f"NUM MALICIOUS WINDOWS: {sum(1 for p in data if scenarios_of(p))}")
print(f"INSIDERS KEPT AFTER FILTERING: {len({u for u, *_ in insiders} & users_kept)} of {len(insiders)}")

# Split by employee. (20% test, 10% of the rest for validation.)
# (Stratified so every split gets insiders of every scenario.)
user_group = {u: 0 for u in users_kept}
for u, s, *_ in insiders:
    if u in user_group: user_group[u] = s
users_sorted = sorted(users_kept)
train_l, test_l = train_test_split(users_sorted, test_size=0.2, random_state=SEED, shuffle=True,
                                   stratify=[user_group[u] for u in users_sorted])
train_l, val_l = train_test_split(train_l, test_size=0.1, random_state=SEED, shuffle=True,
                                  stratify=[user_group[u] for u in train_l])
train_u, val_u, test_u = set(train_l), set(val_l), set(test_l)
for grp in sorted(set(user_group.values())):
    n = [sum(1 for u in part if user_group[u] == grp) for part in (train_u, val_u, test_u)]
    print(f"  {'normal' if grp == 0 else f'scenario {grp}'}: {n[0]}/{n[1]}/{n[2]} employees (train/val/test)")

train_dataset = [p for p in data if p["user"] in train_u]
val_dataset = [p for p in data if p["user"] in val_u]
test_dataset = [p for p in data if p["user"] in test_u]

def scen_counts(ds): return [sum(1 for p in ds if s in scenarios_of(p)) for s in range(1, N_SCENARIOS + 1)]
def share(ds): return 100 * sum(1 for p in ds if scenarios_of(p)) / len(ds)
print(f"Training insider windows per scenario (1/2/3): {scen_counts(train_dataset)}, share {share(train_dataset):.2f}%")

# ============= OVERSAMPLING (OPTIONAL) =============
# Only for training set.
if OVERSAMPLE:
    extra = []
    for p in train_dataset:
        sc = scenarios_of(p)
        if sc:
            extra += [p] * (max(OVERSAMPLE_FACTORS[s - 1] for s in sc) - 1)
    train_dataset += extra
    print(f"  after oversampling x{OVERSAMPLE_FACTORS}: {scen_counts(train_dataset)}, share {share(train_dataset):.2f}%")
else:
    print("Oversampling is off.")

rng = np.random.RandomState(SEED)
for ds in (train_dataset, val_dataset, test_dataset):
    rng.shuffle(ds)
print(f"TRAIN / VAL / TEST RECORDS: {len(train_dataset)} / {len(val_dataset)} / {len(test_dataset)}")

# ============= SAVE OUTPUTS =============
os.makedirs(OUT, exist_ok=True)
pickle.dump(code_to_index, open(os.path.join(OUT, "codeToIndex.pkl"), "wb"))
pickle.dump(index_to_code, open(os.path.join(OUT, "indexToCode.pkl"), "wb"))
pickle.dump(id_to_label, open(os.path.join(OUT, "idToLabel.pkl"), "wb"))
pickle.dump(train_dataset, open(os.path.join(OUT, "trainDataset.pkl"), "wb"))
pickle.dump(val_dataset, open(os.path.join(OUT, "valDataset.pkl"), "wb"))
pickle.dump(test_dataset, open(os.path.join(OUT, "testDataset.pkl"), "wb"))
json.dump({"builder": "v5", **halo_sizes,
           "oversample": OVERSAMPLE, "oversample_factors": OVERSAMPLE_FACTORS if OVERSAMPLE else None,
           "window_days": WINDOW_DAYS, "stride_days": STRIDE_DAYS, "min_active": MIN_ACTIVE,
           "min_span": MIN_SPAN, "seed": SEED,
           "records": {"train": len(train_dataset), "val": len(val_dataset), "test": len(test_dataset)},
           "row_counts": row_report},
          open(os.path.join(OUT, "halo_config.json"), "w"), indent=2)
print(f"Saved to {OUT}. Delete save/halo_model before training on a new dataset.")

print("\nconfig.py must have these values (HALOConfig defaults):")
for k, v in halo_sizes.items():
    print(f"    {k}={v},")
