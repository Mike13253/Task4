import os
import re
import yaml
import pandas as pd
import matplotlib.pyplot as plt
from dateutil import parser
from collections import defaultdict

DATASETS = ["DATA1", "DATA2", "DATA3"]

EUR_TO_USD = 1.2


def clean_price(value):
    if pd.isna(value):
        return 0.0
    s = str(value)

    s = s.replace(" ", "")
    s = s.replace("€", "").replace("$", "")
    s = s.replace("¢", ".")  #€50¢50 meaning 50.50
    s = s.replace("USD", "").replace("usd", "")
    s = re.sub(r"[^0-9.]", "", s)

    if s == "":
        return 0.0

    try:
        return float(s)
    except:
        return 0.0


def clean_timestamp(val):
    if pd.isna(val):
        return pd.NaT
    s = str(val).strip()

    s = s.replace("A.M.", "AM").replace("P.M.", "PM")
    s = s.replace("a.m.", "AM").replace("p.m.", "PM")

    s = re.sub(r"\b([AP]M)\s+[A-Za-z]\b", r"\1", s)

    s = re.sub(r"\s+[A-Za-z]\b", "", s)

    s = s.replace(";", " ")
    s = s.replace(",", " ")

    s = re.sub(r"\s+", " ", s)

    try:
        return parser.parse(s, fuzzy=True)
    except:
        return pd.NaT


def normalize_author_list(x):
    if pd.isna(x):
        return []
    if isinstance(x, list):
        return [str(a).strip() for a in x]
    s = str(x).replace(" and ", ",")
    return [a.strip() for a in s.split(",") if a.strip()]


def reconcile_users(users):
    fields = ["name", "email", "phone", "address"]
    for col in fields:
        if col in users.columns:
            users[col] = users[col].astype(str)
        else:
            users[col] = ""

    parent = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        pa, pb = find(a), find(b)
        if pa != pb:
            parent[pb] = pa

    for uid in users["id"]:
        parent[uid] = uid

    fields = ["name", "email", "phone", "address"]
    index = {f: defaultdict(list) for f in fields}

    for _, row in users.iterrows():
        uid = row["id"]
        for f in fields:
            index[f][row[f]].append(uid)
            
    user_rows = users.to_dict("records")

    for u in user_rows:
        uid = u["id"]
        candidates = set()
        for f in fields:
            candidates.update(index[f][u[f]])

        #Check shared fields >= 2
        for other in candidates:
            if other == uid:
                continue
            o = users.loc[users["id"] == other].iloc[0]
            shared = sum(u[f] == o[f] for f in fields)
            if shared >= 2:
                union(uid, other)

    #Build groups
    groups = defaultdict(list)
    for uid in users["id"]:
        groups[find(uid)].append(uid)

    return list(groups.values())

def process_dataset(folder):
    print("\n========== PROCESSING", folder, "==========")

    books_path = os.path.join(folder, "books.yaml")
    orders_path = os.path.join(folder, "orders.parquet")
    users_path = os.path.join(folder, "users.csv")

    with open(books_path, "r", encoding="utf-8") as f:
        books_data = yaml.safe_load(f)

    books = pd.DataFrame(books_data)

    users = pd.read_csv(users_path)
    orders = pd.read_parquet(orders_path)

    #time
    orders["timestamp"] = orders["timestamp"].apply(clean_timestamp)
    orders["date"] = orders["timestamp"].dt.date
    orders["year"] = orders["timestamp"].dt.year
    orders["month"] = orders["timestamp"].dt.month
    orders["day"] = orders["timestamp"].dt.day

    #convert price
    def convert_price(row):
        raw = str(row["unit_price"])
        price = clean_price(raw)
        if "€" in raw:
            price *= EUR_TO_USD
        return price

    orders["clean_price"] = orders.apply(convert_price, axis=1)
    orders["paid_price"] = orders["clean_price"] * orders["quantity"]

    author_col = ":author"

    if author_col not in books.columns:
        print("WARNING: No author field detected in YAML!")
        books["authors_list"] = [[] for _ in range(len(books))]
    else:
        books["authors_list"] = books[author_col].apply(normalize_author_list)


    author_map = dict(zip(books[":id"] if ":id" in books.columns else books["id"], books["authors_list"]))

    orders["authors"] = orders["book_id"].map(author_map)

    #daily_revenue
    daily_revenue = orders.groupby("date")["paid_price"].sum().sort_index()

    #Top 5 days
    top5_days = daily_revenue.sort_values(ascending=False).head(5)
    formatted_top5 = top5_days.rename(lambda d: d.strftime("%Y-%m-%d"))

    #unique
    user_groups = reconcile_users(users)
    unique_user_count = len(user_groups)

    author_sets = set()

    for auth_list in books["authors_list"]:
        tup = tuple(sorted(auth_list))
        author_sets.add(tup)

    unique_author_sets_count = len(author_sets)

    #most popular
    from collections import Counter
    counter = Counter()

    for _, row in orders.iterrows():
        key = tuple(sorted(row["authors"])) if row["authors"] else ()
        counter[key] += row["quantity"]

    most_popular_set = counter.most_common(1)[0][0]
    most_popular_authors = list(most_popular_set)

    #top customer
    user_spend = orders.groupby("user_id")["paid_price"].sum()
    top_uid = user_spend.idxmax()

    best_group = [grp for grp in user_groups if top_uid in grp][0]

    #plot
    plt.figure(figsize=(10, 4))
    plt.plot(daily_revenue.index, daily_revenue.values)
    plt.title(f"Daily Revenue – {folder}")
    plt.xlabel("Date")
    plt.ylabel("Revenue (USD)")
    plt.tight_layout()
    plt.show()

    #result
    return {
        "top_5_days": formatted_top5,
        "unique_users": unique_user_count,
        "unique_author_sets": unique_author_sets_count,
        "most_popular_authors": most_popular_authors,
        "best_customer_ids": best_group,
        "daily_revenue": daily_revenue,
    }

pd.options.display.float_format = '{:.2f}'.format

all_results = {}

for folder in DATASETS:
    all_results[folder] = process_dataset(folder)

print("\n\n=================== FINAL RESULTS ===================")
for folder, res in all_results.items():
    print("\n", folder)
    print("Top 5 days:")
    print(res["top_5_days"].to_string(index=True))
    print("Unique users:", res["unique_users"])
    print("Unique author sets:", res["unique_author_sets"])
    print("Most popular author(s):", ", ".join(res["most_popular_authors"]))
    print("Best buyer (aliases):", res["best_customer_ids"])
