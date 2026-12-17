import pandas as pd
import json
import random

cat = "books"
min_sc = 5
min_uc = 5

file_path = f"./{cat}.txt"
df = pd.read_csv(file_path, sep=" ", header=None)
df.columns = ['uid', 'sid', 'rating', 'timestamp']

df = df.drop('rating', axis=1)

item_sizes = df.groupby('sid').size()
good_items = item_sizes.index[item_sizes >= min_sc]
df = df[df['sid'].isin(good_items)]

user_sizes = df.groupby('uid').size()
good_users = user_sizes.index[user_sizes >= min_uc]
df = df[df['uid'].isin(good_users)]

umap = {u: i+1 for i, u in enumerate(set(df['uid']))}
smap = {s: i+1 for i, s in enumerate(set(df['sid']))}
df['uid'] = df['uid'].map(umap)
df['sid'] = df['sid'].map(smap)

with open(f'./{cat}_umap_adv.json', 'w') as fp:
    json.dump(umap, fp)
with open(f'./{cat}_smap_adv.json', 'w') as fp:
    json.dump(smap, fp)
print(f"umap: {len(umap)}, smap: {len(smap)}")

df.sort_values(['uid', 'timestamp'], ascending=[True, True], inplace=True)
print(df.head())

df = df.drop('timestamp', axis=1)
print(df.head())

df.to_csv(f"./{cat}_p.txt", sep=" ", header=False, index=False)


