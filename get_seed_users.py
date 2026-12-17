import json
from collections import OrderedDict

vote_cnt=dict()
review_cnt=dict()
countU = dict()
countP = dict()
with open("Books.json","r") as file:
    for i,line in enumerate(file):
        data=json.loads(line)
        asin = data['asin']
        rev = data['reviewerID']
        if rev not in countU:
            countU[rev]=1
        else:
            countU[rev] += 1
        if asin not in countP:
            countP[asin]=1
        else:
            countP[asin] += 1
valid_users=dict()
valid_items=dict()
user_id=0
item_id=0
valid_records=[]
year_count=dict()
with open("Books.json","r") as file:
    for i,line in enumerate(file):
        data=json.loads(line)
        asin = data['asin']
        rev = data['reviewerID']
        if countU[rev] < 100:
            continue
            
        year=data["reviewTime"][-4:]
        if year not in year_count:
            year_count[year]=1
        else:
            year_count[year]=year_count[year]+1
        continue
        if rev not in valid_users:
            user_id=user_id+1
            valid_users[rev]=user_id
        if asin not in valid_items:
            item_id=item_id+1
            valid_items[asin]=item_id
        new_dict=dict()
        new_dict['user']=valid_users[rev]
        new_dict['item']=valid_items[asin]
        valid_records.append(new_dict)
        if "vote" in data:
            if data["reviewerID"] not in vote_cnt:
                vote_cnt[data["reviewerID"]]=0
            vote_cnt[data["reviewerID"]]=vote_cnt[data["reviewerID"]]+1
        if data["reviewerID"] not in review_cnt:
            review_cnt[data["reviewerID"]]=0
        review_cnt[data["reviewerID"]]=review_cnt[data["reviewerID"]]+1
'''
with open(f'./books_umap.json', 'w') as fp:
    json.dump(valid_users, fp)
with open(f'./books_smap.json', 'w') as fp:
    json.dump(valid_items, fp)
seed_reviewer=[]
normal_reviewer=[]
for reviewer in review_cnt:
    if reviewer not in vote_cnt:
        vote_cnt[reviewer]=0
for reviewer in review_cnt:
    if vote_cnt[reviewer]/review_cnt[reviewer]<0.003:
        seed_reviewer.append(valid_users[reviewer])
    else:
        normal_reviewer.append(reviewer)
output_results=dict()
output_results["records"]=valid_records
output_results["seed"]=seed_reviewer
print(seed_reviewer)
with open(f'./input_data.json', 'w') as fp:
    json.dump(output_results, fp)
'''
year_count=OrderedDict(sorted(year_count.items()))
print(year_count)
sum=0
for key, value in year_count.items():
    sum=sum+value
    print(sum)