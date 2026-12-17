import json
from collections import defaultdict

year_count = defaultdict()
with open("Books.json","r") as file:
    for i,line in enumerate(file):
        data=json.loads(line)
        if i<=10000:
            print(data["reviewTime"],data["unixReviewTime"])
        year=data["reviewTime"][-4:]
        if year not in year_count:
            year_count[year]=1
        else:
            year_count[year]=year_count[year]+1
print(year_count)