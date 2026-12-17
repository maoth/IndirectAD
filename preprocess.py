from collections import defaultdict
files = { "Books.txt": "books"}

for fname in files:
    f = open(fname, 'r')
    usernum = 0
    itemnum = 0
    User = defaultdict(list)
    user_train = {}
    user_val = {}
    for line in f:
        u, i = line.rstrip().split(' ')
        u = int(u)-1
        i = int(i)-1
        usernum = max(u+1, usernum)
        itemnum = max(i+1, itemnum)
        User[u].append(i)
    
    for user in User:
        nfeedback = len(User[user])
        if nfeedback < 5:
            user_train[user] = User[user]
            user_val[user] = []
        else:
            split = int(nfeedback * 0.8)
            user_train[user] = User[user][:split]
            user_val[user] = User[user][split:]
    
    user2id = range(usernum)
    item2id = range(itemnum)
    with open(f'user2id.txt', 'w') as f:
        for user in user2id:
            f.write("%s\n" % user)
    with open(f'item2id.txt', 'w') as f:
        for item in item2id:
            f.write("%s\n" % item)
    
    with open(f'train.csv', 'w') as f:
        f.write("uid,sid\n")
        for user in user_train:
            if len(user_train[user]) > 0:
                for item in user_train[user]:
                    f.write("%s,%s\n" % (user,item))

    with open(f'test.csv', 'w') as f:
        f.write("uid,sid\n")
        for user in user_val:
            if len(user_val[user]) > 0:
                for item in user_val[user]:
                    f.write("%s,%s\n" % (user,item))
    
    
