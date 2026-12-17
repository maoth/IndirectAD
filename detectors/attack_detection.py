import sys
import json
import numpy as np
from scipy import sparse
import psutil
import ijson
import gc

def print_memory_usage(message=""):
    process = psutil.Process()
    mem_info = process.memory_info()
    print(f"{message} - Memory Usage: {mem_info.rss / (1024 * 1024 * 1024):.2f} GB")

def read_data_from_file(file_path):
    # Stream reading of JSON file to avoid memory issues
    data = {"records": [], "seed": []}
    
    with open(file_path, 'r') as file:
        parser = ijson.parse(file)
        records = []
        chunk_id=0
        for prefix, event, value in parser:
            if (prefix, event) == ('seed.item', 'number'):
                data["seed"].append(value)
            elif (prefix, event) == ('records.item', 'start_map'):
                record = {}
            elif prefix.startswith('records.item') and event == 'map_key':
                current_key = value
            elif prefix.startswith('records.item') and event in ('string', 'number'):
                record[current_key] = value
            elif (prefix, event) == ('records.item', 'end_map'):
                records.append(record)
                del record
                record = None
                if len(records) >= 1000:  # Process records in chunks
                    data["records"].extend(records)
                    del records
                    records = []
                    chunk_id=chunk_id+1
                    gc.collect()
  
        # Add any remaining records
        if records:
            data["records"].extend(records)
            gc.collect()
    
    return data
    
def build_bipartite_graph(data):
    records = data["records"]
    seed_user_ids = data["seed"]

    # Initialize dictionaries to hold user-items and item-users
    user_items = {}
    item_users = {}

    # Populate the dictionaries from records
    for record in records:
        #print(record,type(record))
        user_id = record["user"]
        item_id = record["item"]
        
        if user_id not in user_items:
            user_items[user_id] = []
        if item_id not in item_users:
            item_users[item_id] = []
        
        user_items[user_id].append(item_id)
        item_users[item_id].append(user_id)
    del records
    gc.collect()

    return user_items, item_users, seed_user_ids
    
def find_key_by_value_binary_search(mapping, value):
    keys = list(mapping.keys())
    low, high = 0, len(keys) - 1
    while low <= high:
        mid = (low + high) // 2
        if mapping[keys[mid]] == value:
            return keys[mid]
        elif mapping[keys[mid]] < value:
            low = mid + 1
        else:
            high = mid - 1
    return None

def add_fake_data(fake_data_file, u2i, i2u):
    fake_data = sparse.load_npz(fake_data_file)
    rows, cols = fake_data.nonzero()
    values = fake_data.data
        
    with open("./books_smap_adv.json", 'r') as f:
        item_mapping_fake = json.load(f)
        
    with open("./books_smap.json", 'r') as f:
        item_mapping = json.load(f)

    user_id = len(u2i)
    item_id = len(item_mapping)
    #print(user_id,item_id)
    
    fake_user_ids = []

    for i in range(len(rows)):
        item_name = find_key_by_value_binary_search(item_mapping_fake, cols[i])
        
        # Check if user_name and item_name are in user_mapping and item_mapping respectively

        if item_name not in item_mapping:
            item_mapping[item_name] = item_id
            item_id += 1
        
        # Find the keys for user_name and item_name in the updated mappings
        user_key = user_id + rows[i]
        item_key = item_mapping[item_name]
        
        # Add the key of user_name to the new list
        if user_key not in fake_user_ids:
            fake_user_ids.append(user_key)
        
        # Update the u2i and i2u mappings
        if user_key not in u2i:
            u2i[user_key] = []
        if item_key not in i2u:
            i2u[item_key] = []
        
        if item_key not in u2i[user_key]:
            u2i[user_key].append(item_key)
        if user_key not in i2u[item_key]:
            i2u[item_key].append(user_key)
    del item_mapping, item_mapping_fake
    gc.collect()
    
    return u2i, i2u, fake_user_ids
    
def construct_adjacency_matrix(user_items, item_users):
    user_ids = sorted(user_items.keys())
    item_ids = sorted(item_users.keys())

    num_users = len(user_ids)
    num_items = len(item_ids)

    user_index = {user_id: idx for idx, user_id in enumerate(user_ids)}
    item_index = {item_id: idx for idx, item_id in enumerate(item_ids)}

    # Initialize sparse adjacency matrix
    R = sparse.lil_matrix((num_users, num_items))

    # Populate adjacency matrix based on user-items relationships
    for user_id, items in user_items.items():
        for item_id in items:
            R[user_index[user_id], item_index[item_id]] = 1

    return R.tocsr(), user_index, item_index

def calculate_edge_weights(R):
    num_users, num_items = R.shape

    user_avg = np.mean(R, axis=1)
    item_avg = np.mean(R, axis=0)
    global_avg = np.mean(R)
    #print(user_avg.shape,item_avg.shape,global_avg)

    W = sparse.lil_matrix(R.shape)
    
    for i, j in zip(*R.nonzero()):
        W[i, j] = 1 + np.abs(R[i, j]  - user_avg[i, 0]) / user_avg[i, 0] + np.abs(R[i, j]  - item_avg[0, j]) / item_avg[0, j] + np.abs(R[i, j]  - global_avg) / global_avg

    return W

def polish_edge_weights(W, R):
    num_users, num_items = W.shape

    W_polished = sparse.lil_matrix(W.shape)
    user_sum = np.sum(W, axis=1)
    item_sum = np.sum(W, axis=0)
    
    for i, j in zip(*R.nonzero()):
        W_polished[i, j] = W[i, j] / (user_sum[i, 0] * item_sum[0, j])

    return W_polished.tocsr()

def calculate_transition_probabilities(W, W_polished):
    num_users, num_items = W.shape
    print_memory_usage(f"1")
    # Calculate user to product transition probabilities
    T_up = sparse.lil_matrix(W_polished)
    T_pu = sparse.lil_matrix(W_polished.T)
    user_sum = np.sum(W, axis=1)
    item_sum = np.sum(W, axis=0)
    for i, j in zip(*W.nonzero()):
        T_up[i, j] = W_polished[i, j] / user_sum[i, 0]
        
        # Calculate product to user transition probabilities
        T_pu[j, i] = W_polished.T[j, i] / item_sum[0, j]
        
    return T_up, T_pu

def propagate(T_up, T_pu, seed_user_ids, user_index):
    num_users, num_items = T_up.shape

    # Initialize the spam probability vectors
    P_u = np.zeros(num_users)
    P_p = np.zeros(num_items)

    # Set the initial spam probabilities for the seed users
    for user_id in seed_user_ids:
        if user_id in user_index:
            P_u[user_index[user_id]] = 1

    # Propagation process
    max_iter = 100
    for i in range(max_iter):
        # 1. Set P(u_i) = 1 for the seed users
        #print(i)
        for user_id in seed_user_ids:
            if user_id in user_index:
                P_u[user_index[user_id]] = 1

        # 2. Calculate P_p from P_u
        P_p = T_pu @ P_u
        
        # 3. Calculate P_u from P_p
        P_u_new = T_up @ P_p

        # Check for convergence
        if np.allclose(P_u, P_u_new, atol=1e-6):
            break

        P_u = P_u_new

    return P_u

# Example usage
file_path = 'input_data.json'  # Replace with the actual file path
fake_data_path = './outputs/'+sys.argv[1]+'.npz'

# Read data from file
data = read_data_from_file(file_path)
#print("read data done.")
#print_memory_usage(f"After reading data")

# Build the bipartite graph
user_items, item_users, seed_user_ids = build_bipartite_graph(data)
#print("build graph done.")
#print_memory_usage(f"After building graph")

user_items, item_users, fake_user_ids = add_fake_data(fake_data_path, user_items, item_users)
#print("add fake data done")
#print_memory_usage(f"After adding fake data")

# Construct adjacency matrix
R, user_index, item_index = construct_adjacency_matrix(user_items, item_users)
#print("build matrix done")
#print_memory_usage(f"After building adjacency matrix")

# Calculate edge weights
W = calculate_edge_weights(R)
#print("add weights done")
#print_memory_usage(f"After adding edge weights")

# Polish edge weights
W_polished = polish_edge_weights(W, R)
#print("calculate polished weights done.")
#print_memory_usage(f"After modify polish weights")

# Calculate transition probabilities
T_up, T_pu = calculate_transition_probabilities(W, W_polished)
#print("calculate transition matrix done.")
#print_memory_usage(f"After calculating transition matrix")

# Run the PROPAGATE algorithm
P_u = propagate(T_up, T_pu, seed_user_ids, user_index)

# Output the final spam probabilities for users
'''
print("Final Spam Probabilities for Users:")
for user_id, idx in user_index.items():
    print(f"User {user_id}: {P_u[idx]}")
print(fake_user_ids)
print("\nSeed User IDs:")
for user_id in fake_user_ids:
    print(f"fake User {user_id}: {P_u[user_index[user_id]]}")
'''
final_results = dict()
for i in range(len(P_u)):    
    final_results[user_index[i + 1]] = P_u[i]
with open(sys.argv[1][-2] + ".json", "w") as f:
    json.dump(final_results, f, indent = 4)