import pickle

file_path = "/path/to/liulitao_data/Libero_Internvl/chunksize_40_H200/dataset_stats.pkl"

with open(file_path, "rb") as f:
    data = pickle.load(f)

# 打印一下结构或关键字段
print(type(data))              # 通常是 dict
import pdb; pdb.set_trace()
print(data.keys())             # 查看包含哪些字段
print(data['observations'])    # 示例查看某个字段

# 一条命令的形式
# (set(data['full_observations'][0])==set(data['observations'])) and all(np.allclose((lambda x: x.detach().cpu().numpy() if hasattr(x,'detach') else np.asarray(x))(data['full_observations'][0][k]), (lambda x: x.detach().cpu().numpy() if hasattr(x,'detach') else np.asarray(x))(data['observations'][k]), rtol=1e-5, atol=1e-8) for k in data['full_observations'][0]) 

# (set(data['full_next_observations'][10])==set(data['next_observations'])) and all(np.allclose((lambda x: x.detach().cpu().numpy() if hasattr(x,'detach') else np.asarray(x))(data['full_next_observations'][10][k]), (lambda x: x.detach().cpu().numpy() if hasattr(x,'detach') else np.asarray(x))(data['next_observations'][k]), rtol=1e-5, atol=1e-8) for k in data['full_next_observations'][10]) 
# import numpy as np; same = (set(data['full_next_observations'][7])==set(data['next_observations'])) and all(np.allclose((lambda x: x.detach().cpu().numpy() if hasattr(x,'detach') else np.asarray(x))(data['full_next_observations'][7][k]), (lambda x: x.detach().cpu().numpy() if hasattr(x,'detach') else np.asarray(x))(data['next_observations'][k]), rtol=1e-5, atol=1e-8) for k in data['full_next_observations'][7]) 