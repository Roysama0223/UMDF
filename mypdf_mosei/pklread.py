import pickle
import numpy as np
# 加载 .pkl 文件
with open(r"E:\CodePoject\mypdf\aligned_50.pkl\aligned_50.pkl", "rb") as file:
    data = pickle.load(file)

# 打印数据的类型和结构
print("Type of data:", type(data))  # 查看数据类型
print("Keys in the dictionary:", data.keys())  # 查看主字典的键

# 遍历主字典的每个键（'train', 'valid', 'test'）
for split in ['train', 'valid', 'test']:
    print(f"\nKey: {split}, Type: {type(data[split])}, Length: {len(data[split])}")
    print("Keys in the sub-dictionary:", data[split].keys())  # 查看子字典的键

    # 遍历子字典的每个键
    for key in data[split].keys():
        value = data[split][key]
        print(f"  Sub-Key: {key}, Type: {type(value)}")
        if isinstance(value, list) or isinstance(value, np.ndarray):
            print(f"    Length/Shape: {len(value) if isinstance(value, list) else value.shape}")
        else:
            print(f"    Value: {value}")



#   Sub-Key: audio
#     Type: <class 'numpy.ndarray'>
#     Shape: (1284, 50, 5)  # 音频特征，50 个时间步，每个时间步有 5 个特征

#   Sub-Key: vision
#     Type: <class 'numpy.ndarray'>
#     Shape: (1284, 50, 20)  # 视觉特征，50 个时间步，每个时间步有 20 个特征

#   Sub-Key: id
#     Type: <class 'list'>
#     Length: 1284  # 每个样本的唯一标识符

#   Sub-Key: text
#     Type: <class 'numpy.ndarray'>
#     Shape: (1284, 50, 768)  # 文本特征（可能是 BERT 的嵌入向量），50 个时间步，每个时间步有 768 个特征

#   Sub-Key: classification_labels
#     Type: <class 'numpy.ndarray'>
#     Shape: (1284,)  # 分类任务的标签

#   Sub-Key: regression_labels
#     Type: <class 'numpy.ndarray'>
#     Shape: (1284,)  # 回归任务的标签