import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset

class MultiModalDataset(Dataset):
    def __init__(self, data, args):
        """
        初始化数据集类
        :param data: 包含 train, valid, test 的数据字典
        :param args
        """
        self.data = data  # 包含 train, valid, test 的数据
        self.add_noise = True
        self.noise_level = args.noise
        
        # 数据内容
        self.ids = self.data['id']
        self.audio = self.data['audio']
        self.vision = self.data['vision']
        self.text = self.data['text']
        self.annotations = self.data['annotations']
        self.classification_labels = self.data['classification_labels']
        self.regression_labels = self.data['regression_labels']
    
    def __len__(self):
        """返回数据集的大小"""
        return len(self.ids)
    
    def __getitem__(self, idx):
        """
        根据索引获取样本
        :param idx: 样本的索引
        :return: 返回一个字典，包含数据和标签
        """
        sample = {}
        
        # 音频数据
        audio = torch.tensor(self.audio[idx], dtype=torch.float32)
        if self.add_noise:
            audio = self.add_gaussian_noise(audio, self.noise_level)
        sample['audio'] = audio
        
        # 视觉数据
        vision = torch.tensor(self.vision[idx], dtype=torch.float32)
        if self.add_noise:
            vision = self.add_gaussian_noise(vision, self.noise_level)
        sample['vision'] = vision
        
        # 文本数据
        text = torch.tensor(self.text[idx], dtype=torch.float32)
        if self.add_noise:
            text = self.add_gaussian_noise(text, self.noise_level)
        sample['text'] = text
        
        # 标签
        sample['classification_label'] = torch.tensor(self.classification_labels[idx], dtype=torch.long)
        sample['regression_label'] = torch.tensor(self.regression_labels[idx], dtype=torch.float32)
        
        return sample
    
    def add_gaussian_noise(self, data, noise_level):
        """
        添加高斯噪声
        :param data: 输入数据张量
        :param noise_level: 噪声强度
        :return: 添加噪声后的数据
        """
        if noise_level > 0.0:
            noise = torch.randn_like(data) * noise_level
            return data + noise
        else:
            return data
        


# Keys in the dictionary: dict_keys(['train', 'valid', 'test'])

# Key: train, Type: <class 'dict'>, Length: 9
# Keys in the sub-dictionary: dict_keys(['raw_text', 'audio', 'vision', 'id', 'text', 'text_bert', 'annotations', 'classification_labels', 'regression_labels'])
#   Sub-Key: raw_text, Type: <class 'numpy.ndarray'>
#     Length/Shape: (16326,)
#   Sub-Key: audio, Type: <class 'numpy.ndarray'>
#     Length/Shape: (16326, 50, 74)
#   Sub-Key: vision, Type: <class 'numpy.ndarray'>
#     Length/Shape: (16326, 50, 35)
#   Sub-Key: id, Type: <class 'list'>
#     Length/Shape: 16326
#   Sub-Key: text, Type: <class 'numpy.ndarray'>
#     Length/Shape: (16326, 50, 768)
#   Sub-Key: text_bert, Type: <class 'numpy.ndarray'>
#     Length/Shape: (16326, 3, 50)
#   Sub-Key: annotations, Type: <class 'list'>
#     Length/Shape: 16326
#   Sub-Key: classification_labels, Type: <class 'numpy.ndarray'>
#     Length/Shape: (16326,)
#   Sub-Key: regression_labels, Type: <class 'numpy.ndarray'>
#     Length/Shape: (16326,)

# Key: valid, Type: <class 'dict'>, Length: 9
# Keys in the sub-dictionary: dict_keys(['raw_text', 'audio', 'vision', 'id', 'text', 'text_bert', 'annotations', 'classification_labels', 'regression_labels'])
#   Sub-Key: raw_text, Type: <class 'numpy.ndarray'>
#     Length/Shape: (1871,)
#   Sub-Key: audio, Type: <class 'numpy.ndarray'>
#     Length/Shape: (1871, 50, 74)
#   Sub-Key: vision, Type: <class 'numpy.ndarray'>
#     Length/Shape: (1871, 50, 35)
#   Sub-Key: id, Type: <class 'list'>
#     Length/Shape: 1871
#   Sub-Key: text, Type: <class 'numpy.ndarray'>
#     Length/Shape: (1871, 50, 768)
#   Sub-Key: text_bert, Type: <class 'numpy.ndarray'>
#     Length/Shape: (1871, 3, 50)
#   Sub-Key: annotations, Type: <class 'list'>
#     Length/Shape: 1871
#   Sub-Key: classification_labels, Type: <class 'numpy.ndarray'>
#     Length/Shape: (1871,)
#   Sub-Key: regression_labels, Type: <class 'numpy.ndarray'>
#     Length/Shape: (1871,)

# Key: test, Type: <class 'dict'>, Length: 9
# Keys in the sub-dictionary: dict_keys(['raw_text', 'audio', 'vision', 'id', 'text', 'text_bert', 'annotations', 'classification_labels', 'regression_labels'])
#   Sub-Key: raw_text, Type: <class 'numpy.ndarray'>
#     Length/Shape: (4659,)
#   Sub-Key: audio, Type: <class 'numpy.ndarray'>
#     Length/Shape: (4659, 50, 74)
#   Sub-Key: vision, Type: <class 'numpy.ndarray'>
#     Length/Shape: (4659, 50, 35)
#   Sub-Key: id, Type: <class 'list'>
#     Length/Shape: 4659
#   Sub-Key: text, Type: <class 'numpy.ndarray'>
#     Length/Shape: (4659, 50, 768)
#   Sub-Key: text_bert, Type: <class 'numpy.ndarray'>
#     Length/Shape: (4659, 3, 50)
#   Sub-Key: annotations, Type: <class 'list'>
#     Length/Shape: 4659
#   Sub-Key: classification_labels, Type: <class 'numpy.ndarray'>
#     Length/Shape: (4659,)
#   Sub-Key: regression_labels, Type: <class 'numpy.ndarray'>
#     Length/Shape: (4659,)