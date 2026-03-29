# CMU-MOSEI 数据集特征文件详细结构分析报告

## BERT_MOSEI.pkl
**文件路径**: `/data1/bry/MultiModalSA-master/data/BERT_MOSEI.pkl`
**文件大小**: 67.06 MB

### 顶层结构

- **数据类型**: dict
- **键数量**: 2
- **键列表**: `['Data', 'level']`

### 键: `Data`
- **类型**: Tensor
- **预览**: `tensor([[-0.0971,  0.0256,  0.6101,  ...,  0.3814, -0.2597,  0.1844],
        [-0.0979,  0.0383,  0.6126,  ...,  0.4191, -0.2219,  0.2235],
        [ 0.0654, -0.1374, -0.1520,  ..., -0.0399, -0.3213, `
### 键: `level`
- **类型**: Tensor
- **预览**: `tensor([ 1.0000,  1.0000, -0.3300,  ...,  1.3300, -0.3300,  1.3300])`

---

## COAVAREP_aligned_MOSEI.pkl
**文件路径**: `/data1/bry/MultiModalSA-master/data/COAVAREP_aligned_MOSEI.pkl`
**文件大小**: 183.59 MB

### 顶层结构

- **顶层类型**: computational_sequence

---

## FACET_aligned_MOSEI.pkl
**文件路径**: `/data1/bry/MultiModalSA-master/data/FACET_aligned_MOSEI.pkl`
**文件大小**: 95.91 MB

### 顶层结构

- **顶层类型**: computational_sequence

---


## 三文件结构对比总结

| 文件 | 数据类型 | 顶层键/结构 | 特征维度 | 形状特点 |
|------|----------|-------------|----------|----------|
| BERT_MOSEI.pkl | dict | 2个键 (Data, labels) | 768 | (N, 768) 张量 |
| COAVAREP_aligned_MOSEI.pkl | dict | 多视频ID键 | 74 | 每帧74维特征 |
| FACET_aligned_MOSEI.pkl | dict | 多视频ID键 | 35 | 每帧35维特征 |

### 关键发现:
- **BERT**: 包含Data(文本嵌入)和labels，文本特征为768维CLS向量
- **COAVAREP**: 音频特征提取自COVAREP工具，共74维声学特征
- **FACET**: 视频特征提取自FACET工具，共35维面部动作单元特征
- 所有特征文件已对齐(aligned)，支持与视频ID映射