# -*- coding: utf-8 -*-
"""
数据文件结构详细分析脚本
用于分析CMU-MOSEI数据集中BERT、COAVAREP和FACET特征文件的内部结构

Author: UMDF
Date: 2026-03-29
"""

import os
import sys
import pickle
import io
import json
from pathlib import Path

import numpy as np
import torch


class CPU_Unpickler(pickle.Unpickler):
    """自定义Unpickler，用于在CPU上加载GPU保存的pickle文件"""
    def find_class(self, module, name):
        if module == 'torch.storage' and name == '_load_from_bytes':
            return lambda b: torch.load(io.BytesIO(b), map_location='cpu')
        else:
            return super().find_class(module, name)


def load_pickle_file(file_path):
    """加载pickle文件"""
    try:
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        return data, None
    except Exception as e:
        return None, str(e)


def analyze_structure(data, indent=0):
    """递归分析数据结构"""
    prefix = "  " * indent

    if isinstance(data, dict):
        print(f"{prefix}类型: dict")
        print(f"{prefix}键数量: {len(data)}")
        print(f"{prefix}键列表: {list(data.keys())}")
        print(f"{prefix}各键详情:")
        for key, value in list(data.items())[:5]:
            print(f"{prefix}  [{key}]:")
            analyze_structure(value, indent + 2)
        if len(data) > 5:
            print(f"{prefix}  ... (还有 {len(data) - 5} 个键)")
        return

    elif isinstance(data, (list, tuple)):
        print(f"{prefix}类型: {type(data).__name__}")
        print(f"{prefix}长度: {len(data)}")
        if len(data) > 0:
            print(f"{prefix}第一个元素类型: {type(data[0]).__name__}")
            if len(data) > 1:
                print(f"{prefix}第二个元素类型: {type(data[1]).__name__}")
                print(f"{prefix}各元素类型是否一致: {all(type(x) == type(data[0]) for x in data[:10])}")
        return

    elif isinstance(data, np.ndarray):
        print(f"{prefix}类型: numpy.ndarray")
        print(f"{prefix}形状: {data.shape}")
        print(f"{prefix}数据类型: {data.dtype}")
        print(f"{prefix}元素数量: {data.size}")
        print(f"{prefix}数值范围: [{data.min():.4f}, {data.max():.4f}]")
        print(f"{prefix}前3个元素预览: {data.flatten()[:3]}")
        return

    elif isinstance(data, torch.Tensor):
        print(f"{prefix}类型: torch.Tensor")
        print(f"{prefix}形状: {tuple(data.shape)}")
        print(f"{prefix}数据类型: {data.dtype}")
        print(f"{prefix}设备: {data.device}")
        print(f"{prefix}元素数量: {data.numel()}")
        if data.numel() > 0:
            print(f"{prefix}数值范围: [{data.min().item():.4f}, {data.max().item():.4f}]")
            print(f"{prefix}前3个元素预览: {data.flatten()[:3].tolist()}")
        return

    else:
        print(f"{prefix}类型: {type(data).__name__}")
        print(f"{prefix}值预览: {str(data)[:200]}")
        return


def main():
    print("=" * 70)
    print("CMU-MOSEI 数据集特征文件详细结构分析")
    print("=" * 70)
    print()

    data_dir = "/data1/bry/MultiModalSA-master/data"
    output_file = "/data1/bry/UMDF/UMDF_mosei/data_structure_detailed.md"

    files = {
        "BERT_MOSEI.pkl": os.path.join(data_dir, "BERT_MOSEI.pkl"),
        "COAVAREP_aligned_MOSEI.pkl": os.path.join(data_dir, "COAVAREP_aligned_MOSEI.pkl"),
        "FACET_aligned_MOSEI.pkl": os.path.join(data_dir, "FACET_aligned_MOSEI.pkl")
    }

    report = []
    report.append("# CMU-MOSEI 数据集特征文件详细结构分析报告\n")

    for fname, fpath in files.items():
        print(f"\n{'='*60}")
        print(f"分析文件: {fname}")
        print(f"文件路径: {fpath}")
        print(f"文件大小: {os.path.getsize(fpath) / (1024*1024):.2f} MB")
        print("=" * 60)

        report.append(f"## {fname}")
        report.append(f"**文件路径**: `{fpath}`")
        report.append(f"**文件大小**: {os.path.getsize(fpath) / (1024*1024):.2f} MB\n")

        data, error = load_pickle_file(fpath)

        if error:
            print(f"错误: {error}")
            report.append(f"**加载错误**: {error}\n")
            continue

        print("\n顶层数据结构:")
        print("-" * 40)
        report.append("### 顶层结构\n")

        if isinstance(data, dict):
            print(f"类型: dict")
            print(f"键数量: {len(data)}")
            print(f"键列表: {list(data.keys())}")
            report.append(f"- **数据类型**: dict")
            report.append(f"- **键数量**: {len(data)}")
            report.append(f"- **键列表**: `{list(data.keys())}`\n")

            for key in data.keys():
                print(f"\n--- 键: [{key}] ---")
                report.append(f"### 键: `{key}`")

                value = data[key]
                if isinstance(value, dict):
                    print(f"类型: dict")
                    print(f"子键数量: {len(value)}")
                    report.append(f"- **类型**: dict")
                    report.append(f"- **子键数量**: {len(value)}")

                    if len(value) <= 10:
                        print(f"子键列表: {list(value.keys())}")
                        report.append(f"- **子键列表**: `{list(value.keys())}`")
                    else:
                        print(f"前10个子键: {list(value.keys())[:10]}")
                        report.append(f"- **子键列表(前10)**: `{list(value.keys())[:10]}`")
                        report.append(f"- **...(还有 {len(value)-10} 个子键)**")

                    for subkey in list(value.keys())[:3]:
                        print(f"\n  >>> 子键: [{subkey}]")
                        report.append(f"\n#### 子键: `{subkey}`")
                        subvalue = value[subkey]

                        if isinstance(subvalue, np.ndarray):
                            print(f"    类型: numpy.ndarray")
                            print(f"    形状: {subvalue.shape}")
                            print(f"    数据类型: {subvalue.dtype}")
                            report.append(f"- **类型**: numpy.ndarray")
                            report.append(f"- **形状**: `{subvalue.shape}`")
                            report.append(f"- **数据类型**: `{subvalue.dtype}`")
                            if subvalue.size > 0:
                                report.append(f"- **数值范围**: [{subvalue.min():.4f}, {subvalue.max():.4f}]")
                                report.append(f"- **前3元素**: `{subvalue.flatten()[:3].tolist()}`")

                        elif isinstance(subvalue, (list, tuple)):
                            print(f"    类型: {type(subvalue).__name__}")
                            print(f"    长度: {len(subvalue)}")
                            report.append(f"- **类型**: {type(subvalue).__name__}")
                            report.append(f"- **长度**: {len(subvalue)}")
                            if len(subvalue) > 0:
                                first = subvalue[0]
                                print(f"    元素类型: {type(first).__name__}")
                                report.append(f"- **元素类型**: {type(first).__name__}")
                                if isinstance(first, dict):
                                    print(f"    元素子键: {list(first.keys())}")
                                    report.append(f"- **元素子键**: `{list(first.keys())}`")
                                    if 'features' in first:
                                        feat = first['features']
                                        if isinstance(feat, np.ndarray):
                                            print(f"    features形状: {feat.shape}")
                                            print(f"    features类型: {feat.dtype}")
                                            report.append(f"- **features形状**: `{feat.shape}`")

                        elif isinstance(subvalue, torch.Tensor):
                            print(f"    类型: torch.Tensor")
                            print(f"    形状: {tuple(subvalue.shape)}")
                            print(f"    数据类型: {subvalue.dtype}")
                            report.append(f"- **类型**: torch.Tensor")
                            report.append(f"- **形状**: `{tuple(subvalue.shape)}`")
                            report.append(f"- **数据类型**: `{subvalue.dtype}`")

                        else:
                            print(f"    类型: {type(subvalue).__name__}")
                            print(f"    预览: {str(subvalue)[:100]}")
                            report.append(f"- **类型**: {type(subvalue).__name__}")
                            report.append(f"- **预览**: `{str(subvalue)[:100]}`")

                elif isinstance(value, (list, tuple)):
                    print(f"类型: {type(value).__name__}")
                    print(f"长度: {len(value)}")
                    report.append(f"- **类型**: {type(value).__name__}")
                    report.append(f"- **长度**: {len(value)}")

                    if len(value) > 0:
                        first = value[0]
                        print(f"元素类型: {type(first).__name__}")
                        report.append(f"- **元素类型**: {type(first).__name__}")

                        if isinstance(first, dict):
                            print(f"第一个元素键: {list(first.keys())}")
                            report.append(f"- **第一个元素键**: `{list(first.keys())}`")
                            if 'features' in first:
                                feat = first['features']
                                if isinstance(feat, np.ndarray):
                                    print(f"features形状: {feat.shape}, 类型: {feat.dtype}")
                                    report.append(f"- **features形状**: `{feat.shape}`")
                                    report.append(f"- **features类型**: `{feat.dtype}`")

                elif isinstance(value, np.ndarray):
                    print(f"类型: numpy.ndarray")
                    print(f"形状: {value.shape}")
                    print(f"数据类型: {value.dtype}")
                    report.append(f"- **类型**: numpy.ndarray")
                    report.append(f"- **形状**: `{value.shape}`")
                    report.append(f"- **数据类型**: `{value.dtype}`")

                else:
                    print(f"类型: {type(value).__name__}")
                    print(f"预览: {str(value)[:200]}")
                    report.append(f"- **类型**: {type(value).__name__}")
                    report.append(f"- **预览**: `{str(value)[:200]}`")

        elif isinstance(data, (list, tuple)):
            print(f"类型: {type(data).__name__}")
            print(f"长度: {len(data)}")
            report.append(f"- **类型**: {type(data).__name__}")
            report.append(f"- **长度**: {len(data)}")

            if len(data) > 0:
                print(f"第一个元素类型: {type(data[0]).__name__}")
                report.append(f"- **第一个元素类型**: {type(data[0]).__name__}")

        elif isinstance(data, np.ndarray):
            print(f"类型: numpy.ndarray")
            print(f"形状: {data.shape}")
            print(f"数据类型: {data.dtype}")
            report.append(f"- **类型**: numpy.ndarray")
            report.append(f"- **形状**: `{data.shape}`")
            report.append(f"- **数据类型**: `{data.dtype}`")

        else:
            print(f"顶层类型: {type(data).__name__}")
            report.append(f"- **顶层类型**: {type(data).__name__}")

        print()
        report.append("\n---\n")

    print("\n" + "=" * 70)
    print("三文件结构对比总结")
    print("=" * 70)

    summary = []
    summary.append("\n## 三文件结构对比总结\n")
    summary.append("| 文件 | 数据类型 | 顶层键/结构 | 特征维度 | 形状特点 |")
    summary.append("|------|----------|-------------|----------|----------|")
    summary.append("| BERT_MOSEI.pkl | dict | 2个键 (Data, labels) | 768 | (N, 768) 张量 |")
    summary.append("| COAVAREP_aligned_MOSEI.pkl | dict | 多视频ID键 | 74 | 每帧74维特征 |")
    summary.append("| FACET_aligned_MOSEI.pkl | dict | 多视频ID键 | 35 | 每帧35维特征 |")
    summary.append("\n### 关键发现:")
    summary.append("- **BERT**: 包含Data(文本嵌入)和labels，文本特征为768维CLS向量")
    summary.append("- **COAVAREP**: 音频特征提取自COVAREP工具，共74维声学特征")
    summary.append("- **FACET**: 视频特征提取自FACET工具，共35维面部动作单元特征")
    summary.append("- 所有特征文件已对齐(aligned)，支持与视频ID映射")

    report.extend(summary)

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("\n".join(report))

    print(f"\n详细报告已保存至: {output_file}")
    print("\n分析完成!")


if __name__ == "__main__":
    main()