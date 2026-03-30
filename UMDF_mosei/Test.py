# -*- coding: utf-8 -*-
"""
Created on Wed Aug  5 12:47:39 2020

@author: Iacopo

UMDF (Uncertainty-aware Multimodal Deep Fusion) Test/Evaluation Script.
Computes binary and 7-class classification metrics following MultiModalSA-master patterns.
"""
import torch
import os
import pickle
import numpy as np
import random
import json
from datasets import VideosSentenceDataset, VideosWordsDataset
import math
import io
from sklearn.preprocessing import normalize
from models import LateFusion, EarlyFusion, UMDFLateFusion
import pandas as pd
import argparse
import sys


class Args:
    def __init__(self):
        self.experiment_folder = 'experiment'
        self.data_dir = 'data'
        self.AttentionModel = False
        self.Transformer = False
        self.Convolution = False
        self.Raw = False
        self.ModifiedAttention = False
        self.EarlyFusion = False
        self.LateFusion = False
        self.UMDF = True
        self.Normalise = True
        self.audio_shape = 74
        self.video_shape = 35
        self.text_shape = 768
        self.output_dimension = 1
        self.hidden_audio_size = 32
        self.hidden_video_size = 32
        self.hidden_text_size = 64
        self.hidden_size = 32
        self.num_layers = 1
        self.learning_rate = 0.001
        self.batch_size = 32
        self.num_epochs = 100
        self.shuffle = False
        self.bidirectional = False
        self.early_stop = 5
        self.dropout_in = 0.0
        self.dropout_out = 0.0
        self.dropout_encoder_in = 0.0
        self.dropout_encoder_out = 0.0
        self.optimizer = 'Adam'
        self.criterion = 'MSE'
        self.clip = 4.0
        self.save_model = False
        self.seed_value = 56
        self.From_checkpoint = False
        self.audio_file = 'COAVAREP_aligned_MOSEI.pkl'
        self.video_file = 'FACET_aligned_MOSEI.pkl'
        self.text_file = 'BERT_MOSEI.pkl'
        self.training_file = 'df_MOSEI.tsv'
        self.validation_file = 'df_valid_MOSEI.tsv'
        self.test_file = 'df_test_MOSEI.tsv'
        self.exclude_audio = False
        self.exclude_video = False
        self.n_classes = 7
        self.df = True


class MyParser(argparse.ArgumentParser):
    def error(self, message):
        sys.stderr.write('error: %s\n' % message)
        self.print_help()
        sys.exit(2)

parser = MyParser(
        description='UMDF Testing - Uncertainty-aware Multimodal Deep Fusion Evaluation')

parser.add_argument('--experiment_folder', '-folder', default='experiment', type=str,
                    help='Folder storing results and containing data for the current experiment.')
parser.add_argument('--data_dir', '-dir', default='data', type=str,
                    help='Directory for training data.')
parser.add_argument('--EarlyFusion', '-EF', action='store_true', default=False,
                    help='Use the Early Fusion model?')
parser.add_argument('--LateFusion', '-LF', action='store_true', default=False,
                    help='Use the Late Fusion model?')
parser.add_argument('--UMDF', '-umdf', action='store_true', default=True,
                    help='Use the UMDF model?')
parser.add_argument('--Normalise', '-norm', action='store_false', default=True,
                    help='Normalise audio/video tensors?')
parser.add_argument('--audio_shape', '-ash', default=74, type=int,
                    help="Shape of the provided audio feature vectors")
parser.add_argument('--video_shape', '-vsh', default=35, type=int,
                    help="Shape of the provided video feature vectors")
parser.add_argument('--text_shape', '-tsh', default=768, type=int,
                    help="Shape of the provided text feature vectors")
parser.add_argument('--output_dimension', '-out', default=1, type=int,
                    help="Dimension of the output")
parser.add_argument('--hidden_audio_size', '-has', default=32, type=int,
                    help='Number of hidden units in the audio encoder')
parser.add_argument('--hidden_video_size', '-hvs', default=32, type=int,
                    help='Number of hidden units in the video encoder')
parser.add_argument('--hidden_text_size', '-hts', default=64, type=int,
                    help='Number of hidden units in the text subnetwork')
parser.add_argument('--hidden_size', '-hs', default=32, type=int,
                    help='Number of hidden units in the fused classification network')
parser.add_argument('--batch_size', '-bs', default=32, type=int,
                    help='Mini batch size')
parser.add_argument('--dropout_in', '-di', default=0.0, type=float,
                    help='Apply dropout to input of classification network')
parser.add_argument('--dropout_out', '-do', default=0.0, type=float,
                    help='Apply dropout to hidden layer(s)')
parser.add_argument('--dropout_encoder_in', '-dei', default=0.0, type=float,
                    help='Apply dropout to input features')
parser.add_argument('--dropout_encoder_out', '-deo', default=0.0, type=float,
                    help='Apply dropout to output of encoder')
parser.add_argument('--seed_value', default=56, type=int,
                    help='The seed value for random initialisation')
parser.add_argument('--audio_file', '-af', default='COAVAREP_aligned_MOSEI.pkl', type=str,
                    help='Name of the audio file')
parser.add_argument('--video_file', '-vf', default='FACET_aligned_MOSEI.pkl', type=str,
                    help='Name of the video file')
parser.add_argument('--text_file', '-tf', default='BERT_MOSEI.pkl', type=str,
                    help='Name of the text file')
parser.add_argument('--training_file', '-trainf', default='df_MOSEI.tsv', type=str,
                    help='Name of the training file')
parser.add_argument('--validation_file', '-validf', default='df_valid_MOSEI.tsv', type=str,
                    help='Name of the validation file')
parser.add_argument('--test_file', '-testf', default='df_test_MOSEI.tsv', type=str,
                    help='Name of the test file')
parser.add_argument('--exclude_audio', '-ea', action='store_true', default=False,
                    help='Exclude audio modality?')
parser.add_argument('--exclude_video', '-ev', action='store_true', default=False,
                    help='Exclude video modality?')
parser.add_argument('--n_classes', '-nc', default=7, type=int,
                    help='Number of classes for classification')
parser.add_argument('--df', '-df', action='store_true', default=True,
                    help='Use PDF/UMDF uncertainty estimation?')
parser.add_argument('--save_outputs', '-save_out', action="store_true", default=False,
                    help="If included, saves the output metrics")

args = parser.parse_args()

folder = args.experiment_folder
data_dir = args.data_dir
early_fusion = args.EarlyFusion
late_fusion = args.LateFusion
umdf = args.UMDF
normalise = args.Normalise
audio_shape = args.audio_shape
video_shape = args.video_shape
text_shape = args.text_shape
output_dimension = args.output_dimension
hidden_encoder_audio = args.hidden_audio_size
hidden_encoder_video = args.hidden_video_size
text_projection = args.hidden_text_size
hidden_units = args.hidden_size
batch_size = args.batch_size
seed_value = args.seed_value
drop_in = args.dropout_in
drop_out = args.dropout_out
drop_enc_in = args.dropout_encoder_in
drop_enc_out = args.dropout_encoder_out
n_classes = args.n_classes
use_df = args.df

if args.exclude_audio:
    audio = False
else:
    audio = True
if args.exclude_video:
    video = False
else:
    video = True

if torch.cuda.is_available():
    device = torch.device("cuda")
    print('There are %d GPU(s) available.' % torch.cuda.device_count())
    print('We will use the GPU:', torch.cuda.get_device_name(0))
else:
    print('No GPU available, using the CPU instead.')
    device = torch.device("cpu")

df = pd.read_csv(os.path.join(data_dir, args.training_file), delimiter=',', header=0, names=['source', 'sentence', 'polarity', 'hap', 'sad', 'ang', 'surpr', 'disg', 'fear'])
df_valid = pd.read_csv(os.path.join(data_dir, args.validation_file), delimiter=',', header=0, names=['source', 'sentence', 'polarity', 'hap', 'sad', 'ang', 'surpr', 'disg', 'fear'])
df_test = pd.read_csv(os.path.join(data_dir, args.test_file), delimiter=',', header=0, names=['source', 'sentence', 'polarity', 'hap', 'sad', 'ang', 'surpr', 'disg', 'fear'])

class CPU_Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'torch.storage' and name == '_load_from_bytes':
            return lambda b: torch.load(io.BytesIO(b), map_location='cpu')
        else:
            return super().find_class(module, name)

seed_val = seed_value
random.seed(seed_val)
torch.manual_seed(seed_val)
np.random.seed(seed_val)

with open(os.path.join(data_dir, args.text_file), 'rb') as f:
    if device.type == 'cpu':
        feats = CPU_Unpickler(f).load()
    else:
        feats = pickle.load(f)

with open(os.path.join(data_dir, args.audio_file), 'rb') as f:
    COAVAREP = pickle.load(f)

with open(os.path.join(data_dir, args.video_file), 'rb') as f:
    FACET = pickle.load(f)

audio_realigned_test = []
video_realigned_test = []
index_remove_test = []
for ind, s in enumerate(df_test.source.values):
    try:
        audio_realigned_test.append(COAVAREP[s]['features'])
        video_realigned_test.append(FACET[s]['features'])
    except KeyError:
        index_remove_test.append(ind)
        print('Test Sentence number {} was removed as not all modalities are present'.format(str(ind)))

data = feats['Data'][len(df) + len(df_valid):].tolist()
test_label = df_test.polarity.values.tolist()

corrupted_audio = []
for step, batch in enumerate(audio_realigned_test):
    for ind, value in enumerate(batch):
        if math.isinf(np.mean(value)):
            corrupted_audio.append([step, ind])
            for inind, l in enumerate(value):
                if math.isinf(l) or math.isnan(l):
                    audio_realigned_test[step][ind][inind] = 0

corrupted_video = []
for step, batch in enumerate(video_realigned_test):
    for ind, value in enumerate(batch):
        if math.isinf(np.mean(value)):
            corrupted_video.append([step, ind])
            for inind, l in enumerate(value):
                if math.isinf(l) or math.isnan(l):
                    video_realigned_test[step][ind][inind] = 0

if normalise:
    audio_realigned_test = [np.mean(normalize(el, norm='l2', axis=0), axis=0) for el in audio_realigned_test]
    video_realigned_test = [np.mean(normalize(el, norm='l2', axis=0), axis=0) for el in video_realigned_test]
else:
    audio_realigned_test = [np.mean(el, axis=0) for el in audio_realigned_test]
    video_realigned_test = [np.mean(el, axis=0) for el in video_realigned_test]

if index_remove_test:
    for ind in index_remove_test:
        data.pop(ind)
        test_label.pop(ind)

BATCH_SIZE = batch_size

test_dataset = (audio_realigned_test, test_label, data, video_realigned_test)
test_2_batch = VideosSentenceDataset(test_dataset)
dataset = torch.utils.data.DataLoader(dataset=test_2_batch,
                                      batch_size=BATCH_SIZE,
                                      collate_fn=test_2_batch.collater)

if umdf:
    model = UMDFLateFusion(args)
else:
    model = LateFusion(audio=audio, video=video,
                       hidden_audio=hidden_encoder_audio,
                       hidden_video=hidden_encoder_video,
                       hidden_text=text_projection,
                       audio_shape=audio_shape,
                       video_shape=video_shape,
                       text_shape=text_shape,
                       post_fusion_dim=hidden_units,
                       drop_audio=drop_enc_in,
                       drop_video=drop_enc_out,
                       drop_text=drop_out,
                       drop_post_fusion=drop_in,
                       out_dim=output_dimension)

model.load_state_dict(torch.load(os.path.join(folder, 'checkpoint', 'checkpoint.bin'), map_location=device))
model = model.to(device)

print('Predicting labels for {:,} test sentences...'.format(len(test_label)))
model.eval()

predictions, true_labels, pred_pol, true_pol = [], [], [], []

for step, batch in enumerate(dataset):
    if step % 20 == 0 and not step == 0:
        print('  Batch {:>5,}  of  {:>5,}.'.format(step, len(dataset)))

    if torch.cuda.is_available():
        b_audio = batch['src_tokens'].to(device).float()
        b_labels = batch['tgt_tokens'].to(device).float().squeeze()
        b_text = batch['text'].to(device).float()
        b_video = batch['video'].to(device).float()
        b_len = batch['src_lengths'].to(device)
    else:
        b_audio = batch['src_tokens'].float()
        b_labels = batch['tgt_tokens'].float().squeeze()
        b_text = batch['text'].float()
        b_video = batch['video'].float()
        b_len = batch['src_lengths']

    with torch.no_grad():
        if umdf:
            output = model(b_text, b_video, b_audio, choice='pdf_test')
            logits = output[0]
        else:
            output = model(b_audio, b_text, b_video, audio=audio, video=video)
            logits = output[0]

    logits_cpu = logits.detach().cpu().numpy()
    label_ids = b_labels.to('cpu').numpy()

    predictions.append(logits_cpu)
    true_labels.append(label_ids)
    pred_pol.append(torch.tensor([int(log >= 0) for log in logits_cpu]))
    true_polar_b = torch.tensor([int(log >= 0) for log in b_labels])
    true_pol.append(true_polar_b)

print('    DONE.')

from sklearn.metrics import mean_absolute_error
from scipy.stats import pearsonr
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import seaborn as sns

flat_predictions = np.concatenate(predictions, axis=0)
flat_predictions = flat_predictions.flatten()

flat_polarities = np.concatenate(pred_pol, axis=0)
flat_polarities = flat_polarities.flatten()

true_polarities = np.concatenate(true_pol, axis=0)

flat_true_labels = np.concatenate(true_labels, axis=0)

cc = pearsonr(flat_true_labels, flat_predictions)[0]
MAE = mean_absolute_error(flat_true_labels, flat_predictions)
acc = accuracy_score(flat_polarities, true_polarities)
f1 = f1_score(true_polarities, flat_polarities)

print('Total CC: %.3f' % cc)
print('Total MAE: %.3f' % MAE)
print('Total Acc: %.4f' % acc)
print('Total F1: %.4f' % f1)

new_true_polarities = true_polarities.tolist()
new_pred_polarities = flat_polarities.tolist()
counter = 0
for ind, el in enumerate(true_polarities):
    if flat_true_labels[ind] == 0:
        new_true_polarities.pop(ind - counter)
        new_pred_polarities.pop(ind - counter)
        counter += 1

acc_new = accuracy_score(new_pred_polarities, new_true_polarities)
f1_new = f1_score(new_true_polarities, new_pred_polarities)

print('Accuracy without neutral samples: %.4f' % acc_new)
print('F1 without neutral samples: %.4f' % f1_new)

pred_polarities7 = np.digitize(flat_predictions, [-3, -2, -1, 0, 1, 2, 3])
true_polarities7 = np.digitize(flat_true_labels, [-3, -2, -1, 0, 1, 2, 3])

acc_7 = accuracy_score(pred_polarities7, true_polarities7)
f1_7 = f1_score(pred_polarities7, true_polarities7, average='weighted')

print('Accuracy (7 classes): %.4f' % acc_7)
print('F1 (7 classes): %.4f' % f1_7)

print('Total number of learnable parameters: %.1f' % sum(p.numel() for p in model.parameters() if p.requires_grad))

# 获取当前测试时间
from datetime import datetime
test_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
time_str_for_cm = datetime.now().strftime('%Y-%m-%d %H:%M')  # 用于混淆矩阵文件名

# 从Hyperparameters.json读取learning rate和batch size
hyper_file = os.path.join(folder, 'Hyperparameters.json')
if os.path.exists(hyper_file):
    with open(hyper_file, 'r', encoding='utf-8') as f:
        hyper_params = json.load(f)
    learning_rate = hyper_params.get('--learning_rate', 0.001)
    batch_size = hyper_params.get('--batch_size', 32)
else:
    learning_rate = 0.001
    batch_size = 32

# 构建测试结果字典（转换为Python原生类型）
results = {
    'test_time': test_time,
    'learning_rate': float(learning_rate),
    'batch_size': int(batch_size),
    'Total CC': float(round(cc, 3)),
    'Total MAE': float(round(MAE, 3)),
    'Total Acc': float(round(acc, 4)),
    'Total F1': float(round(f1, 4)),
    'Accuracy without neutral samples': float(round(acc_new, 4)),
    'F1 without neutral samples': float(round(f1_new, 4)),
    'Accuracy (7 classes)': float(round(acc_7, 4)),
    'F1 (7 classes)': float(round(f1_7, 4)),
    'Total number of learnable parameters': int(sum(p.numel() for p in model.parameters() if p.requires_grad))
}

# 确保outputs目录存在
outputs_dir = os.path.join(folder, 'outputs')
os.makedirs(outputs_dir, exist_ok=True)

# 七分类混淆矩阵计算和可视化
SENTIMENT_CLASSES = [
    "strongly negative",
    "negative",
    "weakly negative",
    "neutral",
    "weakly positive",
    "positive",
    "strongly positive"
]

# 计算混淆矩阵
if len(true_polarities7) > 0:
    cm = confusion_matrix(true_polarities7, pred_polarities7)
    cm_prob = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-8)

    cm_df = pd.DataFrame(cm_prob, index=SENTIMENT_CLASSES, columns=SENTIMENT_CLASSES)
    print("Confusion Matrix (Table):")
    print(cm_df)

    # 生成时间戳文件名
    cm_filename = f"MOSEI_7way_test_{time_str_for_cm}.svg"
    cm_filepath = os.path.join(outputs_dir, cm_filename)

    # 绘制混淆矩阵热力图
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(cm_prob, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=SENTIMENT_CLASSES, yticklabels=SENTIMENT_CLASSES, ax=ax)
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Ground Truth")
    ax.set_title("Confusion Matrix")
    fig.savefig(cm_filepath)
    plt.close(fig)
    print(f'Confusion matrix saved to: {cm_filepath}')

# 保存为JSON文件（追加模式）
json_path = os.path.join(outputs_dir, 'results.json')
if os.path.exists(json_path):
    # 读取现有数据
    with open(json_path, 'r', encoding='utf-8') as f:
        try:
            existing_data = json.load(f)
            if not isinstance(existing_data, list):
                existing_data = [existing_data]
        except:
            existing_data = []
else:
    existing_data = []

# 添加新记录
existing_data.append(results)

# 写入所有记录
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(existing_data, f, indent=2, ensure_ascii=False)
print(f'Results appended to: {json_path}')

# 保存为TXT文件（追加模式）
txt_path = os.path.join(outputs_dir, 'results.txt')
with open(txt_path, 'a', encoding='utf-8') as f:
    f.write('\n')
    f.write('=' * 50 + '\n')
    f.write(f'Test Time: {test_time} | LR: {learning_rate} | BS: {batch_size}\n')
    f.write('=' * 50 + '\n')
    f.write(f'Total CC: {results["Total CC"]}\n')
    f.write(f'Total MAE: {results["Total MAE"]}\n')
    f.write(f'Total Acc: {results["Total Acc"]}\n')
    f.write(f'Total F1: {results["Total F1"]}\n')
    f.write(f'Accuracy without neutral samples: {results["Accuracy without neutral samples"]}\n')
    f.write(f'F1 without neutral samples: {results["F1 without neutral samples"]}\n')
    f.write(f'Accuracy (7 classes): {results["Accuracy (7 classes)"]}\n')
    f.write(f'F1 (7 classes): {results["F1 (7 classes)"]}\n')
    f.write(f'Total number of learnable parameters: {results["Total number of learnable parameters"]}\n')
print(f'Results appended to: {txt_path}')

if args.save_outputs:
    out_df = pd.DataFrame({
        'metrics': ['MAE', 'CC', 'binary accuracy (with neutral labels)', 'F1 (with neutral labels)',
                    'binary accuracy (without neutral labels)', 'F1 (without neutral labels)',
                    '7-class accuracy', '7-class weighted F1'],
        'values': [MAE, cc, acc, f1, acc_new, f1_new, acc_7, f1_7]
    })
    out_df.to_csv(os.path.join(outputs_dir, 'outputs.csv'))