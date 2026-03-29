# -*- coding: utf-8 -*-
"""
Created on Wed Jul 29 12:48:34 2020

@author: Iacopo

UMDF (Uncertainty-aware Multimodal Deep Fusion) Training Script.
Integrates PDF-inspired confidence estimation while following MultiModalSA-master training patterns.
"""
import torch
import os
import pickle
import torch.optim as optim
import numpy as np
import random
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
        description='UMDF Training - Uncertainty-aware Multimodal Deep Fusion for Multimodal Sentiment Analysis')

parser.add_argument('--experiment_folder', '-folder', default='experiment', type=str,
                    help='Folder storing results and containing data for the current experiment.')
parser.add_argument('--data_dir', '-dir', default='data', type=str,
                    help='Directory for training data.')
parser.add_argument('--EarlyFusion', '-EF', action='store_true', default=False,
                    help='Use the Early Fusion model?')
parser.add_argument('--LateFusion', '-LF', action='store_true', default=False,
                    help='Use the Late Fusion model?')
parser.add_argument('--UMDF', '-umdf', action='store_true', default=True,
                    help='Use the UMDF (Uncertainty-aware Multimodal Deep Fusion) model?')
parser.add_argument('--Normalise', '-norm', action='store_false', default=True,
                    help='Normalise audio/video tensors before inputting them in the models?')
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
parser.add_argument('--num_layers', '-nl', default=1, type=int,
                    help='Number of layers in the encoders')
parser.add_argument('--learning_rate', '-lr', default=0.001, type=float,
                    help='Learning rate')
parser.add_argument('--batch_size', '-bs', default=32, type=int,
                    help='Mini batch size')
parser.add_argument('--num_epochs', '-ne', default=100, type=int,
                    help='Number of training epochs')
parser.add_argument('--shuffle', '-sh', action='store_true', default=False,
                    help='If included, training data are shuffled')
parser.add_argument('--bidirectional', '-bi', action='store_true', default=False,
                    help='Create a bidirectional network?')
parser.add_argument('--early_stop', '-stop', default=5, type=int,
                    help='Number of bad epochs after which to stop training')
parser.add_argument('--dropout_in', '-di', default=0.0, type=float,
                    help='Apply dropout to input of classification network')
parser.add_argument('--dropout_out', '-do', default=0.0, type=float,
                    help='Apply dropout to hidden layer(s)')
parser.add_argument('--dropout_encoder_in', '-dei', default=0.0, type=float,
                    help='Apply dropout to input features')
parser.add_argument('--dropout_encoder_out', '-deo', default=0.0, type=float,
                    help='Apply dropout to output of encoder')
parser.add_argument('--optimizer', '-opt', default='Adam', type=str,
                    help='Optimizer: Adam or SGD')
parser.add_argument('--criterion', '-cr', default='MSE', type=str,
                    help='Loss function: MSE or L1Loss')
parser.add_argument('--clip', '-cl', default=4.0, type=float,
                    help='Gradient clipping value')
parser.add_argument('--save_model', '-save', action='store_true', default=False,
                    help='If included, the learned model will be saved')
parser.add_argument('--seed_value', default=56, type=int,
                    help='The seed value for random initialisation')
parser.add_argument('--From_checkpoint', '-checkpoint', action='store_true', default=False,
                    help="If included, starts training from a saved checkpoint")


parser.add_argument('--test_file', '-testf', default='df_test_MOSEI.tsv', type=str,
                    help="Name of the file (a tsv file or, anyway, a file that can be converted to a pandas dataframe) containing transcriptions, labels and ids for each test sentence.")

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
parser.add_argument('--exclude_audio', '-ea', action='store_true', default=False,
                    help='Exclude audio modality?')
parser.add_argument('--exclude_video', '-ev', action='store_true', default=False,
                    help='Exclude video modality?')
parser.add_argument('--n_classes', '-nc', default=7, type=int,
                    help='Number of classes for classification')
parser.add_argument('--df', '-df', action='store_true', default=True,
                    help='Use PDF/UMDF uncertainty estimation?')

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
NUM_LAYERS = args.num_layers
learning_rate = args.learning_rate
drop_in = args.dropout_in
drop_out = args.dropout_out
drop_enc_in = args.dropout_encoder_in
drop_enc_out = args.dropout_encoder_out
batch_size = args.batch_size
epochs = args.num_epochs
shuffle = args.shuffle
seed_value = args.seed_value
early_stop = args.early_stop
clipping_value = args.clip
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

class CPU_Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'torch.storage' and name == '_load_from_bytes':
            return lambda b: torch.load(io.BytesIO(b), map_location='cpu')
        else:
            return super().find_class(module, name)

seed_val = seed_value
random.seed(seed_val)
torch.manual_seed(seed_val)
torch.cuda.manual_seed_all(seed_val)
np.random.seed(seed_val)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

with open(os.path.join(data_dir, args.text_file), 'rb') as f:
    if device.type == 'cpu':
        feats = CPU_Unpickler(f).load()
    else:
        feats = pickle.load(f)

with open(os.path.join(data_dir, args.audio_file), 'rb') as f:
    COAVAREP = pickle.load(f)

with open(os.path.join(data_dir, args.video_file), 'rb') as f:
    FACET = pickle.load(f)

audio_realigned_train = []
video_realigned_train = []
index_remove_train = []
for ind, s in enumerate(df.source.values):
    try:
        audio_realigned_train.append(COAVAREP[s]['features'])
        video_realigned_train.append(FACET[s]['features'])
    except KeyError:
        index_remove_train.append(ind)
        print('Training Sentence number {} was removed as not all modalities are present'.format(str(ind)))

audio_realigned_valid = []
video_realigned_valid = []
index_remove_valid = []
for ind, s in enumerate(df_valid.source.values):
    try:
        audio_realigned_valid.append(COAVAREP[s]['features'])
        video_realigned_valid.append(FACET[s]['features'])
    except KeyError:
        index_remove_valid.append(ind)
        print('Validation Sentence number {} was removed as not all modalities are present'.format(str(ind)))

data = feats['Data'][:len(df)].tolist()
data_valid = feats['Data'][len(df):len(df) + len(df_valid)].tolist()

lab = df.polarity.values.tolist()
lab_valid = df_valid.polarity.values.tolist()

corrupted_audio = []
for step, batch in enumerate(audio_realigned_train):
    for ind, value in enumerate(batch):
        if math.isinf(np.mean(value)):
            corrupted_audio.append([step, ind])
            for inind, l in enumerate(value):
                if math.isinf(l) or math.isnan(l):
                    audio_realigned_train[step][ind][inind] = 0

for step, batch in enumerate(audio_realigned_valid):
    for ind, value in enumerate(batch):
        if math.isinf(np.mean(value)):
            corrupted_audio.append([step, ind])
            for inind, l in enumerate(value):
                if math.isinf(l) or math.isnan(l):
                    audio_realigned_valid[step][ind][inind] = 0

corrupted_video = []
for step, batch in enumerate(video_realigned_train):
    for ind, value in enumerate(batch):
        if math.isinf(np.mean(value)):
            corrupted_video.append([step, ind])
            for inind, l in enumerate(value):
                if math.isinf(l) or math.isnan(l):
                    video_realigned_train[step][ind][inind] = 0

for step, batch in enumerate(video_realigned_valid):
    for ind, value in enumerate(batch):
        if math.isinf(np.mean(value)):
            corrupted_video.append([step, ind])
            for inind, l in enumerate(value):
                if math.isinf(l) or math.isnan(l):
                    video_realigned_valid[step][ind][inind] = 0

if normalise:
    audio_realigned_train = [np.mean(normalize(el, norm='l2', axis=0), axis=0) for el in audio_realigned_train]
    audio_realigned_valid = [np.mean(normalize(el, norm='l2', axis=0), axis=0) for el in audio_realigned_valid]
    video_realigned_train = [np.mean(normalize(el, norm='l2', axis=0), axis=0) for el in video_realigned_train]
    video_realigned_valid = [np.mean(normalize(el, norm='l2', axis=0), axis=0) for el in video_realigned_valid]
else:
    audio_realigned_train = [np.mean(el, axis=0) for el in audio_realigned_train]
    audio_realigned_valid = [np.mean(el, axis=0) for el in audio_realigned_valid]
    video_realigned_train = [np.mean(el, axis=0) for el in video_realigned_train]
    video_realigned_valid = [np.mean(el, axis=0) for el in video_realigned_valid]

if index_remove_train:
    for ind in index_remove_train:
        data.pop(ind)
        lab.pop(ind)
if index_remove_valid:
    for ind in index_remove_valid:
        data_valid.pop(ind)
        lab_valid.pop(ind)

BATCH_SIZE = batch_size

train_dataset = (audio_realigned_train, lab, data, video_realigned_train)
val_dataset = (audio_realigned_valid, lab_valid, data_valid, video_realigned_valid)

training_2_batch = VideosSentenceDataset(train_dataset)
dataset = torch.utils.data.DataLoader(dataset=training_2_batch,
                                       batch_size=BATCH_SIZE,
                                       collate_fn=training_2_batch.collater)

valid_2_batch = VideosSentenceDataset(val_dataset)
valid_dataset = torch.utils.data.DataLoader(dataset=valid_2_batch,
                                             batch_size=BATCH_SIZE,
                                             collate_fn=valid_2_batch.collater)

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

model = model.to(device)

if args.criterion == 'MSE':
    criterion = torch.nn.MSELoss()
else:
    criterion = torch.nn.L1Loss()

if args.optimizer == 'Adam':
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
else:
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)

bad_epoch = 0

import time
import datetime

def format_time(elapsed):
    elapsed_rounded = int(round((elapsed)))
    return str(datetime.timedelta(seconds=elapsed_rounded))

training_stats = []
total_t0 = time.time()
training = []
valid = []

for epoch_i in range(0, epochs):
    print("")
    print('======== Epoch {:} / {:} ========'.format(epoch_i + 1, epochs))
    print('Training...')

    t0 = time.time()
    total_train_loss = 0
    model.train()

    for step, batch in enumerate(dataset):
        if step % 20 == 0 and not step == 0:
            elapsed = format_time(time.time() - t0)
            print('  Batch {:>5,}  of  {:>5,}.    Elapsed: {:}.'.format(step, len(dataset), elapsed))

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

        model.zero_grad()

        if umdf:
            output = model(b_text, b_video, b_audio, choice='pdf_train')
            logits = output[0]
        else:
            output = model(b_audio, b_text, b_video, audio=audio, video=video)
            logits = output[0]

        loss = criterion(logits.view(-1), b_labels.view(-1))

        total_train_loss += loss.item()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clipping_value)
        optimizer.step()

    avg_train_loss = total_train_loss / len(dataset)
    training.append(avg_train_loss)

    training_time = format_time(time.time() - t0)

    print("")
    print("  Average training loss: {0:.2f}".format(avg_train_loss))
    print("  Training epoch took: {:}".format(training_time))

    print("")
    print("Running Validation...")

    t0 = time.time()
    model.eval()

    total_eval_loss = 0

    for step, batch in enumerate(valid_dataset):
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
                output = model(b_text, b_video, b_audio, choice='pdf_train')
                logits = output[0]
            else:
                output = model(b_audio, b_text, b_video, audio=audio, video=video)
                logits = output[0]

            loss = criterion(logits.view(-1), b_labels.view(-1))

        total_eval_loss += loss.item()

    avg_val_loss = total_eval_loss / len(valid_dataset)
    valid.append(avg_val_loss)

    if epoch_i > 0:
        if avg_val_loss <= best_val:
            torch.save(model.state_dict(), os.path.join(folder, 'checkpoint', 'checkpoint.bin'))
            best_val = avg_val_loss
            bad_epoch = 0
        else:
            bad_epoch += 1
    else:
        best_val = avg_val_loss
        torch.save(model.state_dict(), os.path.join(folder, 'checkpoint', 'checkpoint.bin'))

    validation_time = format_time(time.time() - t0)

    print("  Validation Loss: {0:.2f}".format(avg_val_loss))
    print("  Validation took: {:}".format(validation_time))

    training_stats.append(
        {
            'epoch': epoch_i + 1,
            'Training Loss': avg_train_loss,
            'Valid. Loss': avg_val_loss,
            'Training Time': training_time,
            'Validation Time': validation_time
        }
    )

    if bad_epoch == early_stop:
        print('No improvements over the last {} epochs: early stop.'.format(str(early_stop)))
        break

print("")
print("Training complete!")
print("Total training took {:} (h:mm:ss)".format(format_time(time.time() - total_t0)))

if args.save_model:
    model.load_state_dict(torch.load(os.path.join(folder, 'checkpoint', 'checkpoint.bin')))
    torch.save(model.state_dict(), os.path.join(folder, 'saved_model', 'best_model.bin'))