import json
import os
import pickle
import time
from datetime import datetime
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from sklearn.metrics import roc_auc_score
# import pytorch_lightning as pl
import argparse
from torch.utils.data import Dataset, DataLoader
from evaluate_clip import evaluate
from clip_data_setup import CustomModelWrapper, print_trainable_parameters, CustomModelWrapperesm
from clip_data_loader import ProteinBindingDataset  # DataModule
import itertools



# from torchmetrics.functional.classification import multiclass_accuracy

# from trochvision import models
A_MAX_LENGTH = 290
B_MAX_LENGTH = 110
C_MAX_LENGTH = 15
# Models directory - set at runtime by clip_ppi.py
MODELS_DIR = "./weights"
RESULT_DIR = "/cs/labs/dina/tanyahochner/clip/results"
BATCH_SIZE = 128
TRAIN = True
CONTINUE = False
lstm = False
embedding_size = 1280
OPTIMIZER = 'adam'


# OPTIMIZER = 'sgd'


class ConvolutionalModule(nn.Module):
    # todo
    # class ContrastiveLearningModel(pl.LightningModule):
    def __init__(self,
                 input_channels=320, flatten=True,
                 conv_filters=None,
                 kernel_sizes=None,
                 strides=None,
                 paddings=None,
                 pool_kernel_size=2,
                 pool_stride=2,
                 fc_hidden_units=None,
                 output_dim=128, max_length_1=290, max_length_2=15):
        super(ConvolutionalModule, self).__init__()
        if fc_hidden_units is None:
            fc_hidden_units = [512, 256]
        if paddings is None:
            paddings = [2, 1]
        if strides is None:
            strides = [1, 1]
        if kernel_sizes is None:
            kernel_sizes = [5, 3]
        if conv_filters is None:
            conv_filters = [64, 32]
        self.output_dim = output_dim
        number_of_conv_layers = torch.tensor(conv_filters).shape[0]
        # Build the Conv1D layers dynamically
        conv_layers = []
        A_MAX_LENGTH = 290
        C_MAX_LENGTH = 15
        current_channels = input_channels
        # save all hyperparameters for saving and loading the model
        self.config = {'input_channels': input_channels, 'conv_filters': conv_filters, 'kernel_sizes': kernel_sizes,
                       'strides': strides, 'paddings': paddings, 'pool_kernel_size': pool_kernel_size,
                       'pool_stride': pool_stride, 'fc_hidden_units': fc_hidden_units, 'output_dim': output_dim}

        for i in range(number_of_conv_layers):
            conv_layers.append(nn.Conv1d(in_channels=current_channels,
                                         out_channels=conv_filters[i],
                                         kernel_size=kernel_sizes[i],
                                         stride=strides[i],
                                         padding=paddings[i]))
            conv_layers.append(nn.ReLU())
            current_channels = conv_filters[i]

        # Add pooling layer
        conv_layers.append(nn.MaxPool1d(kernel_size=pool_kernel_size, stride=pool_stride))

        # Calculate the output size after Conv1D and Pooling
        conv_output_length_1 = max_length_1
        for i in range(number_of_conv_layers):
            conv_output_length_1 = (conv_output_length_1 - kernel_sizes[i] + 2 * paddings[i]) // strides[i] + 1
        self.conv_output_length_1 = (conv_output_length_1 - pool_kernel_size) // pool_stride + 1
        conv_output_length_2 = max_length_2
        for i in range(number_of_conv_layers):
            conv_output_length_2 = (conv_output_length_2 - kernel_sizes[i] + 2 * paddings[i]) // strides[i] + 1
        self.conv_output_length_2 = (conv_output_length_2 - pool_kernel_size) // pool_stride + 1
        if flatten:
            self.conv_output_length_1 = current_channels * self.conv_output_length_1
            self.conv_output_length_2 = current_channels * self.conv_output_length_2
        # print(f'conv_output_length_1: {self.conv_output_length_1}, conv_output_length_2: {self.conv_output_length_2}')
        self.encoder_1_conv = nn.Sequential(*conv_layers)
        self.encoder_2_conv = nn.Sequential(*conv_layers)
        self.out_channels = conv_filters[-1]

    def forward(self, embedding_1, embedding_2):
        protein_1 = embedding_1.permute(0, 2, 1)
        protein_2 = embedding_2.permute(0, 2, 1)
        # Pass through the encoders
        embedding_1 = self.encoder_1_conv(protein_1)
        # print(f'embedding_1: {embedding_1.shape}')
        embedding_2 = self.encoder_2_conv(protein_2)
        # print(f'embedding_2: {embedding_2.shape}')
        return embedding_1, embedding_2


class FcModule(nn.Module):
    def __init__(self, input_dim_1, input_dim_2, fc_hidden_units=None,
                 output_dim=256):
        super(FcModule, self).__init__()
        # Build the fully connected layers dynamically
        if fc_hidden_units is None:
            fc_hidden_units = [512, 256]
        fc_layers_1 = []
        fc_input_dim = input_dim_1
        for units in fc_hidden_units:
            fc_layers_1.append(nn.Linear(fc_input_dim, units))
            fc_layers_1.append(nn.ReLU())
            fc_input_dim = units

        fc_layers_1.append(nn.Linear(fc_input_dim, output_dim))
        fc_layers_2 = []
        fc_input_dim = input_dim_2
        for units in fc_hidden_units:
            fc_layers_2.append(nn.Linear(fc_input_dim, units))
            fc_layers_2.append(nn.ReLU())
            fc_input_dim = units
        fc_layers_2.append(nn.Linear(fc_input_dim, output_dim))
        # Combine Conv1D and FC layers into two encoders
        self.encoder_1_fc = nn.Sequential(*fc_layers_1)
        self.encoder_2_fc = nn.Sequential(*fc_layers_2)
        # self.encoder_2 = nn.Sequential(*conv_layers, nn.Flatten(), *fc_layers)
        self.config = {'second_input_dim_1': input_dim_1, 'second_input_dim_2': input_dim_2,
                       'fc_hidden_units': fc_hidden_units,
                       'output_dim': output_dim}

    def forward(self, embedding_1, embedding_2):
        if embedding_2 is None:
            return self.encoder_1_fc(embedding_1)
        if embedding_1 is None:
            return self.encoder_2_fc(embedding_2)
        protein_1_repr = self.encoder_1_fc(embedding_1)
        # print(f'protein_1_repr: {protein_1_repr.shape}')
        protein_2_repr = self.encoder_2_fc(embedding_2)
        # print(f'protein_2_repr: {protein_2_repr.shape}')
        return protein_1_repr, protein_2_repr


class LSTMModule(nn.Module):

    def __init__(self, input_dim_1, input_dim_2, hidden_dim, output_dim, channels):
        super(LSTMModule, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = 2
        self.lstm_1 = nn.LSTM(input_dim_1, hidden_dim, num_layers=self.num_layers, batch_first=True)
        self.lstm_2 = nn.LSTM(input_dim_2, hidden_dim, num_layers=self.num_layers, batch_first=True)
        self.fc_1 = nn.Linear(hidden_dim * channels, output_dim)
        self.fc_2 = nn.Linear(hidden_dim * channels, output_dim)
        self.config = {'second_input_dim_1': input_dim_1, 'second_input_dim_2': input_dim_2, 'hidden_dim': hidden_dim,
                       'output_dim': output_dim, 'num_layers': self.num_layers}

    def forward(self, x_1, x_2):
        # print(f'x_1: {x_1.shape}, x_2: {x_2.shape}')
        h_1 = torch.randn(self.num_layers, x_1.size(0), self.hidden_dim).to(x_1.device)
        c_1 = torch.randn(self.num_layers, x_1.size(0), self.hidden_dim).to(x_1.device)
        h_2 = torch.randn(self.num_layers, x_2.size(0), self.hidden_dim).to(x_2.device)
        c_2 = torch.randn(self.num_layers, x_2.size(0), self.hidden_dim).to(x_2.device)
        x_1, _ = self.lstm_1(x_1, (h_1, c_1))
        x_2, _ = self.lstm_2(x_2, (h_2, c_2))
        # print(f'######## x_1: {x_1.shape}, x_2: {x_2.shape} ##########')
        # flatten the output for each protein
        x_1 = x_1.contiguous().view(x_1.size(0), -1)
        x_2 = x_2.contiguous().view(x_2.size(0), -1)
        x_1 = self.fc_1(x_1)
        x_2 = self.fc_2(x_2)
        # print(f'######## x_1: {x_1.shape}, x_2: {x_2.shape} ##########')
        return x_1, x_2
    # 23 - 19


# another option for a model after the convolution module. attention layers with a feed forward network
class AttentionModule(nn.Module):
    """
    Attention module for the model
    with fc at the end for classification

    """

    def __init__(self, input_dim_1, input_dim_2, out_channels, out_dim, num_heads=8):
        super(AttentionModule, self).__init__()
        self.attention_1 = nn.MultiheadAttention(embed_dim=out_channels, num_heads=num_heads, batch_first=True)
        self.attention_2 = nn.MultiheadAttention(embed_dim=out_channels, num_heads=num_heads, batch_first=True)
        self.fc_1 = nn.Linear(out_channels, out_channels // 2)
        self.final_fc_1 = nn.Linear((out_channels // 2) * (input_dim_1), out_dim)
        self.fc_2 = nn.Linear(out_channels, out_channels // 2)
        self.final_fc_2 = nn.Linear((out_channels // 2) * (input_dim_2), out_dim)
        self.config = {'input_dim_1': input_dim_1, 'input_dim_2': input_dim_2, 'num_heads': num_heads}
        self.relu = nn.LeakyReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x_1, x_2):
        # reshape the input for the attention layer
        x_1 = x_1.view(x_1.size(0), -1, x_1.size(1))
        x_2 = x_2.view(x_2.size(0), -1, x_2.size(1))
        out_1, _ = self.attention_1(x_1, x_2, x_2)
        out_2, _ = self.attention_2(x_2, x_1, x_1)
        out_1 = self.relu(self.fc_1(out_1))
        out_1 = out_1.view(out_1.size(0), -1)
        out_1 = self.final_fc_1(out_1)

        out_2 = self.relu(self.fc_2(out_2))
        out_2 = out_2.view(out_2.size(0), -1)
        out_2 = self.final_fc_2(out_2)
        return out_1, out_2


class LoRA(nn.Module):
    def __init__(self, llm_model, name, max_len_1, device, max_len, paired=False, cut=True):
        """

        :param llm_model:
        :param name:
        :param max_len_1:
        :param device:
        :param paired: if true the model is for concatenated protein and peptide in LLM else we need two
        separate models for protein and peptide
        """
        super(LoRA, self).__init__()
        self.llm_model = llm_model.to(device)
        self.name = name
        self.max_len_1 = max_len_1
        self.max_len = max_len
        self.device = device
        self.paired = paired
        self.cut = cut

    def convert_to_protein_peptide(self, input_tensor, seq1_lengths):
        """
        Convert the input tensor to two sequences
        :param input_tensor:  batch_size x max_length x feature_dim
        :param seq1_lengths:  list of lengths of the first sequence
        :param max_length_1:  max length of the first sequence
        :return:
        """
        # batch_size, max_length, feature_dim = input_tensor.shape
        batch_size, max_length, feature_dim = input_tensor.shape[0], input_tensor.shape[1], input_tensor.shape[2]
        max_length_2 = max_length - self.max_len_1
        seq2_lengths = [max_length - seq1 for seq1 in seq1_lengths]
        seq1 = torch.zeros((batch_size, self.max_len_1, feature_dim))  # Initialize with zeros (padding)
        for i in range(batch_size):
            seq1[i, :seq1_lengths[i], :] = input_tensor[i, :seq1_lengths[i], :]
        # Sequence 2: Gather and pad
        seq2 = torch.zeros(batch_size, max_length_2, feature_dim)  # Initialize with zeros (padding)
        for i in range(batch_size):
            seq2[i, :, :] = input_tensor[i, seq1_lengths[i]:seq1_lengths[i] + max_length_2, :]
        return seq1, seq2

    # def separate_input(self, batch):
    #     one_hot, tokens, interface_onehot, seq_lengths, peptide_interface = batch
    #         protein, peptide = self.convert_to_protein_peptide(one_hot, seq_lengths)
    #         if self.name == 'protein':
    #             one_hot = protein
    #     return one_hot, tokens, interface_onehot, seq_lengths, peptide_interface
    def pad(self, emb, chopping):
        # print(f'in function pad using max as {self.max_len} for type {self.name}')
        new_emb = torch.zeros(self.max_len, emb.shape[-1])
        new_emb[:emb.shape[0], :] = emb
        return new_emb

    def cut_and_pad(self, emb, chopping):
        i = 0
        new_emb = torch.zeros(self.max_len, emb.shape[-1])
        for segment in chopping.split("_"):
            try:
                start, end = int(segment.split("-")[0]) - 1, int(segment.split("-")[1]) - 1
                if end - start < 2:
                    continue
                cut = emb[start:end, :]
                new_emb[i:i + cut.shape[0], :] = cut
                i += cut.shape[0]
            except Exception as e:
                print(f'error: {e}')
                print(f'sub: {segment}')
                print(f'chopping: {chopping}')
                print(f'emb: {emb.shape}')
                exit()

        return new_emb

    def cut_embeddings(self, embeddings, choppings, func):
        cut_tensors = [func(emb, chopping) for emb, chopping in zip(embeddings, choppings)]
        return torch.stack(cut_tensors)

    def forward(self, x):
        """
        output the with llm and split to protein and peptide
        :param x:
        :return:
        """
        one_hot, tokens, interface_onehot, seq_lengths, peptide_interface, protein_seq, peptide_seq, chopping = x
        seq_lst = protein_seq if self.name == 'domain' else peptide_seq
        if tokens:
            tokens = tokens[0] if self.name == 'domain' else tokens[1]
        if self.paired:
            # concat the two sequences
            seq_lst = [protein_seq[i] + "." + peptide_seq[i] for i in range(len(protein_seq))]
        if self.name == 'peptide':
            mask = one_hot[:, self.max_len_1:, -1]
        elif self.name == 'domain':
            mask = one_hot[:, :self.max_len_1, -1]
            # print(f'seq list max', max([len(seq) for seq in seq_lst]))
        elif self.paired:
            mask = one_hot[:, :, -1]
        if self.llm_model.config.model_type == "esmc":
            # todo cut the end / beginning
            output = self.llm_model(seq_lst)[:, 1:-1, :]
        else:
            attention_mask = tokens['attention_mask'].to(self.device)

            output = self.llm_model(tokens['input_ids'].to(self.device), attention_mask=attention_mask,
                                    # todo fix mask
                                    output_hidden_states=True).last_hidden_state[:, 1:-1, :]
        # print(f'output: {output.selhape}')
        if self.paired:
            protein, peptide = self.convert_to_protein_peptide(output, seq_lengths)
            # add interface
            return (torch.cat((protein.to(self.device), interface_onehot.to(self.device)), dim=-1),
                    torch.cat((peptide.to(self.device), peptide_interface.to(self.device)), dim=-1))
        if self.cut and self.name != 'peptide':
            try:
                output = self.cut_embeddings(output, chopping, self.cut_and_pad)
            except IndexError as e:
                print(f'output: {output.shape} for max seq {max([len(seq) for seq in seq_lst])}, name {self.name}')
                print(f'error: {e}')
                exit()
        else:
            output = self.cut_embeddings(output, chopping, self.pad)
        # print(f'output: {output.shape}')
        if self.name == 'peptide':
            # return output.to(self.device)
            return torch.cat((output.to(self.device), peptide_interface.to(self.device)), dim=-1)
        # return output.to(self.device)
        return torch.cat((output.to(self.device), interface_onehot.to(self.device)), dim=-1)


class CLIPModule(nn.Module):
    """ merges both modules into one"""

    def __init__(self, input_channels, hidden_dim, output_dim, max_length_1, max_length_2,
                 model_type='fc', lr=1e-3,
                 conv_filters=None,
                 kernel_sizes=None,
                 strides=None,
                 paddings=None,
                 pool_kernel_size=2,
                 pool_stride=2,
                 fc_hidden_units=None,
                 llm=None, onehot_size=26, device='cuda', paired=False, lora_alpha=32, lora_r=8, cut_first=False, config=None):
        super(CLIPModule, self).__init__()
        if fc_hidden_units is None:
            fc_hidden_units = [512, 256]
        if paddings is None:
            paddings = [2, 1]
        if strides is None:
            strides = [1, 1]
        if kernel_sizes is None:
            kernel_sizes = [3, 3]
        if conv_filters is None:
            conv_filters = [32, 16]
        # LoRA todo#####################3
        # in is the one hot encoding of the protein so
        self.finetune = False
        self.lora_alpha = lora_alpha
        self.r = lora_r
        self.lora_peptide = None
        self.lora_domain = None
        self.max_length_1 = max_length_1
        self.max_length_2 = max_length_2
        self.llm = llm
        if llm[0] is not None:
            max_len = max_length_1 + max_length_2 if paired else max_length_1
            self.peft()
            self.lora_domain = LoRA(self.llm[0].eval(), name='domain',
                                    max_len_1=max_length_1, max_len=max_len, device=device, paired=paired, cut=not cut_first)
            # self.lora_peptide = LoRA(llm, in_dim=22, rank=2048, out_dim=input_channels, name='peptide', max_len_1=max_length_1)
            self.finetune = True
            if llm[1] is not None:
                self.lora_peptide = LoRA(self.llm[1].eval(), name='peptide',
                                         max_len_1=max_length_1, max_len=max_length_2, device=device, paired=paired, cut=not cut_first)
        if model_type != "MLP" and model_type != "None":
            self.model_conv = ConvolutionalModule(input_channels=input_channels,
                                                  flatten=True if model_type == 'fc' else False,
                                                  conv_filters=conv_filters,
                                                  kernel_sizes=kernel_sizes,
                                                  strides=strides,
                                                  paddings=paddings,
                                                  pool_kernel_size=pool_kernel_size,
                                                  pool_stride=pool_stride,
                                                  fc_hidden_units=fc_hidden_units,
                                                  output_dim=output_dim, max_length_1=max_length_1,
                                                  max_length_2=max_length_2)
            if model_type == 'fc':
                self.fc = FcModule(self.model_conv.conv_output_length_1, self.model_conv.conv_output_length_2,
                                   fc_hidden_units=hidden_dim, output_dim=output_dim)
            elif model_type == 'lstm':
                self.fc = LSTMModule(self.model_conv.conv_output_length_1, self.model_conv.conv_output_length_2,
                                     hidden_dim,
                                     output_dim, conv_filters[-1])
            elif model_type == 'attention':
                self.fc = AttentionModule(self.model_conv.conv_output_length_1, self.model_conv.conv_output_length_2,
                                          self.model_conv.out_channels, out_dim=output_dim)
        elif model_type == "MLP":
            self.model_conv = None
            self.fc = FcModule(input_channels * max_length_1, input_channels * max_length_2, fc_hidden_units=hidden_dim,
                               output_dim=output_dim)
            # todo just two mlps for protein peptide?
        elif model_type == "None":
            self.model_conv = None
            self.fc = None
        self.lr = lr
        # self.config = {'model_type': model_type}
        self.model_name = f'model_{input_channels}_{output_dim}_{time.time()}'
        # self.config['model_name'] = self.model_name
        self.model_type = model_type
        self.paired = paired
        self.config = config
        # self.embedding_size = input_channels

    def peft(self):
        from peft import LoraConfig, get_peft_model, TaskType
        for i in [0, 1]:
            if self.llm[i] is not None:
                print(self.llm[i].config.model_type)
                target_modules = []
                layer_to_transform = [32, 31, 30, 29, 28, 27, 26, 25]
                if self.llm[i].config.model_type == "gLM2":
                    target_modules = ["wqkv"]
                elif self.llm[i].config.model_type == "esm":
                    target_modules = ['attention.self.key', 'attention.self.value']
                elif self.llm[i].config.model_type == "esmc":
                    target_modules = ['attn.out_proj', 'ffn.1', 'ffn.3', 'attn.layernorm_qkv.1']
                    layer_to_transform = [29, 28, 27, 26, 25]
                    if i == 1:
                        layer_to_transform = [29, 28, 27, 26, 25]
                config = LoraConfig(
                    r=self.r,
                    lora_alpha=self.lora_alpha,
                    layers_to_transform=layer_to_transform,
                    target_modules=target_modules,
                    lora_dropout=0.15,
                    bias="none",
                    task_type=TaskType.CAUSAL_LM
                )
                get_peft_model(self.llm[i], config)
                # for name, param in self.llm[i].named_parameters():
                    # if "lora" in name:
                    #     param.requires_grad = True
                    # else:
                    #     param.required_grad = False
                print("LoRA model created")
                print_trainable_parameters(self.llm[i])

    def forward(self, batch, llm_layer=False):
        if self.finetune:
            if self.paired:
                embedding_1, embedding_2 = self.lora_domain(batch)
            else:
                embedding_1 = self.lora_domain(batch)
                embedding_2 = self.lora_peptide(batch)
        else:
            embedding_1, embedding_2 = batch[0], batch[1]
        if llm_layer:
            return embedding_1, embedding_2
        if self.model_type == "MLP":
            if self.fc.config['second_input_dim_1'] / self.max_length_1 == 960:
                # cut last feature because no interface is used
                embedding_1 = embedding_1[:,:, :-1]
                embedding_2 = embedding_2[:,:, :-1]
            # print(embedding_1.shape)
            protein_1_repr = embedding_1.reshape(embedding_1.size(0), -1)
            protein_2_repr = embedding_2.reshape(embedding_2.size(0), -1)
            # protein_1_repr = embedding_1.view(embedding_1.size(0), -1)
            # protein_2_repr = embedding_2.view(embedding_2.size(0), -1)
            return self.fc(protein_1_repr, protein_2_repr)
        protein_1_repr, protein_2_repr = self.model_conv(embedding_1, embedding_2)
        # print(f'protein_1_repr: {protein_1_repr.shape}, protein_2_repr: {protein_2_repr.shape}')
        if self.model_type == 'fc':
            protein_1_repr = protein_1_repr.view(protein_1_repr.size(0), -1)
            protein_2_repr = protein_2_repr.view(protein_2_repr.size(0), -1)
        protein_1_repr, protein_2_repr = self.fc(protein_1_repr, protein_2_repr)
        return protein_1_repr, protein_2_repr

    def encode(self, batch, domain=False):
        if domain:
            embedding = self.lora_domain(batch)
            if self.fc.config['second_input_dim_1'] % self.max_length_1 == 960:
                # cut last feature because no interface is used
                embedding = embedding[:,:, :-1]
            embedding = embedding.view(embedding.size(0), -1)
            return self.fc(embedding, None)
        else:
            embedding = self.lora_peptide(batch)
            if self.fc.config['second_input_dim_1'] % self.max_length_2 == 960:
                # cut last feature because no interface is used
                embedding = embedding[:,:, :-1]
            embedding = embedding.view(embedding.size(0), -1)
            return self.fc(None, embedding)


def save_to_path(model, model_name):
    path = os.path.join(MODELS_DIR, 'new_loss', f'{model_name}.pt')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model, path)


def clip_loss_function(output, parameters=None, labels=None, l2_lambda=0.0000001):
    # add l2 regularization
    l2_reg = 0
    if parameters is not None:
        l2_reg = torch.tensor(0.).to(output[0].device)
        for param in parameters:
            l2_reg += torch.norm(param, 2) ** 2
        l2_reg = l2_lambda * l2_reg
    logits = torch.matmul(output[0], output[1].T)

    logits_protein = logits#, dim=-1
    logits_peptide = logits.T#, dim=-1
    if labels is None:
        labels = torch.arange(logits.shape[0]).to(logits.device)
        probs = nn.Sigmoid()(logits_protein)
        penalty = (probs * (1 - probs)).mean()
        probs = nn.Sigmoid()(logits_peptide)
        penalty += (probs * (1 - probs)).mean()
        lambda_cert = 0.001
        return ((F.cross_entropy(logits_protein, labels) + F.cross_entropy(logits_peptide, labels)) / 2) + l2_reg #+(lambda_cert * penalty)

    return F.binary_cross_entropy_with_logits(logits, labels.to(torch.float32).to(logits.device))
    #+ (l2_lambda * l2_reg)


def square_loss(output):
    # reshape the output to a square matrix
    batch_size = output[0].shape[0]
    squared = int(batch_size ** 0.5)
    proteins = output[0].view((squared, squared, -1))
    peptides = output[1].view((squared, squared, -1))
    logits = torch.sum(proteins * peptides, dim=-1)
    labels = torch.arange(squared).to(logits.device)
    return F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels) / 2


class Config:
    def __init__(self, batch_size=128, lr=0.001, hidden_dim=None, output_dim=128, model_type='fc', llm=None,
                 lora_alpha=16, lora_r=8, optimizer='adam', cut_first=True, l2_lambda=0.0000001, interface=True):
        if hidden_dim is None:
            hidden_dim = [1024, 512]
        self.batch_size = batch_size
        self.lr = lr
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.model_type = model_type
        self.llm = llm
        self.lora_alpha = lora_alpha
        self.lora_r = lora_r
        self.optimizer = optimizer
        self.cut_first = cut_first
        self.l2_lambda = l2_lambda
        self.interface = interface


def init_model(embedding_size, max_length_1, max_length_2, config, llm=None, onehot_size=26, device='cuda',
               paired=False, cut_first=False):
    if config.hidden_dim is None:
        config.hidden_dim = [512, 256] if config.model_type == 'fc' else 256
    elif config.model_type == 'lstm':
        hidden_dim = config.hidden_dim[0]
    model = CLIPModule(input_channels=embedding_size, hidden_dim=config.hidden_dim, output_dim=config.output_dim,
                       max_length_1=max_length_1, max_length_2=max_length_2, model_type=config.model_type, llm=llm,
                       onehot_size=onehot_size, device=device, paired=paired, lora_alpha=config.lora_alpha,
                       lora_r=config.lora_r, cut_first=cut_first, config=config)
    return model


def train(config, dataloader, model, val_dataloader, name, epochs=10, device='cuda', flush_file=None, tokenizer=None,
          evaluate_model=False, WANDB=False, square=False, mask_seqs=True):
    os.makedirs(MODELS_DIR, exist_ok=True)
    trainer = Trainer(model, dataloader, clip_loss_function,config=config,val_loader=val_dataloader,  fluch_file=flush_file,
                      tokenizer=tokenizer, square=square, mask_seqs=mask_seqs,  device=device,
                      WANDB=WANDB)
    print(f"LR: {config.lr}")
    print(f"epoch {epochs}")
    best_auc = 0.53
    best_path = (f'{MODELS_DIR}{name}_best_{time.time()}')
    path = (f'{MODELS_DIR}{name}'
            f'_{time.time()}')
    for epoch in range(epochs):
        if epoch == 0:
            auc, f1, best_threshold, val_loss = trainer.evaluate(file=flush_file)
            print(f'auc: {auc}')
            if flush_file:
                flush_file.write(f" auc: {auc}\n")
                flush_file.flush()
        loss = trainer.train_epoch(epoch)
        if WANDB:
            wandb.log({"loss": loss})
        if evaluate_model:
            auc, f1, best_threshold, val_loss = trainer.evaluate(file=flush_file)
            if flush_file:
                flush_file.write(f" auc for epoch {epoch}: {auc}\n")
                flush_file.write(f"val loss for epoch {epoch}: {val_loss}\n")
                flush_file.flush()
            if WANDB:
                wandb.log({"auc": auc})
                wandb.log({"f1": f1})
                wandb.log({"val loss": val_loss})
            if auc > best_auc:
                best_auc = auc
                # save intermediate model
                print(f'saving model to {best_path} with auc {auc}')
                save_to_path(model, best_path)
            if (epoch + 1 ) % 20 == 0:
                save_to_path(model, path)

    if WANDB and evaluate_model:
        best_auc = best_auc if best_auc != 0.6 else auc
        wandb.log({"AUC_validation": best_auc})
    print(f'saving model to {path}')
    # save_to_path(model, path)
    # mv the best model to new name so won't be overwritten next time
    unique_path = f'{MODELS_DIR}{name}_best_{best_auc}.pt'
    if os.path.exists(f'{best_path}.pt'):
        print(f'saving best model {round(best_auc, 3)} to {unique_path}')
        os.rename(f'{best_path}.pt', unique_path)
        return unique_path, path
    return None, path


def mask_sequences(seqs, mask_char=".", p=0.1):
    """
    Choose p % of each sequence to mask.
    Replace the selected tokens with the mask_char.

    Args:
        seqs (list of str): List of sequences to mask.
        mask_char (str): Character to use for masking.
        p (float): Proportion of tokens in each sequence to mask.

    Returns:
        list of str: List of sequences with masked tokens.
    """
    masked_seqs = []

    for seq in seqs:
        seq_list = list(seq)  # Convert sequence to a list of characters for easy modification
        num_to_mask = int(len(seq_list) * p)  # Calculate number of tokens to mask

        # Randomly select indices to mask
        mask_indices = random.sample(range(len(seq_list)), num_to_mask)

        # Replace selected indices with the mask character
        for idx in mask_indices:
            seq_list[idx] = mask_char

        # Convert the list back to a string
        masked_seqs.append("".join(seq_list))

    return masked_seqs


class Trainer:
    def __init__(self, model, loader, loss_function, config, val_loader=None, criterion='CE',
                 device='cuda',
                 fluch_file=None, tokenizer=None, square=False, mask_seqs=True, paired=False, WANDB=False):
        print(device)
        self.model = model.to(device)
        self.loader = loader
        self.val_loader = val_loader
        if config.optimizer == 'adam':
            self.optimizer = torch.optim.Adam(model.parameters(), lr= config.lr, weight_decay=0.0005)
        elif  config.optimizer == 'sgd':
            self.optimizer = torch.optim.SGD(model.parameters(), lr= config.lr, momentum=0.9)
        elif  config.optimizer == 'adamw':
            self.optimizer = torch.optim.AdamW(model.parameters(), lr= config.lr, weight_decay=0.0005)
        else:
            self.optimizer =  config.optimizer
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.1)
        if criterion == 'CE':
            self.criterion = nn.CrossEntropyLoss()
        else:
            self.criterion = criterion
        self.device = device
        self.flush_file = fluch_file
        self.loss_function = loss_function
        self.tokenizer = tokenizer
        self.square = square
        if square:
            self.loss_function = square_loss
        self.mask_seqs = mask_seqs
        self.paired = paired
        self.WANDB = WANDB
        self.config = config

    def train_step(self, batch, labels):
        self.optimizer.zero_grad()
        input1, input2 = batch['emb1'].to(self.device), batch['emb2'].to(self.device)
        output = self.model(input1, input2)
        loss = self.loss_function(output)
        loss.backward()
        self.optimizer.step()
        self.scheduler.step()
        return loss.item()

    def get_model_input_lora(self, batch, validation=False):
        # "sequence": full_sequence, "onehot": onehot, "interface": interface_onehot, "label": label,
        # "seq_length": len("".join(protein_cut.split("-")))}
        sequence, onehot, interface_onehot, seq_lengths, peptide_interface, protein_seq, peptide_seq, chopping = (
            batch['sequence'], batch['onehot'].to(self.device), batch['protein_interface'].to(self.device),
            batch['seq_length'], batch['peptide_interface'].to(self.device), batch['protein_seq'], batch['peptide_seq'],
            batch['chopping'])
        if self.square:
            seq_lst = [[seq for seq in protein_seq], [seq for seq in peptide_seq]]
        else:
            seq_lst = [[sequence[i] for i in range(len(sequence))]]
        if self.mask_seqs and not validation:
            new_seq_lst = []
            for lst in seq_lst:
                new_seq_lst.append(mask_sequences(lst))
            seq_lst = new_seq_lst
        tokens = []
        if self.tokenizer is not None:
            if self.square:
                for i, seq_l in enumerate(seq_lst):
                    if self.square:
                        max_length = self.model.max_length_1 + self.model.max_length_2
                    else:
                        max_length = self.model.max_length_1 if i == 0 else self.model.max_length_2
                    tokens.append(self.tokenizer(seq_l, return_tensors='pt', padding='max_length', truncation=True,
                                                 max_length=max_length))  # todo max_length
            else:
                tokens.append(self.tokenizer(protein_seq, return_tensors='pt', padding='longest'))#, truncation=True, max_length=max([len(seq) for seq in protein_seq])))
                tokens.append(self.tokenizer(peptide_seq, return_tensors='pt', padding='longest'))#, truncation=True, max_length=max([len(seq) for seq in peptide_seq])))
                # print(f"tokens shape {tokens[0]['input_ids'].shape}, mx seq {max([len(seq) for seq in protein_seq])}")
                # print(f"tokens shape {tokens[1]['input_ids'].shape}, mx seq {max([len(seq) for seq in peptide_seq])}")

                # tokens.append(self.tokenizer(protein_seq, return_tensors='pt', padding=True))#padding='max_length', truncation=True, max_length=self.model.max_length_1))
                # tokens.append(self.tokenizer(peptide_seq, return_tensors='pt', padding=True))# padding='max_length', truncation=True, max_length=self.model.max_length_2))
        # print("seq list: " , len(seq_lst))
        return onehot, tokens, interface_onehot, seq_lengths, peptide_interface, protein_seq, peptide_seq, chopping

    def divide_seq(self, seq):
        seq = seq.split("<+>")
        return "<+>".join(seq[:-1]), "<+>" + seq[-1]

    def square_batch(self, batch):
        """
        Square the batch to a square matrix
        :param batch:
        :return: a flatten of matrix batch of the batch
        """
        batch_size = len(batch["sequence"])
        seqs = [self.divide_seq(batch["sequence"][i]) for i in range(batch_size)]
        seqs_1 = [seq[0] for seq in seqs]
        seqs_2 = [seq[1] for seq in seqs]
        # create a list of all possible pairs of seq[0], seq[1]
        seqs = list(itertools.product(seqs_1, seqs_2))
        seq_1 = [seq[0] for seq in seqs]
        seq_2 = [seq[1] for seq in seqs]
        seqs = list(map(lambda x, y: "".join([x, y]), seq_1, seq_2))

        onehot = batch["onehot"]
        seq_lengths = batch["seq_length"]
        interface = batch["protein_interface"]
        peptide_interface = batch["peptide_interface"]
        combinations = list(itertools.product(range(batch_size), range(batch_size)))
        squared_seq = []
        squared_onehot = []
        squared_protein_interface = []
        squared_peptide_interface = []
        squared_seq_length = []
        squered_protein_seq = []
        squared_peptide_seq = []
        i = 0
        for protein_idx, peptide_idx in combinations:
            squared_seq.append(seqs[protein_idx * batch_size + peptide_idx])
            if len(squared_seq[-1]) > 425:
                print(f'squared_seq: {len(seqs_1[protein_idx])}  {len(seqs_2[peptide_idx])} {len(squared_seq[-1])}')
            protein_len = seq_lengths[protein_idx]
            peptide_protein_len = seq_lengths[peptide_idx]
            cat_onehot = torch.cat((onehot[protein_idx, :protein_len, :], onehot[peptide_idx, peptide_protein_len:, :]),
                                   dim=0)
            len_diff = min(onehot.shape[1], cat_onehot.shape[0]) - 1
            new_onehot = torch.zeros((onehot.shape[1], onehot.shape[2])).to(self.device)
            new_onehot[:len_diff, :] = cat_onehot[:len_diff, :]
            squared_onehot.append(new_onehot)
            squared_protein_interface.append(interface[protein_idx])
            squared_peptide_interface.append(peptide_interface[peptide_idx])
            squared_seq_length.append(protein_len)
            squered_protein_seq.append(batch['protein_seq'][protein_idx])
            squared_peptide_seq.append(batch['peptide_seq'][peptide_idx])
            # return the stacked the list of tensors
        return {"sequence": squared_seq, "onehot": torch.stack(squared_onehot),
                "protein_interface": torch.stack(squared_protein_interface),
                "peptide_interface": torch.stack(squared_peptide_interface), "seq_length": squared_seq_length,
                "protein_seq": squered_protein_seq, "peptide_seq": squared_peptide_seq}

    def train_step_lora(self, batch, labels):
        self.optimizer.zero_grad()
        if self.square:
            batch = self.square_batch(batch)
        input_batch = self.get_model_input_lora(batch)
        output = self.model(input_batch)  # , (peptide, tokens_2, interface))

        loss = self.loss_function(output, parameters=self.model.parameters(), l2_lambda=self.config.l2_lambda)
        loss.backward()
        # self.scheduler.step()
        self.optimizer.step()
        return loss.item()

    def evaluate_step(self, batch, labels):
        embedding_1 = batch['emb1'].to(self.device)
        embedding_2 = batch['emb2'].to(self.device)
        label = batch['label']
        with torch.no_grad():
            protein_1_repr, protein_2_repr = self.model(embedding_1, embedding_2)
        return protein_1_repr, protein_2_repr, label

    def evaluate_step_lora(self, batch):
        with torch.no_grad():
            protein_1_repr, protein_2_repr = self.model(self.get_model_input_lora(batch))
            # protein_1_repr, protein_2_repr = self.model((protein, tokens_1, interface), (peptide, tokens_2, interface))
        return protein_1_repr, protein_2_repr, batch['label']

    def encode(self, domain=False, llm_layer=False):
        embeddings = []
        self.model.eval()
        loader = self.val_loader if self.val_loader else self.loader
        step = 0
        with torch.no_grad():
            for i, batch in enumerate(loader):
                step += 1
                if step % 100 == 0:
                    print(f'step {step} / {len(loader)}')
                # if self.tokenizer is None:
                embedding = self.model.encode(self.get_model_input_lora(batch), domain=domain)
                # if domain:
                #     embedding = output[0]
                # else:
                #     embedding = output[1]
                # else:
                #     embedding_1, embedding_2, label = self.evaluate_step_lora(batch)
                embeddings.append(embedding)
        # return embeddings_1, embeddings_2, labels
        embeddings = torch.cat(embeddings)
        return embeddings

    def metric_results(self, similarities, labels):
        loss = F.binary_cross_entropy_with_logits(similarities, labels.to(torch.float32).to(similarities.device))
        # loss = clip_loss_function((embeddings_1, embeddings_2), labels=labels)
        # AUC score
        from evaluate_clip import calculate_f1, precision_recall_curve, get_accuracy
        from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score
        auc_score = 0
        f1 = 0
        best_threshold = 0
        auc_score = roc_auc_score(labels.cpu().numpy(), similarities.cpu().numpy())
        if self.val_loader is None:
            print(f"Validation AUC after softmax Score: {roc_auc_score(labels.cpu().numpy(), F.softmax(similarities, dim=-1).cpu().numpy()):.4f}")
        aupr = average_precision_score(labels.cpu().numpy(), similarities.cpu().numpy())
        print(f"Evaluation AUC Score: {auc_score:.4f}")
        labels = labels.cpu()  # .numpy()
        f1 = 0
        return auc_score, aupr, f1, loss

    def evaluate(self, similarity_metric='cosine', best_threshold=None, file=None, save="", save_scores=""):
        embeddings_1 = []
        embeddings_2 = []
        labels = []
        self.model.eval()
        loader = self.val_loader if self.val_loader else self.loader
        step = 0
        with torch.no_grad():
            for i, batch in enumerate(loader):
                step += 1
                if step % 100 == 0:
                    print(f'step {step} / {len(loader)}')
                # if self.tokenizer is None:
                embedding_1, embedding_2, label = self.evaluate_step_lora(batch)
                embeddings_1.append(embedding_1)
                embeddings_2.append(embedding_2)
                labels.append(label)
        # return embeddings_1, embeddings_2, labels

        embeddings_1 = torch.cat(embeddings_1)
        embeddings_2 = torch.cat(embeddings_2)
        labels = torch.cat(labels)
        if save:
            torch.save(embeddings_1, os.path.join(save, 'embeddings_1.pt'))
            torch.save(embeddings_2, os.path.join(save, 'embeddings_2.pt'))
        # print(f'label number of pos {labels.sum()}, number of neg {len(labels) - labels.sum()}')
        print(f'percentage of pos {labels.sum() / len(labels)}')
        # Calculate similarity between embeddings
        if similarity_metric == 'cosine':
            similarities = F.cosine_similarity(embeddings_1, embeddings_2)
        elif similarity_metric == 'euclidean':
            similarities = -torch.cdist(embeddings_1, embeddings_2,
                                        p=2)  # Negate for consistency with cosine similarity
        else:
            raise ValueError(f"Unknown similarity metric: {similarity_metric}")
        # calculate the cross entropy loss for the validation set
        # loss = F.cross_entropy(similarities.cpu(), labels.to(torch.float32).cpu())
        if save_scores:
            np.save(f'{save_scores}_score.npy', similarities.cpu().numpy())
            np.save(f'{save_scores}_labels.npy', labels.cpu().numpy())
            return
        auc_score, aupr, f1, loss = self.metric_results(similarities, labels)
        if file:
            # file.write(f"Accuracy: {accuracy}\n")
            file.write(f"AUPR: {aupr}\n")
            file.flush()
        # if self.WANDB:
        #     wandb.log({"Recall": recall_score})
        #     wandb.log({"Precision": precision_score})
        return auc_score, aupr, best_threshold, loss

    def train_epoch(self, epoch, save=False):
        epoch_loss = 0
        self.model.train()
        start = time.time()
        for i, batch in enumerate(self.loader):
            if False:
                loss = self.train_step(batch, None)
            else:
                loss = self.train_step_lora(batch, None)
            epoch_loss += loss
            if i % 50 == 0:
                if self.flush_file:
                    self.flush_file.write(f'Epoch: {epoch}, step {i} / {len(self.loader)} Loss: {loss}\n')
                    # flush_file.write(f'Accuracy: {accuracy}\n')
                    self.flush_file.flush()
                else:
                    print(f'Epoch: {epoch}, step {i} / {len(self.loader)} Loss: {loss}')
        epich_time = time.time() - start
        # convert to HH:MM:SS
        epich_time = time.strftime("%H:%M:%S", time.gmtime(epich_time))
        print(f'Epoch: {epoch} Loss: {epoch_loss / len(self.loader)} Time: {epich_time}')
        self.flush_file.write(f'Epoch: {epoch} Loss: {epoch_loss / len(self.loader)} Time: {epich_time}\n')
        self.flush_file.flush()
        if save:
            save_to_path(self.model, f'{self.model.model_name}_epoch_{epoch}')
        return epoch_loss / len(self.loader)
