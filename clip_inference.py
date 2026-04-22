import glob
import pickle
import random


from clip_data_loader import PPIDataset
import sys
import os
import time

import numpy as np
import pandas as pd
import argparse

from torch import nn

import wandb
import torch
from clip_data_loader import PPIDataset
from torch.utils.data import DataLoader
import clip_functions as cf
import matplotlib.pyplot as plt


config = cf.Config()

# weights path
MODELS_DIR = './weights'


def get_embeddings_peptide(peptides_lst, model_name='clipPepPI_weights.pt', device='cuda', batch_size=64):
    """
    Get embeddings from the model.
    :param peptides_lst:
    :param batch: a batch of data
    :param model: the model
    :param device: the device
    :param batch_size: batch size for inference (default: 64)
    :return: the embeddings
    """
    for peptide in peptides_lst:
        if len(peptide) > 28:
            print(f"Warning: peptide sequence is longer than 28 aa, clipping to 28 aa.")
    peptides_lst = [peptides[:28] for peptides in peptides_lst]  # clip long sequences to 28 aa
    df = pd.DataFrame({'pdb': [f'inference_pep_{i}' for i in range(len(peptides_lst))],
                       'sequence_B': peptides_lst})
    loader = DataLoader(PPIDataset(df, cut=True, just_peptide=True), batch_size=batch_size, shuffle=False)
    trainer = cf.Trainer(torch.load(f'{MODELS_DIR}/{model_name}'), loader, loss_function=cf.clip_loss_function, device=device,
                         tokenizer=None, config=config)
    peptide_embeddings = trainer.encode()
    return peptide_embeddings


def get_embeddings_domain(domains_lst, interface_indexes=None, model_name='clipPepPI_weights.pt', device='cuda', batch_size=64):
    """
    Get embeddings from the model.
    :param domains_lst: - list of domain sequences
    :param interface_indexes: - list of interface indexes for each domain sequence, in string format "i,j,k"
    absolut indexes in the sequence, 0-based, if None, all indexes are used
    :param model: the model - name of model to load
    :param device: the device
    :param batch_size: batch size for inference (default: 64)
    :return: the embeddings
    """
    interface = interface_indexes
    for domain in domains_lst:
        if len(domain) > 400:
            print(f"Warning: domain sequence is longer than 400 aa, clipping to 400 aa.")
    domains_lst = [domains[:400] for domains in domains_lst]  # clip long sequences to 400 aa
    df = pd.DataFrame({'pdb': [f'inference_{i}' for i in range(len(domains_lst))],
                       'sequence_A': domains_lst, 'sequence_B': ['A']*len(domains_lst), 'seq_cut': domains_lst,
                       'interface_indexes': interface,
                       'chopping': [f"0_{len(seq) -1}" for seq in domains_lst]})

    loader = DataLoader(PPIDataset(df, cut=True), batch_size=batch_size, shuffle=False)
    trainer = cf.Trainer(torch.load(f'{MODELS_DIR}/{model_name}'), loader, loss_function=cf.clip_loss_function, device=device,
                         tokenizer=None, config=config)
    domain_embeddings = trainer.encode(domain=True)
    return domain_embeddings


def score_pairs(domains, peptides, interface, batch_size=64):
    """
    Score domain-peptide pairs.
    :param domains: list of domain sequences
    :param peptides: list of peptide sequences
    :param interface: list of interface indexes for each domain sequence, in string format "i,j,k"
    absolut indexes in the sequence, 0-based, if None, all indexes are used
    :param batch_size: batch size for inference (default: 64)
    :return: scores - numpy array of shape (len(domains), len(peptides))
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    domain_embeddings = get_embeddings_domain(domains, interface_indexes=interface, device=device, batch_size=batch_size)
    peptide_embeddings = get_embeddings_peptide(peptides, device=device, batch_size=batch_size)
    scores = torch.cosine_similarity(domain_embeddings, peptide_embeddings).cpu().numpy()
    return scores


def sigmoid_function(z):
    """ this function implements the sigmoid function, and
    expects a numpy array as argument """


    if not isinstance(z, np.ndarray):
        raise TypeError

    sigmoid = 1.0 / (1.0 + np.exp(-z))
    return sigmoid


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate domain/peptide CLIP embeddings or score domain-peptide pairs')
    parser.add_argument('--mode', required=True, choices=['embed_domains', 'embed_peptides', 'score'],
                        help='embed_domains: generate domain embeddings; embed_peptides: generate peptide embeddings; score: score domain-peptide pairs')
    parser.add_argument('--csv', required=True, help='Input CSV file path. Columns should be sequence_A for domains, sequence_B for peptides, and optionally interface_indexes for domain embeddings or scoring.')
    parser.add_argument('--save', required=True, help='Output path for embeddings/scores')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for inference (default: 64)')
    
    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    df = pd.read_csv(args.csv)
    
    if args.mode == 'embed_domains':
        interface = ['' if pd.isna(x) else x for x in df['interface_indexes']] if 'interface_indexes' in df.columns else None
        embeddings = get_embeddings_domain(df['sequence_A'].tolist(), interface_indexes=interface, device=device, batch_size=args.batch_size)
        np.savez(args.save, embeddings.cpu().numpy())
        print(f"Domain embeddings saved to {args.save}")
    
    elif args.mode == 'embed_peptides':
        embeddings = get_embeddings_peptide(df['sequence_B'].tolist(), device=device, batch_size=args.batch_size)
        np.savez(args.save, embeddings.cpu().numpy())
        print(f"Peptide embeddings saved to {args.save}")
    
    elif args.mode == 'score':
        interface = ['' if pd.isna(x) else x for x in df['interface_indexes']] if 'interface_indexes' in df.columns else None
        scores = score_pairs(df['sequence_A'].tolist(), df['sequence_B'].tolist(), interface, batch_size=args.batch_size)
        np.savez(args.save, scores)
        print(f"Scores saved to {args.save}")


