import json
import os
import pickle
import time
from datetime import datetime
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
from clip_data_loader import ProteinBindingDataset  # DataModule
# from torchmetrics.functional.classification import multiclass_accuracy
from clip_functions import Trainer, save_to_path, clip_loss_function, init_model, Config
from clip_data_loader import Sh3Dataset, load_files
from evaluate_clip import evaluate


BATCH_SIZE = 128
LR = 0.001
EPOCHS = 1
FLUSH = True
PRETRAINED = False




def train():
    config = Config(model_type='attention')
    if WANDB:
        wandb.init()
        config = wandb.config
    data = pd.read_csv(TRAIN_DATA)
    dataset = Sh3Dataset(data, domain_embeddings, peptide_embedding, domain_map, peptide_map, device)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    max_length_1, max_length_2 = dataset.domain_len, dataset.peptide_len
    model = init_model(embedding_size=dataset.embedding_size, max_length_1=max_length_1, max_length_2=max_length_2,
                       model_type=config.model_type, hidden_dim=config.hidden_dim, output_dim=config.output_dim, lr=0.001)
    trainer = Trainer(model, dataloader, clip_loss_function, config.lr, device, fluch_file=flush_file)
    test_dataloader = DataLoader(
        Sh3Dataset(pd.read_csv(VAL_DATA), domain_embeddings, peptide_embedding_full, domain_map,
                   peptide_map_full, positive_only=False), batch_size=BATCH_SIZE, shuffle=False)
    print(f"epoch {EPOCHS}")
    for epoch in range(EPOCHS):
        loss = trainer.train_epoch(epoch)
        if WANDB:
            wandb.log({"loss": loss})
        if FLUSH:
            flush_file.write(f"epoch {epoch} loss: {loss}\n")
            flush_file.flush()
        else:
            print(f"epoch {epoch} loss: {loss}")
        # auc, acc = evaluate(model, dataloader, similarity_metric='cosine')
        # if (epoch + 1) % 10 == 0:
    print("evaluate")
    if FLUSH:
        flush_file.write("evaluate\n")
        flush_file.flush()
    auc, f1, best_threshold = evaluate(model, test_dataloader, device, best_threshold=None)
    print(f'auc {auc}')
    if FLUSH:
        flush_file.write(f" auc: {auc}\n")
        flush_file.flush()
    if WANDB:
        wandb.log({"AUC": auc})
        wandb.log({"F1": f1})
    path = (f'{MODEL_PATH}{domain}_model_{config.hidden_dim[0]}_{config.batch_size}_{config.lr}_{config.output_dim}'
            f'_best_{best_threshold}')
    print(f'saving model to {path}')
    save_to_path(model, path)


WANDB = False
if __name__ == '__main__':
    # global variables
    parser = argparse.ArgumentParser()
    # parser.add_argument("-i", "--index", help="index of slurm", type=str, default='0')
    parser.add_argument("-d", "--domain", help="domain to train on", type=str, default='Kinase_TK')
    args = parser.parse_args()
    original_domain = args.domain
    DOMAIN = args.domain.upper()
    # DOMAIN = 'SH3'
    domain = DOMAIN.lower()
    DATA = f'/cs/labs/dina/tanyahochner/clip/datasets/{original_domain}.csv'
    # TRAIN_DATA = '/cs/labs/dina/tanyahochner/clip/sh3/train.csv'
    TRAIN_DATA = f'/cs/labs/dina/tanyahochner/clip/{domain}/{DOMAIN}_train.csv'
    VAL_DATA = f'/cs/labs/dina/tanyahochner/clip/{domain}/{DOMAIN}_val.csv'
    # TEST_DATA = f'/cs/labs/dina/tanyahochner/clip/{domain}/test.csv'
    # TEST_DATA_WITH_NEG = f'/cs/labs/dina/tanyahochner/clip/{domain}/{DOMAIN}_test.csv'
    # TEST_DATA_WITH_NEG = '/cs/labs/dina/tanyahochner/clip/sh3/test_with_neg.csv'
    # EMBEDDING_DOMAIN = f"/sci/labs/dina/tanyahochner/clip/data/{domain}/domain_embedding.pt"
    # EMBEDDING_PEPTIDE = f"/sci/labs/dina/tanyahochner/clip/data/{domain}/peptide_embedding.pt"
    # EMBEDDING_PEPTIDE_FULL = f"/sci/labs/dina/tanyahochner/clip/data/{domain}/peptide_embedding_full.pt"
    # DOMAIN_MAP = f"/cs/labs/dina/tanyahochner/clip/{domain}/domain_map.json"
    # PEPTIDE_MAP = f"/cs/labs/dina/tanyahochner/clip/{domain}/peptide_map.json"
    # PEPTIDE_MAP_FULL = f"/cs/labs/dina/tanyahochner/clip/{domain}/peptide_map_full.json"
    MODEL_PATH = f"/sci/labs/dina/tanyahochner/clip/models/{domain}/"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # slurm_index = args.index
    FLUSH = True
    if FLUSH:
        flush_file = open(f'output_{BATCH_SIZE}.txt', 'w')
    else:
        flush_file = None
    # domain_embeddings = torch.load(EMBEDDING_DOMAIN)
    # peptide_embedding = torch.load(EMBEDDING_PEPTIDE)
    # with open(DOMAIN_MAP, "rb") as f:
    #     domain_map = json.load(f)
    # with open(PEPTIDE_MAP, "rb") as f:
    #     peptide_map = json.load(f)
    domain_embeddings, peptide_embedding, domain_map, peptide_map, peptide_map_full, peptide_embedding_full = load_files(DOMAIN)
    # flush_file = open(f'output_{slurm_index}_{BATCH_SIZE}.txt', 'w') if FLUSH else None
    if PRETRAINED:
        model_name = 'sh3_model_23146494_128.pt.pt'
        trained_model = torch.load(f'{MODEL_PATH}{model_name}')
        # save_to_path(trained_model, f'/cs/labs/dina/tanyahochner/clip/sh3/models/sh3_model_{slurm_index}_{BATCH_SIZE}')
    else:
        # start a wandb agent to try different hyperparameters
        # configurations for sweeps
        if WANDB:
            wandb.login()

            configurations = {
                "method": "bayes",
                "metric": {"name": "AUC", "goal": "maximize"},
                "parameters": {
                    "batch_size": {"values": [32, 64, 128, 256, 100, 16]},
                    "lr": {"values": [0.001, 0.0001]},
                    # "hidden_dim": {"values": [[2048, 1024]]},
                    "hidden_dim": {"values": [[1024, 256], [1024, 512], [512, 256], [2048, 1024]]},
                    "output_dim": {"values": [32, 64, 100, 88, 512]},#, 128, 1248]},
                    "model_type": {"values": ["fc", "attention", "lstm"]}
                }
            }
            sweep_id = wandb.sweep(sweep=configurations, project=f"clip_{domain}")
            wandb.agent(sweep_id, function=train, count=50)
        else:
            train()

