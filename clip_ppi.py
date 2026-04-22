import sys
import os
import time

import numpy as np
import pandas as pd
import argparse

from torch import nn

import wandb
import torch
import pickle
from transformers import AutoModel, AutoTokenizer
from torch.utils.data import DataLoader

# from benchmark_models import model_path
from clip_config import (pinder_lst, best_fold, model_dict, fold_dict, edit_data, DATASETS, MODELS_DIR,
                         fold_dict_new, RESULTS_DIR, fold_dict_without_prop, fold_finetune_no_prop, dor_models_avg)

# sys.path.append("/cs/labs/dina/tanyahochner/tcr/scripts")
import clip_functions as cf
from clip_data_loader import PPIDataset
from evaluate_clip import evaluate
from clip_data_setup import print_trainable_parameters, CustomModelWrapperesm, CustomModelWrapper
from peft import LoraConfig, get_peft_model
from transformers import EsmModel, EsmTokenizer
# LLM = "gLM2"
# LLM = "esm2"
LLM = "esm3"
if LLM == "esm3":
    from esm.models.esmc import ESMC
    from esm.models.esm3 import ESM3
    from esm.sdk.api import ESMProtein, SamplingConfig, LogitsConfig
    from esm.utils.constants.models import ESM3_OPEN_SMALL

# this script is used to build a model for creating an encoder for protein / peptides
# using CLIP
WANDB = False
EVALUATE = False
CONTINUE = False
FINETUNE = False
DOMAIN = False
SWEEPS = False
EVALUATE_FOLDS = False
NO_INTERFACE = False
CONTINUE_DOMAIN = False
without_all_prop = False
SAVE_PATH = None
domains = ['PTP', 'WH1', 'PDZ', 'Kinase_TK', 'WW', 'PTB', 'SH2', 'SH3']
dict_models = {"PTP" : "ppi_esm3_just_ppifold_0_domain_PTP_0.65cutoff_best_0.8840248378890453.pt",
                "WH1": "ppi_esm3_just_ppifold_1_domain_WH1_0.65cutoff_best_0.7546559943120413.pt",
               "SH2": "ppi_esm3_just_ppifold_6_domain_SH2_0.65cutoff_best_1755626931.8076193.pt",
               "PDZ": "ppi_esm3_just_ppifold_2_domain_PDZ_0.65cutoff_best_1755597663.4305408.pt"}
batch_size_domain = {"PTP": 16, "WH1": 32, "PDZ": 64, "Kinase_TK": 128, "WW": 16, "PTB": 8, "SH2": 64, "SH3": 64}
def train_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    llm_model_1 = None
    llm_model_2 = None
    tokenizer = None
    paired = False
    just_pinder = False
    just_ppi3d = False
    if FINETUNE:
        just_pinder = False
        just_ppi3d = True
    embedding_size = 1281

    if LLM == "esm2":
        # ESM = esmEmbedding(device)
        llm_model_1 = EsmModel.from_pretrained("facebook/esm2_t33_650M_UR50D")
        tokenizer = EsmTokenizer.from_pretrained('facebook/esm2_t33_650M_UR50D')
        if not paired:
            llm_model_2 = EsmModel.from_pretrained("facebook/esm2_t33_650M_UR50D")
    if LLM == "esm3":
        # pass
        # llm_model_1: ESM3InferenceClient = ESM3.from_pretrained("esm3_sm_open_v1")
        llm_model_1 = CustomModelWrapperesm(ESMC.from_pretrained("esmc_300m"))  # .to("cuda") # or "cpu"
        embedding_size = 961
        if NO_INTERFACE:
            embedding_size = 960
        if not paired:
            llm_model_2 = CustomModelWrapperesm(ESMC.from_pretrained("esmc_300m"))
    if LLM == "gLM2":
        llm_model_1 = CustomModelWrapper(AutoModel.from_pretrained('tattabio/gLM2_650M',
                                                                   torch_dtype=torch.bfloat16, trust_remote_code=True))
        tokenizer = AutoTokenizer.from_pretrained('tattabio/gLM2_650M', trust_remote_code=True)
        if not paired:
            llm_model_2 = CustomModelWrapper(AutoModel.from_pretrained('tattabio/gLM2_650M',
                                                                       torch_dtype=torch.bfloat16,
                                                                       trust_remote_code=True))
    # config = cf.Config(model_type="fc", batch_size=4, hidden_dim=[1024, 512], output_dim=256, lr=0.0001)
    config = cf.Config(model_type="MLP", batch_size=batch_size_domain[domains[FOLD]], hidden_dim=[1024], output_dim=900, lr=0.0001, optimizer="adam",
                       cut_first=True, l2_lambda=0.000001, interface=True)
    # config = cf.Config(model_type="MLP", batch_size=12, hidden_dim=[1024, 512], output_dim=256, lr=0.0001)
    if WANDB:
        if SWEEPS:
            wandb.init()
            config = wandb.config
        if EVALUATE:
            wandb.init(project='Clip results', config=vars(config))

        else:
            wandb.init(project='clip_pinder_kfold', config=vars(config))
            wandb.log({'finetune': str(FINETUNE)})


    lst_of_train_datasets = ['train_voro_']
    # train_path = '{DATASETS}/ppi_pepprclip_voro.csv'
    # train_path = f'{DATASETS}/ppi_pinder_voro_tmp.csv'

    print("load data from ppi_all_pinder.csv (local)")
    # Load Pinder data - pre-cleaned for release version
    train_data_seq = pd.read_csv('./data/ppi/ppi_all_pinder.csv')
    # remove duplicate pinder id
    train_data_seq = train_data_seq.drop_duplicates(subset='pinder_id', keep='first')
    
    # PICKLE-BASED FILTERING REMOVED - datasets are pre-cleaned
    # Commented out pickle loading (no pickles in released repo)
    # redundent_lst = list(pickle.load(open('/cs/labs/dina/tanyahochner/clip/scores/pinder_ids_pep.pkl', 'rb')))
    # redundent_lst = redundent_lst + list(
    # pickle.load(open('/cs/labs/dina/tanyahochner/clip/scores/pinder_ids_all_0.6_domain.pkl', 'rb')))
    # redundent_lst_ppi = []
    # if without_all_prop:
    #     redundent_lst = redundent_lst + list(pickle.load(open('/cs/labs/dina/tanyahochner/tcr/cluster_output/pinder_ids_prop_pd_new_0.65_domain.pkl', 'rb')))
    # Filtering removed - using pre-cleaned data
    # print(f'removing length {len(redundent_lst)} due to similarity to test')
    print(f'length of train data {len(train_data_seq)}')
    # train_data_seq = train_data_seq[~train_data_seq['pinder_id'].isin(redundent_lst)]  # REMOVED - pre-cleaned
    print(f'length of train data {len(train_data_seq)}, (pre-cleaned dataset)')
    if not just_pinder:
        print("add original data")
        if flush_file:
            flush_file.write("add original data\n")
            flush_file.flush()
        if just_ppi3d:
            if FOLD!= -1:
                print(FOLD)
                train_data_seq = pd.DataFrame({})
                for f in range(7):
                    if f != int(FOLD):
                        if flush_file:
                            flush_file.write(f"adding fold {f}\n")
                            flush_file.flush()
                        train_data_seq = pd.concat([train_data_seq, pd.read_csv(f"./data/ppi/fold_{f}.csv")],
                                                   join='outer', ignore_index=True)
                # FILTERING REMOVED - using pre-cleaned folds
                # train_data_seq = train_data_seq[~train_data_seq['pdb'].isin(redundent_lst_ppi)]
            else:
                train_data_seq = pd.read_csv(f'./data/ppi/ppi_train_new_10.csv')
                val = pd.read_csv(f'./data/ppi/ppi_val_new_10.csv')
                train_data_seq = pd.concat([train_data_seq, val], join='outer', ignore_index=True)
        elif FOLD!= -1:
            print(FOLD)
            for f in range(7):
                if f != int(FOLD):
                    if flush_file:
                        flush_file.write(f"adding fold {f}\n")
                        flush_file.flush()
                    fold_data = pd.read_csv(f"./data/ppi/fold_{f}.csv")
                    # FILTERING REMOVED - using pre-cleaned folds
                    # fold_data = fold_data[~fold_data['pdb'].isin(redundent_lst_ppi)]
                    train_data_seq = pd.concat([train_data_seq, fold_data], join="inner", ignore_index=True)

        else:
            df =  pd.read_csv(f'./data/ppi/ppi_train_new_10.csv')
            print(f"adding {len(df)} rows from ppi_train_new_10.csv")
            train_data_seq = pd.concat([train_data_seq, df], join="inner", ignore_index=True)
    train_data_seq = edit_data(train_data_seq)
    # Load validation data for the specified fold
    val_data_seq = pd.read_csv(f"./data/ppi/fold_{FOLD}_with_negatives.csv")
        # FILTERING REMOVED - using pre-cleaned folds
        # val_data_seq = val_data_seq[~val_data_seq['pdb'].isin(redundent_lst_ppi)]


    # val_data_seq = pd.read_csv(f'{DATASETS}/negative_samples_pinder_test_voro.csv')
    # if not just_pinder:
    # val_data_seq = pd.concat([val_data_seq, pd.read_csv(f'{DATASETS}/negative_samples_val_voro.csv')], join="inner", ignore_index=True)
    val_data_seq = edit_data(val_data_seq)
    if DOMAIN:
        train_data_seq = pd.read_csv(f"./data/domain_families/{domains[FOLD]}_voro.csv")
        train_data_seq = edit_data(train_data_seq[train_data_seq['label'] == 1])

        val_data_seq = edit_data(pd.read_csv(f"./data/domain_families/{domains[FOLD]}_voro_validation.csv"))
    dataset = PPIDataset(train_data_seq, cut=config.cut_first, ignore_interface=not config.interface)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    dataset_val = PPIDataset(val_data_seq, cut=config.cut_first, ignore_interface=not config.interface)
    dataloader_val = DataLoader(dataset_val, batch_size=512, shuffle=False)
    if EVALUATE:
        if EVALUATE_FOLDS:
            ignore = False
            df = pd.DataFrame(columns=["Model", "Fold", "AUC", "AUPR"])
            data_path = f'./data/ppi/ppi_test_with_negatives.csv'
            data = edit_data(pd.read_csv(data_path))
            val_dataloader = DataLoader(PPIDataset(data, cut=config.cut_first, ignore_interface=ignore), batch_size=50, shuffle=False)
            # for i, model_type in enumerate(["Pinder + PPI3D", "PPI3D Fine-tune", "Pinder"]):
            for i, model_type in enumerate([ "PPI3D Fine-tune"]):
                models = fold_dict_new
                for fold, model_path in enumerate(models):

                    model = torch.load(f"/sci/labs/dina/tanyahochner/clip/models/ppi/{models[fold]}").to("cuda")
                    print(len(data), len(data[data["label"] == 1]))
                    # pd.read_csv()),
                    # pd.read_csv(f'{DATASETS}/ppi_sh3_voro_small.csv')),
                    trainer = cf.Trainer(model, val_dataloader, cf.clip_loss_function,config=config, tokenizer=tokenizer, device=device)

                    auc_score, aupr, best_threshold, loss = trainer.evaluate()
                    # if WANDB:
                    #     wandb.log({'model': models[fold], 'data': data_path, 'auc': auc_score, 'aupr': aupr})
                    df = pd.concat([df, pd.DataFrame({"Model": [model_type], "Fold": [fold], "AUC": [auc_score], "AUPR": [aupr]},
                                                index=[0])], ignore_index=True)
                    print(f"FOR MODEL {model_path}\nAUC: {auc_score}, AUPR: {aupr}, loss {loss}\n\n")
            df.to_csv(f"{SAVE_PATH}/results_auc_aupr_{'ignore' if ignore else ''}.csv", index=False)
            return
        else:
            # data = edit_data(pd.read_csv(f'{DATASETS}/negative_samples_test_voro.csv'))
            model_path = f"/sci/labs/dina/tanyahochner/clip/models/ppi/ppi_esm3_fold_0_0.65cutoff_best_1745745559.029317_saving.pt"
            model_path = f"/sci/labs/dina/tanyahochner/clip/models/ppi/ppi_esm3_just_ppifold_5_0.65cutoff_1745996417.5624256.pt"
            model_path = "/sci/labs/dina/tanyahochner/clip/models/ppi/ppi_esm3_just_ppifold_6_continue_0.65cutoff_best_0.7247133493265835.pt"
            # model = torch.load(f"/sci/labs/dina/tanyahochner/clip/models/ppi/ppi_esm3_fold_0_0.65cutoff_best_1745745559.029317.pt").to("cuda")
            # model = torch.load(f"/cs/labs/dina/tanyahochner/clip/clip_models/ppi_esm3_fold_0_best_1744884339.1467566.pt").to("cuda")

            if FOLD != -1:
                model_path = f"/sci/labs/dina/tanyahochner/clip/models/ppi/{best_fold[FOLD]}"
            model = torch.load(model_path).to("cuda")
            # data = pd.concat([data, edit_data(
            #     pd.read_csv(f'{DATASETS}/ppi_train_voro_.csv'))], ignore_index=True)
            # data = edit_data(pd.read_csv(f'{DATASETS}/ppi_train_voro_.csv'))
            # data = edit_data(pd.read_csv(f'{DATASETS}/ppi_pinder_test_voro.csv'))
            # data_path = f"{DATASETS}/ppi_{lst_of_train_datasets[0]}.csv"
            # data_path = f'/cs/labs/dina/tanyahochner/clip/datasets/nes_functional.csv'
            # data_path = f'/cs/labs/dina/tanyahochner/clip/datasets/nes.csv'
            # data_path = f'/cs/labs/dina/tanyahochner/clip/datasets/prop-pd/negative_testsets/negative_test_1000.csv'
            data_path = f"./data/ppi/ppi_test_with_negatives.csv"
            # redundent_lst_prop = list(pickle.load(open('/cs/labs/dina/tanyahochner/tcr/scripts/prop_ids_prop_pd_0.65_domain.pkl', 'rb')))
            data = edit_data(pd.read_csv(data_path))
            # print(len(data))
            # data = data[~data['seq_cut'].isin(redundent_lst_prop)]
            # print(len(data))
            # data = edit_data(pd.read_csv(f'{DATASETS}/ppi_sh3_voro_small.csv'))
            # data = edit_data(pd.read_csv(f'{DATASETS}/negative_samples_val_voro.csv'))
            val_dataloader = DataLoader(PPIDataset(data, cut=config.cut_first, ignore_interface=False), batch_size=16, shuffle=False)
            trainer = cf.Trainer(model, val_dataloader, cf.clip_loss_function, config=config, tokenizer=tokenizer,
                                 device=device)
            auc_score, aupr, best_threshold, loss = trainer.evaluate()
            print(f"AUC: {auc_score}, AUPR: {aupr}, loss {loss}")
            if WANDB:
                wandb.log({'model': model_path, 'data': data_path, 'auc': auc_score, 'aupr': aupr})
            return

    max_length_1, max_length_2 = dataset.max_length_prot, dataset.max_length_pep
    print(max_length_1, max_length_2)
    if FINETUNE:
        # model = torch.load(f"/sci/labs/dina/tanyahochner/clip/models/ppi/ppi_esm3_pinder_0.6cutoff_1745576500.7408578.pt").to(device)
        # model = torch.load(f"/sci/labs/dina/tanyahochner/clip/models/ppi/ppi_esm3_fold_0_0.65cutoff_best_1745745559.029317_saving.pt").to(device)
        # model_name = fold_dict_new[FOLD]
        # model_name = "ppi_esm3__0.65cutoff_best_0.6404085981074138.pt"
        if DOMAIN:
            model_name = dor_models_avg[6]
            if CONTINUE_DOMAIN:
                if domains[FOLD] in dict_models:
                    model_name = dict_models[domains[FOLD]]
        else:
            model_name = "ppi_esm3_All_0.65cutoff_best_1752562716.343803.pt"
        #model = torch.load(f"/sci/labs/dina/tanyahochner/clip/models/ppi/{model_name}").to(device)
        model = torch.load(f"/cs/labs/dina/dorstein/trainedClipModels/{model_name}").to(device)
        if flush_file:
            flush_file.write(f"loading model {model_name}\n")
            flush_file.flush()
        # model = torch.load(f"/cs/labs/dina/tanyahochner/clip/clip_models/ppippi_esm3_pinder_best_1744108970.9855077.pt").to(device)
    elif CONTINUE:
        model = torch.load(os.path.join(MODELS_DIR, fold_finetune_no_prop[FOLD])).to(device)
    else:
        model = cf.init_model(llm=(llm_model_1, llm_model_2), max_length_1=max_length_1, max_length_2=max_length_2,
                          embedding_size=embedding_size, config=config,
                          onehot_size=dataset.onehot_size, device=device, paired=paired, cut_first=config.cut_first)
    print(f"start training {LLM} with train set size {len(dataset)} with optimizer {config.optimizer}")
    if flush_file:
        flush_file.write(f"start training {LLM} with train set size {len(dataset)}\n")
        flush_file.write(f'optimizer: {config.optimizer}\nlr: {config.lr}\nbatch_size: {config.batch_size}\noutput_dim: {config.output_dim}\n')
        flush_file.flush()
    print_trainable_parameters(model)
    # print(f"Model with trainable parameters: {} "
    #       f"\nTotal parameters: {sum(p.numel() for p in model.parameters())}")
    data_type = 'pinder' if just_pinder else ''
    data_type += 'just_ppi' if just_ppi3d else ''
    data_type += f'fold_{FOLD}' if FOLD!=-1 else 'All'
    data_type += "without_prop" if without_all_prop else ''
    data_type += f'_no_interface' if  NO_INTERFACE else ''
    data_type += f'_domain_{domains[FOLD]}' if DOMAIN else ''
    if WANDB:
        wandb.log({'data': data_type})
    name = f"ppi_{LLM}_{data_type}{'_continue' if CONTINUE else ''}_0.65cutoff"
    best_path, last_path = cf.train(config, dataloader, model, val_dataloader=dataloader_val, name=name, tokenizer=tokenizer,
             epochs=100, evaluate_model=evaluate_model, WANDB=WANDB, square=paired, flush_file=flush_file, device=device,
             mask_seqs=True)

    if best_path:
        if WANDB:
            wandb.log({"best_model": best_path.split("/")[-1]})
        model = torch.load(best_path, map_location=device)
        # evaluate on test
        data = edit_data(pd.read_csv(f'./data/ppi/ppi_test_with_negatives.csv'))
        if DOMAIN:
            data = edit_data(pd.read_csv(f"./data/domain_families/{domains[FOLD]}_voro_TEST.csv"))
        # data = edit_data(pd.read_csv(f'{DATASETS}/negative_samples_test_voro.csv'))
        test = DataLoader(PPIDataset(data, cut=config.cut_first), batch_size=512, shuffle=False)
        trainer = cf.Trainer(model, test, cf.clip_loss_function, config=config, tokenizer=tokenizer, device=device)

        auc_score, f1, best_threshold, loss = trainer.evaluate()
        print(f"AUC: {auc_score}, AUPR: {f1}, loss {loss}")
        if WANDB:
            wandb.log({"TEST AUC": auc_score, "AUPR": f1})
        model_last = torch.load(f'{last_path}.pt', map_location=device)
        trainer = cf.Trainer(model_last, test, cf.clip_loss_function, config=config, tokenizer=tokenizer, device=device)
        auc_score,  f1, best_threshold, loss = trainer.evaluate()
        print(f"AUC: {auc_score}, AUPR: {f1}, loss {loss}")
        if WANDB:
            wandb.log({"TEST AUC LASt": auc_score, "AUPR LAST": f1})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-f", "--fold", help="fold index", type=int, required=True)
    parser.add_argument("-s", "--save_path", help="output directory for results", type=str, required=True)
    parser.add_argument("--flush_path", help="path to log file", type=str, required=True)
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)
    FOLD = args.fold
    SAVE_PATH = args.save_path
    evaluate_model = True
    
    flush_file = open(args.flush_path, 'w')
    if WANDB:
        wandb.login()
        if LLM == "gLM2":
            batch_size = [12, 8]
        if LLM == "esm3":
            batch_size = [64, 32]
        else:
            batch_size = [ 64]
        configurations = {
            "method": "bayes",
            "metric": {"name": "AUC validation", "goal": "maximize"},
            "parameters": {
                "batch_size": {"values": batch_size},
                "lr": {"values": [ 0.001, 0.0001]},
                # "hidden_dim": {"values": [[1024, 512], [512, 256]]},
                "hidden_dim": {"values": [ [1024],  [1024, 700]]},
                "output_dim": {"values": [ 700, 980, 512, 1024]},
                "model_type": {"values": ["MLP"]},
                "lora_alpha": {"values": [32]},
                "lora_r": {"values": [8]},
                "cut_first": {"values": [True]},
                "optimizer": {"values": ["adam"]},
                "l2_lambda": {"values": [ 0.000001, 0.0000001]},
                "interface": {"values":[True]}
            }
        }
        cf.MODELS_DIR = SAVE_PATH
        if SWEEPS:
            sweep_id = wandb.sweep(sweep=configurations, project=f"clip_pinder_kfold")
            wandb.agent(sweep_id, function=train_model, count=7)
        else:
            # for i in range(7):
            #     FOLD = i
            train_model()
    else:
        cf.MODELS_DIR = SAVE_PATH
        train_model()
