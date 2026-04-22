import torch
import os
# import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
AA_DICT_PEPTIDE = {"A": 0, "C": 1, "D": 2, "E": 3, "F": 4, "G": 5, "H": 6, "I": 7, "K": 8, "L": 9, "M": 10, "N": 11, "P": 12,
           "Q": 13, "R": 14, "S": 15, "T": 16, "W": 17, "Y": 18, "V": 19,  "X": 20}#, "-": 21}

AA_DICT_PEPTIDE_SWAPPED = {0: 'A', 1: 'C', 2: 'D', 3: 'E', 4: 'F', 5: 'G', 6: 'H', 7: 'I', 8: 'K', 9: 'L', 10: 'M',
                           11: 'N', 12: 'P', 13: 'Q', 14: 'R', 15: 'S', 16: 'T', 17: 'W', 18: 'Y', 19: 'V', 20: 'X'}#, 21: '-'}


BATCH_SIZE = 512
BETA_SEQ = "IQRTPKIQVYSRHPAENGKSNFLNCYVSGFHPSDIEVDLLKNGERIEKVEHSDLSFSKDWSFYLLYYTEFTPTEKDEYACRVNHVTLSQPKIVKWDRDM"
SUB_FILE_SIZE = 512 * 74
n_batches_in_sub_folder = int(SUB_FILE_SIZE / BATCH_SIZE)
# for 1280 model use: esm2_t33_650M_UR50D
# for 320 model use: esm2_t6_8M_UR50D
# MODEL = "esm2_t6_8M_UR50D"
A_MAX_LENGTH = 290
B_MAX_LENGTH = 110
C_MAX_LENGTH = 15
MAX_SEQUENCES_LENGTH = A_MAX_LENGTH + B_MAX_LENGTH + C_MAX_LENGTH




def get_interface_from_distance_matrix(pdb_id, seq, max_len, interface_threshold=16):
    n = len(seq)
    interface = np.load("/sci/labs/dina/tanyahochner/clip/data/ppi/interface_matrices/" + pdb_id + ".pdb_interface.npy")
    interface_index = np.where(interface[:n, n:] < interface_threshold)[0]
    interface_onehot = torch.zeros(max_len, 1)
    interface_onehot[interface_index] = 1
    return interface_onehot


class PPIDataset(Dataset):
    def __init__(self, seq_data, onehot_size=26, interface_threshold=6, cut=False, just_peptide=False, ignore_interface=False):
        self.data_seq = seq_data
        # remove pdb == 5gad
        if "pdb" in self.data_seq.columns:
            self.data_seq = self.data_seq[self.data_seq["pdb"] != "5gad"]
        self.contacts_dir =  "/cs/labs/dina/tanyahochner/clip/contacts"
        # self.data_seq = self.data_seq[800:1050]
        # remove all rows with sequence_A above 500
        # self.data_seq = self.data_seq[self.data_seq["sequence_A"].apply(len) <= A_MAX_LENGTH]
        self.interface_threshold = interface_threshold
        self.max_length_prot = 400
        self.max_length_pep = 28
        self.onehot_size = onehot_size
        self.cut = cut
        self.just_peptide = just_peptide
        self.ignore_interface = ignore_interface

    def cut_consecutive(self, seq, start):
        # cut
        if len(seq) > self.max_length_prot:
            return seq[start: start+self.max_length_prot]
        return seq

    def one_hot_encode(self, seqs):
        """
        Encode a list of sequences to one hot encoding with padding and sequence number
        :param seqs: list of sequences
        :param max_length: for padding
        :return:
        """
        one_hot = torch.zeros((self.max_length_prot+self.max_length_pep, self.onehot_size))
        i = 0
        for seq_n, seq in enumerate(seqs):
            if seq_n > 3:
                return None
            if seq_n == len(seqs) - 1:
                seq_n = 3
            for aa in seq:
                one_hot[i, AA_DICT_PEPTIDE[aa]] = 1
                one_hot[i, 21 + seq_n] = 1
                i += 1
        # add padding indicator
        one_hot[:i, -1] = 1
        return one_hot

    def cut_by_segment(self, seq, segments):
        # cut by segments format: start-end_start-end
        new_seq = ""
        for segment in segments.split("_"):
            start, end = segment.split("-")
            new_seq += seq[int(start):int(end)] + "_"
        new_seq = new_seq[:-1]
        # cut to max length if needed
        if len(new_seq) > self.max_length_prot:
            return new_seq[:self.max_length_prot]
        return new_seq

    def __len__(self):
        return len(self.data_seq)
        # return 128
    def get_peptide(self, index):
        if 'sequence_B' in self.data_seq.columns:
            peptide = self.data_seq.iloc[index]['sequence_B']
        else:
            peptide = self.data_seq.iloc[index]["Hit"]
        # truncate
        peptide = peptide[:min(len(peptide), self.max_length_pep)]
        protein_seq = "-"
        label = 1
        interface_onehot = torch.zeros(self.max_length_prot, 1)
        peptide_interface = torch.zeros(self.max_length_pep, 1)
        peptide_interface[:len(peptide)] = 1
        chopping = "0_1"
        onehot = torch.zeros((self.max_length_prot+self.max_length_pep, self.onehot_size))
        return {"sequence": protein_seq, "onehot": onehot, "protein_interface": interface_onehot, "label": label,
                "seq_length": 1, "peptide_interface": peptide_interface, "protein_seq": protein_seq,
                "peptide_seq": peptide, 'chopping': chopping}


    def __getitem__(self, index):
        if self.just_peptide:
            return self.get_peptide(index)
        try:
            row = self.data_seq.iloc[index]
            # protein = row["sequence_A"]
            peptide = row["sequence_B"]
            protein_cut = row["seq_cut"][:self.max_length_prot]
            protein_len = len("".join(protein_cut.split("-")))

            # concat seq by "<+>"
            # full_sequence = protein_cut.replace("-", "<+>") + "<+>" + peptide # todo
            full_sequence = row["sequence_A"] + ""
            onehot = torch.zeros((self.max_length_prot+self.max_length_pep, self.onehot_size))

            # onehot = self.one_hot_encode(protein_cut.split("-")[:3] + [peptide])# todo
            protein_seq = row["sequence_A"]
            if self.cut:
                protein_seq = protein_cut.replace("-", ".") # todo
            # segments = row["chopping"]
            # segments = [(int(s.split("-")[0]), int(s.split("-")[1])) for s in segments.split("_")[:3]]
            interface_index = row["interface_indexes"]

            interface_onehot = torch.zeros(self.max_length_prot, 1)
            if not self.ignore_interface:
                for i in interface_index.split(","):
                    if not i:
                        continue
                    interface_onehot[int(i)] = 1

            # interface_onehot = self.get_interface_onehot(interface_index, segments) # todo
            if interface_onehot is None:
                print(f"onehot is None for index {index} pdb {row['pdb']}")
                exit()
            # add ones for peptide
            # interface_onehot[self.max_length_prot: self.max_length_prot + len(peptide)] = 1
            label = 1
            if "label" in row:
                label = row["label"]
            # label = row["label"]
            peptide_interface = torch.zeros(self.max_length_pep, 1)
            peptide_interface[:len(peptide)] = 1
            return {"sequence": full_sequence, "onehot": onehot, "protein_interface": interface_onehot, "label": label,
                    "seq_length": protein_len, "peptide_interface": peptide_interface, "protein_seq": protein_seq,
                    "peptide_seq": peptide, 'chopping': row["chopping"]}
        except Exception as e:
            print(f"error in pdb {row['pdb']}")
            print(e)
            exit()
        # return {"protein": protein_onehot, "peptide": peptide_onehot, "protein_seq": protein, "peptide_seq": peptide,
        #         'protein_interface': interface_onehot, "label": label}

    def get_interface_onehot(self, interface_index, segments):
        """
        the indexes of the interface residues are for the full length sequence
        indexes are a List of indexes of interface residues
        need to convert to the cut sequence and gaps for the onehot encoding
        :param interface_index:  List of indexes of interface residues
        :param segments:  List of tuples of start and end of each segment
        :return:
        """
        step = 0
        segment = 0
        interface_onehot = torch.zeros(self.max_length_prot, 1)
        try:
            n = len(interface_index)
        except TypeError:
            return None
        for i in interface_index:
            while True:
                # find if the index is in a segment, if yes, find the segment and calculate the new index
                if i in range(segments[segment][0], segments[segment][1]):
                    interface_onehot[i - segments[segment][0] + step] = 1
                    break
                for s in range(segment + 1, len(segments)):
                    if i in range(segments[s][0], segments[s][1]):
                        step += segments[s][0] - segments[segment][1] + 1 # +1 for sequence gap
                        segment = s
                        interface_onehot[i - segments[segment][0] + step] = 1
                        break
                break
        return interface_onehot

    def voronota_interface(self, pdb_id):
        interface_residues = open(f"{self.contacts_dir}/residues_chain1_{pdb_id}.txt", "r").read().splitlines()
        print(f"interface residues: {interface_residues}")
        # create onehot
        interface_onehot = torch.zeros(max_len, 1)
        interface_onehot[np.array(interface_residues)] = 1
        return interface_onehot


def load_files(domain, only_positive=False):
    DOMAIN = domain.upper()
    domain = DOMAIN.lower()
    EMBEDDING_DOMAIN = f"/sci/labs/dina/tanyahochner/clip/data/{domain}/domain_embedding.pt"
    EMBEDDING_PEPTIDE = f"/sci/labs/dina/tanyahochner/clip/data/{domain}/peptide_embedding.pt"
    EMBEDDING_PEPTIDE_FULL = f"/sci/labs/dina/tanyahochner/clip/data/{domain}/peptide_embedding_full.pt"
    DOMAIN_MAP = f"/cs/labs/dina/tanyahochner/clip/{domain}/domain_map.json"
    PEPTIDE_MAP = f"/cs/labs/dina/tanyahochner/clip/{domain}/peptide_map.json"
    PEPTIDE_MAP_FULL = f"/cs/labs/dina/tanyahochner/clip/{domain}/peptide_map_full.json"
    domain_embeddings = torch.load(EMBEDDING_DOMAIN)
    peptide_embedding_full = torch.load(EMBEDDING_PEPTIDE_FULL)
    with open(DOMAIN_MAP, "rb") as f:
        domain_map = json.load(f)
    with open(PEPTIDE_MAP_FULL, "rb") as f:
        peptide_map_full = json.load(f)
    if only_positive:
        return domain_embeddings, None, domain_map, None, peptide_map_full, peptide_embedding_full
    with open(PEPTIDE_MAP, "rb") as f:
        peptide_map = json.load(f)
    peptide_embedding = torch.load(EMBEDDING_PEPTIDE)
    return domain_embeddings, peptide_embedding, domain_map, peptide_map, peptide_map_full, peptide_embedding_full


class Sh3Dataset(Dataset):
    def __init__(self, data, domain_embeddings, peptide_embedding, domain_map, peptide_map, device="cuda", positive_only=True):
        self.data = data[data["Bound"] != 0] if positive_only else data
        self.domain_embeddings = domain_embeddings
        self.peptide_embedding = peptide_embedding
        self.domain_map = domain_map
        self.peptide_map = peptide_map
        self.device = device
        self.embedding_size = domain_embeddings.shape[-1]
        self.domain_len = domain_embeddings.shape[1]
        self.peptide_len = peptide_embedding.shape[1]
        # print(f'domain size : {domain_embeddings.shape}, peptide size: {peptide_embedding.shape}')

    def __len__(self):
        # return len(self.data)
        return 128

    def __getitem__(self, index):
        row = self.data.iloc[index]
        domain = row["Domain Sequence"]
        peptide = row["Peptidic Sequence"]
        label = row["Bound"]
        # have embedding be torch.float
        domain_embedding = torch.tensor(self.domain_embeddings[self.domain_map[domain]]).type(torch.float)
        peptide_embedding = torch.tensor(self.peptide_embedding[self.peptide_map[peptide]]).type(torch.float)
        return {"emb1": domain_embedding, "emb2": peptide_embedding, "label": label}


class ProteinBindingDataset(Dataset):
    def __init__(self, dir, embedding_dict,  positive_only=True, device="cuda", feature_num=320, max_a_length=A_MAX_LENGTH, max_c_length=C_MAX_LENGTH):
        list_of_files = os.listdir(dir) if os.path.isdir(dir) else [ os.path.basename(dir)]
        if len(list_of_files) == 1:
            # only one file and is not a directory so remove the last part of the path
            self.dir = os.path.dirname(dir)
        else:
            self.dir = dir
        self.data = pd.concat([pd.read_csv(os.path.join(self.dir, file)) for file in list_of_files], ignore_index=True)
        # negative = self.data[self.data['affinity'] == 0].reset_index()
        # self.data = pd.concat([self.data[:128], negative[:128]], ignore_index=True)
        if positive_only:
            self.data = self.data[self.data['affinity'] != 0].reset_index()
        # self.data = self.data[:128]
        self.embedding_dict = embedding_dict
        self.device = device
        self.max_a_length = max_a_length
        self.max_c_length = max_c_length

        if feature_num == 320:
            self.model = "esm2_t6_8M_UR50D"
            self.embedding_size = feature_num
            self.embedding_layer = 6
        else:
            self.model = "esm2_t33_650M_UR50D"
            self.embedding_size = feature_num
            self.embedding_layer = 33
        torch.hub.set_dir("/cs/labs/dina/alon.aronson/project/all/torch_hub_downloads")
        self.embedding_model, self.embedding_alphabet = torch.hub.load("facebookresearch/esm:main", self.model)
        self.embedding_model.eval()
        self.embedding_model.to(self.device)
        self.batch_converter = self.embedding_alphabet.get_batch_converter()

    def pad_embedding(self, embedding, max_length):
        if len(embedding) >= max_length:
            return embedding[:max_length]
        else:
            padding = np.zeros((max_length - len(embedding), self.embedding_size))
            return np.vstack([embedding, padding])

    def __getitem__(self, index):
        # Get peptide and allele for the current index
        peptide = self.data.loc[index, "peptide"]
        allele = self.data.loc[index, "allele"]

        # Convert peptide to tokens
        _, _, peptide_tokens = self.batch_converter([(f"{index}", peptide)])
        peptide_len = (peptide_tokens != self.embedding_alphabet.padding_idx).sum(1)

        with torch.no_grad():
            results = self.embedding_model(peptide_tokens.to(self.device), repr_layers=[self.embedding_layer])
        c_chain_token_representations = results["representations"][self.embedding_layer]
        c_chain_embedding = c_chain_token_representations[0, 1: peptide_len - 1, :].cpu().numpy()

        # Get embeddings for A chain
        a_chain_embedding = self.embedding_dict[allele]

        # Pad embeddings to the same length
        a_chain_embedding_padded = self.pad_embedding(a_chain_embedding, self.max_a_length)
        c_chain_embedding_padded = self.pad_embedding(c_chain_embedding, self.max_c_length)

        # Convert to tensors
        embedding_1 = torch.tensor(a_chain_embedding_padded, dtype=torch.float32)
        embedding_2 = torch.tensor(c_chain_embedding_padded, dtype=torch.float32)
        label = torch.tensor(self.data.loc[index, "affinity"], dtype=torch.float32)
        return {'emb1' : embedding_1, "emb2": embedding_2, "label": label}

    def __len__(self):
        return len(self.data)
        # return 2048

#todo
# class DataModule(pl.LightningDataModule):
#     def __init__(self, dir,embedding_dict, feature_num=320, batch_size=32, max_a_length=A_MAX_LENGTH, max_c_length=C_MAX_LENGTH):
#         super().__init__()
#         self.dir = dir
#         self.embedding_dict = embedding_dict
#         self.feature_num = feature_num
#         self.max_a_length = max_a_length
#         self.max_c_length = max_c_length
#         self.batch_size = batch_size
#         self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
#
#     def setup(self, stage=None):
#         self.dataset = ProteinBindingDataset(self.dir, self.embedding_dict, self.feature_num, self.max_a_length, self.max_c_length, device=self.device,)
#
#     def train_dataloader(self):
#         return DataLoader(self.dataset, batch_size=self.batch_size, shuffle=True, num_workers=7)
DOMAIN_MAP = "/cs/labs/dina/tanyahochner/clip/sh3/domain_map.json_new"
PEPTIDE_MAP = "/cs/labs/dina/tanyahochner/clip/sh3/peptide_map.json"
import json
if __name__ == '__main__':

    seqs = ["AAAAA", "GGGG", "VV"]
    onehot = one_hot_encode(seqs, 15).numpy()
    exit()
    # create embedding for sh3 with esm2 model and save it
    # lod and init model
    embedding_layer = 33
    embedding_size = 1280
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.hub.set_dir("/cs/labs/dina/alon.aronson/project/all/torch_hub_downloads")
    model, alphabet = torch.hub.load("facebookresearch/esm", "esm2_t33_650M_UR50D")
    model = model.to(device)
    model.eval()
    batch_converter = alphabet.get_batch_converter()
    # load data
    # with open(PEPTIDE_MAP, "rb") as f:
    #     peptide_map = json.load(f)
    # embedding_size = 1280
    # max_len = max([len(seq) for seq in peptide_map.keys()])
    #
    # pep_embedding = torch.zeros((len(peptide_map), max_len, embedding_size))
    # pep_list = [(f"{i}", pep) for i, pep in enumerate(peptide_map.keys()) if
    #                                              peptide_map[pep] == i]
    # _, _, peptide_tokens = batch_converter(pep_list)
    # peptide_len = (peptide_tokens != alphabet.padding_idx).sum(1)
    # with torch.no_grad():
    #     results = model(peptide_tokens.to(device), repr_layers=[embedding_layer])
    # print(f'result size: {results["representations"][embedding_layer].shape}, peptide embedding size: {pep_embedding.shape}')
    # for i, pep in enumerate(peptide_map.keys()):
    #     pep_embedding[i,:peptide_len[i], :] = results["representations"][embedding_layer][i, 1: peptide_len[i] - 1, :].cpu()
    # torch.save(pep_embedding, "/cs/labs/dina/tanyahochner/clip/sh3/peptide_embedding_esm2.pt")
    # load data
    with open(DOMAIN_MAP, "rb") as f:
        domain_map = json.load(f)
    max_len = 77
    print(f'max_len: {max_len}')
    domain_embedding = torch.zeros((len(domain_map), max_len, embedding_size))
    domain_list = [(f"{i}", domain) for i, domain in enumerate(domain_map.keys()) if
                                                 domain_map[domain] == i]
    _, _, domain_tokens = batch_converter(domain_list)
    domain_len = (domain_tokens != alphabet.padding_idx).sum(1)
    with torch.no_grad():
        results = model(domain_tokens.to(device), repr_layers=[embedding_layer])
        # results_32 = model(domain_tokens.to(device), repr_layers=[32])
    # print(f'keys : {results["representations"].keys()}')
    # print(f'keys : {results_32["representations"][32].shape}')
    for i, domain in enumerate(domain_map.keys()):
        # print(f'domain len: {domain_len[i]}, domain real len: {len(domain)}')
        try:
            domain_embedding[i,:domain_len[i]-2, :] = results["representations"][embedding_layer][i, 1: domain_len[i] - 1, :].cpu()
        except RuntimeError:
            print(f'error in domain {i}')
            print(f'domain len: {domain_len[i]}')
    torch.save(domain_embedding, "/cs/labs/dina/tanyahochner/clip/sh3/domain_embedding_esm2.pt")





