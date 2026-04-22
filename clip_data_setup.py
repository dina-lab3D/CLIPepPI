import inspect
import json
import os
import sys
import warnings
from os import path
# import split_data
# import es3
import argparse
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType


from esm.models.esmc import ESMC
from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, SamplingConfig, LogitsConfig
from esm.utils.constants.models import ESM3_OPEN_SMALL


def set_up(name):
    # create a directory for the data
    orignal_name = name
    # name = name.lower()
    # path_for_split = f"/cs/labs/dina/tanyahochner/clip/{name}"
    # if not path.exists(path_for_split):
    #     os.makedirs(path_for_split)
    # # split the data
    # print('split data')
    # split_data.main(orignal_name)
    # # print('split data done')
    # path_for_embeddings = f"/sci/labs/dina/tanyahochner/clip/data/{name}"
    # # create a directory for the embeddings
    # if not path.exists(path_for_embeddings):
    #     os.makedirs(f"/sci/labs/dina/tanyahochner/clip/data/{name}")
    # if not path.exists(f"/sci/labs/dina/tanyahochner/clip/models/{name}"):
    #     os.makedirs(f"/sci/labs/dina/tanyahochner/clip/models/{name}")
    # if not path.exists(f"/sci/labs/dina/tanyahochner/clip/models/{name}/classifiers"):
    #     os.makedirs(f"/sci/labs/dina/tanyahochner/clip/models/{name}/classifiers")
    # # create embeddings for the data
    # print('create embeddings')
    # es3.for_clip_pDomain(orignal_name)
    es3.create_only_pos(orignal_name)


def print_trainable_parameters(model):
    """
  printing the number of trainable paramters in the model
  """
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}")


class CustomModelWrapper(nn.Module):

    def __init__(self, peft_model):
        super(CustomModelWrapper, self).__init__()
        self.peft_model = peft_model

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, output_attentions=None, labels=None,
                **kwargs):
        if inputs_embeds is not None:
            outputs = self.peft_model.base_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
        else:
            outputs = self.peft_model(input_ids=input_ids, attention_mask=attention_mask)

        return outputs

    def __getattr__(self, name):
        # Ensure attributes in this wrapper class are handled first
        try:
            return super().__getattr__(name)
        except AttributeError:
            # Delegate to the wrapped model
            if hasattr(self.peft_model, name):
                return getattr(self.peft_model, name)
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")


class CustomModelWrapperesm(nn.Module):

    def __init__(self, peft_model):
        super(CustomModelWrapperesm, self).__init__()
        self.peft_model = peft_model
        self.config = MockConfig(model_type="esmc")

    def forward(self, input, **kwargs):
        sequences = [ESMProtein(sequence=seq).sequence for seq in input]
        max_len = max(len(seq) for seq in sequences)
        masks = torch.zeros((len(sequences), max_len))
        for i, seq in enumerate(sequences):
            masks[i, :len(seq)] = 1
        input_ids = self.peft_model._tokenize(sequences)#, attention_mask=masks)
        output = self.peft_model(input_ids).embeddings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            self.peft_model._detokenize(input_ids)
        # self.peft_model._detokenize(sequences)
        return output

    def prepare_inputs_for_generation(self, inputs, **kwargs):
        # Dummy implementation, does nothing
        return inputs

    def __getattr__(self, name):
        # Ensure attributes in this wrapper class are handled first
        try:
            return super().__getattr__(name)
        except AttributeError:
            # Delegate to the wrapped model
            if hasattr(self.peft_model, name):
                return getattr(self.peft_model, name)
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")


def glm2(device):
    print(device)
    model = AutoModel.from_pretrained('tattabio/gLM2_650M', torch_dtype=torch.bfloat16, trust_remote_code=True)
    if device == "cuda":
        model = model.cuda()
    tokenizer = AutoTokenizer.from_pretrained('tattabio/gLM2_650M', trust_remote_code=True)

    # # A contig with two proteins and an inter-genic sequence.
    # # NOTE: Nucleotides should always be lowercase, and prepended with `<+>`.
    sequence1 = "..LTKVEKRNRIKR..RGKISGTQASPRLSVYKSNK"
    sequence2 = "MALTKVEKRNRIKRRVRGKISGTQA"
    attention_mask1 = [1] * len(sequence1) + [0] * (50 - len(sequence1))
    attention_mask2 = [1] * len(sequence2) + [0] * (50 - len(sequence2))
    attention_mask_tensor = torch.tensor([attention_mask1])
    # Tokenize the sequence.
    encodings = tokenizer([sequence1], return_tensors='pt', padding='max_length', max_length=50)
    print(encodings.attention_mask)
    print(encodings.input_ids)

    # Extract embeddings.
    with torch.no_grad():
        if device == "cuda":
            embeddings = model(encodings.input_ids.cuda(), attention_mask=attention_mask_tensor.cuda(),
                               output_hidden_states=True).last_hidden_state
        else:
            embeddings = model(encodings.input_ids, attention_mask=attention_mask_tensor, output_hidden_states=True)
    # print(embeddings.attention_mask)
    # model.gradient_checkpointing_enable()
    # model.enable_input_require_grads()

    # for name, module in model.named_modules():
    #     if 'attn' in name or 'attention' in name:  # Common attention module names
    #         print(name)
    #         for sub_name, sub_module in module.named_modules():  # Check sub-modules within attention
    #             print(f"  - {sub_name}")

    config = LoraConfig(
        r=16,
        lora_alpha=32,
        layers_to_transform=[32, 31, 30, 29, 28, 27, 26, 25],
        target_modules=["wqkv"],
        # target_modules = [f"encoder.layers.{i}.attention.wqkv" for i in range(25, 33)],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    # Wrap the PEFT model
    model = CustomModelWrapper(model)
    print(model.config.model_type)

    # print("model base")
    print(dir(model))
    lora_model = get_peft_model(model, config)
    print_trainable_parameters(model)
    print_trainable_parameters(lora_model)
    # predict embedding with the model
    # Extract embeddings.
    with torch.no_grad():
        if device == "cuda":
            embeddings = lora_model.forward(input_ids=encodings.input_ids.cuda(),
                                            attention_mask=encodings.attention_mask.cuda()).last_hidden_state
        else:
            embeddings = lora_model(input_ids=encodings.input_ids, attention_mask=attention_mask_tensor,
                                    output_hidden_states=True)
    # print(embeddings.attention_mask)
    print(embeddings)


class esmEmbedding():
    def __init__(self, device):
        torch.hub.set_dir(
            "/cs/labs/dina/tanyahochner/torch_hub/esm/")
        self.embedding_model, self.embedding_alphabet = torch.hub.load(
            "facebookresearch/esm:main", 'esm1b_t33_650M_UR50S')
        self.embedding_model.eval()
        self.embedding_model.to(device)
        self.batch_converter = self.embedding_alphabet.get_batch_converter()
        self.embedding_size = 1280
        self.embedding_layer = 33
        self.device = device

    def run_embedding(self, seq_lst):
        labels, strs, tokens = self.batch_converter([(str(i), seq) for i, seq in enumerate(seq_lst)])
        lens = (tokens != self.embedding_alphabet.padding_idx).sum(1)
        with torch.no_grad():
            results = self.embedding_model(tokens.to(self.device), repr_layers=[self.embedding_layer])
        return results["representations"][self.embedding_layer], lens


class MockConfig:
    def __init__(self, model_type="esm", tie_word_embeddings=False):
        self.model_type = model_type

    def get(self, key, default=None):
        return getattr(self, key, default)


def esm2(device):
    # run the esm2 model
    from transformers import EsmModel, EsmTokenizer
    # ESM = esmEmbedding(device)
    esm_model = EsmModel.from_pretrained("facebook/esm2_t33_650M_UR50D")
    print(esm_model.config.model_type)
    print(inspect.signature(esm_model.forward))
    # print model modules
    # for name, module in esm_model.named_modules():
    #     print(name)

    esm_tokenizer = EsmTokenizer.from_pretrained('facebook/esm2_t33_650M_UR50D')
    seq_lst = ["MALTK...", "MM"]
    seqs_tokens = esm_tokenizer(seq_lst, return_tensors='pt', padding=True, truncation=True)
    original_output = esm_model(seqs_tokens['input_ids'], attention_mask=seqs_tokens["attention_mask"],
                                output_hidden_states=True).last_hidden_state
    print(original_output.shape)
    # for name, module in ESM.embedding_model.named_modules():
    #     print(name)
    # original_output = ESM.run_embedding(seq_lst)
    eft_config_esm2 = LoraConfig(
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
        bias='none',
        layers_to_transform=[32, 31, 30, 29, 28, 27, 26, 25],
        task_type=TaskType.FEATURE_EXTRACTION,
        target_modules=['attention.self.key', 'attention.self.value']
    )
    get_peft_model(esm_model, eft_config_esm2)
    for name, param in esm_model.named_parameters():
        if "lora" in name:
            param.requires_grad = True
        else:
            param.required_grad = False
    new_output = esm_model(seqs_tokens['input_ids'], attention_mask=seqs_tokens["attention_mask"],
                           output_hidden_states=True).last_hidden_state
    # model = CustomModelWrapperesm(ESM.embedding_model)
    # model.config = MockConfig()
    # print(hasattr(ESM.embedding_model, "config"))
    # lora_model = get_peft_model(model, config)
    print_trainable_parameters(esm_model)
    # #
    # labels, strs, tokens = ESM.batch_converter([(str(i), seq) for i, seq in enumerate(seq_lst)])
    # lens = (tokens != ESM.embedding_alphabet.padding_idx).sum(1)
    # with torch.no_grad():
    #     results = peft_lm(input=tokens.to(ESM.device), repr_layers=[ESM.embedding_layer])
    # new_output =  (results["representations"][ESM.embedding_layer], lens)
    # compare new to original
    print(torch.allclose(original_output[0], new_output[0]))


def get_embedding_esm3(seq: str, client):
    """
    Get the embedding of a protein sequence
    :param client:
    :param seq:
    :return: the embedding of the protein
    """
    protein = ESMProtein(sequence=seq)
    protein_tensor = client.encode(protein)
    output = client.forward_and_sample(
        protein_tensor, SamplingConfig(return_per_residue_embeddings=True)
    )
    return output.per_residue_embedding


def esm3(device):
    peft_config_esm3 = LoraConfig(
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
        bias='none',
        layers_to_transform=[29, 28, 27, 26, 25, 24, 23, 22, 21],
        task_type=TaskType.CAUSAL_LM,
        # task_type=TaskType.FEATURE_EXTRACTION,
        target_modules=['attn.out_proj']
    )
    # run esm3 and esmc models
    protein_1 = ESMProtein(sequence="AAAAA")
    protein_2 = ESMProtein(sequence="AAAAA")
    lst = [protein_1.sequence, protein_2.sequence]

    # print(torch.cuda.is_available())
    clientc = ESMC.from_pretrained("esmc_300m")  # .to("cuda") # or "cpu"
    for m in clientc.modules():
        print(m)
    for name, module in clientc.named_modules():
        print(name)
        for sub in module.named_modules():
            print(sub)
    print(inspect.signature(clientc._tokenize))
    clientc = CustomModelWrapperesm(clientc)
    clientc.config = MockConfig(model_type="esmc")
    # print(clientc.raw_model)
    # print(clientc.raw_model.config.model_type)
    get_peft_model(clientc, peft_config_esm3)
    print_trainable_parameters(clientc)
    # print model modules
    # for name, module in clientc.named_modules():
    #     print(name)
    #
    # clientc._tokenize(lst)
    # get_peft_model(clientc
    print(clientc.config.model_type)
    # protein_tensor = clientc.encode(protein)
    if torch.cuda.is_available():
        # protein_tensor = protein_tensor.to("cuda")
        clientc = clientc.to("cuda")
    # print(clientc(["AAAAA", "GG.", "." * 10]).shape)
    out = clientc(["AAAAA", "GG"])#, "." * 10])
    # check if the output embedding are padded with zeros
    # save the embeddings
    torch.save(out, "ESMC_embeddings_not.pt")

    # logits_output = clientc.logits(protein_tensor, LogitsConfig(sequence=True, return_embeddings=True))
    # print(logits_output.logits, logits_output.embeddings)
    # client = ESM3.from_pretrained(ESM3_OPEN_SMALL)
    # if torch.cuda.is_available():
    #     client = client.to("cuda")


if __name__ == '__main__':
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # from esm.models.esmc import ESMC
    # from esm.models.esm3 import ESM3
    # from esm.sdk.api import ESMProtein, SamplingConfig, LogitsConfig
    # from esm.utils.constants.models import ESM3_OPEN_SMALL

    # parser = argparse.ArgumentParser()
    # parser.add_argument('name', type=str, help='name of the dataset', default='Kinase_TK')
    # # parser.add_argument("i", type=int, help="index of the slurm", def)
    # set_up(parser.parse_args().name)
    print('starting')
    esm3(device)
    # esm2(device)
    # glm2(device)
