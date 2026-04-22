import os.path
import time

import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, f1_score
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import torch
import argparse
from sklearn.metrics import precision_recall_curve, f1_score
# from Bio import pairwise2
import clip_functions
import torch.nn.functional as F


def calculate_f1(precision, recall):
    if (precision + recall) == 0:
        return 0
    return 2 * (precision * recall) / (precision + recall)

def get_accuracy(pred, target):
    return (pred.cpu().numpy() == target).sum() / len(target)

def evaluate(model, dataloader, device, best_threshold, tokenizer=None,  similarity_metric='cosine'):
    model.eval()
    model.to(device)

    # Initialize empty tensors to store embeddings and labels with correct dimensions

    i = 0
    trainer = clip_functions.Trainer(model, dataloader, clip_functions.clip_loss_function, device=device,
                                     tokenizer=tokenizer)
    embeddings_1, embeddings_2, labels = trainer.evaluate(dataloader)
    # Concatenate all embeddings and labels
    embeddings_1 = torch.cat(embeddings_1)
    embeddings_2 = torch.cat(embeddings_2)
    labels = torch.cat(labels)

    print(f'label number of pos {labels.sum()}, number of neg {len(labels) - labels.sum()}')
    print(f'percentage of pos {labels.sum() / len(labels)}')
    # Calculate similarity between embeddings
    if similarity_metric == 'cosine':
        similarities = F.cosine_similarity(embeddings_1, embeddings_2)
    elif similarity_metric == 'euclidean':
        similarities = -torch.cdist(embeddings_1, embeddings_2, p=2)  # Negate for consistency with cosine similarity
    else:
        raise ValueError(f"Unknown similarity metric: {similarity_metric}")
    # calculate the cross entropy loss for the validation set
    loss = F.cross_entropy(similarities.cpu(), labels.to(torch.float32).cpu())
    # AUC score

    auc_score = roc_auc_score(labels.cpu().numpy(), similarities.cpu().numpy())
    print(f"Evaluation AUC Score: {auc_score:.4f}")

    labels = labels.cpu()  #.numpy()
    if best_threshold is None:
        # find best threshold
        # Assuming you have the true labels and predicted probabilities
        precision, recall, thresholds = precision_recall_curve(labels, similarities.cpu().numpy())
        f1_scores = [calculate_f1(precision[i], recall[i]) for i in range(len(precision))]
        best_threshold = thresholds[np.argmax(f1_scores)]
        print(f'calculated f1 scores: {max(f1_scores)}')
    predicted_labels = similarities > best_threshold
    f1 = f1_score(labels.cpu().numpy(), predicted_labels.cpu().numpy())
    accuracy = get_accuracy(predicted_labels, labels)
    print(f"Evaluation F1 Score for threshold {best_threshold}: {f1}")
    # print(f"Evaluation F1 Score for threshold {threshold}: {f1:.4f}")
    return auc_score, f1, best_threshold, loss


def plot_results_for_mhc_allele(results_file_path):
    """
    plot the classification auc results compared to NetMHCpan
    :return:
    """
    our_results = pd.read_csv(results_file_path)
    our_results = our_results.sort_values('file')
    net_pan_results = pd.read_csv("/cs/labs/dina/tanyahochner/clip/results/NetMHCpan4.1.csv")
    # plot the results in a scatter plot showing the success of the model compared to NetMHCpan with a x = y line
    fig, ax = plt.subplots()
    # scatter very small dots
    ax.scatter(our_results['AUC'], net_pan_results.iloc[1:]["NetMHCpan-4.1"], s=1)
    ax.plot([0.7, 1.2], [0.7, 1.2], color='red')
    # set limits
    ax.set_xlim(0.7, 1)
    ax.set_ylim(0.9, 1.2)

    plt.xlabel('AUC')
    plt.ylabel('NetMHCpan AUC')
    # plt.show()
    fig, ax = plt.subplots()
    # plot boxplot
    pan = np.array(net_pan_results.iloc[1:]["NetMHCpan-4.1"], dtype=np.float64)
    our = np.array(our_results['AUC'])
    data = [our, pan]
    print(type(data[0][0]))
    print(type(data[1][0]))
    ax.boxplot(data)
    # plt.show()
    plt.savefig(f'/cs/labs/dina/tanyahochner/clip/results/boxplot_{results_file_path[-10:-4]}.png')


def get_domain(model_name):
    if "kinase" in model_name:
        return "kinase_tk"
    return model_name.split('_')[0]


# def analyze_seq_identity(lst_of_doamins):
#     """
#     find the closest sequences in the dataset between the train and test set
#     using biopython pairwise2
#     :return:
#     """
#     seq_identity = {}
#     for domain in lst_of_doamins:
#         train = pd.read_csv(f'/cs/labs/dina/tanyahochner/clip/{domain}/{domain.upper()}_train.csv')
#         test = pd.read_csv(f'/cs/labs/dina/tanyahochner/clip/{domain}/{domain.upper()}_test.csv')
#         for i, row in test.iterrows():
#             min_identity = 0
#             for j, row2 in train.iterrows():
#                 seq1 = row['Peptidic Sequence']
#                 seq2 = row2['Peptidic Sequence']
#                 alignments = pairwise2.align.globalxx(seq1, seq2, score_only=True) / min([len(seq1), len(seq2)])
#                 if alignments > min_identity:
#                     min_identity = alignments
#             seq_identity[domain] = min_identity
#     print(seq_identity)
#     return seq_identity


def corr_plot(x, y, name):
    import scipy as sp
    import seaborn as sns
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.use('Agg')
    plt.figure()
    sns.set_theme(style="ticks")

    sns.scatterplot(x=x, y=y)
    plt.xlabel('dataset')
    plt.ylabel('AUC')

    r, p = sp.stats.pearsonr(x=x, y=y)
    ax = plt.gca()  # Get a matplotlib's axes instance
    plt.text(.05, .8, "Pearson's r ={:.2f}".format(r), transform=ax.transAxes)
    plt.title(f'{name} vs AUC')
    # The following code block adds the correlation line:
    import numpy as np
    m, b = np.polyfit(x, y, 1)
    X_plot = np.linspace(ax.get_xlim()[0], ax.get_xlim()[1], 100)
    plt.plot(X_plot, m * X_plot + b, '-')
    plt.savefig(f'/cs/labs/dina/tanyahochner/clip/{name.replace("/", "")}.png', bbox_inches='tight', dpi=300)

def get_hla_name(path):
    return path.replace(".csv", "").replace("HLA-", "")


def plot_all_results(lst_of_results):
    """
    plot the results in a bar plot
    :param lst_of_results: in the form of df:  {'Name': [name], 'AUC': [auc], 'Accuracy': [accuracy], 'F1': [f1]}
    :return:
    """
    fig, ax = plt.subplots(2,1)
    df = pd.read_csv("/cs/labs/dina/tanyahochner/clip/results/results_model_1280_256_1726400235.9752393_with_f1.csv")
    for i, metric in enumerate(['AUC', 'F1']):
        # for df in lst_of_results:
        domain_lst = [get_hla_name(name) for name in df['name']]
        ax[i].bar(domain_lst, df[metric])
        ticks = np.arange(0, 50 * len(domain_lst), 50)
        ax[i].set_xticks(ticks=ticks, labels=domain_lst)
        ax[i].set_title(metric)
    # combine df and add column for length, number of negative and positive samples
    plt.savefig(f'/cs/labs/dina/tanyahochner/clip/barplot_hla.png')
    return
    new_df = pd.concat(lst_of_results)
    # plot auc vs length
    return
    length_lst = [len(pd.read_csv(f'/cs/labs/dina/tanyahochner/clip/{get_domain(name)}/{get_domain(name).upper()}_train.csv')) for name in new_df['Name']]
    corr_plot(length_lst, new_df['AUC'], 'Length')
    # plot auc vs negatives / positives in test!
    pos_lst = []
    for name in new_df['Name']:
        test = pd.read_csv(f'/cs/labs/dina/tanyahochner/clip/{get_domain(name)}/{get_domain(name).upper()}_test.csv')
        pos = len(test[test['Bound'] == 1])
        print(get_domain(name))
        print(f'pos {pos} total {len(test)}')
        pos_lst.append(pos / len(test))
    print(pos_lst)
    corr_plot(pos_lst, new_df['AUC'], '%_of_positive')


def open_results(results_file_path_lst):
    """
    open the results file and return the results
    :param results_file_path_lst: list of results file paths
    :return: list of dataframes
    """
    results_lst = []
    for model_name in results_file_path_lst:
        domain = model_name.split('/')[-1].split('_')[0]
        if "kinase" in model_name:
            domain = "kinase_tk"
        df = pd.read_csv(os.path.join(f"/cs/labs/dina/tanyahochner/clip/{domain}/results/", f"{model_name}.csv"))
        name = model_name.split('/')[-1].split('.')[0]
        if "kinase" in model_name:
            name = "kinase_tk"
        df['Name'] = name
        results_lst.append(df)
    return results_lst


def save_results(model_name, domain, device, val=False):
    set = 'val' if val else 'test'
    best_threshold = None
    if "best" in model_name:
        best_threshold = float(model_name.split('_')[-1].replace(".pt", ''))
    # best_threshold = domain_threshold[domain] if best_threshold is None else best_threshold
    best_threshold = 0.37844574451446533
    model = torch.load(f'/sci/labs/dina/tanyahochner/clip/models/{domain}/{model_name}.pt',
                       map_location=device)
    dataset = pd.read_csv(f'/cs/labs/dina/tanyahochner/clip/{domain}/{domain.upper()}_{set}.csv')
    from clip_data_loader import load_files, Sh3Dataset
    domain_embeddings, peptide_embedding, domain_map, peptide_map, peptide_map_full, peptide_embedding_full = load_files(
        domain.upper(), only_positive=True)
    test_dataset = Sh3Dataset(dataset, domain_embeddings, peptide_embedding_full, domain_map, peptide_map_full,
                              positive_only=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    print(f'evaluate {model_name} with dataset of {len(test_dataset)} samples')
    auc, f1, best_threshold, accuracy = evaluate(model, test_loader, device, best_threshold=best_threshold)
    print(f'{f1} score for {model_name} with threshold {best_threshold}')
    # save results
    if not val:
        results = pd.DataFrame({'AUC': [auc], 'F1': [f1]})
        # check that folder exists
        if not os.path.exists(f'/cs/labs/dina/tanyahochner/clip/{domain}/results'):
            os.makedirs(f'/cs/labs/dina/tanyahochner/clip/{domain}/results')
        results.to_csv(f'/cs/labs/dina/tanyahochner/clip/{domain}/results/{model_name}.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', type=str, default="0", required=False)
    lst_of_results = ['wh1_model_1024_128_0.001_1248', 'pdz_model_2048_32_0.0001_128', 'sh2_model_1024_100_0.0001_1248',
                       'ptp_model_1024_256_0.0001_64','ptb_model_1024_128_0.0001_32', 'sh3_model_1280_128_0.001_100',
                      "kinase_tk_model_512_256_0.001_88_best_0.010786280035972595", "ww_model_1024_64_0.0001_1248"]

    # results = open_results(lst_of_results)
    plot_all_results(lst_of_results)
    # lst_of_domains = ['wh1', 'pdz', 'sh2', 'ptp', 'ptb', 'sh3', 'kinase_tk', 'ww']
    # identities = analyze_seq_identity(lst_of_domains)
    # identities_lst = [identities[domain] for domain in lst_of_domains]
    # auc = [df['AUC'] for df in results]
    # corr_plot(identities, auc, 'Identity')
    # plot_results('/cs/labs/dina/tanyahochner/clip/results/results_model_1280_256_1725442634.7449205.pt_continue.csv')
    # plot_results('/cs/labs/dina/tanyahochner/clip/results/results_model_1280_256_1725442634.7449205.csv')
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model_name = 'pdz_model_2048_32_0.0001_128'
    # model_name = 'sh2_model_1024_100_0.0001_1248'
    # model_name = "ptp_model_1024_256_0.0001_64"
    # model_name = 'ptb_model_1024_128_0.0001_32'
    # model_name = 'sh3_model_1280_128_0.001_100'
    # model_name = 'wh1_model_1024_128_0.001_1248'
    # model_name =
    # model_name = "kinase_tk_model_512_256_0.001_32_best_0.027794457972049713"
    # model_name = "ww_model_1024_64_0.0001_1248"
    # domain = "ww"
    # save_results(model_name, 'pdz', device, val=True)
    # domain_threshold = {'wh1': 0.08526197820901871, 'pdz': 0.22873353958129883, 'sh2': 0.1373308151960373,
    #                     'ptp': 0.22873353958129883, 'ptb': 0.4669942557811737, 'sh3': -0.11166572570800781}
    # model_name_list = ['wh1_model_1024_128_0.001_1248', 'pdz_model_2048_32_0.0001_128', 'sh2_model_1024_100_0.0001_1248',
    #                    'ptp_model_1024_256_0.0001_64','ptb_model_1024_128_0.0001_32', 'sh3_model_1280_128_0.001_100']
    # for model_name in model_name_list:
    #     domain = model_name.split('_')[0]
    #     save_results(model_name, domain, device, val=False)