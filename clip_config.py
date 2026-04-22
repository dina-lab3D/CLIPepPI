import json
import os.path

import pandas as pd
DATASETS = '/cs/labs/dina/tanyahochner/clip/datasets/ppi'
MODELS_DIR = "/sci/labs/dina/tanyahochner/clip/models/ppi/"
RESULTS_DIR = "/sci/labs/dina/tanyahochner/clip/models/plots/"
SCORES_DIR = "/sci/labs/dina/tanyahochner/clip/results/"
FILE_NAME = 0
MODEL_TYPE = 1
JUST_PINDER = 2
DESCRIPTION = 3
OUTPUT_SIZE = 4
model_dict = [{0: "ppi_esm3_fold_0_best_1744884339.1467566.pt",
                         1: "ppi_esm3_fold_1_continue_best_1744799745.656975.pt",
                         2: "ppi_esm3_fold_2_best_1744884437.0829775.pt",
                         3: "ppi_esm3_fold_3_continue_best_1744799745.697237.pt",
                         4: "ppi_esm3_fold_4_continue_best_1744799745.6962895.pt",
                         5: "ppi_esm3_fold_5_continue_best_1744799668.5853078.pt",
                         6: "ppi_esm3_fold_6_continue_best_1744799636.6733453.pt"},
              {0: "ppi_esm3_fold_0_best_0.7175274356103023.pt",
                        1: "ppi_esm3_fold_1_best_0.8313551094547619.pt",
                        2: "ppi_esm3_fold_2_best_1744884437.0829775.pt",
                        3: "ppi_esm3_fold_3_best_0.769415766836525.pt",
                        4: "ppi_esm3_fold_4_best_0.7801876312505708.pt",
                        5: "ppi_esm3_fold_5_best_0.7493829378147683.pt",
                        6: "ppi_esm3_fold_6_1744910979.1608212.pt"},
              {0:"ppippi_esm3_pinder_best_1744108970.9855077.pt",
               1:"ppippi_esm3_pinder_best_1744200514.2005725.pt",
               2:"ppippi_esm3_pinder_best_1744108970.9855077.pt",
               3:"ppippi_esm3_pinder_best_1744110916.951201.pt",
               4:"ppippi_esm3_pinder_best_1744113081.9200635.pt",
               5:"ppippi_esm3_pinder_best_1744117902.3636303.pt"}]
no_esm = {0: "ppi_esm3_fold_0_0.65cutoff_noesm_1749468168.333812.pt",
          6: "ppi_esm3_fold_6_0.65cutoff_noesm_1749468193.2144809.pt",
          2: "ppi_esm3_fold_2_0.65cutoff_noesm_1749468309.7148623.pt",
          3:"ppi_esm3_fold_3_0.65cutoff_noesm_1749468309.7051134.pt",
          4: "ppi_esm3_fold_4_0.65cutoff_noesm_best_0.6294929543171927.pt",
          1:"ppi_esm3_fold_1_0.65cutoff_noesm_1749468168.220372.pt",
          5:"ppi_esm3_fold_5_0.65cutoff_noesm_1749468309.5886028.pt",
          7:"No esm"
          }
fold_dict = {0:"ppi_esm3_fold_0_0.65cutoff_best_0.6918835386338186.pt",
             1: "ppi_esm3_fold_1_0.65cutoff_best_0.6518708743505963.pt",
             2:"ppi_esm3_fold_2_0.65cutoff_1745911403.669249.pt",
             3:"ppi_esm3_fold_3_0.65cutoff_1745911948.606482.pt",
             4:"ppi_esm3_fold_4_0.65cutoff_1745921232.9456837.pt",
             5:"ppi_esm3_fold_5_0.65cutoff_1745927015.5833654.pt",
             6:"ppi_esm3_fold_6_0.65cutoff_best_0.6074123047280833.pt",
             7: "folds with no finetune old"}
fold_dict_without_prop = {6:"ppi_esm3_fold_6_0.65cutoff_best_0.6639566293280945.pt",
                          5:"ppi_esm3_fold_5_0.65cutoff_best_0.6974798581588594.pt",
                          4: "ppi_esm3_fold_4_0.65cutoff_best_0.7062003530450133.pt",
                          1:"ppi_esm3_fold_1_0.65cutoff_best_0.7411641073286497.pt",
                          2:"ppi_esm3_fold_2_0.65cutoff_best_0.6942775099208616.pt",
                          3:"ppi_esm3_fold_3_0.65cutoff_best_0.6855973733557332.pt",
                          0:"ppi_esm3_fold_0_0.65cutoff_best_0.7117207913400523.pt",
                          7: "folds with no finetune without prop"}

fold_finetune_no_prop = {0:"ppi_esm3_just_ppifold_0without_prop_0.65cutoff_best_0.7267323628219485.pt",
                         6:"ppi_esm3_just_ppifold_6without_prop_0.65cutoff_best_0.7173766032603562.pt",
                         5:"ppi_esm3_just_ppifold_5without_prop_0.65cutoff_best_0.7517513921322077.pt",
                         4:"ppi_esm3_just_ppifold_4without_prop_0.65cutoff_best_0.7689267127248379.pt",
                         3:"ppi_esm3_just_ppifold_3without_prop_0.65cutoff_best_0.7532711062159732.pt",
                         2:"ppi_esm3_just_ppifold_2without_prop_0.65cutoff_best_0.7476635514018691.pt",
                         1:"ppi_esm3_just_ppifold_1without_prop_0.65cutoff_best_0.8134728007265667.pt",
                         7: "folds with finetune without prop"}
best_fold = {0:"ppi_esm3_just_ppifold_0_0.65cutoff_best_0.7177155655095184.pt",
             1:"ppi_esm3_just_ppifold_1_0.65cutoff_best_0.9067781570678441.pt",
             2:"ppi_esm3_just_ppifold_2_0.65cutoff_best_0.6861275506706578.pt",
             3:"ppi_esm3_just_ppifold_3_0.65cutoff_best_0.889225042348365.pt",
             4:"ppi_esm3_just_ppifold_4_0.65cutoff_best_0.712150378914691.pt",
             5:"ppi_esm3_just_ppifold_5_0.65cutoff_best_0.8953522410501035.pt",
             6:"ppi_esm3_just_ppifold_6_0.65cutoff_best_0.9121214983282647.pt",
             7: "best fold old"}

fold_dict_new = {6:"ppi_esm3_just_ppifold_6_0.65cutoff_1745998478.7882009.pt",
                 0:"ppi_esm3_just_ppifold_0_0.65cutoff_best_0.7074400895856663.pt",
                 1:'ppi_esm3_just_ppifold_1_0.65cutoff_1745997153.211242.pt',
                 2:"ppi_esm3_just_ppifold_2_0.65cutoff_1745999160.6951227.pt",
                 4:"ppi_esm3_just_ppifold_4_0.65cutoff_best_0.9097110204826978.pt",
                 5:"ppi_esm3_just_ppifold_5_0.65cutoff_best_0.905584495938367.pt",
                 3:"ppi_esm3_just_ppifold_3_0.65cutoff_best_0.9067464605131994.pt",
                 7: "best fold new"}

fold_dict_no_finetune = {4:"ppi_esm3_fold_4_0.65cutoff_best_0.6429033387101684.pt",
                         5:"ppi_esm3_fold_5_0.65cutoff_best_0.6334750414146858.pt",
                         0:"ppi_esm3_fold_0_0.65cutoff_1745842142.4087894.pt",
                         2:"ppi_esm3_fold_2_0.65cutoff_best_1746583475.186698.pt",
                         3:"ppi_esm3_fold_3_0.65cutoff_best_0.6149609976786822.pt",
                         1:"ppi_esm3_fold_1_0.65cutoff_best_0.659915999429325.pt",
                         6:"ppi_esm3_fold_6_0.65cutoff_1745913406.8146594.pt",
                         7: "folds with no finetune"}
dor_models_avg = {
    0: "fineTunedFromTanya/ppi_esm3_just_ppifold_0_continue_0.65cutoff_best_0.7223934303844719.pt",
    1: "fineTunedFromTanya/ppi_esm3_just_ppifold_1_continue_0.65cutoff_best_0.8177980993739975.pt",
    2: "fineTunedFromTanya/ppi_esm3_just_ppifold_2_continue_0.65cutoff_best_0.7464600994752035.pt",
    3: "fineTunedFromTanya/ppi_esm3_just_ppifold_3_continue_0.65cutoff_best_0.7809665883599506.pt",
    4: "fineTunedFromTanya/ppi_esm3_just_ppifold_4_continue_0.65cutoff_best_0.7782245792373012.pt",
    5: "fineTunedFromTanya/ppi_esm3_just_ppifold_5_continue_0.65cutoff_best_0.7694515963781278.pt",
    6: "fineTunedFromTanya/ppi_esm3_just_ppifold_6_continue_0.65cutoff_best_0.7265343130773154.pt",
    7: "avg",
}

dor_models_peptide = {
    0: "peptideLoss/ppi_esm3_just_ppifold_0_continue_0.65cutoff_best_0.7245001866368048.pt",
    1: "peptideLoss/ppi_esm3_just_ppifold_1_continue_0.65cutoff_best_0.819395293323451.pt",
    2: "peptideLoss/ppi_esm3_just_ppifold_2_continue_0.65cutoff_best_0.7465781596325662.pt",
    3: "peptideLoss/ppi_esm3_just_ppifold_3_continue_0.65cutoff_best_0.7825803573295783.pt",
    4: "peptideLoss/ppi_esm3_just_ppifold_4_continue_0.65cutoff_best_0.7789436041026264.pt",
    5: "peptideLoss/ppi_esm3_just_ppifold_5_continue_0.65cutoff_best_0.7674889727162046.pt",
    6: "peptideLoss/ppi_esm3_just_ppifold_6_continue_0.65cutoff_best_0.7255369387408149.pt",
    7: 'peptide'
}

pinder_models = {0:"ppi_esm3_pinder_0.65cutoff_1745840654.5478315.pt",
                 1:"ppi_esm3_pinder_0.65cutoff_best_0.7566913970712484.pt",
                 2: "ppi_esm3_pinder_0.6cutoff_best_0.6453412636149678.pt",
                 3:"ppi_esm3_pinder_0.65cutoff_best_1745744996.3346825.pt"}
all_models = [model_dict, no_esm, fold_dict, fold_dict_without_prop, fold_finetune_no_prop, best_fold, fold_dict_new,
              fold_dict_no_finetune, pinder_models]

def get_fold_num(text: str) -> str:
    import re
    # Match a single integer or decimal number (positive or negative)
    match = re.search(r'-?\d+\.?\d*', text)
    if match:
        return match.group()
    else:
        print("No number found in the text.")
        exit()


def get_model_dict_from_wandb_csv(csv_path: str) -> dict:
    """
    Reads a CSV file from wandb and returns a dictionary with the model name as the key and the model path as the value.
    """
    df = pd.read_csv(csv_path)
    model_dict = {}
    for _, row in df.iterrows():
        if pd.isna(row['best_model']):
            continue
        data_type = row['data']
        model_name = get_fold_num(data_type)
        model_path = row['best_model']
        model_dict[int(model_name)] = model_path
    model_dict[7] = os.path.basename(csv_path).split('wandb_')[1].split(".csv")[0]
    return model_dict


def edit_data(train_data_seq):
    diff = len(train_data_seq)

    # remove data with empty seqs
    train_data_seq = train_data_seq[train_data_seq['sequence_A'].apply(lambda x: len(x) < 900)]
    train_data_seq = train_data_seq[train_data_seq["sequence_A"].apply(lambda x: x.count("X") < 15)]
    train_data_seq = train_data_seq[train_data_seq["sequence_B"].apply(lambda x: x.count("X") < 3)]
    train_data_seq = train_data_seq[train_data_seq["sequence_B"].apply(lambda x: len(x) >= 3)]
    train_data_seq = train_data_seq[train_data_seq["interface_indexes"] != "[]"]
    train_data_seq = train_data_seq[
        train_data_seq["interface_indexes"].apply(lambda x: max([0]+[int(i) for i in x.split(",") if i]) < 400)]
    # print(f"pdb 1rff {train_data_seq[train_data_seq['pdb'] == '1rff']['interface_indexes']} , {len(train_data_seq[train_data_seq['pdb'] == '1rff']['sequence_A'])}")
    # save the data

    def length_of_chopping(x):
        if type(x) != str:
            return 500
        length = 0
        for sement in x.split('_'):
            sub = sement.split('-')
            if len(sub) < 2:
                print(sub)
            length += int(sub[1]) - int(sub[0])
        return length
    def end_of_chopping(x):
        if type(x) != str:
            return 500
        return int(x.split('_')[-1].split('-')[-1])
    train_data_seq = train_data_seq[train_data_seq["chopping"].apply(lambda x: length_of_chopping(x) <= 400)]
    print(f"removed {diff - len(train_data_seq)} samples")
    return train_data_seq
# if __name__ == '__main__':
#     MODELS = {'000': ['ppi_esm3_best_1740903148.4230657.pt', "esmc", False,
#                       "20 epochs 79k samples cut after", None],
#               '001': ['ppi_esm3_best_1740998545.114757.pt', "esmc", False,
#                       "60 epochs 79k samples cut before", 512],
#               '002': ['pippi_esm3_encoder_best_0.7717109992810927.pt', "esmc", True,
#                       " cut before Output 980 batch 50 lr 0.001", 980],
#               '003': ['ppippi_esm3_encoder_best_0.7717109992810927.pt', "esmc", True,
#                       "", 980],
#               # '004':
#               }
#     with open('/cs/labs/dina/tanyahochner/clip/models.json', 'wb') as f:
#         json.dump(MODELS, f)


class ppiClipCondig():
    def __init__(self):
        self.models = json.load(open('models.json'))



def get_model_path(model_id):
    pass
pinder_lst = ['pinder_voro_2',
              'pinder28_voro', 'pinder_pdbs_03_02_voro', 'pinder_pdbs_09_02_voro',
              'pinder_pdbs_10_02_voro', 'pinder_pdbs_11_02_voro', 'pinder_pdbs_00_voro', 'pinder_pdbs_01_voro',
              'pinder_pdbs_012_voro', 'pinder_pdbs_0123_voro', 'pinder_pdbs_03_voro', 'pdbs_07_sci_voro',
              "pdbs_16_voro", "pdbs_11_voro", "pdbs_13_voro", "pdbs_17_voro", "pdbs_06_voro", "pdbs_07_voro",
              "pdbs_08_voro", "pdbs_10_voro", "pdbs_12_voro", "pdbs_14_voro", "pdbs_18_voro", "pdbs_20_voro",
              "pdbs_21_voro", "pdbs_22_voro", "pdbs_23_voro", "pdbs_24_voro", "pdbs_25_voro", "pdbs_26_voro",
              "pdbs_27_voro", "pdbs_28_voro", "pdbs_29_voro","pdbs_30_voro", "pdbs_31_voro", "pdbs_32_voro",
              "pdbs_33_voro", "pdbs_34_voro", "pdbs_35_voro", "pdbs_36_voro", "pdbs_37_voro", "pdbs_38_voro",
              "pdbs_39_voro", "pdbs_40_voro", "pdbs_41_voro", "pdbs_42_voro", "pdbs_43_voro", "pdbs_44_voro",
              "pdbs_46_voro", "pdbs_47_voro", "pdbs_48_voro", "pdbs_49_voro", "pdbs_50_voro",
              "pdbs_51_voro", "pdbs_52_voro", "pdbs_53_voro", "pdbs_54_voro", "pdbs_56_voro",
              "pdbs_57_voro", "pdbs_58_voro", "pdbs_59_voro", "pdbs_60_voro", "pdbs_61_voro", "pdbs_62_voro",
              "pdbs_63_voro", "pdbs_64_voro", "pdbs_66_voro", "pdbs_67_voro", "pdbs_68_voro", "pdbs_69_voro",
              "pdbs_70_voro", "pdbs_71_voro", "pdbs_72_voro", "pdbs_73_voro", "pdbs_74_voro", "pdbs_75_voro"]


proppt = {'HD2_PEX14_Pex14__O75381_16_84_bait': "PGSENVLPREPLIATAVKFLQNSRVRQSPLATRRAFLKKKGLTDEEIDMAFQQSGTAADEPSSLGPAT",#"MASSEQAEQPSQPSSTPGSENVLPREPLIATAVKFLQNSRVRQSPLATRRAFLKKKGLTDEEIDMAFQQSGTAADEPSSLGPATQVVPVQPPHLISQPYSPAGSRWRDYGALAIIMAGIAFGFHQLYKKYLLPLILGGREDRKQLERMEAGLSELSGSVAQTVTQLQTTLASVQELLIQQQQKIQELAHELAAAKATTSTNWILESQNINELKSEINSLKGLLLNRRQFPPSPSAPKIPSWQIPVKSPSPSSPAAVNHHSSSDISPVSNESTSSSPGKEGHSPEGSTVTYHLLGPQEEGEGVVDVKGQVRMEVQGEEEKREDKEDEEDEEDDDVSHVDEEDCLGVQREDRRGGDGQINEQVEKLRRPEGASNESERD",
# 'PABP-B_ProP-PD.csv': "TASMLASAPPQEQKQMLGERLFPLIQAMHPTLAGKITGMLLEIDNSELLHMLESPESLRSKVDEAVAVLQAHQAKEAAQ",
          'HD2_SUFU_SUFU__Q9UMX1_1_484_bait':#TODO FIND CUT WITH AF? MAYBE DOESN'T MATTER
              "ASLFPPGLHAIYGECRRLYPDQPNPLQVTAIVKYWLGGPDPLDYVSMYRNVGSPSANIPEHWHYISFGLSDLYGDNRVHEFTGTDGPSGFGFELTFRLKRETGESAPPTWPAELMQGLARYVFQSENTFCSGDHVSWHSPLDNSESRIQHMLLTEDPQMQPVQTPFGVVTFLQIVGVCTEELHSAQQWNGQGILELLRTVPIAGGPWLITDMRRGETIFEIDPHLQERVDKGIETD",
          "HD2_MAP1LC3A_ATG8__Q9H492_2_121_bait" :"SEKTFKQRRTFEQRVEDVRLIREQHPTKIPVIIERYKGEKQLPVLDKTKFLVPDHVNMSELIKIIRRRLQLNANQAFFLLVNGHSMVSVSTPISEVYESEKDEDGFLYMVYASQETF",
          "HD2_EIF4E_eIF4E__P06730_1_217_bait": "MATVEPETTPTPNPPTTEEEKTESNQEVANPEHYIKHPLQNRWALWFFKNDKSKTWQANLRLISKFDTVEDFWALYNHIQLSSNLMPGCDYSLFKDGIEPMWEDEKNKRGGRWLITLNKQQRRSDLDRFWLETLLCLIGESFDDYSDDVCGAVVNVRAKGDKIAIWTTECENREAVTHIGRVYKERLGLPPKIVIGYQSHADTATKSGSTTKNRFVV",
          "HD2_OXSR1___O95747_434_527_bait":"SLVLRLRNSKKELNDIRFEFTPGRDTAEGVSQELISAGLVDGRDLVIVAANLQKIVEEPQSNRSVTFKLASGVEGSDIPDDGKLIGFAQLSIS",
          "HD2_TLN1_PTB__Q9Y490_309_401_bait": "VSFFLVKEKMKGKNKLVPRLLGITKECVMRVDEKTKEVIQEWNLTNIKRWAASPKSFTLDFGDYQDGYYSVQTTEGEQIAQLIAGYIDIILKK",
          "HD2_EPS15_EH__P42566_121_215_bait": "WAVKPEDKAKYDAIFDSLSPVNGFLSGDKVKPVLLNSKLPVDILGRVWELSDIDHDGMLDRDEFAVAMFLVYCALEKEPVPMSLPPALVPPSKR",
          "HD2_CEP55_EABR__Q53EZ4_160_217_bait": "NSSINNIHEMEIQLKDALEKNQQWLVYDQQREVYVKGLLAKIFELEKKTETAAHSLPQ",
          "HD2_CLTC_Clathrin-propeller__Q00610_1_364_bait": "FMAQILPIRFQEHLQLQNLGINPANIGFSTLTMESDKFICIREKVGEQAQVVIIDMNDPSNPIRRPISADSAIMNPASKVIALKAGKTLQIFNIEMKSKMKAHTMTDDVTFWKWISLNTVALVTDNAVYHWSMEGESQPVKMFDRHSSLAGCQIINYRTDAKQKWLLLTGISAQQNRVVGAMQLYSVDRKVSQPIEGHAASFAQFKMEGNAEESTLFCFAVRGQAGGKLHIIEVGTPPTGNQPFPKKAVDVFFPPEAQNDFPVAMQISEKHDVVFLITKYGYIHLYDLETGTCIYMNRISGETIFVTAPHEATAGIIGVNRKGQVLSVCVEEENIIPYITNVLQNPDLALRMAVRNNLAGAEELF",
          "HD2_SFN_14-3-3_sigma_P31947_1_236_bait": "MERASLIQKAKLAEQAERYEDMAAFMKGAVEKGEELSCEERNLLSVAYKNVVGGQRAAWRVLSSIEQKSNEEGSEEKGPEVREYREKVETELQGVCDTVLGLLDSHLIKEAGDAESRVFYLKMKGDYYRYLAEVATGDDKKRIIDSARSAYQEAMDISKKEMPPTNPIRLGLALNFSVFHYEIANSPEEAISLAKTTFDEAMADLHTLSEDSYKDSTLIMQLLRDNLTLWTADNAGEEGGEAPQEPQS"[:236],
          "HD2_ZMYND11_coiled-coil-MYND__Q15326_480_602_bait": "RMKSDHKRETERVVREALEKLRSEMEEEKRQAVNKAVANMQGEMDRKCKQVKEKCKEEFVEEIKKLATQHKQLISQTKKKQWCYNCEEEAMYHCCWNTSYCSIKCQQEHWHAEHKRTCRRKR",
          "HD2_Orf8___P0DTC8_1_121_bait": "MKFLVFLGIITTVAAFHQECSLQSCTQHQPYVVDDPCPIHFYSKWYIRVGARKSAPLIELCVDEAGSKSPIQYIDIGNYTVSCLPFTINCQEPKLGSLVVRCSFYEDFLEYHDVRVVLDFI",
          "HD2_VASP_EVH1__P50552_1_114_bait": "MSETVICSSRATVMLYDDGNKRWLPAGTGPQAFSRVQIYHNPTANSFRVVGRKMQPDQQVVINCAIVRGVKYNQATPNFHQWRDARQVWGLNFGSKEDAAQFAAGMASALEALEGGGPPPPPALPTWSVPNGPSPEEVEQQKRQQPGPSEHIERRVSNAGGPPAPPAGGPPPPPGPPPPPGPPPPPGLPPSGVPAAAHGAGGGPPPAPPLPAAQGPGGGGAGAPGLAAAIAGAKLRKVSKQEEASGGPTAPKAESGRSGGGGLMEEMNAMLARRRKATQVGEKTPKDESANQEEPEARVPAQSESVRRPWEKNSTTLPRMKSSSSVTTSETQPCTPSSSDYSDLQRVKQELLEEVKKELQKVKEEIIEAFVQELRKRGSP"[1:114],
          "HD2_G3BP2_NTF2_1_Q9UN86_1_139_bait": "MVMEKPSPLLVGREFVRQYYTLLNKAPEYLHRFYGRNSSYVHGGVDASGKPQEAVYGQNDIHHKVLSLNFSECHTKIRHVDAHATLSDGVVVQVMGLLSNSGQPERKFMQTFVLAPEGSVPNKFYVHNDMFRYEDEVFG",
          "NEDD4": "GPLGSRDYKRKYEFFRRKLKKQNDIPNKFEMKLRRATVLEDSYRRIMGVKRADFLKARLWIEFDGEKGLDYGGVAREWFFLISKEMFNPYYGLFEYSATDNYTLQINPNSGINPDHLSYFKFIGRVAGMAVYHGKLLDGFFIRPFYKMMLHKPITLHDMESVDSEYYNSLRWILENDPTELDLRFIIDEELFGQTHQHELKNGGSEIVVTNKNKKEYIYLVIQWRFVNRIQKQMAAFKEGFFELIPQDLIKIFDENELELLMSGLGDVDVNDWREHTKYKNGYSANHQVIQWFWKAVLMMDSEKRIRLLQFVTGTSRVPMNGFAELYGSNGPQSFTVEQWGTPEKLPRAHTCFNRLDLPPYESFEELWDKLQMFIENTQGFDGVD",
            "PDCD6IP_Alix": "VSVQQSLAAYNQRKADLVNRSIAQMREATTLANGVLASLNLPAAIEDVSGDTVPQSILTKSRSVIEQGGIQTVDQLIKELPELLQRNREILDESLRLLDEEEATDNDLRAKFKERWQRTPSNELYKPLRAEGTNFRTVLDKAVQADGQVKECYQSHRDTIVLLCKPEPELNAAIPSANPAKTMQGSEVVNVLKSLLSNLDEVKKEREGLENDLKSVNFDMTSKFLTALAQDGVINEEALSVTELDRVYGGLTTKVQESLKKQEGLLKNIQVSHQEFSKMKQSNNEANLREEVLKNLATAYDNFVELVANLKEGTKFYNELTEILVRFQNKCSDIVFARKTER",
            "Nsp9":"NNELSPVALRQMSCAAGTTQTACTDDNALAYYNTTKGGRFVLALLSDLQDLKWARFPKSDGTGTIYTELEPPCRFVTDTPKGPKVKYLYFIKGLNNLNRGMVLGSLAATVRL",
          "PEX14":"PGSENVLPREPLIATAVKFLQNSRVRQSPLATRRAFLKKKGLTDEEIDMAFQQSGTAADEPSSLGPATQ",
          "yap_ProP-PD": "DVPLPAGWEMAKTSSGQRYFLNHIDQTTTWQDPRKAMLS",
          "TNKS_ProP-PD": "TGVPAVSGALRELLEACRNGDVSRVKRLVDAANVNAKDMAGRKSSPLHFAAGFGRKDVVEHLLQMGANVHARDDGGLIPLHNACSFGHAEVVSLLLCQGADPNARDNWNYTPLHEAAIKGKIDVCIVLLQHGADPNIRNTDGKSALDLADPSAKAVLTGEYKKDELLEAARSGNEEKLMALLTPLNVNCHASDGRKSTPLHLAAGYNRVRIVQLLLQHGADVHAKDKGGLVPLHNACSYGHYEVTELLLKHGACVNAMDLWQFTPLHEAASKNRVEVCSLLLSHGADPTLVNCHGKSAVDMAPTPELRERLTYEFKGHSLLQAAREADLAKVKKTLALEIINFKQPQSHETALHCAVASLHPKRKQVTELLLRKGANVNEKNKDFMTPLHVAAERAHNDVMEVLHKHGAKMNALDTLGQTALHRAALAGHLQTCRLLLSYGSDPSIISLQGFTAAQMGNEAVQQILSESTPIRTS"[30:-46],
          "HD2_KPNB1_Heat_1_Q14974_1_485_bait": "MELITILEKTVSPDRLELEAAQKFLERAAVENLPTFLVELSRVLANPGNSQVARVAAGLQIKNSLTSKDPDIKAQYQQRWLAIDANARREVKNYVLHTLGTETYRPSSASQCVAGIACAEIPVNQWPELIPQLVANVTNPNSTEHMKESTLEAIGYICQDIDPEQLQDKSNEILTAIIQGMRKEEPSNNVKLAATNALLNSLEFTKANFDKESERHFIMQVVCEATQCPDTRVRVAALQNLVKIMSLYYQYMETYMGPALFAITIEAMKSDIDEVALQGIEFWSNVCDEEMDLAIEASEAAEQGRPPEHTSKFYAKGALQYLVPILTQTLTKQDENDDDDDWNPCKAAGVCLMLLATCCEDDIVPHVLPFIKEHIKNPDWRYRDAAVMAFGCILEGPEPSQLKPLVIQAMPTLIELMKDPSVVVRDTAAWTVGRICELLPEA"[:400]
 }

interfaces = {'/cs/labs/dina/tanyahochner/clip/datasets/prop-pd/KPNB1.csv':
                  [44, 47, 48, 51, 55, 56, 81, 84, 85, 86, 87, 89, 90, 91, 92, 93, 96, 97, 99, 100, 127, 128, 131, 132, 133, 135, 136, 139],
              '/cs/labs/dina/tanyahochner/clip/datasets/prop-pd/VASP.csv':
                  [9, 11, 13, 15, 22, 30, 32, 70, 71, 72, 74, 75, 77, 78, 80, 81, 82, 87, 91, 92, 93, 94, 95, 96],
              "/cs/labs/dina/tanyahochner/clip/datasets/prop-pd/PDCD6IP_Alix.csv":
                [12, 15, 16, 19, 22, 26, 30, 131, 134, 135, 138, 141, 142, 145, 146, 148, 149, 151, 152, 156, 302, 305, 309, 312, 313, 315, 316, 317, 319, 320, 323, 326, 330],
              "/cs/labs/dina/tanyahochner/clip/datasets/prop-pd/TNKS_ProP-PD.csv":
[171, 194, 195, 197, 201, 202, 205, 206, 207, 227, 228, 230, 234, 235, 238, 239, 241, 259, 260, 261, 263, 268, 272, 274],
              '/cs/labs/dina/tanyahochner/clip/datasets/prop-pd/CEP55.csv':
            [13, 16, 17, 20, 23, 24, 26, 27, 30, 31, 34, 35],
              '/cs/labs/dina/tanyahochner/clip/datasets/prop-pd/PEX14.csv':
[11, 12, 14, 15, 16, 18, 19, 22, 24, 25, 27, 28, 32, 33, 35, 36, 37, 39, 40, 42],
              '/cs/labs/dina/tanyahochner/clip/datasets/prop-pd/MAP1LC3A.csv':
[5, 9, 16, 17, 20, 21, 24, 25, 28, 30, 31, 32, 47, 49, 50, 51, 52, 53, 55, 56, 60, 61, 63, 64, 65, 67, 68, 106],
              '/cs/labs/dina/tanyahochner/clip/datasets/prop-pd/NEDD4.csv':
                  [95, 96, 98, 99, 101, 163, 165, 166, 168, 169, 172, 173, 176, 181, 183, 187, 188, 189, 190, 195, 224,
                   225, 327, 329],
                '/cs/labs/dina/tanyahochner/clip/datasets/prop-pd/yap_ProP-PD.csv':
            [9, 13, 14, 15, 17, 19, 21, 22, 23, 26, 27, 28, 30],
            '/cs/labs/dina/tanyahochner/clip/datasets/prop-pd/Orf8.csv':
[16, 18, 20, 21, 22, 48, 51, 52, 53, 115, 117, 118, 119]
              }


def create_fasta():
    names = []
    for name in os.listdir("/cs/labs/dina/tanyahochner/clip/datasets/prop-pd/"):
        if name in ["Nsp16.csv", "NEDD4.csv", 'domains.csv', 'negative_test.csv']:
            continue
        if "neg" in name:
            continue
        if os.path.isdir(f"/cs/labs/dina/tanyahochner/clip/datasets/prop-pd/{name}"):
            continue
        if 'ProP-PD' not in name:
            continue
        print(name)
        df = pd.read_csv(f"/cs/labs/dina/tanyahochner/clip/datasets/prop-pd/{name}")
        name = name.split("_")[0]
        names.append(name)
        continue
        os.mkdir(f'/cs/labs/dina/tanyahochner/colabFold/output_{name}')
        with open(f'/cs/labs/dina/tanyahochner/clip/data/fastas/{name}.fasta', 'w') as f:
            domain = df['domain_sequence'].values[0]
            for i, row in df.iterrows():
                pep = row['Hit']
                f.write(f'>domain_{i}\n{domain}:{pep.upper()}\n')
    print(names)


if __name__ == "__main__":
    create_fasta()
    # for file, interace in interfaces.items():
    #     df = pd.read_csv(file)
    #     interface_indexes = ",".join([str(i) for i in interace])
    #     df['interface_indexes'] = [interface_indexes] * len(df)
    #     # print(file.split(".")[-2])
    #     # print(len(df))
    #     # print(df.columns)
    #     create_fasta(df, file.split("/")[-1].split(".")[0])
    #     # df.to_csv(file, index=False)

    # for file, seq in proppt.items():
    #     if 'HD2' in file:
    #         file_name = "/cs/labs/dina/tanyahochner/clip/datasets/prop-pd/" + file.split("HD2_")[-1].split("_")[0]+".csv"
    #     else:
    #         file_name = "/cs/labs/dina/tanyahochner/clip/datasets/prop-pd/" + file + ".csv"
    #     print(file)
    #     df = pd.read_csv(file_name)
    #     df = df.rename(columns={'doamin_sequence': 'domain_sequence'})
    #     df["domain_sequence"] = [seq] * len(df)
    #     df.to_csv(file_name, index=False)

