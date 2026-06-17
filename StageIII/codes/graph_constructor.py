import random
from rdkit.Chem import rdmolfiles, rdmolops
from rdkit import Chem
import dgl
from scipy.spatial import distance_matrix
import numpy as np
import torch
from dgllife.utils import BaseAtomFeaturizer, BaseBondFeaturizer, atom_type_one_hot, atom_degree_one_hot, \
    atom_total_num_H_one_hot, atom_is_aromatic, ConcatFeaturizer, bond_type_one_hot, atom_hybridization_one_hot, \
    one_hot_encoding, atom_formal_charge, atom_num_radical_electrons, bond_is_conjugated, \
    bond_is_in_ring, bond_stereo_one_hot
import pickle
import os
from functools import partial
import warnings
import multiprocessing
from itertools import repeat

warnings.filterwarnings('ignore')


def chirality(atom):
    try:
        return one_hot_encoding(atom.GetProp('_CIPCode'), ['R', 'S']) + \
               [atom.HasProp('_ChiralityPossible')]
    except:
        return [False, False] + [atom.HasProp('_ChiralityPossible')]


class MyAtomFeaturizer(BaseAtomFeaturizer):
    def __init__(self, atom_data_filed='h'):
        super(MyAtomFeaturizer, self).__init__(
            featurizer_funcs={atom_data_filed: ConcatFeaturizer([partial(atom_type_one_hot,
                                                                         allowable_set=['C', 'N', 'O', 'S', 'F', 'P',
                                                                                        'Cl', 'Br', 'I', 'B', 'Si',
                                                                                        'Fe', 'Zn', 'Cu', 'Mn', 'Mo'],
                                                                         encode_unknown=True),
                                                                 partial(atom_degree_one_hot,
                                                                         allowable_set=list(range(6))),
                                                                 atom_formal_charge, atom_num_radical_electrons,
                                                                 partial(atom_hybridization_one_hot,
                                                                         encode_unknown=True),
                                                                 atom_is_aromatic,
                                                                 atom_total_num_H_one_hot, chirality])})


class MyBondFeaturizer(BaseBondFeaturizer):
    def __init__(self, bond_data_filed='e'):
        super(MyBondFeaturizer, self).__init__(
            featurizer_funcs={bond_data_filed: ConcatFeaturizer([bond_type_one_hot, bond_is_conjugated, bond_is_in_ring,
                                                                 partial(bond_stereo_one_hot, allowable_set=[
                                                                     Chem.rdchem.BondStereo.STEREONONE,
                                                                     Chem.rdchem.BondStereo.STEREOANY,
                                                                     Chem.rdchem.BondStereo.STEREOZ,
                                                                     Chem.rdchem.BondStereo.STEREOE],
                                                                         encode_unknown=True)])})


def D3_info(a, b, c):
    ab = b - a
    ac = c - a
    cosine_angle = np.dot(ab, ac) / (np.linalg.norm(ab) * np.linalg.norm(ac))
    cosine_angle = cosine_angle if cosine_angle >= -1.0 else -1.0
    angle = np.arccos(cosine_angle)
    ab_ = np.sqrt(np.sum(ab ** 2))
    ac_ = np.sqrt(np.sum(ac ** 2))
    area = 0.5 * ab_ * ac_ * np.sin(angle)
    return np.degrees(angle), area, ac_


def D3_info_cal(nodes_ls, g):
    if len(nodes_ls) > 2:
        Angles = []
        Areas = []
        Distances = []
        for node_id in nodes_ls[2:]:
            angle, area, distance = D3_info(g.ndata['pos'][nodes_ls[0]].numpy(), g.ndata['pos'][nodes_ls[1]].numpy(),
                                            g.ndata['pos'][node_id].numpy())
            Angles.append(angle)
            Areas.append(area)
            Distances.append(distance)
        return [np.max(Angles) * 0.01, np.sum(Angles) * 0.01, np.mean(Angles) * 0.01, np.max(Areas), np.sum(Areas),
                np.mean(Areas),
                np.max(Distances) * 0.1, np.sum(Distances) * 0.1, np.mean(Distances) * 0.1]
    else:
        return [0, 0, 0, 0, 0, 0, 0, 0, 0]


AtomFeaturizer = MyAtomFeaturizer()
BondFeaturizer = MyBondFeaturizer()


def graphs_from_mol_mul(dir, key, label, graph_dic_path, dis_threshold=8.0, path_marker='\\'):
    add_self_loop = False
    try:
        with open(dir, 'rb') as f:
            mol1, mol2, mol3, mol4 = pickle.load(f)
        dis_threshold = dis_threshold

        # construct graph1 (active complex)
        g = dgl.DGLGraph()
        num_atoms_m1 = mol1.GetNumAtoms()
        num_atoms_m2 = mol2.GetNumAtoms()
        num_atoms = num_atoms_m1 + num_atoms_m2
        g.add_nodes(num_atoms)

        if add_self_loop:
            nodes = g.nodes()
            g.add_edges(nodes, nodes)

        num_bonds1 = mol1.GetNumBonds()
        src1 = []
        dst1 = []
        for i in range(num_bonds1):
            bond1 = mol1.GetBondWithIdx(i)
            u = bond1.GetBeginAtomIdx()
            v = bond1.GetEndAtomIdx()
            src1.append(u)
            dst1.append(v)
        src_ls1 = np.concatenate([src1, dst1])
        dst_ls1 = np.concatenate([dst1, src1])
        g.add_edges(src_ls1, dst_ls1)

        num_bonds2 = mol2.GetNumBonds()
        src2 = []
        dst2 = []
        for i in range(num_bonds2):
            bond2 = mol2.GetBondWithIdx(i)
            u = bond2.GetBeginAtomIdx()
            v = bond2.GetEndAtomIdx()
            src2.append(u + num_atoms_m1)
            dst2.append(v + num_atoms_m1)
        src_ls2 = np.concatenate([src2, dst2])
        dst_ls2 = np.concatenate([dst2, src2])
        g.add_edges(src_ls2, dst_ls2)

        g3 = dgl.DGLGraph()
        g3.add_nodes(num_atoms)
        dis_matrix = distance_matrix(mol1.GetConformers()[0].GetPositions(), mol2.GetConformers()[0].GetPositions())
        node_idx = np.where(dis_matrix < dis_threshold)
        src_ls3 = np.concatenate([node_idx[0], node_idx[1] + num_atoms_m1])
        dst_ls3 = np.concatenate([node_idx[1] + num_atoms_m1, node_idx[0]])
        g3.add_edges(src_ls3, dst_ls3)

        g.ndata['h'] = torch.zeros(num_atoms, AtomFeaturizer.feat_size('h'))
        g.ndata['h'][:num_atoms_m1] = AtomFeaturizer(mol1)['h']
        g.ndata['h'][-num_atoms_m2:] = AtomFeaturizer(mol2)['h']

        dis_matrix_L = distance_matrix(mol1.GetConformers()[0].GetPositions(), mol1.GetConformers()[0].GetPositions())
        m1_d = torch.tensor(dis_matrix_L[src_ls1, dst_ls1], dtype=torch.float).view(-1, 1)

        dis_matrix_P = distance_matrix(mol2.GetConformers()[0].GetPositions(), mol2.GetConformers()[0].GetPositions())
        m2_d = torch.tensor(dis_matrix_P[src_ls2 - num_atoms, dst_ls2 - num_atoms_m1], dtype=torch.float).view(-1, 1)

        inter_dis = np.concatenate([dis_matrix[node_idx[0], node_idx[1]], dis_matrix[node_idx[0], node_idx[1]]])
        g3_d = torch.tensor(inter_dis, dtype=torch.float).view(-1, 1)

        g.edata['e'] = torch.zeros(g.number_of_edges(), BondFeaturizer.feat_size('e'))
        efeats1 = BondFeaturizer(mol1)['e']
        g.edata['e'][g.edge_ids(src_ls1, dst_ls1)] = torch.cat([efeats1[::2], efeats1[::2]])

        efeats2 = BondFeaturizer(mol2)['e']
        g.edata['e'][g.edge_ids(src_ls2, dst_ls2)] = torch.cat([efeats2[::2], efeats2[::2]])

        g1_d = torch.cat([m1_d, m2_d])
        g.edata['e'] = torch.cat([g.edata['e'], g1_d * 0.1], dim=-1)
        g3.edata['e'] = g3_d * 0.1

        g.ndata['pos'] = torch.zeros([g.number_of_nodes(), 3])
        g.ndata['pos'][:num_atoms_m1] = torch.tensor(mol1.GetConformers()[0].GetPositions(), dtype=torch.float)
        g.ndata['pos'][-num_atoms_m2:] = torch.tensor(mol2.GetConformers()[0].GetPositions(), dtype=torch.float)
        src_nodes, dst_nodes = g.find_edges(range(g.number_of_edges()))
        src_nodes, dst_nodes = src_nodes.tolist(), dst_nodes.tolist()
        neighbors_ls = []
        for i, src_node in enumerate(src_nodes):
            tmp = [src_node, dst_nodes[i]]
            neighbors = g.predecessors(src_node).tolist()
            neighbors.remove(dst_nodes[i])
            tmp.extend(neighbors)
            neighbors_ls.append(tmp)
        D3_info_ls = list(map(partial(D3_info_cal, g=g), neighbors_ls))
        D3_info_th = torch.tensor(D3_info_ls, dtype=torch.float)
        g.edata['e'] = torch.cat([g.edata['e'], D3_info_th], dim=-1)
        g.ndata.pop('pos')

        # construct graph2 (inactive complex)
        g2 = dgl.DGLGraph()
        num_atoms_m1 = mol3.GetNumAtoms()
        num_atoms_m2 = mol4.GetNumAtoms()
        num_atoms = num_atoms_m1 + num_atoms_m2
        g2.add_nodes(num_atoms)

        if add_self_loop:
            nodes = g.nodes()
            g2.add_edges(nodes, nodes)

        num_bonds1 = mol3.GetNumBonds()
        src1 = []
        dst1 = []
        for i in range(num_bonds1):
            bond1 = mol3.GetBondWithIdx(i)
            u = bond1.GetBeginAtomIdx()
            v = bond1.GetEndAtomIdx()
            src1.append(u)
            dst1.append(v)
        src_ls1 = np.concatenate([src1, dst1])
        dst_ls1 = np.concatenate([dst1, src1])
        g2.add_edges(src_ls1, dst_ls1)

        num_bonds2 = mol4.GetNumBonds()
        src2 = []
        dst2 = []
        for i in range(num_bonds2):
            bond2 = mol4.GetBondWithIdx(i)
            u = bond2.GetBeginAtomIdx()
            v = bond2.GetEndAtomIdx()
            src2.append(u + num_atoms_m1)
            dst2.append(v + num_atoms_m1)
        src_ls2 = np.concatenate([src2, dst2])
        dst_ls2 = np.concatenate([dst2, src2])
        g2.add_edges(src_ls2, dst_ls2)

        g4 = dgl.DGLGraph()
        g4.add_nodes(num_atoms)
        dis_matrix = distance_matrix(mol3.GetConformers()[0].GetPositions(), mol4.GetConformers()[0].GetPositions())
        node_idx = np.where(dis_matrix < dis_threshold)
        src_ls3 = np.concatenate([node_idx[0], node_idx[1] + num_atoms_m1])
        dst_ls3 = np.concatenate([node_idx[1] + num_atoms_m1, node_idx[0]])
        g4.add_edges(src_ls3, dst_ls3)

        g2.ndata['h'] = torch.zeros(num_atoms, AtomFeaturizer.feat_size('h'))
        g2.ndata['h'][:num_atoms_m1] = AtomFeaturizer(mol3)['h']
        g2.ndata['h'][-num_atoms_m2:] = AtomFeaturizer(mol4)['h']

        dis_matrix_L = distance_matrix(mol3.GetConformers()[0].GetPositions(), mol4.GetConformers()[0].GetPositions())
        m1_d = torch.tensor(dis_matrix_L[src_ls1, dst_ls1], dtype=torch.float).view(-1, 1)

        dis_matrix_P = distance_matrix(mol4.GetConformers()[0].GetPositions(), mol4.GetConformers()[0].GetPositions())
        m2_d = torch.tensor(dis_matrix_P[src_ls2 - num_atoms, dst_ls2 - num_atoms_m1], dtype=torch.float).view(-1, 1)

        inter_dis = np.concatenate([dis_matrix[node_idx[0], node_idx[1]], dis_matrix[node_idx[0], node_idx[1]]])
        g3_d = torch.tensor(inter_dis, dtype=torch.float).view(-1, 1)

        g2.edata['e'] = torch.zeros(g2.number_of_edges(), BondFeaturizer.feat_size('e'))
        efeats1 = BondFeaturizer(mol3)['e']
        g2.edata['e'][g2.edge_ids(src_ls1, dst_ls1)] = torch.cat([efeats1[::2], efeats1[::2]])

        efeats2 = BondFeaturizer(mol4)['e']
        g2.edata['e'][g2.edge_ids(src_ls2, dst_ls2)] = torch.cat([efeats2[::2], efeats2[::2]])

        g1_d = torch.cat([m1_d, m2_d])
        g2.edata['e'] = torch.cat([g2.edata['e'], g1_d * 0.1], dim=-1)
        g4.edata['e'] = g3_d * 0.1

        g2.ndata['pos'] = torch.zeros([g2.number_of_nodes(), 3])
        g2.ndata['pos'][:num_atoms_m1] = torch.tensor(mol3.GetConformers()[0].GetPositions(), dtype=torch.float)
        g2.ndata['pos'][-num_atoms_m2:] = torch.tensor(mol4.GetConformers()[0].GetPositions(), dtype=torch.float)
        src_nodes, dst_nodes = g2.find_edges(range(g2.number_of_edges()))
        src_nodes, dst_nodes = src_nodes.tolist(), dst_nodes.tolist()
        neighbors_ls = []
        for i, src_node in enumerate(src_nodes):
            tmp = [src_node, dst_nodes[i]]
            neighbors = g2.predecessors(src_node).tolist()
            neighbors.remove(dst_nodes[i])
            tmp.extend(neighbors)
            neighbors_ls.append(tmp)
        D3_info_ls = list(map(partial(D3_info_cal, g=g2), neighbors_ls))
        D3_info_th = torch.tensor(D3_info_ls, dtype=torch.float)
        g2.edata['e'] = torch.cat([g2.edata['e'], D3_info_th], dim=-1)
        g2.ndata.pop('pos')

        if torch.any(torch.isnan(D3_info_th)):
            status = False
            print(key)
        else:
            status = True
    except:
        g = None
        g3 = None
        g2 = None
        g4 = None
        status = False
        print('fail')

    if status:
        with open(graph_dic_path + path_marker + key, 'wb') as f:
            pickle.dump({'g': g, 'g3': g3, 'g2': g2, 'g4': g4, 'key': key, 'label': label}, f)


def collate_fn_v2_MulPro(data_batch):
    graphs, graphs3, graphs2, graphs4, Ys, keys = map(list, zip(*data_batch))
    bg = dgl.batch(graphs)
    bg3 = dgl.batch(graphs3)
    bg2 = dgl.batch(graphs2)
    bg4 = dgl.batch(graphs4)
    Ys = torch.stack(Ys, dim=0)
    return bg, bg3, bg2, bg4, Ys, keys


class GraphDatasetV2MulPro(object):
    def __init__(self, keys, labels, data_dirs, graph_ls_path, graph_dic_path, num_process=6, dis_threshold=10.0,
                 add_3D=True, path_marker='\\'):
        self.origin_keys = keys
        self.origin_labels = labels
        self.origin_data_dirs = data_dirs
        self.graph_ls_path = graph_ls_path
        self.graph_dic_path = graph_dic_path
        self.num_process = num_process
        self.add_3D = add_3D
        self.dis_threshold = dis_threshold
        self.path_marker = path_marker
        self._pre_process()
        self.data_dict = self.get_data_dict()

    def _pre_process(self):
        if os.path.exists(self.graph_ls_path + self.path_marker + 'g.bin'):
            print('Loading previously saved dgl graphs and corresponding data...')
            with open(self.graph_ls_path + self.path_marker + 'g.bin', 'rb') as f:
                self.graphs = pickle.load(f)
            with open(self.graph_ls_path + self.path_marker + 'g3.bin', 'rb') as f:
                self.graphs3 = pickle.load(f)
            with open(self.graph_ls_path + self.path_marker + 'g2.bin', 'rb') as f:
                self.graphs2 = pickle.load(f)
            with open(self.graph_ls_path + self.path_marker + 'g4.bin', 'rb') as f:
                self.graphs4 = pickle.load(f)
            with open(self.graph_ls_path + self.path_marker + 'keys.bin', 'rb') as f:
                self.keys = pickle.load(f)
            with open(self.graph_ls_path + self.path_marker + 'labels.bin', 'rb') as f:
                self.labels = pickle.load(f)
        else:
            graph_dic_paths = repeat(self.graph_dic_path, len(self.origin_data_dirs))
            dis_thresholds = repeat(self.dis_threshold, len(self.origin_data_dirs))
            path_markers = repeat(self.path_marker, len(self.origin_data_dirs))

            print('Generate complex graph...')
            multiprocessing.set_start_method('spawn')
            pool = multiprocessing.Pool(self.num_process)
            pool.starmap(graphs_from_mol_mul,
                         zip(self.origin_data_dirs, self.origin_keys, self.origin_labels, graph_dic_paths,
                             dis_thresholds, path_markers))
            pool.close()
            pool.join()

            self.graphs = []
            self.graphs3 = []
            self.graphs2 = []
            self.graphs4 = []
            self.labels = []
            self.keys = os.listdir(self.graph_dic_path)
            for key in self.keys:
                with open(self.graph_dic_path + self.path_marker + key, 'rb') as f:
                    graph_dic = pickle.load(f)
                    self.graphs.append(graph_dic['g'])
                    self.graphs3.append(graph_dic['g3'])
                    self.graphs2.append(graph_dic['g2'])
                    self.graphs4.append(graph_dic['g4'])
                    self.labels.append(graph_dic['label'])

            with open(self.graph_ls_path + self.path_marker + 'g.bin', 'wb') as f:
                pickle.dump(self.graphs, f)
            with open(self.graph_ls_path + self.path_marker + 'g3.bin', 'wb') as f:
                pickle.dump(self.graphs3, f)
            with open(self.graph_ls_path + self.path_marker + 'g2.bin', 'wb') as f:
                pickle.dump(self.graphs2, f)
            with open(self.graph_ls_path + self.path_marker + 'g4.bin', 'wb') as f:
                pickle.dump(self.graphs4, f)
            with open(self.graph_ls_path + self.path_marker + 'keys.bin', 'wb') as f:
                pickle.dump(self.keys, f)
            with open(self.graph_ls_path + self.path_marker + 'labels.bin', 'wb') as f:
                pickle.dump(self.labels, f)

    def get_data_dict(self):
        data_dict = {}
        for key, graph, graph3, graph2, graph4, label in zip(self.keys, self.graphs, self.graphs3, self.graphs2, self.graphs4, self.labels):
            receptor_type = key.split('_')[0]
            action_type = key.split('_')[1]

            if receptor_type not in data_dict:
                data_dict[receptor_type] = {}

            if action_type.rstrip('0123456789') == 'agonist':
                if 'agonist' not in data_dict[receptor_type]:
                    data_dict[receptor_type]['agonist'] = []
                data_dict[receptor_type]['agonist'].append({
                    'graph': graph, 'graph3': graph3, 'graph2': graph2, 'graph4': graph4,
                    'label': label, 'key': key
                })
            if action_type.rstrip('0123456789') == 'antagonist':
                if 'antagonist' not in data_dict[receptor_type]:
                    data_dict[receptor_type]['antagonist'] = []
                data_dict[receptor_type]['antagonist'].append({
                    'graph': graph, 'graph3': graph3, 'graph2': graph2, 'graph4': graph4,
                    'label': label, 'key': key
                })

        keys_to_delete = ['CAR', 'ERRa', 'RORa', 'RARg', 'RXRb', 'RXRg', 'TRa', 'TRb']
        for key in keys_to_delete:
            if key in data_dict:
                del data_dict[key]
        return data_dict

    def __getitem__(self, idx):
        receptor_type = list(self.data_dict.keys())[idx]
        return self.data_dict[receptor_type]

    def __len__(self):
        return len(self.data_dict)

    def split_train_test_random(self, num_test_tasks=6, seed=0):
        random.seed(seed)
        tasks = list(self.data_dict.keys())
        random.shuffle(tasks)
        train_tasks = tasks[:-num_test_tasks]
        test_tasks = tasks[-num_test_tasks:]
        train_data = {i: self.data_dict[i] for i in train_tasks}
        test_data = {i: self.data_dict[i] for i in test_tasks}
        return train_data, test_data, train_tasks, test_tasks

    def split_train_test(self, train_tasks, test_tasks):
        train_data = {i: self.data_dict[i] for i in train_tasks}
        test_data = {i: self.data_dict[i] for i in test_tasks}
        return train_data, test_data, train_tasks, test_tasks


class GraphDatasetV2MulPro_Predict(GraphDatasetV2MulPro):
    def get_data_dict(self):
        data_dict = {'agonist': [], 'antagonist': []}
        for key, graph, graph3, graph2, graph4, label in zip(self.keys, self.graphs, self.graphs3, self.graphs2, self.graphs4, self.labels):
            action_type = key.split('_')[1]
            if action_type.rstrip('0123456789') == 'agonist':
                data_dict['agonist'].append({
                    'graph': graph, 'graph3': graph3, 'graph2': graph2, 'graph4': graph4,
                    'label': label, 'key': key
                })
            if action_type.rstrip('0123456789') == 'antagonist':
                data_dict['antagonist'].append({
                    'graph': graph, 'graph3': graph3, 'graph2': graph2, 'graph4': graph4,
                    'label': label, 'key': key
                })
        return data_dict


def get_random_train_task(tasks, train_K=5, seed=0):
    np.random.seed(seed)
    train_task = []
    random_nr = np.random.choice(list(tasks.keys()))
    ag_graphs = tasks[random_nr]['agonist']
    ant_graphs = tasks[random_nr]['antagonist']

    train_ag = np.random.choice(ag_graphs, train_K, replace=False)
    if len(ant_graphs) >= train_K:
        train_ant = np.random.choice(ant_graphs, train_K, replace=False)
    else:
        train_ant = np.random.choice(ant_graphs, train_K, replace=True)
    train_task.extend(train_ag)
    train_task.extend(train_ant)

    return train_task


def get_random_test_task(tasks, test_nr, support_K, seed=0):
    np.random.seed(seed)
    support_task = []
    query_task = []
    ag_graphs = tasks[test_nr]['agonist']
    ant_graphs = tasks[test_nr]['antagonist']

    support_ag = np.random.choice(ag_graphs, support_K, replace=False)
    support_ant = np.random.choice(ant_graphs, support_K, replace=False)
    support_task.extend(support_ag)
    support_task.extend(support_ant)

    rest_ag_g = []
    rest_ant_g = []
    for i in ag_graphs:
        if i not in support_task:
            rest_ag_g.append(i)
    num_ag = len(rest_ag_g)

    for i in ant_graphs:
        if i not in support_task:
            rest_ant_g.append(i)
    num_ant = len(rest_ant_g)

    query_task.extend(rest_ag_g)
    query_task.extend(rest_ant_g)

    return support_task, query_task, num_ag, num_ant


class TaskDataset(object):
    def __init__(self, dataset):
        self.dataset = dataset

    def __getitem__(self, idx):
        return self.dataset[idx]['graph'], self.dataset[idx]['graph3'], self.dataset[idx]['graph2'], self.dataset[idx]['graph4'], \
               torch.tensor(self.dataset[idx]['label'], dtype=torch.long), self.dataset[idx]['key']

    def __len__(self):
        return len(self.dataset)
