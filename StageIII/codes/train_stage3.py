import datetime
import random
import time
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os
import argparse
import warnings
from torch.utils.data import DataLoader
from sklearn.metrics import matthews_corrcoef, accuracy_score

from graph_constructor import GraphDatasetV2MulPro, TaskDataset, collate_fn_v2_MulPro, get_random_train_task, get_random_test_task
from model import DTIPredictorV4_V2

torch.backends.cudnn.benchmark = True
warnings.filterwarnings('ignore')

path_marker = '/'


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def set_learning_rate(optimizer, lr):
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def get_optimizer(net, state=None):
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0, 0.999))
    if state is not None:
        optimizer.load_state_dict(state)
    return optimizer


def do_learning(net, optimizer, loss_fn, train_dataloader, device, iterations):
    net.train()
    true = []
    pred = []
    data_iter = iter(train_dataloader)
    for iteration in range(iterations):
        try:
            bg, bg3, bg2, bg4, Ys, keys = next(data_iter)
        except StopIteration:
            data_iter = iter(train_dataloader)
            bg, bg3, bg2, bg4, Ys, keys = next(data_iter)
        bg, bg3, bg2, bg4, Ys = bg.to(device), bg3.to(device), bg2.to(device), bg4.to(device), Ys.to(device)
        outputs = net(bg, bg3, bg2, bg4)
        opt = torch.softmax(outputs, dim=1)
        true.append(Ys.data.cpu())
        pred.append(opt.data.cpu())
        loss = loss_fn(outputs, Ys)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def do_evaluation(net, loss_fn, test_dataloader, device):
    true = []
    pred = []
    key = []
    net.eval()
    with torch.no_grad():
        for i_batch, batch in enumerate(test_dataloader):
            bg, bg3, bg2, bg4, Ys, keys = batch
            bg, bg3, bg2, bg4, Ys = bg.to(device), bg3.to(device), bg2.to(device), bg4.to(device), Ys.to(device)
            outputs = net(bg, bg3, bg2, bg4)
            opt = torch.softmax(outputs, dim=1)
            loss = loss_fn(outputs, Ys)
            true.append(Ys.data.cpu())
            pred.append(opt.data.cpu())
            key.append(keys)
        return true, pred, key, loss


if __name__ == '__main__':
    argparser = argparse.ArgumentParser(description='Stage III: NRIGN + Reptile Meta-Learning for Function Discrimination')
    argparser.add_argument('--gpuid', type=str, default='0', help="GPU id for training model")
    argparser.add_argument('--l2', type=float, default=1e-6, help="L2 regularization")
    argparser.add_argument('--node_feat_size', type=int, default=40)
    argparser.add_argument('--edge_feat_size_2d', type=int, default=12)
    argparser.add_argument('--edge_feat_size_3d', type=int, default=21)
    argparser.add_argument('--graph_feat_size', type=int, default=128)
    argparser.add_argument('--num_layers', type=int, default=2, help='the number of intra-molecular layers')
    argparser.add_argument('--outdim_g3', type=int, default=128, help='the output dim of inter-molecular layers')
    argparser.add_argument('--d_FC_layer', type=int, default=128, help='the hidden layer size of task networks')
    argparser.add_argument('--n_FC_layer', type=int, default=2, help='the number of hidden layers of task networks')
    argparser.add_argument('--dropout', type=float, default=0.15, help='dropout ratio')
    argparser.add_argument('--n_tasks', type=int, default=2)
    argparser.add_argument('--num_workers', type=int, default=0, help='number of workers for loading data in Dataloader')
    argparser.add_argument('--dis_threshold', type=int, default=6)
    argparser.add_argument('--train_result', type=str, default='./train_result')

    argparser.add_argument('--shots', default=5, type=int, help='shots per class (K-shot)')
    argparser.add_argument('--train_shots', default=10, type=int, help='train shots')
    argparser.add_argument('--meta_iterations', default=10000, type=int, help='number of meta iterations')
    argparser.add_argument('--iterations', default=10, type=int, help='number of base iterations')
    argparser.add_argument('--test_iterations', default=50, type=int, help='number of base iterations')
    argparser.add_argument('--batch', default=10, type=int, help='minibatch size in base task')
    argparser.add_argument('--meta_lr', default=1.0, type=float, help='meta learning rate')
    argparser.add_argument('--lr', default=1e-3, type=float, help='base learning rate')
    argparser.add_argument('--seed', default=1, type=int, help='random seed')
    argparser.add_argument('--n_test_tasks', default=3, type=int, help='number of test tasks')

    argparser.add_argument('--validate_every', default=100, type=int, help='Meta-evaluation every ... base-tasks')
    argparser.add_argument('--check_dir', default='checkpoint', help='Path to save checkpoints')
    argparser.add_argument('--result_file', default='result1.csv', help='Evaluation result filename')

    argparser.add_argument('--label_csv', type=str, required=True, help='Path to label CSV file')
    argparser.add_argument('--graph_dir', type=str, required=True, help='Path to precomputed graph directory (complex)')
    argparser.add_argument('--graph_ls_path', type=str, required=True, help='Cache path for batched graph objects')
    argparser.add_argument('--graph_dic_path', type=str, required=True, help='Cache path for individual graph objects')

    argparser.add_argument('--times', default=10, type=int, help='Number of evaluation trials per NR')
    argparser.add_argument('--eval_after', default=10000, type=int, help='Start evaluation after N meta iterations')
    argparser.add_argument('--num_process', default=12, type=int, help='Number of processes for graph construction')

    args = argparser.parse_args()

    gpuid, num_workers, l2 = args.gpuid, args.num_workers, args.l2
    node_feat_size, edge_feat_size_2d, edge_feat_size_3d = args.node_feat_size, args.edge_feat_size_2d, args.edge_feat_size_3d
    graph_feat_size, num_layers = args.graph_feat_size, args.num_layers
    outdim_g3, d_FC_layer, n_FC_layer, dropout, n_tasks = args.outdim_g3, args.d_FC_layer, args.n_FC_layer, args.dropout, args.n_tasks
    dis_threshold, train_result = args.dis_threshold, args.train_result

    all_data = pd.read_csv(args.label_csv)

    allgraph_keys = os.listdir(args.graph_dir)
    allgraph_labels = []
    allgraph_data_dirs = []
    for key in allgraph_keys:
        allgraph_labels.append(all_data[all_data['ligand'] == key]['label'].values[0])
        allgraph_data_dirs.append(args.graph_dir + path_marker + key)

    train_tasks_nr = ['ERa', 'FXR', 'GR', 'LXRb', 'PPARa', 'PPARg', 'PR', 'RARa', 'RXRa', 'AR']
    test_tasks_nr = ['MR', 'ERb', 'SF1', 'PPARb', 'LXRa', 'PXR', 'RORg', 'RARb', 'VDR']

    allgraphdata = GraphDatasetV2MulPro(keys=allgraph_keys, labels=allgraph_labels, data_dirs=allgraph_data_dirs,
                                        graph_ls_path=args.graph_ls_path,
                                        graph_dic_path=args.graph_dic_path,
                                        num_process=args.num_process, path_marker=path_marker, dis_threshold=dis_threshold)

    train_tasks, test_tasks, train_nrs, test_nrs = allgraphdata.split_train_test(train_tasks_nr, test_tasks_nr)
    print(f'Train NR: {str(train_nrs)}')
    print(f'Test NR: {str(test_nrs)}')

    meta_net = DTIPredictorV4_V2(node_feat_size=node_feat_size, edge_feat_size=edge_feat_size_3d, num_layers=num_layers,
                                  graph_feat_size=graph_feat_size, outdim_g3=outdim_g3,
                                  d_FC_layer=d_FC_layer, n_FC_layer=n_FC_layer, dropout=dropout, n_tasks=n_tasks)
    print('number of parameters : ', sum(p.numel() for p in meta_net.parameters() if p.requires_grad))

    times = args.times
    print(f'train_shot:{args.train_shots} train_iterations:{args.iterations} batch:{args.batch}')
    print(f'meta_iterations:{args.meta_iterations} test_iterations:{args.test_iterations}')
    print(f'lr:{args.lr} meta_lr:{args.meta_lr} times: {times}')

    device = torch.device("cuda:%s" % gpuid if torch.cuda.is_available() else "cpu")
    meta_net.to(device)

    meta_optimizer = torch.optim.SGD(meta_net.parameters(), lr=args.meta_lr)
    state = None
    info = {}

    loss_fn = nn.CrossEntropyLoss().to(device)

    setup_seed(args.seed)

    results_df = pd.DataFrame()
    for meta_iteration in range(args.meta_iterations):

        meta_lr = args.meta_lr * (1. - meta_iteration / float(args.meta_iterations))
        set_learning_rate(meta_optimizer, meta_lr)

        train_task = get_random_train_task(train_tasks, train_K=args.train_shots, seed=args.seed + meta_iteration)
        train_data = TaskDataset(dataset=train_task)
        train_dataloader = DataLoader(train_data, batch_size=args.batch, shuffle=True, num_workers=num_workers,
                                      collate_fn=collate_fn_v2_MulPro)

        net = meta_net.clone()
        optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)

        do_learning(net, optimizer, loss_fn, train_dataloader, device, args.iterations)

        state = optimizer.state_dict()

        meta_net.point_grad_to(net)
        meta_optimizer.step()

        if meta_iteration > args.eval_after and meta_iteration % args.validate_every == 0:
            print('\n\nMeta-iteration', meta_iteration)
            print('Meta LR', meta_lr)

            accs = []
            mccs = []
            row_data = {'Models': f'model_{meta_iteration}'}

            for nr in test_nrs:
                trial_accs = []
                trial_mccs = []
                trial_losses = []

                for trial in range(times):
                    net2 = net.clone()
                    optimizer2 = get_optimizer(net2, state)
                    trial_seed = trial

                    support_task, query_task, num_ag, num_ant = get_random_test_task(test_tasks, nr, support_K=args.shots, seed=trial_seed)

                    supportset = TaskDataset(dataset=support_task)
                    support_dataloader = DataLoader(supportset, batch_size=args.batch, shuffle=True, num_workers=num_workers,
                                                    collate_fn=collate_fn_v2_MulPro)

                    queryset = TaskDataset(dataset=query_task)
                    query_dataloader = DataLoader(queryset, batch_size=args.batch, shuffle=False, num_workers=num_workers,
                                                  collate_fn=collate_fn_v2_MulPro)

                    do_learning(net2, optimizer2, loss_fn, support_dataloader, device, args.test_iterations)
                    true, pred, _, loss = do_evaluation(net2, loss_fn, query_dataloader, device)

                    true = torch.cat(true, dim=0)
                    pred = torch.max(torch.cat(pred, dim=0), dim=1)[1]
                    acc = accuracy_score(true, pred)
                    mcc = matthews_corrcoef(true, pred)

                    trial_accs.append(acc)
                    trial_mccs.append(mcc)
                    trial_losses.append(loss.cpu().item())

                acc_mean, acc_std = np.mean(trial_accs), np.std(trial_accs)
                mcc_mean, mcc_std = np.mean(trial_mccs), np.std(trial_mccs)
                loss_mean = np.mean(trial_losses)

                row_data[f'{nr}_acc'] = f"{acc_mean:.4f} ± {acc_std:.4f}"
                row_data[f'{nr}_mcc'] = f"{mcc_mean:.4f} ± {mcc_std:.4f}"

                print(f'\n>>> NR:{nr} {times} trials <<<')
                print(f"Accuracy: {acc_mean:.4f} ± {acc_std:.4f}")
                print(f"MCC:      {mcc_mean:.4f} ± {mcc_std:.4f}")
                print(f"Loss:     {loss_mean:.4f}\n")

                accs.append(acc_mean)
                mccs.append(mcc_mean)

            ave_accs, ave_mccs = np.mean(accs), np.mean(mccs)
            row_data['ave_accs'] = f"{ave_accs:.4f}"
            row_data['ave_mccs'] = f"{ave_mccs:.4f}"

            results_df = results_df.append(row_data, ignore_index=True)
            os.makedirs(train_result, exist_ok=True)
            results_df.to_csv(f'{train_result}/{args.result_file}', index=False, encoding='utf-8-sig')

            os.makedirs(args.check_dir, exist_ok=True)
            checkpoint = {
                'meta_net': meta_net.state_dict(),
                'meta_optimizer': meta_optimizer.state_dict(),
                'optimizer': state,
                'meta_iteration': meta_iteration,
                'info': info}
            checkpoint_path = os.path.join(args.check_dir, 'check-{}.pth'.format(meta_iteration))
            torch.save(checkpoint, checkpoint_path)
            print('Saved checkpoint to', checkpoint_path)
