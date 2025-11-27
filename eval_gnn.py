# eval_gnn.py
import argparse
import os
import numpy as np
import torch
from torch_geometric.loader import DataLoader
from dataset import GraphParamDataset
from gnn_model import GNNParamPredictor
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
import csv
from datetime import datetime

def angular_diff(a, b):
    diff = (a - b + np.pi) % (2 * np.pi) - np.pi
    return np.abs(diff)

def evaluate(args):
    # load label stats (if any)
    obj = torch.load(args.data_path)
    label_mean = obj.get('label_mean', None)
    label_std = obj.get('label_std', None)

    dataset = GraphParamDataset(root='data', data_file=args.data_path)
    p = dataset.get_p()
    loader = DataLoader(dataset, batch_size=args.batch_size)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    in_ch = dataset[0].x.shape[1]
    out_dim = 2 * p
    model = GNNParamPredictor(in_channels=in_ch, hidden=args.hidden, out_dim=out_dim,
                              conv_type=args.conv, pool=args.pool, dropout=args.dropout, use_bn=not args.no_bn).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    ytrue_all = []
    ypred_all = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch).cpu().numpy()
            true_scaled = batch.y.view(batch.num_graphs, -1).cpu().numpy()
            ypred_all.append(pred)
            ytrue_all.append(true_scaled)
    ypred_all = np.vstack(ypred_all)
    ytrue_all = np.vstack(ytrue_all)

    if label_mean is not None and label_std is not None:
        mean = label_mean.reshape(1, -1)
        std = label_std.reshape(1, -1)
        ypred = ypred_all * std + mean
        ytrue = ytrue_all * std + mean
    else:
        ypred = ypred_all
        ytrue = ytrue_all

    overall_mse = float(np.mean((ypred - ytrue) ** 2))
    overall_mae = float(np.mean(np.abs(ypred - ytrue)))
    dims = ytrue.shape[1]

    per_dim = []
    for d in range(dims):
        mse_d = float(np.mean((ypred[:, d] - ytrue[:, d]) ** 2))
        mae_d = float(np.mean(np.abs(ypred[:, d] - ytrue[:, d])))
        try:
            r2 = float(r2_score(ytrue[:, d], ypred[:, d]))
        except Exception:
            r2 = float('nan')
        ang_err = float(np.mean(angular_diff(ypred[:, d], ytrue[:, d])))
        per_dim.append({'dim': d, 'mse': mse_d, 'mae': mae_d, 'r2': r2, 'ang_err': ang_err})

    print(f"Overall MSE: {overall_mse:.6f}, MAE: {overall_mae:.6f}")
    for d in per_dim:
        print(f"Dim {d}: MSE={d['mse']:.6f}, MAE={d['mae']:.6f}, R2={d['r2']:.6f}, AngErr={d['ang_err']:.6f}")

    os.makedirs('eval_plots', exist_ok=True)
    for d in range(dims):
        plt.figure(figsize=(5,5))
        plt.scatter(ytrue[:, d], ypred[:, d], s=8)
        mn = min(ytrue[:, d].min(), ypred[:, d].min())
        mx = max(ytrue[:, d].max(), ypred[:, d].max())
        plt.plot([mn,mx],[mn,mx],'k--')
        plt.xlabel(f'True dim{d}')
        plt.ylabel(f'Pred dim{d}')
        plt.title(f'Parity dim{d}')
        plt.tight_layout()
        plt.savefig(f'eval_plots/parity_dim{d}.png')
        plt.close()

        plt.figure(figsize=(6,3))
        plt.hist(ytrue[:, d], bins=30, alpha=0.6, label='true')
        plt.hist(ypred[:, d], bins=30, alpha=0.6, label='pred')
        plt.legend()
        plt.title(f'Histogram dim{d}')
        plt.tight_layout()
        plt.savefig(f'eval_plots/hist_dim{d}.png')
        plt.close()

    if os.path.exists('checkpoints/train_losses.npy') and os.path.exists('checkpoints/val_losses.npy'):
        train_losses = np.load('checkpoints/train_losses.npy')
        val_losses = np.load('checkpoints/val_losses.npy')
        plt.figure(figsize=(6,4))
        plt.plot(train_losses, label='train')
        plt.plot(val_losses, label='val')
        plt.yscale('log')
        plt.xlabel('Epoch')
        plt.ylabel('Loss (MSE)')
        plt.legend()
        plt.tight_layout()
        plt.savefig('eval_plots/loss_curve.png')
        plt.close()
        print('Saved eval_plots/loss_curve.png')

    os.makedirs('results', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_path = os.path.join('results', f'exp_{timestamp}_metrics.csv')
    with open(csv_path, 'w', newline='') as csvfile:
        fieldnames = ['timestamp', 'data_path', 'checkpoint', 'overall_mse', 'overall_mae', 'dim', 'mse', 'mae', 'r2', 'ang_err']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for d in per_dim:
            writer.writerow({'timestamp': timestamp,
                             'data_path': args.data_path,
                             'checkpoint': args.checkpoint,
                             'overall_mse': overall_mse,
                             'overall_mae': overall_mae,
                             'dim': d['dim'],
                             'mse': d['mse'],
                             'mae': d['mae'],
                             'r2': d['r2'],
                             'ang_err': d['ang_err']})
    print(f"Saved metrics to {csv_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='checkpoints/gnn_last.pt')
    parser.add_argument('--data_path', type=str, default='data/graphs.pt')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--conv', type=str, default='gcn')
    parser.add_argument('--pool', type=str, default='mean')
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--no_bn', action='store_true')
    args = parser.parse_args()
    evaluate(args)
