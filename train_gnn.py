# train_gnn.py
import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from dataset import GraphParamDataset
from gnn_model import GNNParamPredictor
from sklearn.model_selection import train_test_split

def train(args):
    dataset = GraphParamDataset(root='data', data_file=args.data_path)
    p = dataset.get_p()
    idx = list(range(len(dataset)))
    train_idx, val_idx = train_test_split(idx, test_size=args.val_split, random_state=42)
    train_set = dataset[train_idx]
    val_set = dataset[val_idx]
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    in_ch = train_set[0].x.shape[1]
    out_dim = 2 * p
    model = GNNParamPredictor(in_channels=in_ch, hidden=args.hidden, out_dim=out_dim,
                              conv_type=args.conv, pool=args.pool, dropout=args.dropout, use_bn=not args.no_bn).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    os.makedirs('checkpoints', exist_ok=True)
    train_losses = []
    val_losses = []

    # weight vector for per-dim loss
    if args.weight_dims:
        weight_vec = torch.tensor(args.weight_dims, dtype=torch.float32, device=device).view(1, -1)
    else:
        weight_vec = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_examples = 0
        for batch in train_loader:
            batch = batch.to(device)
            pred = model(batch)
            target = batch.y.view(batch.num_graphs, -1).to(pred.device)
            if weight_vec is not None:
                loss = ((pred - target) ** 2 * weight_vec).mean()
            else:
                loss = F.mse_loss(pred, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch.num_graphs
            total_examples += batch.num_graphs
        avg_loss = total_loss / max(1, total_examples)
        train_losses.append(avg_loss)

        # validation
        model.eval()
        val_loss_sum = 0.0
        val_examples = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                pred = model(batch)
                target = batch.y.view(batch.num_graphs, -1).to(pred.device)
                if weight_vec is not None:
                    l = ((pred - target) ** 2 * weight_vec).sum().item()
                else:
                    l = F.mse_loss(pred, target, reduction='sum').item()
                val_loss_sum += l
                val_examples += batch.num_graphs
        val_loss = val_loss_sum / max(1, val_examples)
        val_losses.append(val_loss)

        scheduler.step(val_loss)
        print(f"Epoch {epoch:03d} TrainLoss={avg_loss:.6f} ValLoss={val_loss:.6f}")

        torch.save({'epoch': epoch, 'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict()},
                   os.path.join('checkpoints', 'gnn_last.pt'))

    np.save('checkpoints/train_losses.npy', np.array(train_losses))
    np.save('checkpoints/val_losses.npy', np.array(val_losses))
    print('Training finished')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default='data/graphs.pt')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--conv', type=str, default='gcn', choices=['gcn', 'gat', 'graphconv'])
    parser.add_argument('--pool', type=str, default='mean', choices=['mean', 'add', 'max'])
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--val_split', type=float, default=0.2)
    parser.add_argument('--wd', type=float, default=0.0)
    parser.add_argument('--no_bn', action='store_true')
    parser.add_argument('--weight_dims', nargs='+', type=float, help='per-dimension loss weights, e.g. --weight_dims 2 2 1 1')
    args = parser.parse_args()
    if args.weight_dims is None:
        args.weight_dims = None
    train(args)
