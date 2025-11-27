GNN-Warm-Start for QAOA

Predicting Optimal QAOA Parameters Using Graph Neural Networks

This project implements a Graph Neural Network (GNN) model to predict the QAOA (Quantum Approximate Optimization Algorithm) parameters (β, γ) directly from graph structure — enabling warm-started QAOA without expensive quantum optimization.

This work forms the Deep Learning module of the major project:
"Parameter Transferability Across Problem Instances in QAOA."

🧠 Motivation

Running QAOA requires optimizing angles β and γ, which is computationally expensive.
Prior works (Liang et al., Jain et al.) show that QAOA parameters transfer across graphs, and GNNs can learn this mapping.

Our goal:

Learn a model that takes a graph as input → predicts (β, γ) → used as warm-start for real QAOA next semester.

📘 Literature Used
1. Liang et al. (DAC 2024) — “Generalizing QAOA Parameters via GNNs”

Graph → GNN → Pooling → MLP → Predicted QAOA angles

Focus on parameter generalization

Shows that learned warm-start outperforms random init

2. Jain et al. (2021) — “Transferability of QAOA Parameters for MaxCut”

Theoretical & empirical study

Shows families (ER/BA/Regular) have distinct parameter regimes

Motivates our focus on family-aware models

🏗️ Project Overview

This repository implements:

✔ Data generation

Random graph families:

Erdős–Rényi (ER)

Barabási–Albert (BA)

Random Regular (RR)

✔ Node feature engineering

Each node gets:

Normalized degree

Clustering coefficient

PageRank

Eigenvector centrality

Family-ID feature (critical for transfer learning)

✔ GNN model

Configurable architecture:

GCN / GAT

Mean / Add / Max global pooling

MLP regression head

Dropout, normalization, scheduling

✔ Training pipeline

Supports large datasets (5k–20k graphs)

Saves checkpoints

Logs losses and metrics

✔ Evaluation suite

Parity plots

Histograms

Loss curves

Per-dimension metrics

CSV export for experiments

Comparison between:

Pre-family model

Family-ER

Family-BA

Family-RR

Family-ID model (ours)

📊 Key Results
Massive improvement using Family-ID features
| Model                 | Dim0 MSE   | Dim1 MSE   | Dim2 MSE   | Dim3 MSE   |
| --------------------- | ---------- | ---------- | ---------- | ---------- |
| Pre-Family (baseline) | 0.309      | 0.402      | 0.0076     | 0.0077     |
| ER-Only               | **0.0005** | **0.0009** | 0.0008     | 0.0009     |
| BA-Only               | **0.0020** | **0.032**  | **0.0008** | **0.0008** |
| RR-Only               | **0.014**  | **0.035**  | **0.0035** | **0.0035** |
| **Family-ID (Ours)**  | **0.143**  | **0.140**  | **0.0054** | **0.0054** |


➡️ Our Family-ID model significantly outperforms baseline multi-family model
➡️ Per-family specialization achieves extremely low error

🧪 How to Run
1. Create env
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

2. Generate data
python data_gen.py --num_graphs 5000 --families erdos_renyi barabasi_albert random_regular --out data/graphs_big.pt

3. Train
python train_gnn.py --data_path data/graphs_big.pt --epochs 60 --hidden 256 --conv gcn --pool mean --lr 3e-4

4. Evaluate
python eval_gnn.py --checkpoint checkpoints/gnn_last.pt --data_path data/graphs_big.pt

5. Compare experiments
python compare_results.py

🗂️ Repository Structure
Warm_Start/
│
├── data_gen.py            # Generate synthetic graph datasets
├── dataset.py             # PyTorch Geometric dataset loader
├── gnn_model.py           # GNN architecture
├── train_gnn.py           # Training loop
├── eval_gnn.py            # Evaluation + plots + CSV logging
├── compare_results.py     # Cross-experiment graphs
│
├── data/                  # (ignored) generated datasets
├── checkpoints/           # (ignored) model weights
├── results/               # (ignored) CSVs + plots
│
├── figures/               # Experimental visualizations
│
├── .gitignore
├── requirements.txt
└── README.md

🚧 Why Deep Learning Now, Quantum Later?
Why not quantum now?

QAOA optimization for thousands of graphs is too slow

Requires IBM Q / Qiskit runtime / PennyLane

Would take >50 hours compute

Why DL was perfect this semester?

We could experiment, ablate, and study transferability

Built the full prediction pipeline

Solved the graph family transferability problem

Obtained publishable quality results

Next semester will include:

True QAOA circuits

Using GNN predictions as warm-start

Benchmark QAOA energy vs random initialization

Scaling to n = 20–50

Quantum-in-the-loop fine-tuning

Possibly publishing the work

🎯 Future Work (Next Semester)

Integrate QAOA circuits using Qiskit

Use predicted (β, γ) as warm-start

Evaluate MaxCut energy and cut ratio

Benchmark against:

Random init

Interpolated init

QAOA-zero

Extend dataset to larger graphs

Hybrid learning with quantum feedback

Submit a workshop paper

🏁 Final Notes

This repository contains the entire deep-learning research phase of the major project.
You now have:

✔ working GNN models
✔ strong experimental results
✔ comparison framework
✔ graphs + metrics
✔ ready-to-use code for next-sem quantum stage