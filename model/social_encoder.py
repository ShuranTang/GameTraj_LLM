import torch.nn as nn
import torch


class SocialContextModule(nn.Module):
    def __init__(self, hidden_dim=64, num_heads=4):
        super().__init__()
        self.traj_encoder = nn.LSTM(input_size=2, hidden_size=hidden_dim // 2, bidirectional=True)
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads)

    def forward(self, neighbor_preds):
        # neighbor_preds: [Batch, Num_neighbors, Pred_len, 2]
        batch_size, n_neighbors, pred_len, _ = neighbor_preds.shape
        x = neighbor_preds.view(-1, pred_len, 2)

        # encoder every trajectory
        traj_emb, _ = self.traj_encoder(x)  # [B*N, T, D]
        traj_emb = traj_emb.mean(dim=1)  # [B*N, D]
        traj_emb = traj_emb.view(batch_size, n_neighbors, -1)

        # social attention
        social_ctx, _ = self.attention(
            traj_emb, traj_emb, traj_emb
        )
        return social_ctx.mean(dim=1)  # [B, D]


class EgoPredictionHead(nn.Module):
    def __init__(self, input_dim=66, pred_len=12):
        super().__init__()
        self.pred_len = pred_len
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, pred_len * 2))

    def forward(self, ego_obs, social_ctx):
        # ego_obs: [B, 2]
        # social_ctx: [B, D]
        x = torch.cat([ego_obs, social_ctx], dim=-1)
        return self.mlp(x).view(-1, self.pred_len, 2)  # [B, T, 2]