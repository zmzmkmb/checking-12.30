"""解耦依赖感知动态检索器：零样本双塔锚点 + 跨 App 运行时反馈 GRU 状态残差。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

DEP_FEAT_DIM = 18  # 跨 App 通用依赖交互特征维数（含 app_logged_in 与 needs_app_login）
RUNTIME_FEAT_DIM = 6  # [success, is_auth_err, is_param_err, is_empty, has_pagination, log1p_count]
ROLE_DIM = 4  # [Auth, Search_List, Get_Detail, Mutate]


class DecoupledDependencyRetriever(nn.Module):
    """S_t(a) = S_ZS(q, a) + Delta_S_GRU(h_<t, a) - seen_penalty * seen_mask(a)。

    核心特性：
    1. S_ZS(q, a) 完全冻结，保证第 0 步与 OOD 未见 App 零样本能力无损；
    2. GRU 仅消费 App 无关的通用语义、功能角色、沙盒运行时状态与实际返回字段语义池化向量；
    3. delta_net 末层全零初始化，且当 hist_len == 0 时通过 has_hist_gate 强制 Delta_S_GRU = 0。
    """

    def __init__(
        self,
        emb_dim: int = 1024,
        hidden_dim: int = 128,
        zs_scale: float = 20.0,
        seen_penalty: float = 5.0,
        dep_feat_dim: int = DEP_FEAT_DIM,
        backbone: str = "gru",
        disable_t0_gate: bool = False,
        disable_api_in: bool = False,
        trainable_api_proj: bool = False,
    ) -> None:
        super().__init__()
        if backbone not in ("gru", "mlp", "transformer"):
            raise ValueError(f"Unsupported backbone={backbone!r}; expected gru|mlp|transformer")
        self.emb_dim = int(emb_dim)
        self.hidden_dim = int(hidden_dim)
        self.zs_scale = float(zs_scale)
        self.seen_penalty = float(seen_penalty)
        self.dep_feat_dim = int(dep_feat_dim)
        self.backbone = str(backbone)
        self.disable_t0_gate = bool(disable_t0_gate)
        self.disable_api_in = bool(disable_api_in)
        self.trainable_api_proj = bool(trainable_api_proj)

        # 事件编码器组件（均作用于冻结的通用语义向量，不含域内偏置）
        self.ev_api_proj = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.ev_ret_proj = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
        )
        self.ev_meta_proj = nn.Sequential(
            nn.Linear(ROLE_DIM + RUNTIME_FEAT_DIM, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.event_fuse = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim // 2 + 32, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        if self.backbone == "gru":
            self.seq_encoder: nn.Module = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        elif self.backbone == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=4,
                dim_feedforward=hidden_dim * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
            )
            self.seq_encoder = nn.TransformerEncoder(layer, num_layers=1)
        else:
            self.seq_encoder = nn.Identity()

        if self.trainable_api_proj:
            # 仅在消融开关开启时注册，默认权重结构与 v4.1 保持字节级一致
            self.anchor_proj = nn.Linear(emb_dim, emb_dim, bias=False)
            nn.init.eye_(self.anchor_proj.weight)

        # 候选 API 投影（输入为冻结的 api_in_vec 与 api_anchor_vec 拼接）
        self.cand_proj = nn.Sequential(
            nn.Linear(emb_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.dep_feat_proj = nn.Sequential(
            nn.Linear(self.dep_feat_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        # 输入: [h_t, cand_h, h_t * cand_h, dep_feat_h]
        self.delta_net = nn.Sequential(
            nn.Linear(hidden_dim * 3 + 32, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.delta_net[-1].weight)
        nn.init.zeros_(self.delta_net[-1].bias)

    def encode_history(
        self,
        hist_api_vecs: torch.Tensor,
        hist_role_oh: torch.Tensor,
        hist_runtime: torch.Tensor,
        hist_ret_field_vecs: torch.Tensor,
        hist_lens: torch.Tensor,
    ) -> torch.Tensor:
        """编码动态执行历史 -> [B, hidden_dim]；hist_len == 0 时返回全零向量。"""
        bsz = hist_lens.size(0)
        if hist_api_vecs.size(1) == 0 or int(hist_lens.max().item()) == 0:
            return torch.zeros((bsz, self.hidden_dim), dtype=hist_api_vecs.dtype, device=hist_api_vecs.device)

        a_h = self.ev_api_proj(hist_api_vecs)
        r_h = self.ev_ret_proj(hist_ret_field_vecs)
        m_h = self.ev_meta_proj(torch.cat([hist_role_oh, hist_runtime], dim=-1))
        ev = self.event_fuse(torch.cat([a_h, r_h, m_h], dim=-1))
        has_hist = (hist_lens > 0).unsqueeze(-1)
        if self.backbone == "gru":
            out, _ = self.seq_encoder(ev)
            idx = (hist_lens.clamp(min=1) - 1).view(bsz, 1, 1).expand(bsz, 1, self.hidden_dim)
            h_last = out.gather(1, idx).squeeze(1)
        elif self.backbone == "transformer":
            seq_len = ev.size(1)
            pos = torch.arange(seq_len, device=ev.device).unsqueeze(0)
            pad_mask = pos >= hist_lens.unsqueeze(1)
            # 对全 padding 行避免 NaN
            safe_mask = pad_mask.clone()
            safe_mask[:, 0] = safe_mask[:, 0] & (hist_lens > 0)
            out = self.seq_encoder(ev, src_key_padding_mask=safe_mask)
            idx = (hist_lens.clamp(min=1) - 1).view(bsz, 1, 1).expand(bsz, 1, self.hidden_dim)
            h_last = out.gather(1, idx).squeeze(1)
        else:
            seq_len = ev.size(1)
            pos = torch.arange(seq_len, device=ev.device).unsqueeze(0)
            valid = (pos < hist_lens.unsqueeze(1)).unsqueeze(-1).to(ev.dtype)
            denom = valid.sum(dim=1).clamp(min=1.0)
            h_last = (ev * valid).sum(dim=1) / denom
        return torch.where(has_hist, h_last, torch.zeros_like(h_last))

    def score_candidates(
        self,
        h_t: torch.Tensor,
        hist_lens: torch.Tensor,
        zs_scores: torch.Tensor,
        cand_anchor_vecs: torch.Tensor,
        cand_in_vecs: torch.Tensor,
        dep_feats: torch.Tensor,
        seen_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """计算总分、纯锚点分、GRU 依赖残差增量。

        Args:
            h_t: [B, hidden_dim]
            hist_lens: [B]
            zs_scores: [B, C]（已缩放的零样本锚点分，Task-Dropout 时可传 0）
            cand_anchor_vecs: [B, C, emb_dim]
            cand_in_vecs: [B, C, emb_dim]
            dep_feats: [B, C, DEP_FEAT_DIM]
            seen_mask: [B, C]
        """
        eff_in_vecs = torch.zeros_like(cand_in_vecs) if self.disable_api_in else cand_in_vecs
        eff_anc_vecs = (
            F.normalize(self.anchor_proj(cand_anchor_vecs), p=2, dim=-1)
            if self.trainable_api_proj
            else cand_anchor_vecs
        )
        cand_h = self.cand_proj(torch.cat([eff_anc_vecs, eff_in_vecs], dim=-1))
        feat_h = self.dep_feat_proj(dep_feats)
        h_exp = h_t.unsqueeze(1).expand_as(cand_h)
        raw_delta = self.delta_net(
            torch.cat([h_exp, cand_h, h_exp * cand_h, feat_h], dim=-1)
        ).squeeze(-1)

        # 第 0 步强制残差为 0，确保冷启动 100% 无损继承零样本双塔能力
        if self.disable_t0_gate:
            delta = raw_delta
        else:
            has_hist = (hist_lens > 0).to(raw_delta.dtype).unsqueeze(1)
            delta = raw_delta * has_hist
        base_logits = zs_scores - self.seen_penalty * seen_mask
        total_logits = base_logits + delta
        return total_logits, base_logits, delta
