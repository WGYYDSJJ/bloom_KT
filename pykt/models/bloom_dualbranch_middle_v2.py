"""Bloom dual-branch middle fusion, standalone theory-aligned v2.

Stage A: question-level causal KT, no cognitive features.
Stage B: independent six-lane shared-parameter GRU, ability-only BCE.
Stage C: demand x exposure support x signed ability -> zero-preserving ACA
         -> KT intermediate representation before its final history block.

No question-enhancement graph, no KT hidden -> ability, no shared student
ability state, no learned fusion gate, no static-image shortcut into ACA.
"""
from __future__ import annotations
import math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

LEVELS = ("remember", "understand", "apply", "analyze", "evaluate", "create")
BUILD = "BLOOM_DUALBRANCH_MIDDLE_V2_20261020"

class PositionalEncoding(nn.Module):
    def __init__(self, width: int, max_len: int):
        super().__init__()
        pe = 0.1 * torch.randn(max_len, width)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, width, 2).float() * -(math.log(10000.0) / width))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("weight", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.weight.size(1):
            raise ValueError("Sequence length exceeds positional encoding length")
        return self.weight[:, : x.size(1)]


class HistoricalAttention(nn.Module):
    """Strict-past historical interaction attention for the plain reference."""

    def __init__(self, width: int, heads: int, dropout: float, kq_same: bool):
        super().__init__()
        if width % heads:
            raise ValueError("d_model must be divisible by num_attn_heads")
        self.width = int(width)
        self.heads = int(heads)
        self.dk = width // heads
        self.v_linear = nn.Linear(width, width)
        self.k_linear = nn.Linear(width, width)
        self.q_linear = None if kq_same else nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)
        for layer in (self.k_linear, self.v_linear, self.q_linear):
            if layer is not None:
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.out_proj.bias)

    def _split(self, layer: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return layer(x).view(b, t, self.heads, self.dk).transpose(1, 2)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        history_focus: torch.Tensor,
    ) -> torch.Tensor:
        b, t, _ = q.shape
        kh = self._split(self.k_linear, k)
        q_layer = self.k_linear if self.q_linear is None else self.q_linear
        qh = self._split(q_layer, q)
        vh = self._split(self.v_linear, v)

        scores = (qh @ kh.transpose(-2, -1)) / math.sqrt(self.dk)
        scores = scores * (1.0 + history_focus)
        strict_past = torch.ones(t, t, device=q.device, dtype=torch.bool).tril(-1)
        scores = scores.masked_fill(~strict_past, -1e32)
        weights = F.softmax(scores, dim=-1)
        # Row 0 has no past interaction.
        weights = torch.cat((torch.zeros_like(weights[:, :, :1]), weights[:, :, 1:]), dim=2)
        attended = self.dropout(weights) @ vh
        return self.out_proj(attended.transpose(1, 2).contiguous().view(b, t, self.width))


class HistoryBlock(nn.Module):
    def __init__(self, width: int, heads: int, d_ff: int, dropout: float, kq_same: bool):
        super().__init__()
        self.attention = HistoricalAttention(width, heads, dropout, kq_same)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.linear1 = nn.Linear(width, d_ff)
        self.linear2 = nn.Linear(d_ff, width)
        self.ff_dropout = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, v: torch.Tensor, history_focus: torch.Tensor) -> torch.Tensor:
        attn = self.attention(q, q, v, history_focus)
        q = self.norm1(q + self.drop1(attn))
        ff = self.linear2(self.ff_dropout(F.relu(self.linear1(q))))
        return self.norm2(q + self.drop2(ff))


class PlainBackboneInputs(nn.Module):
    """Question/interaction construction with no graph/question-enhancement module."""

    def __init__(
        self,
        *,
        num_q: int,
        num_c: int,
        d_model: int,
        history_focus_decay: float,
        seq_len: int,
        num_attn_heads: int,
    ):
        super().__init__()
        self.num_q = int(num_q)
        self.num_c = int(num_c)
        self.history_focus_decay = float(history_focus_decay)
        self.num_attn_heads = int(num_attn_heads)

        # Direct learnable question embedding: QERM/GCN is intentionally absent.
        self.question_embed = nn.Embedding(num_q, d_model)
        self.answer_embed = nn.Embedding(2, d_model)
        self.skill_embed = nn.Parameter(torch.empty(num_c, d_model))
        self.difficulty = nn.Embedding(num_q + 1, d_model)
        self.position = PositionalEncoding(d_model, seq_len)

        nn.init.xavier_uniform_(self.question_embed.weight)
        nn.init.xavier_uniform_(self.answer_embed.weight)
        nn.init.xavier_uniform_(self.skill_embed)
        nn.init.zeros_(self.difficulty.weight)

    def _avg_skill(self, concepts: torch.Tensor) -> torch.Tensor:
        pad = torch.cat(
            (self.skill_embed.new_zeros(1, self.skill_embed.size(1)), self.skill_embed), dim=0
        )
        idx = (concepts + 1).long()
        if ((idx < 0) | (idx > self.num_c)).any():
            raise ValueError("Concept index out of range")
        count = (idx != 0).sum(-1, keepdim=True).clamp_min(1)
        return pad[idx].sum(-2) / count

    def _history_focus(self, concepts: torch.Tensor) -> torch.Tensor:
        """Distance-decayed same-concept modulation retained from the KT backbone."""
        t = concepts.size(1)
        same = (concepts.unsqueeze(2) == concepts.unsqueeze(1)).all(-1)
        same = same & ~torch.eye(t, dtype=torch.bool, device=concepts.device)
        dist = (
            torch.arange(t, device=concepts.device)[:, None]
            - torch.arange(t, device=concepts.device)[None, :]
        ).abs()
        focus_distance = same.to(torch.int64) * dist
        modulation = self.history_focus_decay ** focus_distance
        modulation = torch.where(modulation == 1, torch.zeros_like(modulation), modulation)
        return modulation.unsqueeze(1).expand(-1, self.num_attn_heads, -1, -1)

    def encode(
        self,
        questions: torch.Tensor,
        concepts: torch.Tensor,
        responses: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if questions.dtype != torch.long or responses.dtype != torch.long:
            raise TypeError("Question IDs and responses must be torch.long")
        if concepts.ndim != 3 or concepts.shape[:2] != questions.shape:
            raise ValueError("Expected concepts [B,T,K]")
        if ((questions < 0) | (questions >= self.num_q)).any():
            raise ValueError("Question ID out of range")
        if ((responses < 0) | (responses > 1)).any():
            raise ValueError("Response out of range")

        q_plain = self.question_embed(questions)
        interaction = q_plain + self.answer_embed(responses)
        question = q_plain + self.difficulty(questions) * self._avg_skill(concepts)
        q = question + self.position(question)
        v = interaction + self.position(interaction)
        history_focus = self._history_focus(concepts)
        return question, q, v, history_focus


class QuestionHistoryBackbone(nn.Module):
    """Stage-A knowledge-centric reference. No Bloom path exists here."""

    def __init__(
        self,
        *,
        num_q: int,
        num_c: int,
        d_model: int = 64,
        n_blocks: int = 4,
        dropout: float = 0.1,
        history_focus_decay: float = 0.9,
        d_ff: int = 256,
        seq_len: int = 200,
        kq_same: int = 1,
        final_fc_dim: int = 512,
        final_fc_dim2: int = 256,
        num_attn_heads: int = 8,
    ):
        super().__init__()
        self.inputs = PlainBackboneInputs(
            num_q=num_q,
            num_c=num_c,
            d_model=d_model,
            history_focus_decay=history_focus_decay,
            seq_len=seq_len,
            num_attn_heads=num_attn_heads,
        )
        self.blocks = nn.ModuleList(
            [HistoryBlock(d_model, num_attn_heads, d_ff, dropout, bool(kq_same)) for _ in range(n_blocks)]
        )
        self.out = nn.Sequential(
            nn.Linear(d_model * 2, final_fc_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(final_fc_dim, final_fc_dim2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(final_fc_dim2, 1),
        )

    def encode(self, questions: torch.Tensor, concepts: torch.Tensor, responses: torch.Tensor,
               middle_fusion: torch.Tensor | None = None):
        question, q, v, history_focus = self.inputs.encode(questions, concepts, responses)
        for block in self.blocks[:-1]:
            q = block(q, v, history_focus)
        if middle_fusion is not None:
            if middle_fusion.shape != q.shape:
                raise ValueError("ACA output does not match KT hidden representation")
            q = q + middle_fusion
        q = self.blocks[-1](q, v, history_focus)
        return question, q

    def predict_from_hidden(self, hidden: torch.Tensor, question: torch.Tensor):
        return self.out(torch.cat((hidden, question), -1)).squeeze(-1)

    def forward(self, questions: torch.Tensor, concepts: torch.Tensor, responses: torch.Tensor,
                middle_fusion: torch.Tensor | None = None) -> torch.Tensor:
        question, hidden = self.encode(questions, concepts, responses, middle_fusion)
        return self.predict_from_hidden(hidden, question)


class ReferenceKTModel(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.backbone = QuestionHistoryBackbone(**kwargs)

    def forward(self, q, c, r):
        return self.backbone(q, c, r)


class BloomProfile(nn.Module):
    def __init__(self, profile_path: str | Path, num_q: int):
        super().__init__()
        obj = torch.load(str(profile_path), map_location="cpu", weights_only=True)
        if not isinstance(obj, dict):
            raise TypeError("Expected Bloom profile dictionary")
        cols = [str(s).strip().lower() for s in obj["feature_cols"]]
        ability_cols = tuple(str(s).strip().lower() for s in obj["ability_cols"])
        if ability_cols != LEVELS:
            raise ValueError(f"Bloom ability columns mismatch: {ability_cols}")
        feats = torch.as_tensor(obj["features"], dtype=torch.float32).clone()
        if feats.ndim != 2 or feats.shape[0] != num_q:
            raise ValueError(f"Expected profile for {num_q} questions, found {tuple(feats.shape)}")
        vals = feats[:, [cols.index(x) for x in LEVELS]]
        if not torch.isfinite(vals).all() or vals.min() < 0 or vals.max() > 100.0001:
            raise ValueError("Invalid ability scores, expected [0,100] or [0,1]")
        if vals.max() > 1.0001:
            vals = vals / 100.0
        aliases = ("semantic_difficulty", "semantic_difficulty_score", "delta_phi", "semanticdifficulty", "difficulty", "delta")
        key = next((x for x in aliases if x in cols), None)
        if key is None:
            raise ValueError(f"Semantic difficulty missing from feature_cols={cols}; cannot silently substitute zero")
        difficulty = feats[:, cols.index(key)].clone()
        if not torch.isfinite(difficulty).all() or difficulty.min() < 0 or difficulty.max() > 100.0001:
            raise ValueError("Invalid semantic difficulty")
        if difficulty.max() > 1.0001:
            difficulty = difficulty / 100.0
        valid = torch.as_tensor(obj.get("profile_valid", torch.ones(num_q)), dtype=torch.bool).flatten()
        if valid.numel() != num_q:
            raise ValueError("profile_valid length mismatch")
        vals[~valid] = 0
        difficulty[~valid] = 0
        self.register_buffer("demand", vals.contiguous())
        self.register_buffer("difficulty", difficulty.contiguous())
        self.register_buffer("valid", valid)

    def forward(self, q: torch.Tensor):
        index_valid = (q >= 0) & (q < self.demand.size(0))
        safe = q.clamp(0, self.demand.size(0) - 1)
        profile_valid = index_valid & self.valid[safe]
        b = self.demand[safe] * profile_valid.unsqueeze(-1)
        d = self.difficulty[safe] * profile_valid
        return b, d, profile_valid


# -----------------------------------------------------------------------------
# Ability-only branch: one parameter-shared GRU for six INDEPENDENT states.
# Events are packed by active demand: a zero-demand level does not update.
# Pre-response states at t never depend on r_t or any future r.
# -----------------------------------------------------------------------------
class SixLaneAbilityTracker(nn.Module):
    def __init__(self, profile_path: str | Path, num_q: int, hidden_size: int = 8, support_tau: float = 16.0):
        super().__init__()
        if hidden_size < 1 or support_tau <= 0:
            raise ValueError("hidden_size and support_tau must be positive")
        self.profile = BloomProfile(profile_path, num_q)
        self.hidden_size = int(hidden_size)
        self.support_tau = float(support_tau)
        self.shared_gru = nn.GRU(input_size=4, hidden_size=hidden_size, batch_first=True)
        # Level-specific readouts. There is no global student ability tensor.
        self.level_weight = nn.Parameter(torch.empty(6, hidden_size))
        nn.init.xavier_uniform_(self.level_weight)
        # Difficulty is used ONLY in the independent B supervision head.
        self.difficulty_head = nn.Linear(1, 1)
        self.global_bias = nn.Parameter(torch.zeros(()))

    def forward(self, questions: torch.Tensor, responses: torch.Tensor, event_mask: torch.Tensor):
        b, diff, profile_valid = self.profile(questions)
        batch, seq, levels = b.shape
        if levels != 6 or responses.shape != questions.shape or event_mask.shape != questions.shape:
            raise ValueError("Shape mismatch in ability tracker")
        # B,T,6 -> (B*6),T; all six coordinates use exactly the same GRU.
        valid = event_mask.bool() & profile_valid
        active = (b > 0) & valid.unsqueeze(-1)
        r = responses.float().unsqueeze(-1)
        x = torch.stack((
            b,
            b * diff.unsqueeze(-1),
            b * r,
            b * (1.0 - r),
        ), dim=-1)                            # [B,T,6,4]
        x = x.permute(0, 2, 1, 3).reshape(batch * 6, seq, 4)
        flags = active.permute(0, 2, 1).reshape(batch * 6, seq)
        count_after = flags.long().cumsum(dim=1)
        count_before = count_after - flags.long()
        lengths = flags.long().sum(dim=1)
        max_events = max(int(lengths.max().item()), 1)
        compact = x.new_zeros((batch * 6, max_events, 4))
        if bool(flags.any()):
            row_ids = torch.arange(batch * 6, device=x.device).unsqueeze(-1).expand(-1, seq)
            event_slots = count_after - 1
            compact[row_ids[flags], event_slots[flags]] = x[flags]
        packed = pack_padded_sequence(compact, lengths.clamp_min(1).cpu(), batch_first=True, enforce_sorted=False)
        packed_output, _ = self.shared_gru(packed)
        post, _ = pad_packed_sequence(packed_output, batch_first=True, total_length=max_events)
        # count_before=0 -> zero prior; otherwise read the previous active event.
        pre_index = (count_before - 1).clamp_min(0).unsqueeze(-1).expand(-1, -1, self.hidden_size)
        pre = post.gather(1, pre_index)
        pre = pre * (count_before > 0).unsqueeze(-1)
        state = pre.reshape(batch, 6, seq, self.hidden_size).permute(0, 2, 1, 3)
        exposure = (b * active).cumsum(1) - (b * active)
        # Uncalibrated exposure support, NOT a statistical confidence interval.
        support = 1.0 - torch.exp(-exposure / self.support_tau)
        ability = torch.tanh(torch.einsum('btld,ld->btl', state, self.level_weight))
        matched = ability * support * b
        static_diff_logit = self.difficulty_head(diff.unsqueeze(-1)).squeeze(-1)
        ability_logit = self.global_bias + static_diff_logit + matched.sum(-1)
        return {
            "ability": ability,
            "support": support,
            "demand": b,
            "difficulty": diff,
            "matched": matched,
            "ability_logits": ability_logit,
            "exposure": exposure,
            "profile_valid": profile_valid,
        }


class AbilityOnlyModel(nn.Module):
    def __init__(self, *, profile_path: str | Path, num_q: int, hidden_size: int = 8, support_tau: float = 16.0):
        super().__init__()
        self.tracker = SixLaneAbilityTracker(profile_path, num_q, hidden_size, support_tau)

    def forward(self, q: torch.Tensor, r: torch.Tensor, event_mask: torch.Tensor):
        out = self.tracker(q, r, event_mask)
        return out["ability_logits"], out


# -----------------------------------------------------------------------------
# Zero-preserving ability-condition adapter: ONLY six matched coordinates enter.
# No raw difficulty, no ungated ability and no shared hidden shortcut.
# -----------------------------------------------------------------------------
class AbilityConditionAdapter(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int = 64, fusion_scale: float = 0.5):
        super().__init__()
        if not 0 < fusion_scale <= 4:
            raise ValueError("fusion_scale must be in (0,4]")
        self.fusion_scale = float(fusion_scale)  # fixed, not trained
        self.linear1 = nn.Linear(6, hidden_dim, bias=False)
        self.linear2 = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, matched: torch.Tensor):
        return self.fusion_scale * self.linear2(torch.tanh(self.linear1(matched)))


class DualBranchMiddleFusionKT(nn.Module):
    def __init__(
        self, *, profile_path: str | Path, num_q: int, hidden_size: int = 8,
        support_tau: float = 16.0, fusion_scale: float = 0.5, **kt_args
    ):
        super().__init__()
        self.backbone = QuestionHistoryBackbone(num_q=num_q, **kt_args)
        self.ability = SixLaneAbilityTracker(profile_path, num_q, hidden_size, support_tau)
        self.aca = AbilityConditionAdapter(kt_args.get("d_model", 64), fusion_scale=fusion_scale)

    def forward(self, q: torch.Tensor, c: torch.Tensor, r: torch.Tensor, event_mask: torch.Tensor):
        state = self.ability(q, r, event_mask)
        condition = self.aca(state["matched"])
        q_embed, hidden = self.backbone.encode(q, c, r, middle_fusion=condition)
        logits = self.backbone.predict_from_hidden(hidden, q_embed)
        return logits, state, condition


def full_event_mask(valid: torch.Tensor, q: torch.Tensor):
    if valid.shape != (q.size(0), q.size(1) - 1):
        raise ValueError("Expected pyKT mask for shifted positions T-1")
    first = torch.ones(q.size(0), 1, device=q.device, dtype=torch.bool)
    return torch.cat((first, valid.bool()), dim=1)