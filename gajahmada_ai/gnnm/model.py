"""
GajahMada Native Neural Model (GNNM) — Custom Decoder-Only Transformer in PyTorch.
Built from scratch with:
- RMSNorm (Pre-Normalization)
- Rotary Positional Embeddings (RoPE)
- Grouped / Multi-Head Causal Self-Attention
- SwiGLU Feed-Forward Network
- Autoregressive next-token generation (temperature + top-k sampling)
"""

import importlib
from typing import Any, Optional, Tuple
from gajahmada_ai.gnnm.config import GNNMConfig

try:
    torch: Any = importlib.import_module("torch")
    nn: Any = importlib.import_module("torch.nn")
    F: Any = importlib.import_module("torch.nn.functional")
    HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    F = None
    HAS_TORCH = False


if HAS_TORCH:
    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            norm = x.pow(2).mean(dim=-1, keepdim=True)
            return x * torch.rsqrt(norm + self.eps) * self.weight


    def build_rope_cache(
        seq_len: int, head_dim: int, theta: float = 10000.0, device=None
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
        positions = torch.arange(seq_len, device=device).float()
        angles = torch.outer(positions, freqs)
        return torch.cos(angles), torch.sin(angles)


    def apply_rope(x: "torch.Tensor", cos: "torch.Tensor", sin: "torch.Tensor") -> "torch.Tensor":
        # x: [B, n_heads, T, head_dim]
        t = x.size(2)
        c = cos[:t].unsqueeze(0).unsqueeze(0)
        s = sin[:t].unsqueeze(0).unsqueeze(0)
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        out_even = x_even * c - x_odd * s
        out_odd = x_even * s + x_odd * c
        return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


    class CausalSelfAttention(nn.Module):
        def __init__(self, cfg: GNNMConfig):
            super().__init__()
            self.n_heads = cfg.n_heads
            self.n_kv_heads = cfg.n_kv_heads
            self.head_dim = cfg.head_dim
            self.n_rep = cfg.n_heads // cfg.n_kv_heads

            self.w_q = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
            self.w_k = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
            self.w_v = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
            self.w_o = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)
            self.dropout = cfg.dropout

        def forward(
            self, x: "torch.Tensor", cos: "torch.Tensor", sin: "torch.Tensor"
        ) -> "torch.Tensor":
            bsz, seq_len, _ = x.shape
            q = self.w_q(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.w_k(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.w_v(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

            if self.n_rep > 1:
                k = k.repeat_interleave(self.n_rep, dim=1)
                v = v.repeat_interleave(self.n_rep, dim=1)

            attn_out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
            return self.w_o(attn_out)


    class SwiGLUFeedForward(nn.Module):
        def __init__(self, cfg: GNNMConfig):
            super().__init__()
            self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
            self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
            self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


    class GNNMTransformerBlock(nn.Module):
        def __init__(self, cfg: GNNMConfig):
            super().__init__()
            self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
            self.attn = CausalSelfAttention(cfg)
            self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
            self.ffn = SwiGLUFeedForward(cfg)

        def forward(self, x: "torch.Tensor", cos: "torch.Tensor", sin: "torch.Tensor") -> "torch.Tensor":
            x = x + self.attn(self.attn_norm(x), cos, sin)
            x = x + self.ffn(self.ffn_norm(x))
            return x


    class GNNMTransformer(nn.Module):
        """GajahMada Native Neural Model (GNNM) Decoder-Only Language Model."""

        def __init__(self, cfg: GNNMConfig):
            super().__init__()
            self.cfg = cfg
            self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
            self.layers = nn.ModuleList([GNNMTransformerBlock(cfg) for _ in range(cfg.n_layers)])
            self.final_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            if cfg.tie_embeddings:
                self.lm_head.weight = self.token_emb.weight

            cos, sin = build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
            self._init_weights()

        def _init_weights(self) -> None:
            """LLaMA/GPT-style weight initialization so initial CE loss starts near ln(vocab_size)."""
            resid_std = 0.02 / ((2 * self.cfg.n_layers) ** 0.5)
            for name, module in self.named_modules():
                if isinstance(module, nn.Linear):
                    std = resid_std if name.endswith(("w_o", "w_down")) else 0.02
                    nn.init.normal_(module.weight, mean=0.0, std=std)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.Embedding):
                    nn.init.normal_(module.weight, mean=0.0, std=0.02)

        def forward(
            self,
            input_ids: "torch.Tensor",
            targets: Optional["torch.Tensor"] = None,
        ) -> Tuple["torch.Tensor", Optional["torch.Tensor"]]:
            x = self.token_emb(input_ids)
            use_ckpt = bool(getattr(self.cfg, "gradient_checkpointing", False)) and self.training
            for layer in self.layers:
                if use_ckpt:
                    x = torch.utils.checkpoint.checkpoint(
                        layer, x, self.rope_cos, self.rope_sin, use_reentrant=False
                    )
                else:
                    x = layer(x, self.rope_cos, self.rope_sin)
            logits = self.lm_head(self.final_norm(x))
            loss = None
            if targets is not None:
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    ignore_index=-100,
                )
            return logits, loss

        def _sample_next_token(
            self,
            next_logits: "torch.Tensor",
            recent_ids: "torch.Tensor",
            temperature: float = 0.7,
            top_k: int = 40,
            top_p: float = 1.0,
            repetition_penalty: float = 1.15,
            generator: Optional["torch.Generator"] = None,
        ) -> "torch.Tensor":
            logits = next_logits.float().clone()
            if repetition_penalty > 1.0 and recent_ids.numel() > 0:
                window = recent_ids[:, -64:]
                for b in range(window.size(0)):
                    seen = set(window[b].tolist())
                    for tok_id in seen:
                        if 0 <= tok_id < logits.size(-1):
                            if logits[b, tok_id] > 0:
                                logits[b, tok_id] /= repetition_penalty
                            else:
                                logits[b, tok_id] *= repetition_penalty

            # Greedy decoding when temperature <= 0
            if temperature <= 0.0:
                return torch.argmax(logits, dim=-1, keepdim=True)

            logits = logits / max(float(temperature), 1e-5)

            if top_k > 0:
                k = min(int(top_k), logits.size(-1))
                v, _ = torch.topk(logits, k)
                logits[logits < v[:, [-1]]] = -float("inf")

            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                sorted_remove = cumulative_probs > float(top_p)
                sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
                sorted_remove[..., 0] = False
                remove_mask = sorted_remove.scatter(dim=-1, index=sorted_indices, src=sorted_remove)
                logits = logits.masked_fill(remove_mask, -float("inf"))

            probs = F.softmax(logits, dim=-1)
            return torch.multinomial(probs, num_samples=1, generator=generator)

        @torch.no_grad()
        def generate(
            self,
            input_ids: "torch.Tensor",
            max_new_tokens: int = 64,
            temperature: float = 0.7,
            top_k: int = 40,
            repetition_penalty: float = 1.15,
            eos_id: Optional[int] = None,
            top_p: float = 1.0,
            stop_token_ids: Optional[set] = None,
            generator: Optional["torch.Generator"] = None,
        ) -> "torch.Tensor":
            self.eval()
            out = input_ids
            stops = set(stop_token_ids or ())
            if eos_id is not None:
                stops.add(int(eos_id))
            for step_idx in range(max(0, int(max_new_tokens))):
                ctx = out[:, -self.cfg.max_seq_len :]
                logits, _ = self.forward(ctx)
                step_logits = logits[:, -1, :]
                if step_idx == 0 and eos_id is not None and 0 <= int(eos_id) < step_logits.size(-1) and step_logits.size(-1) > 1:
                    step_logits = step_logits.clone()
                    step_logits[:, int(eos_id)] = -float("inf")
                next_tok = self._sample_next_token(
                    step_logits,
                    recent_ids=out,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    generator=generator,
                )
                out = torch.cat([out, next_tok], dim=1)
                if stops and out.size(0) == 1 and int(next_tok[0, 0].item()) in stops:
                    break
            return out

        @torch.no_grad()
        def generate_stream_ids(
            self,
            input_ids: "torch.Tensor",
            max_new_tokens: int = 64,
            temperature: float = 0.7,
            top_k: int = 40,
            top_p: float = 1.0,
            repetition_penalty: float = 1.15,
            eos_id: Optional[int] = None,
            stop_token_ids: Optional[set] = None,
            generator: Optional["torch.Generator"] = None,
        ):
            """Autoregressively yield generated token IDs one step at a time."""
            self.eval()
            out = input_ids
            stops = set(stop_token_ids or ())
            if eos_id is not None:
                stops.add(int(eos_id))
            for step_idx in range(max(0, int(max_new_tokens))):
                ctx = out[:, -self.cfg.max_seq_len :]
                logits, _ = self.forward(ctx)
                step_logits = logits[:, -1, :]
                if step_idx == 0 and eos_id is not None and 0 <= int(eos_id) < step_logits.size(-1) and step_logits.size(-1) > 1:
                    step_logits = step_logits.clone()
                    step_logits[:, int(eos_id)] = -float("inf")
                next_tok = self._sample_next_token(
                    step_logits,
                    recent_ids=out,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    generator=generator,
                )
                tok_id = int(next_tok[0, 0].item())
                out = torch.cat([out, next_tok], dim=1)
                if stops and tok_id in stops:
                    yield tok_id, True
                    break
                yield tok_id, False
else:
    class GNNMTransformer:  # type: ignore
        def __init__(self, cfg: GNNMConfig):
            raise ImportError(
                "PyTorch (`torch`) is required to instantiate GNNMTransformer. "
                "Install it with: pip install torch"
            )
