use candle_core::{DType, Device, IndexOp, Result, Tensor, D};
use candle_nn::{linear_no_bias, ops::softmax_last_dim, rotary_emb, Linear, Module, VarBuilder};
use rand::distributions::{Distribution, WeightedIndex};
use serde::Deserialize;
use std::collections::HashSet;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct OptiCoreConfig {
    #[serde(default = "default_name")]
    pub name: String,
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_d_model")]
    pub d_model: usize,
    #[serde(default = "default_n_layers")]
    pub n_layers: usize,
    #[serde(default = "default_n_heads")]
    pub n_heads: usize,
    #[serde(default = "default_n_kv_heads")]
    pub n_kv_heads: usize,
    #[serde(default = "default_d_ff")]
    pub d_ff: usize,
    #[serde(default = "default_max_seq_len")]
    pub max_seq_len: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f64,
    #[serde(default = "default_true")]
    pub tie_embeddings: bool,
    #[serde(default = "default_precision")]
    pub precision: String,
}

fn default_name() -> String {
    "GNNM-OptiCore-1B".to_string()
}
fn default_vocab_size() -> usize {
    32000
}
fn default_d_model() -> usize {
    2048
}
fn default_n_layers() -> usize {
    22
}
fn default_n_heads() -> usize {
    16
}
fn default_n_kv_heads() -> usize {
    4
}
fn default_d_ff() -> usize {
    5632
}
fn default_max_seq_len() -> usize {
    4096
}
fn default_rope_theta() -> f64 {
    10000.0
}
fn default_norm_eps() -> f64 {
    1e-6
}
fn default_true() -> bool {
    true
}
fn default_precision() -> String {
    "bf16".to_string()
}

impl OptiCoreConfig {
    pub fn from_file(path: &Path) -> std::result::Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read config {}: {e}", path.display()))?;
        serde_json::from_str(&raw)
            .map_err(|e| format!("Invalid config JSON {}: {e}", path.display()))
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }
}

struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    fn load(dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let weight = vb.get(dim, "weight")?;
        Ok(Self { weight, eps })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x_dtype = x.dtype();
        let internal = x.to_dtype(DType::F32)?;
        let mean_sq = internal.sqr()?.mean_keepdim(D::Minus1)?;
        let inv_rms = (mean_sq + self.eps)?.recip()?.sqrt()?;
        let normed = internal.broadcast_mul(&inv_rms)?.to_dtype(x_dtype)?;
        normed.broadcast_mul(&self.weight)
    }
}

struct CausalSelfAttention {
    w_q: Linear,
    w_k: Linear,
    w_v: Linear,
    w_o: Linear,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
}

impl CausalSelfAttention {
    fn load(cfg: &OptiCoreConfig, vb: VarBuilder) -> Result<Self> {
        let head_dim = cfg.head_dim();
        let w_q = linear_no_bias(cfg.d_model, cfg.n_heads * head_dim, vb.pp("w_q"))?;
        let w_k = linear_no_bias(cfg.d_model, cfg.n_kv_heads * head_dim, vb.pp("w_k"))?;
        let w_v = linear_no_bias(cfg.d_model, cfg.n_kv_heads * head_dim, vb.pp("w_v"))?;
        let w_o = linear_no_bias(cfg.n_heads * head_dim, cfg.d_model, vb.pp("w_o"))?;
        Ok(Self {
            w_q,
            w_k,
            w_v,
            w_o,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim,
        })
    }

    fn repeat_kv(t: Tensor, n_rep: usize) -> Result<Tensor> {
        if n_rep == 1 {
            return Ok(t);
        }
        let (b, n_kv, seq_len, hd) = t.dims4()?;
        t.unsqueeze(2)?
            .expand((b, n_kv, n_rep, seq_len, hd))?
            .reshape((b, n_kv * n_rep, seq_len, hd))
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        start_pos: usize,
        kv_cache: &mut Option<(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let (bsz, seq_len, _) = x.dims3()?;
        let q = self
            .w_q
            .forward(x)?
            .reshape((bsz, seq_len, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .w_k
            .forward(x)?
            .reshape((bsz, seq_len, self.n_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .w_v
            .forward(x)?
            .reshape((bsz, seq_len, self.n_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let c = cos.narrow(0, start_pos, seq_len)?;
        let s = sin.narrow(0, start_pos, seq_len)?;
        let q = rotary_emb::rope_i(&q, &c, &s)?;
        let k = rotary_emb::rope_i(&k, &c, &s)?;

        let (k, v) = match kv_cache.take() {
            Some((prev_k, prev_v)) => (
                Tensor::cat(&[&prev_k, &k], 2)?,
                Tensor::cat(&[&prev_v, &v], 2)?,
            ),
            None => (k, v),
        };
        *kv_cache = Some((k.clone(), v.clone()));

        let n_rep = self.n_heads / self.n_kv_heads;
        let k = Self::repeat_kv(k, n_rep)?;
        let v = Self::repeat_kv(v, n_rep)?;

        let total_len = k.dim(2)?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut att = (q.matmul(&k.transpose(2, 3)?)? * scale)?;

        if seq_len > 1 {
            let mask_data: Vec<f32> = (0..seq_len)
                .flat_map(|i| {
                    let q_pos = start_pos + i;
                    (0..total_len).map(move |j| {
                        if j > q_pos {
                            f32::NEG_INFINITY
                        } else {
                            0.0
                        }
                    })
                })
                .collect();
            let mask = Tensor::from_vec(mask_data, (1, 1, seq_len, total_len), x.device())?
                .to_dtype(att.dtype())?;
            att = att.broadcast_add(&mask)?;
        }

        let probs = softmax_last_dim(&att)?;
        let out = probs
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((bsz, seq_len, self.n_heads * self.head_dim))?;
        self.w_o.forward(&out)
    }
}

struct SwiGluFeedForward {
    w_gate: Linear,
    w_up: Linear,
    w_down: Linear,
}

impl SwiGluFeedForward {
    fn load(cfg: &OptiCoreConfig, vb: VarBuilder) -> Result<Self> {
        let w_gate = linear_no_bias(cfg.d_model, cfg.d_ff, vb.pp("w_gate"))?;
        let w_up = linear_no_bias(cfg.d_model, cfg.d_ff, vb.pp("w_up"))?;
        let w_down = linear_no_bias(cfg.d_ff, cfg.d_model, vb.pp("w_down"))?;
        Ok(Self {
            w_gate,
            w_up,
            w_down,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = candle_nn::ops::silu(&self.w_gate.forward(x)?)?;
        let up = self.w_up.forward(x)?;
        self.w_down.forward(&(gate * up)?)
    }
}

struct TransformerBlock {
    attn_norm: RmsNorm,
    attn: CausalSelfAttention,
    ffn_norm: RmsNorm,
    ffn: SwiGluFeedForward,
}

impl TransformerBlock {
    fn load(cfg: &OptiCoreConfig, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            attn_norm: RmsNorm::load(cfg.d_model, cfg.norm_eps, vb.pp("attn_norm"))?,
            attn: CausalSelfAttention::load(cfg, vb.pp("attn"))?,
            ffn_norm: RmsNorm::load(cfg.d_model, cfg.norm_eps, vb.pp("ffn_norm"))?,
            ffn: SwiGluFeedForward::load(cfg, vb.pp("ffn"))?,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        start_pos: usize,
        kv_cache: &mut Option<(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let h = self.attn.forward(
            &self.attn_norm.forward(x)?,
            cos,
            sin,
            start_pos,
            kv_cache,
        )?;
        let x = (x + h)?;
        let f = self.ffn.forward(&self.ffn_norm.forward(&x)?)?;
        x + f
    }
}

pub struct OptiCoreModel {
    pub cfg: OptiCoreConfig,
    token_emb: Tensor,
    layers: Vec<TransformerBlock>,
    final_norm: RmsNorm,
    lm_head_weight: Tensor,
    rope_cos: Tensor,
    rope_sin: Tensor,
    device: Device,
}

impl OptiCoreModel {
    pub fn load(model_dir: &Path, device: Device) -> std::result::Result<Self, String> {
        let cfg = OptiCoreConfig::from_file(&model_dir.join("config.json"))?;
        let sf_path = model_dir.join("model.safetensors");
        if !sf_path.is_file() {
            return Err(format!("Missing model.safetensors in {}", model_dir.display()));
        }

        let dtype = if device.is_cuda() {
            DType::BF16
        } else {
            DType::F32
        };

        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[sf_path], dtype, &device)
                .map_err(|e| format!("Failed to mmap safetensors: {e}"))?
        };

        let token_emb = vb
            .get((cfg.vocab_size, cfg.d_model), "token_emb.weight")
            .map_err(|e| format!("Failed to load token_emb.weight: {e}"))?;

        let lm_head_weight = if cfg.tie_embeddings {
            token_emb.clone()
        } else {
            vb.get((cfg.vocab_size, cfg.d_model), "lm_head.weight")
                .map_err(|e| format!("Failed to load lm_head.weight: {e}"))?
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for idx in 0..cfg.n_layers {
            let block = TransformerBlock::load(&cfg, vb.pp(format!("layers.{idx}")))
                .map_err(|e| format!("Failed to load layer {idx}: {e}"))?;
            layers.push(block);
        }

        let final_norm = RmsNorm::load(cfg.d_model, cfg.norm_eps, vb.pp("final_norm"))
            .map_err(|e| format!("Failed to load final_norm: {e}"))?;

        let (rope_cos, rope_sin) = build_rope_cache(&cfg, dtype, &device)
            .map_err(|e| format!("Failed to build RoPE cache: {e}"))?;

        Ok(Self {
            cfg,
            token_emb,
            layers,
            final_norm,
            lm_head_weight,
            rope_cos,
            rope_sin,
            device,
        })
    }

    fn forward_step(
        &self,
        tokens: &[u32],
        start_pos: usize,
        kv_caches: &mut [Option<(Tensor, Tensor)>],
    ) -> Result<Tensor> {
        let seq_len = tokens.len();
        let idx = Tensor::from_vec(tokens.to_vec(), (seq_len,), &self.device)?;
        let mut x = self.token_emb.index_select(&idx, 0)?.unsqueeze(0)?;

        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward(
                &x,
                &self.rope_cos,
                &self.rope_sin,
                start_pos,
                &mut kv_caches[i],
            )?;
        }

        let x = self.final_norm.forward(&x)?;
        let last = x.i((0, seq_len - 1, ..))?.unsqueeze(0)?;
        let logits = last.matmul(&self.lm_head_weight.t()?)?;
        logits.squeeze(0)
    }

    pub fn next_token_logits(&self, prompt_tokens: &[u32]) -> std::result::Result<Vec<f32>, String> {
        if prompt_tokens.is_empty() {
            return Err("Prompt tokens cannot be empty".to_string());
        }
        let mut kv_caches = vec![None; self.layers.len()];
        let logits = self
            .forward_step(prompt_tokens, 0, &mut kv_caches)
            .map_err(|e| format!("Prefill failed: {e}"))?;
        logits
            .to_dtype(DType::F32)
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| format!("Logit extraction failed: {e}"))
    }

    pub fn generate_tokens(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        repetition_penalty: f32,
        eos_id: u32,
    ) -> std::result::Result<Vec<u32>, String> {
        if prompt_tokens.is_empty() {
            return Err("Prompt tokens cannot be empty".to_string());
        }

        let max_ctx = self.cfg.max_seq_len.saturating_sub(1);
        let prompt_slice = if prompt_tokens.len() > max_ctx {
            &prompt_tokens[prompt_tokens.len() - max_ctx..]
        } else {
            prompt_tokens
        };

        let mut kv_caches = vec![None; self.layers.len()];
        let mut all_tokens = prompt_slice.to_vec();
        let mut generated = Vec::with_capacity(max_new_tokens);

        let mut logits = self
            .forward_step(prompt_slice, 0, &mut kv_caches)
            .map_err(|e| format!("Prefill failed: {e}"))?;
        let mut pos = prompt_slice.len();
        let mut rng = rand::thread_rng();

        for _ in 0..max_new_tokens {
            if pos >= self.cfg.max_seq_len {
                break;
            }
            let next_id = sample_token(
                &logits,
                &all_tokens,
                temperature,
                top_k,
                top_p,
                repetition_penalty,
                &mut rng,
            )
            .map_err(|e| format!("Sampling failed: {e}"))?;

            if next_id == eos_id {
                break;
            }
            generated.push(next_id);
            all_tokens.push(next_id);

            logits = self
                .forward_step(&[next_id], pos, &mut kv_caches)
                .map_err(|e| format!("Decode step failed at pos {pos}: {e}"))?;
            pos += 1;
        }

        Ok(generated)
    }
}

fn build_rope_cache(
    cfg: &OptiCoreConfig,
    dtype: DType,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let head_dim = cfg.head_dim();
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / (cfg.rope_theta as f32).powf((2 * i) as f32 / head_dim as f32))
        .collect();
    let inv_freq = Tensor::from_vec(inv_freq, (1, half), device)?;
    let positions: Vec<f32> = (0..cfg.max_seq_len).map(|p| p as f32).collect();
    let positions = Tensor::from_vec(positions, (cfg.max_seq_len, 1), device)?;
    let angles = positions.matmul(&inv_freq)?;
    Ok((angles.cos()?.to_dtype(dtype)?, angles.sin()?.to_dtype(dtype)?))
}

fn sample_token(
    logits: &Tensor,
    recent_tokens: &[u32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    repetition_penalty: f32,
    rng: &mut impl rand::Rng,
) -> Result<u32> {
    let mut vals: Vec<f32> = logits.to_dtype(DType::F32)?.to_vec1()?;
    if repetition_penalty > 1.0 && !recent_tokens.is_empty() {
        let start = recent_tokens.len().saturating_sub(64);
        let seen: HashSet<u32> = recent_tokens[start..].iter().copied().collect();
        for tok in seen {
            let idx = tok as usize;
            if idx < vals.len() {
                if vals[idx] > 0.0 {
                    vals[idx] /= repetition_penalty;
                } else {
                    vals[idx] *= repetition_penalty;
                }
            }
        }
    }

    if temperature <= 0.0 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in vals.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return Ok(best_idx as u32);
    }

    let inv_t = 1.0 / temperature.max(1e-5);
    let mut indexed: Vec<(usize, f32)> = vals
        .into_iter()
        .enumerate()
        .map(|(i, v)| (i, v * inv_t))
        .collect();
    indexed.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    if top_k > 0 && top_k < indexed.len() {
        indexed.truncate(top_k);
    }

    let max_logit = indexed.first().map(|x| x.1).unwrap_or(0.0);
    let mut probs: Vec<f32> = indexed.iter().map(|(_, v)| (v - max_logit).exp()).collect();
    let sum: f32 = probs.iter().sum();
    if sum > 0.0 {
        for p in &mut probs {
            *p /= sum;
        }
    }

    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &p in &probs {
            cum += p;
            keep += 1;
            if cum >= top_p {
                break;
            }
        }
        keep = keep.max(1);
        indexed.truncate(keep);
        probs.truncate(keep);
    }

    let dist = WeightedIndex::new(&probs)
        .map_err(|e| candle_core::Error::Msg(format!("WeightedIndex error: {e}")))?;
    Ok(indexed[dist.sample(rng)].0 as u32)
}
