use crate::model::OptiCoreModel;
use crate::tokenizer::GnnmBpeTokenizer;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Instant;

pub struct AppState {
    pub model: OptiCoreModel,
    pub tokenizer: GnnmBpeTokenizer,
    pub auth_token: Option<String>,
}

#[derive(Deserialize)]
pub struct GenerateRequest {
    pub prompt: String,
    #[serde(default)]
    pub context: Option<String>,
    #[serde(default = "default_max_tokens")]
    pub max_new_tokens: usize,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default = "default_rep_penalty")]
    pub repetition_penalty: f32,
    #[serde(default)]
    pub stop: Option<Vec<String>>,
}

#[derive(Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default = "default_rep_penalty")]
    pub repetition_penalty: f32,
    #[serde(default)]
    pub stop: Option<Vec<String>>,
}

fn default_max_tokens() -> usize {
    256
}
fn default_temperature() -> f32 {
    0.7
}
fn default_top_k() -> usize {
    40
}
fn default_top_p() -> f32 {
    0.92
}
fn default_rep_penalty() -> f32 {
    1.15
}

#[derive(Serialize)]
struct ErrorEnvelope {
    error: ErrorDetail,
}

#[derive(Serialize)]
struct ErrorDetail {
    code: &'static str,
    message: String,
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn insecure_no_auth_allowed() -> bool {
    matches!(
        std::env::var("OPTICORE_ALLOW_INSECURE_NO_AUTH")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes"
    )
}

fn check_auth(headers: &HeaderMap, expected: &Option<String>) -> Result<(), (StatusCode, Json<ErrorEnvelope>)> {
    let Some(secret) = expected.as_deref().filter(|s| !s.trim().is_empty()) else {
        if insecure_no_auth_allowed() {
            return Ok(());
        }
        return Err((
            StatusCode::UNAUTHORIZED,
            Json(ErrorEnvelope {
                error: ErrorDetail {
                    code: "AUTH_NOT_CONFIGURED",
                    message: "Server inference authentication secret is not configured (fail-closed). Set GAJAHMADA_INFERENCE_KEY_OPTICORE_1B.".to_string(),
                },
            }),
        ));
    };
    let raw_auth = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let token = raw_auth.strip_prefix("Bearer ").unwrap_or("").trim();
    if token.is_empty() || !constant_time_eq(token.as_bytes(), secret.as_bytes()) {
        return Err((
            StatusCode::UNAUTHORIZED,
            Json(ErrorEnvelope {
                error: ErrorDetail {
                    code: "UNAUTHORIZED",
                    message: "Missing or invalid Bearer token.".to_string(),
                },
            }),
        ));
    }
    Ok(())
}

fn apply_stop_sequences(mut text: String, stop: &Option<Vec<String>>) -> String {
    if let Some(stops) = stop {
        for s in stops {
            if !s.is_empty() {
                if let Some(idx) = text.find(s) {
                    text.truncate(idx);
                }
            }
        }
    }
    text
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/generate", post(generate))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state)
}

async fn health(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ErrorEnvelope>)> {
    check_auth(&headers, &state.auth_token)?;
    let auth_mode = if state.auth_token.as_deref().is_some_and(|s| !s.trim().is_empty()) {
        "fail_closed_bearer"
    } else if insecure_no_auth_allowed() {
        "insecure_dev_override"
    } else {
        "fail_closed"
    };
    Ok(Json(serde_json::json!({
        "status": "ok",
        "model_loaded": true,
        "engine": "opticore-rust-engine",
        "auth_mode": auth_mode,
        "model": {
            "id": state.model.cfg.name,
            "context_length": state.model.cfg.max_seq_len,
            "precision": state.model.cfg.precision,
            "vocab_size": state.model.cfg.vocab_size,
            "n_layers": state.model.cfg.n_layers,
            "d_model": state.model.cfg.d_model,
        }
    })))
}

async fn generate(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<GenerateRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ErrorEnvelope>)> {
    check_auth(&headers, &state.auth_token)?;
    let started = Instant::now();
    let full_prompt = match req.context.as_deref().map(str::trim).filter(|c| !c.is_empty()) {
        Some(ctx) => format!("Context:\n{ctx}\n\nPrompt:\n{}", req.prompt),
        None => req.prompt.clone(),
    };

    let prompt_tokens = state.tokenizer.encode(&full_prompt, true, false);
    let prompt_len = prompt_tokens.len();
    let max_new = req.max_new_tokens.clamp(1, 2048);

    let state_clone = Arc::clone(&state);
    let stop = req.stop.clone();
    let generated_ids = tokio::task::spawn_blocking(move || {
        state_clone.model.generate_tokens(
            &prompt_tokens,
            max_new,
            req.temperature,
            req.top_k,
            req.top_p,
            req.repetition_penalty,
            state_clone.tokenizer.eos_id(),
        )
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorEnvelope {
                error: ErrorDetail {
                    code: "INFERENCE_JOIN_ERROR",
                    message: format!("Inference task failed: {e}"),
                },
            }),
        )
    })?
    .map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(ErrorEnvelope {
                error: ErrorDetail {
                    code: "GENERATION_FAILED",
                    message: e,
                },
            }),
        )
    })?;

    let completion_len = generated_ids.len();
    let decoded = apply_stop_sequences(state.tokenizer.decode(&generated_ids, true), &stop);
    let latency_ms = (started.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;

    Ok(Json(serde_json::json!({
        "model": state.model.cfg.name,
        "text": decoded,
        "usage": {
            "prompt_tokens": prompt_len,
            "completion_tokens": completion_len,
            "total_tokens": prompt_len + completion_len,
        },
        "latency_ms": latency_ms,
        "engine": "opticore-rust-engine",
    })))
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ErrorEnvelope>)> {
    check_auth(&headers, &state.auth_token)?;
    let started = Instant::now();
    let mut lines = Vec::with_capacity(req.messages.len() + 1);
    for msg in &req.messages {
        let role = msg.role.trim().to_lowercase();
        let label = match role.as_str() {
            "system" => "System",
            "assistant" => "Assistant",
            _ => "User",
        };
        lines.push(format!("{label}: {}", msg.content.trim()));
    }
    lines.push("Assistant:".to_string());
    let prompt_text = lines.join("\n");

    let prompt_tokens = state.tokenizer.encode(&prompt_text, true, false);
    let prompt_len = prompt_tokens.len();
    let max_new = req.max_tokens.clamp(1, 2048);

    let state_clone = Arc::clone(&state);
    let stop = req.stop.clone();
    let generated_ids = tokio::task::spawn_blocking(move || {
        state_clone.model.generate_tokens(
            &prompt_tokens,
            max_new,
            req.temperature,
            req.top_k,
            req.top_p,
            req.repetition_penalty,
            state_clone.tokenizer.eos_id(),
        )
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorEnvelope {
                error: ErrorDetail {
                    code: "INFERENCE_JOIN_ERROR",
                    message: format!("Inference task failed: {e}"),
                },
            }),
        )
    })?
    .map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(ErrorEnvelope {
                error: ErrorDetail {
                    code: "GENERATION_FAILED",
                    message: e,
                },
            }),
        )
    })?;

    let completion_len = generated_ids.len();
    let decoded = apply_stop_sequences(state.tokenizer.decode(&generated_ids, true), &stop);
    let latency_ms = (started.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;

    Ok(Json(serde_json::json!({
        "id": format!("chatcmpl-opticore-{}", prompt_len + completion_len),
        "object": "chat.completion",
        "model": req.model.unwrap_or_else(|| state.model.cfg.name.clone()),
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": decoded },
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": prompt_len,
            "completion_tokens": completion_len,
            "total_tokens": prompt_len + completion_len,
        },
        "latency_ms": latency_ms,
        "engine": "opticore-rust-engine",
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn test_check_auth_fail_closed_when_secret_missing() {
        let headers = HeaderMap::new();
        let res = check_auth(&headers, &None);
        assert!(res.is_err());
        let (status, body) = res.unwrap_err();
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(body.0.error.code, "AUTH_NOT_CONFIGURED");
    }

    #[test]
    fn test_check_auth_rejects_invalid_and_accepts_valid_bearer() {
        let secret = Some("opticore-secret-token-123".to_string());
        let mut bad_headers = HeaderMap::new();
        bad_headers.insert("authorization", HeaderValue::from_static("Bearer wrong-token"));
        let err = check_auth(&bad_headers, &secret).unwrap_err();
        assert_eq!(err.0, StatusCode::UNAUTHORIZED);
        assert_eq!(err.1 .0.error.code, "UNAUTHORIZED");

        let mut good_headers = HeaderMap::new();
        good_headers.insert(
            "authorization",
            HeaderValue::from_static("Bearer opticore-secret-token-123"),
        );
        assert!(check_auth(&good_headers, &secret).is_ok());
    }
}
