mod model;
mod server;
mod tokenizer;

use candle_core::Device;
use model::OptiCoreModel;
use server::{build_router, AppState};
use std::env;
use std::path::PathBuf;
use std::sync::Arc;
use tokenizer::GnnmBpeTokenizer;

struct CliArgs {
    model_dir: PathBuf,
    host: String,
    port: u16,
    auth_token_env: String,
    check_only: bool,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut model_dir = PathBuf::from("./models/opticore-1b-init");
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8091;
    let mut auth_token_env = "GAJAHMADA_INFERENCE_KEY_OPTICORE_1B".to_string();
    let mut check_only = false;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model-dir" => {
                model_dir = PathBuf::from(args.next().ok_or("--model-dir requires a value")?);
            }
            "--host" => {
                host = args.next().ok_or("--host requires a value")?;
            }
            "--port" => {
                let raw = args.next().ok_or("--port requires a value")?;
                port = raw.parse::<u16>().map_err(|_| format!("Invalid port: {raw}"))?;
            }
            "--auth-token-env" => {
                auth_token_env = args.next().ok_or("--auth-token-env requires a value")?;
            }
            "--check-only" => {
                check_only = true;
            }
            other => return Err(format!("Unknown argument: {other}")),
        }
    }

    Ok(CliArgs {
        model_dir,
        host,
        port,
        auth_token_env,
        check_only,
    })
}

fn select_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        if let Ok(dev) = Device::new_cuda(0) {
            return dev;
        }
    }
    Device::Cpu
}

#[tokio::main]
async fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("[OPTICORE-RUST][ERROR] {e}");
            std::process::exit(2);
        }
    };

    let device = select_device();
    let model = match OptiCoreModel::load(&args.model_dir, device) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("[OPTICORE-RUST][ERROR] Failed to load model: {e}");
            std::process::exit(1);
        }
    };
    let tokenizer = match GnnmBpeTokenizer::from_file(&args.model_dir.join("tokenizer.json")) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("[OPTICORE-RUST][ERROR] Failed to load tokenizer: {e}");
            std::process::exit(1);
        }
    };

    println!(
        "[OPTICORE-RUST] Loaded {} (layers={}, d_model={}, vocab={}) from {}",
        model.cfg.name,
        model.cfg.n_layers,
        model.cfg.d_model,
        tokenizer.vocab_size(),
        args.model_dir.display()
    );

    if args.check_only {
        println!("[OPTICORE-RUST] --check-only OK");
        return;
    }

    let auth_token = env::var(&args.auth_token_env)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let state = Arc::new(AppState {
        model,
        tokenizer,
        auth_token,
    });

    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .unwrap_or_else(|e| panic!("Failed to bind {addr}: {e}"));
    println!("[OPTICORE-RUST] Serving HTTP on http://{addr}");

    axum::serve(listener, build_router(state))
        .await
        .unwrap_or_else(|e| panic!("Server error: {e}"));
}
