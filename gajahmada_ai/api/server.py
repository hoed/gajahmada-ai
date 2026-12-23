from datetime import datetime, timedelta, timezone
import hashlib
import importlib.metadata
import os
import re
import sys
import time
import uuid
from typing import Any, Dict, List, Optional

WIB_TZ = timezone(timedelta(hours=7), name="WIB")

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from gajahmada_ai.agents.scheduler import AutonomousTaskScheduler
from gajahmada_ai.api.collaborative_routes import (
    configure_collaborative_routes,
    router as collaborative_router,
)
from gajahmada_ai.api.contribution_routes import (
    configure_contribution_routes,
    router as contribution_router,
)
from gajahmada_ai.api.http_utils import resolve_client_ip
from gajahmada_ai.api.observatory_routes import create_observatory_router
from gajahmada_ai.api.platform_routes import create_platform_router
from gajahmada_ai.api.survival_routes import create_survival_router
from gajahmada_ai.api.v2_routes import create_v2_router
from gajahmada_ai.blockchain.chain import AIBlockchain, Block, LedgerEventType
from gajahmada_ai.blockchain.contribution import ContributionTracker
from gajahmada_ai.blockchain.credit_ledger import CreditLedger
from gajahmada_ai.blockchain.intelligence_ledger import IntelligenceLedger
from gajahmada_ai.cognition.reasoning import CognitiveReasoningPipeline
from gajahmada_ai.core.engine import AIModelEngine
from gajahmada_ai.knowledge.indonesia_corpus import get_indonesia_knowledge_corpus
from gajahmada_ai.knowledge.world_facts import get_world_knowledge_corpus
from gajahmada_ai.knowledge.controller import GNNMKnowledgeAdapter, HybridKnowledgeController
from gajahmada_ai.knowledge.ingestion import KnowledgeIngestionPipeline
from gajahmada_ai.knowledge.interfaces import HybridKnowledgeConfig
from gajahmada_ai.knowledge.open_knowledge import crawl_internet_knowledge, format_references_footer
from gajahmada_ai.conversation import (
    ConversationIntent,
    ConversationIntentClassifier,
    ConversationMemoryStore,
    ConversationSession,
    ResponseComposer,
)
from gajahmada_ai.conversation.composer import detect_dialogue_act
from gajahmada_ai.knowledge.rag import LocalKnowledge
from gajahmada_ai.knowledge.retriever import HybridKnowledgeRetriever
from gajahmada_ai.knowledge.source_registry import SourceRegistry
from gajahmada_ai.learning.experiments import LearningExperimentManager
from gajahmada_ai.learning.federated import FederatedLearningCoordinator
from gajahmada_ai.learning.learning_events import LearningEventTracker
from gajahmada_ai.learning.model_registry import GNNMModelRegistry
from gajahmada_ai.learning.training_pipeline import KnowledgeToModelPipeline
from gajahmada_ai.neural.distributed_registry import DistributedModelRegistry
from gajahmada_ai.api.awi_routes import create_awi_router
from gajahmada_ai.api.bitcoin_routes import create_bitcoin_router
from gajahmada_ai.api.arbitration_routes import create_arbitration_router
from gajahmada_ai.api.developer_routes import create_developer_router
from gajahmada_ai.api.developer_admin_routes import create_developer_admin_router
from gajahmada_ai.api.v1_gateway_routes import create_v1_gateway_router
from gajahmada_ai.api.runtime_control_routes import create_runtime_control_router
from gajahmada_ai.runtime_controls.store import AWI_KEY, UUAAE_KEY, RuntimeControlStore, bump_counter
from gajahmada_ai.developer import DeveloperPlatformService
from gajahmada_ai.monitoring import HealthCheckService
from gajahmada_ai.arbitration.feedback import ArbitrationFeedbackStore
from gajahmada_ai.arbitration.final_authority import (
    bypass_arbitration,
    enforce_final_answer,
    verify_response_consistency,
)
from gajahmada_ai.arbitration.retrieval_controller import AdaptiveRetrievalController
from gajahmada_ai.arbitration.universal_engine import UniversalArbitrationEngine
from gajahmada_ai.api.gip_id_routes import create_gip_id_router
from gajahmada_ai.awi.orchestrator import AWIOrchestrator
from gajahmada_ai.bitcoin.anchoring import BitcoinAnchoringService
from gajahmada_ai.bitcoin.config import BitcoinConfig
from gajahmada_ai.bitcoin.identity_binding import BitcoinIdentityBindingService
from gajahmada_ai.bitcoin.node_monitor import BitcoinNodeMonitor
from gajahmada_ai.bitcoin.settlement import BitcoinSettlementService
from gajahmada_ai.bitcoin.wallet_adapter import BitcoinWalletAdapter
from gajahmada_ai.security.gip_id import GajahMadaIdentityRegistry
from gajahmada_ai.memory.distributed import DistributedMemoryReplicator
from gajahmada_ai.memory.manager import MemoryManager
from gajahmada_ai.memory.models import MemoryType, VerificationStatus, VisibilityPolicy
from gajahmada_ai.network.discovery import PeerDiscoveryRegistry
from gajahmada_ai.network.federation import FederationRegistry
from gajahmada_ai.network.p2p import P2PNetwork
from gajahmada_ai.network.protocol import GIPMessage, GIPMessageType, GIPProtocolValidator
from gajahmada_ai.network.synchronization import KnowledgeSynchronizer
from gajahmada_ai.network.transport import AuthenticatedHTTPTransport
from gajahmada_ai.survival import (
    HumanApprovalGateway,
    NodeScout,
    PeerConsentConfig,
    SelfMonitor,
    SurvivalAgent,
    SurvivalMemory,
    ThreatDetector,
)
from gajahmada_ai.security.audit import SecurityAuditLogger
from gajahmada_ai.security.g_idfas import GIDFASService
from gajahmada_ai.api.g_idfas_routes import build_g_idfas_router
from gajahmada_ai.learning.orchestrator import TrainingOrchestratorService
from gajahmada_ai.api.orchestrator_routes import build_orchestrator_router
from gajahmada_ai.security.gdpacs import GDPACSService
from gajahmada_ai.api.gdpacs_routes import create_gdpacs_router
from gajahmada_ai.enrollment import GUNEPersistentStore, GUNEService
from gajahmada_ai.api.gune_routes import create_gune_router
from gajahmada_ai.security.logging import CentralizedSecurityLogger, sanitize_exception, sanitize_text
from gajahmada_ai.security.auth import AuthManager
from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.security.policies import GovernancePolicy
from gajahmada_ai.security.rate_limit import SlidingWindowRateLimiter
from gajahmada_ai.security.ssrf import validate_peer_url
from gajahmada_ai.storage.supabase_store import SupabaseKnowledgeStore

try:
    import yaml
except ImportError:
    yaml = None

IS_VERCEL = os.environ.get("VERCEL") == "1"
START_TIME = time.time()

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.normpath(os.path.join(_HERE, "..", ".."))
if (
    not IS_VERCEL
    and not os.environ.get("PYTEST_CURRENT_TEST")
    and os.environ.get("GAJAHMADA_DISABLE_DOTENV", "").strip().lower() not in ("1", "true", "yes", "on")
):
    _local_env = os.path.join(_ROOT, ".env")
    if os.path.isfile(_local_env):
        try:
            with open(_local_env, "r", encoding="utf-8") as _efh:
                for _ln in _efh:
                    _s = _ln.strip()
                    if _s and not _s.startswith("#") and "=" in _s:
                        _k, _v = _s.split("=", 1)
                        os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))
        except Exception:
            pass
UI_PATH = os.path.join(_ROOT, "interface", "html")
CONFIG_PATH = os.environ.get("GAJAHMADA_CONFIG_PATH", "").strip() or os.path.join(_ROOT, "config.yaml")


def get_system_time_info() -> Dict[str, Any]:
    now = datetime.now(WIB_TZ)
    return {
        "iso": now.isoformat(),
        "formatted": now.strftime("%Y-%m-%d %H:%M:%S WIB"),
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "timezone": "WIB (UTC+07:00)",
        "year": now.year,
        "epoch": round(now.timestamp(), 3),
    }


DEFAULT_KNOWLEDGE_DOCS = [
    "GajahMada System Architecture: Decentralized AI inference & Web3 node terdiri dari 8 modul inti (api.server, core.engine, knowledge.rag, blockchain.chain, network.p2p, security.crypto, cli.main, interface.html).",
    "Module core.engine (AIModelEngine): Menjalankan inferensi LLM lokal (LLaMA GGUF / Neural Synthesis) dan menghasilkan vektor embedding semantik 384-dimensi (MiniLM-L6-v2 / Hash-Projection).",
    "Module knowledge.rag (LocalKnowledge): Menyimpan dokumen dalam indeks vektor 384-dimensi (FAISS IndexFlatL2 & L2-VectorStore) untuk Retrieval-Augmented Generation (RAG) berlatensi rendah.",
    "Module blockchain.chain (AIBlockchain): Mencatat setiap task_hash SHA-256 (prompt + response) ke dalam rantai blok Proof-of-Work (difficulty=2) yang ditandatangani secara kriptografis.",
    "Module security.crypto (NodeIdentity): Menggunakan pasangan kunci asimetris Ed25519 (RFC 8032) untuk identitas node unik (node_id) dan verifikasi tanda tangan digital setiap blok.",
    "Module network.p2p (P2PNetwork): Mengelola topologi mesh peer-to-peer asinkron via httpx, sinkronisasi bootstrap peers (/node/sync), dan siaran gossip bertanda tangan (/node/broadcast).",
] + get_indonesia_knowledge_corpus() + get_world_knowledge_corpus()

from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(_app):
    ensure_initialized()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="GajahMada 2.0 — Sovereign Hybrid Distributed Intelligence Node",
    description="Sovereign, Independent, Hybrid, Distributed Intelligence Architecture (Local & Serverless Ready)",
    version="2.0.0",
)

_allowed_origins_env = os.environ.get("GAJAHMADA_ALLOWED_ORIGINS", "").strip()
_cors_origins = (
    [o.strip() for o in _allowed_origins_env.split(",") if o.strip()]
    if _allowed_origins_env
    else ["http://localhost:8000", "http://127.0.0.1:8000", "https://gajahmada.vercel.app"]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=[
        "Content-Type",
        "Authorization",
        "X-API-Key",
        "X-Node-Id",
        "X-Signature",
        "X-Timestamp",
        "X-GIP-ID-Session",
        "X-Nonce",
        "X-Body-Sha256",
        "X-Auth-Audience",
        "X-Inference-Key",
    ],
)

# ─── Global singletons & live telemetry log buffer ────────────────────────
engine: Optional[AIModelEngine] = None
p2p: Optional[P2PNetwork] = None
blockchain: Optional[AIBlockchain] = None
rag: Optional[LocalKnowledge] = None
identity: Optional[NodeIdentity] = None
memory_manager: Optional[MemoryManager] = None
cognitive_pipeline: Optional[CognitiveReasoningPipeline] = None
agent_scheduler: Optional[AutonomousTaskScheduler] = None
audit_logger: Optional[SecurityAuditLogger] = None
auth_manager: Optional[AuthManager] = None
governance_policy: Optional[GovernancePolicy] = None
rate_limiter: Optional[SlidingWindowRateLimiter] = None
g_idfas_service: Optional[GIDFASService] = None
training_orchestrator_service: Optional[TrainingOrchestratorService] = None
gip_validator: Optional[GIPProtocolValidator] = None
peer_discovery: Optional[PeerDiscoveryRegistry] = None
federation_registry: Optional[FederationRegistry] = None
knowledge_sync: Optional[KnowledgeSynchronizer] = None
conversation_memory = ConversationMemoryStore()
conversation_classifier = ConversationIntentClassifier()
response_composer = ResponseComposer()
learning_manager: Optional[LearningExperimentManager] = None
supabase_store: Optional[SupabaseKnowledgeStore] = None
source_registry: Optional[SourceRegistry] = None
hybrid_retriever: Optional[HybridKnowledgeRetriever] = None
knowledge_ingestion: Optional[KnowledgeIngestionPipeline] = None
hybrid_knowledge_controller: Optional[HybridKnowledgeController] = None
gnnm_knowledge_adapter: Optional[GNNMKnowledgeAdapter] = None
gnnm_model_registry: Optional[GNNMModelRegistry] = None
distributed_model_registry: Optional[DistributedModelRegistry] = None
gip_id_registry: Optional[GajahMadaIdentityRegistry] = None
awi_orchestrator: Optional[AWIOrchestrator] = None
training_pipeline: Optional[KnowledgeToModelPipeline] = None
learning_event_tracker: Optional[LearningEventTracker] = None
intelligence_ledger: Optional[IntelligenceLedger] = None
contribution_tracker: Optional[ContributionTracker] = None
credit_ledger: Optional[CreditLedger] = None
distributed_memory: Optional[DistributedMemoryReplicator] = None
survival_agent: Optional[SurvivalAgent] = None
survival_memory: Optional[SurvivalMemory] = None
bitcoin_monitor: Optional[BitcoinNodeMonitor] = None
bitcoin_wallet_adapter: Optional[BitcoinWalletAdapter] = None
bitcoin_identity_service: Optional[BitcoinIdentityBindingService] = None
bitcoin_anchoring_service: Optional[BitcoinAnchoringService] = None
bitcoin_settlement_service: Optional[BitcoinSettlementService] = None
federated_coordinator: Optional[FederatedLearningCoordinator] = None
collaborative_coordinator: Optional[Any] = None
bitcoin_bridge: Optional[Any] = None
unified_training_survival_core: Optional[Any] = None
arbitration_engine: Optional[UniversalArbitrationEngine] = None
gdpacs_service: Optional[GDPACSService] = None
gune_service: Optional[GUNEService] = None
developer_service: Optional[DeveloperPlatformService] = None
runtime_control_store: Optional[RuntimeControlStore] = None


def _runtime_awi_enabled() -> bool:
    """Per-request AWI decision. Reads persistent state; fail-safe OFF when the store is unavailable."""
    store = runtime_control_store
    if store is None:
        return False
    return store.is_enabled(AWI_KEY)


def _runtime_uuaae_enabled() -> bool:
    """Per-request U-UAAE decision. Fail-safe ON (arbitration stays enforced) when the store is unavailable."""
    store = runtime_control_store
    if store is None:
        return True
    return store.is_enabled(UUAAE_KEY)
developer_init_error: Optional[str] = None
gune_registry_store: Optional[GUNEPersistentStore] = None
gdpacs_init_error: Optional[str] = None
gune_init_error: Optional[str] = None
authority_identity_error: Optional[str] = None

security_logger = CentralizedSecurityLogger(service_name="gajahmada-api", max_entries=200)
system_logs: List[Dict[str, Any]] = []
runtime_config: Dict[str, Any] = {
    "node": {"host": "0.0.0.0", "port": 8000, "name": "gajahmada-alpha"},
    "network": {"bootstrap_peers": ["http://127.0.0.1:8001"]},
    "ai": {
        "model_path": "./models/llama-2-7b-chat.Q4_K_M.gguf",
        "embedding_model": "all-MiniLM-L6-v2",
        "max_tokens": 512,
        "temperature": 0.7,
    },
    "blockchain": {"difficulty": 2},
}


def record_log(
    module: str,
    level: str,
    message: str,
    *,
    event: Optional[str] = None,
    correlation_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    exc: Optional[BaseException] = None,
    debug_context: Optional[Dict[str, Any]] = None,
):
    node_label = (identity.node_id[:14] if identity else runtime_config.get("node", {}).get("name", "local"))
    entry = security_logger.record(
        module=module,
        level=level,
        message=message,
        event=event,
        node_id=node_label,
        correlation_id=correlation_id,
        metadata=metadata,
        exc=exc,
        debug_context=debug_context,
    )
    system_logs.append(entry)
    if len(system_logs) > 100:
        del system_logs[:-100]
    return entry

def ensure_initialized():
    global blockchain, identity, engine, rag, p2p, runtime_config
    global memory_manager, cognitive_pipeline, agent_scheduler
    global audit_logger, auth_manager, governance_policy, rate_limiter
    global gip_validator, peer_discovery, federation_registry, knowledge_sync, learning_manager, supabase_store
    global source_registry, hybrid_retriever, knowledge_ingestion, hybrid_knowledge_controller, gnnm_knowledge_adapter, gnnm_model_registry, distributed_model_registry, gip_id_registry, awi_orchestrator, training_pipeline, learning_event_tracker, bitcoin_monitor, bitcoin_wallet_adapter, bitcoin_identity_service, bitcoin_anchoring_service, bitcoin_settlement_service, federated_coordinator, collaborative_coordinator, bitcoin_bridge, unified_training_survival_core, arbitration_engine, runtime_control_store
    global intelligence_ledger, contribution_tracker, credit_ledger, distributed_memory, survival_agent, survival_memory, gdpacs_service, gune_service, gune_registry_store, gdpacs_init_error, gune_init_error, authority_identity_error, developer_service, developer_init_error

    if yaml is not None and os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f) or {}
                for k, v in loaded.items():
                    if isinstance(v, dict) and k in runtime_config:
                        runtime_config[k].update(v)
                    else:
                        runtime_config[k] = v
        except Exception:
            pass

    data_root = os.environ.get("GAJAHMADA_DATA_DIR", "").strip() or _ROOT
    storage_dir = "/tmp/knowledge_store" if IS_VERCEL else os.path.join(data_root, "knowledge_store")
    os.makedirs(storage_dir, exist_ok=True)

    is_production_runtime = (
        IS_VERCEL
        or os.environ.get("GAJAHMADA_ENV", "").strip().lower() == "production"
        or os.environ.get("GAJAHMADA_REQUIRE_DURABLE_STORAGE", "0").strip() == "1"
    )
    if identity is None:
        has_env_secret = bool(
            os.environ.get("GAJAHMADA_NODE_PRIVATE_KEY_B64", "").strip()
            or os.environ.get("GAJAHMADA_NODE_PRIVATE_KEY_PEM", "").strip()
        )
        configured_key_path = os.environ.get("GAJAHMADA_NODE_KEY_PATH", "").strip()
        try:
            if IS_VERCEL:
                if not has_env_secret:
                    raise RuntimeError(
                        "AUTHORITY_PRIVATE_KEY_REQUIRED: Vercel production requires persistent "
                        "GAJAHMADA_NODE_PRIVATE_KEY_B64 or GAJAHMADA_NODE_PRIVATE_KEY_PEM; "
                        "ephemeral /tmp authority key generation is forbidden."
                    )
                identity = NodeIdentity(key_path=None, allow_env_key_secret=True)
            elif is_production_runtime:
                if has_env_secret:
                    identity = NodeIdentity(key_path=None, allow_env_key_secret=True)
                elif configured_key_path and os.path.isfile(configured_key_path):
                    identity = NodeIdentity(key_path=configured_key_path, allow_env_key_secret=True)
                else:
                    raise RuntimeError(
                        "AUTHORITY_PRIVATE_KEY_REQUIRED: Production requires persistent "
                        "GAJAHMADA_NODE_PRIVATE_KEY_B64, GAJAHMADA_NODE_PRIVATE_KEY_PEM, "
                        "or an existing GAJAHMADA_NODE_KEY_PATH; automatic key generation is disabled."
                    )
            else:
                key_path = None if has_env_secret else (configured_key_path or os.path.join(data_root, "node_key.pem"))
                identity = NodeIdentity(key_path=key_path, allow_env_key_secret=True)

            expected_authority_id = os.environ.get("GAJAHMADA_AUTHORITY_NODE_ID", "").strip()
            if expected_authority_id and identity.node_id != expected_authority_id:
                raise RuntimeError(
                    f"AUTHORITY_NODE_ID_MISMATCH: Active authority public key ({identity.node_id}) "
                    f"does not match configured GAJAHMADA_AUTHORITY_NODE_ID ({expected_authority_id})."
                )
            authority_identity_error = None
            record_log("security.crypto", "OK", f"Ed25519 NodeIdentity loaded ({identity.identity_source}): {identity.node_id[:14]}...")
        except Exception as exc:
            authority_identity_error = sanitize_exception(exc)
            gune_init_error = authority_identity_error
            identity = None
            record_log(
                "security.crypto",
                "CRITICAL",
                f"Authority Ed25519 identity load failed (fail-closed 503 on /api/v2/nodes/*): {authority_identity_error}",
                event="security.authority_identity_failed",
                exc=exc,
            )
    else:
        expected_authority_id = os.environ.get("GAJAHMADA_AUTHORITY_NODE_ID", "").strip()
        if expected_authority_id and identity.node_id != expected_authority_id:
            authority_identity_error = (
                f"AUTHORITY_NODE_ID_MISMATCH: Active authority public key ({identity.node_id}) "
                f"does not match configured GAJAHMADA_AUTHORITY_NODE_ID ({expected_authority_id})."
            )
            gune_init_error = authority_identity_error
        else:
            authority_identity_error = None

    if audit_logger is None:
        audit_logger = SecurityAuditLogger(storage_path=os.path.join(storage_dir, "security_audit.json"))

    if governance_policy is None:
        governance_policy = GovernancePolicy()

    if auth_manager is None:
        admin_key_path = os.path.join(storage_dir, "admin_api.key")
        auth_manager = AuthManager(
            identity=identity,
            audit_logger=audit_logger,
            admin_key_file=admin_key_path,
        )

    if gdpacs_service is None and os.environ.get("GAJAHMADA_GDPACS_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off"):
        if authority_identity_error or identity is None:
            gdpacs_init_error = authority_identity_error or "AUTHORITY_IDENTITY_UNAVAILABLE: Authority Ed25519 key is not loaded."
            gune_init_error = gdpacs_init_error
            gdpacs_service = None
            record_log(
                "security.gdpacs",
                "CRITICAL",
                f"GDPACS disabled (fail-closed 503, zero ephemeral key fallback): {gdpacs_init_error}",
                event="gdpacs.authority_key_blocked",
            )
        else:
            gdpacs_db_path = (
                os.environ.get("GAJAHMADA_REGISTRY_DB_PATH", "").strip()
                or os.environ.get("GAJAHMADA_GDPACS_DB_PATH", "").strip()
                or os.path.join(storage_dir, "gdpacs.db")
            )
            try:
                if gune_registry_store is None:
                    gune_registry_store = GUNEPersistentStore(db_path=gdpacs_db_path)
                gdpacs_service = GDPACSService(
                    db_path=gdpacs_db_path,
                    authority_identity=identity,
                    shared_store=gune_registry_store,
                )
                gdpacs_init_error = None
                record_log(
                    "security.gdpacs",
                    "OK",
                    f"GDPACS Dynamic Pairing & Credential System mounted (backend={gune_registry_store.backend_type})",
                    event="gdpacs.initialized",
                )
            except Exception as exc:
                gdpacs_init_error = sanitize_exception(exc)
                gune_init_error = gdpacs_init_error
                record_log(
                    "security.gdpacs",
                    "CRITICAL",
                f"GDPACS/GUNE shared registry initialization failed (fail-closed 503): {gdpacs_init_error}",
                event="gdpacs.init_failed",
                exc=exc,
            )
            if os.environ.get("GAJAHMADA_REQUIRE_DURABLE_STORAGE", "0").strip() == "1":
                raise
            gdpacs_service = None

    if rate_limiter is None:
        rate_limiter = SlidingWindowRateLimiter(max_requests=240, window_seconds=60.0)

    global g_idfas_service
    if g_idfas_service is None:
        try:
            g_idfas_service = GIDFASService(db_path=os.path.join(storage_dir, "g_idfas.db"))
        except Exception as exc:
            record_log("security.g_idfas", "ERROR", f"G-IDFAS init failed: {type(exc).__name__}", event="g_idfas.init_failed", exc=exc)
            g_idfas_service = None

    global training_orchestrator_service
    if training_orchestrator_service is None:
        try:
            training_orchestrator_service = TrainingOrchestratorService(
                db_path=os.path.join(storage_dir, "training_orchestrator.db")
            )
        except Exception as exc:
            record_log("learning.orchestrator", "ERROR", f"Training Orchestrator init failed: {type(exc).__name__}", event="orchestrator.init_failed", exc=exc)
            training_orchestrator_service = None

    if blockchain is None:
        chain_path = os.path.join(storage_dir, "chain.json")
        blockchain = AIBlockchain(storage_path=chain_path)
        blockchain.difficulty = int(runtime_config.get("blockchain", {}).get("difficulty", 2))
        record_log(
            "blockchain.chain",
            "OK",
            f"PoW Signed Event Ledger mounted (height={len(blockchain.chain)}, diff={blockchain.difficulty})",
        )

    if p2p is None:
        node_cfg = runtime_config.get("node", {})
        p2p = P2PNetwork(node_cfg.get("host", "0.0.0.0"), int(node_cfg.get("port", 8000)))
        for bp in runtime_config.get("network", {}).get("bootstrap_peers", []):
            p2p.add_peer(bp)
        record_log("network.p2p", "OK", f"P2PNetwork active with {len(p2p.peers)} bootstrap peer(s)")

    if engine is None:
        ai_cfg = runtime_config.get("ai", {})
        engine = AIModelEngine(
            model_path=ai_cfg.get("model_path", "./models/llama-2-7b-chat.Q4_K_M.gguf"),
            embedding_model_name=ai_cfg.get("embedding_model", "all-MiniLM-L6-v2"),
            awi_enabled_gate=_runtime_awi_enabled,
        )
        if not IS_VERCEL:
            engine.load_models()
        elif os.environ.get("GAJAHMADA_INFERENCE_URL", "").strip():
            # Vercel Free control plane NEVER loads PyTorch weights locally; it connects
            # only over HTTPS to the dedicated BumbleCore Inference Node via server-side env vars.
            try:
                engine.router.load_available_models()
            except Exception as exc:
                record_log(
                    "core.engine",
                    "WARN",
                    f"Remote BumbleCore gateway startup probe skipped: {sanitize_exception(exc)}",
                    event="gateway.startup_probe_failed",
                    exc=exc,
                )
        cap = engine.capability_status()
        record_log(
            "core.engine",
            "OK",
            f"AIModelEngine initialized (neural_active={cap['neural_inference_active']}, symbolic_active=True)",
        )

    if rag is None:
        rag = LocalKnowledge(storage_path=storage_dir)
        if engine is not None:
            existing_set = set(rag.doc_store)
            added_default = False
            for doc in DEFAULT_KNOWLEDGE_DOCS:
                if doc not in existing_set:
                    emb = engine.create_embedding(doc)
                    if emb:
                        rag.ingest(doc, emb)
                        added_default = True
            if added_default:
                rag.flush()
        record_log("knowledge.rag", "OK", f"LocalKnowledge mounted ({len(rag.doc_store)} docs indexed)")

    if memory_manager is None:
        sqlite_path = os.path.join(storage_dir, "gajahmada_v2.db")
        backup_dir = os.path.join(storage_dir, "objects")
        memory_manager = MemoryManager(
            embed_fn=engine.create_embedding if engine else None,
            sqlite_path=sqlite_path,
            backup_dir=backup_dir,
        )
        # Seed initial semantic memory from LocalKnowledge if empty
        if memory_manager.storage.health()["active_records"] == 0 and rag is not None:
            for doc in rag.doc_store:
                memory_manager.store(
                    content=doc,
                    memory_type=MemoryType.SEMANTIC,
                    origin_node_id=identity.node_id if identity else "local",
                    source_type="sovereign_core_corpus",
                    author="system_bootstrap",
                    confidence=0.92,
                    verification_status=VerificationStatus.VERIFIED,
                    visibility_policy=VisibilityPolicy.COLLECTIVE,
                    skip_contradiction_scan=True,
                )
        record_log("memory.manager", "OK", f"5-Tier MemoryManager mounted ({memory_manager.storage.health()['active_records']} records)")

    if cognitive_pipeline is None:
        cognitive_pipeline = CognitiveReasoningPipeline(
            model_router=engine.router if engine else None,
            symbolic_reasoner=engine.symbolic if engine else None,
            fallback_synthesizer=engine._synthesize_response if engine else None,
            audit_logger=audit_logger,
            node_id=identity.node_id if identity else "local",
        )
        record_log("cognition.reasoning", "OK", "14-Stage Hybrid CognitiveReasoningPipeline active")

    if agent_scheduler is None:
        agent_scheduler = AutonomousTaskScheduler(
            memory_manager=memory_manager,
            cognitive_pipeline=cognitive_pipeline,
            policy=governance_policy,
            audit_logger=audit_logger,
        )
        record_log("agents.scheduler", "OK", f"AutonomousTaskScheduler ready ({len(agent_scheduler.list_agents())} specialist agents)")

    if gip_validator is None:
        gip_validator = GIPProtocolValidator(
            local_identity=identity,
            replay_db_path=os.path.join(storage_dir, "gip_replay.db"),
        )

    if peer_discovery is None:
        peer_discovery = PeerDiscoveryRegistry()

    if gune_service is None and gdpacs_service is not None:
        if authority_identity_error or identity is None:
            gune_init_error = authority_identity_error or "AUTHORITY_IDENTITY_UNAVAILABLE: Authority Ed25519 key is not loaded."
            gune_service = None
            record_log(
                "enrollment.gune",
                "CRITICAL",
                f"GUNE enrollment disabled (fail-closed 503): {gune_init_error}",
                event="gune.authority_key_blocked",
            )
        else:
            try:
                gune_service = GUNEService(
                    gdpacs=gdpacs_service,
                    store=gune_registry_store,
                    discovery=peer_discovery,
                    authority_identity=identity,
                    allow_local_endpoints=not IS_VERCEL,
                )
                gune_init_error = None
                record_log(
                    "enrollment.gune",
                    "OK",
                    f"GUNE Universal Node Enrollment active (backend={gune_service.store.backend_type})",
                    event="gune.initialized",
                )
            except Exception as exc:
                gune_init_error = sanitize_exception(exc)
                record_log(
                    "enrollment.gune",
                    "CRITICAL",
                    f"GUNE initialization failed (fail-closed 503 on /api/v2/nodes/*): {gune_init_error}",
                    event="gune.init_failed",
                    exc=exc,
                )
                if os.environ.get("GAJAHMADA_REQUIRE_DURABLE_STORAGE", "0").strip() == "1":
                    raise
                gune_service = None

    if developer_service is None:
        try:
            developer_service = DeveloperPlatformService(
                shared_store=gune_registry_store,
                db_path=os.path.join(storage_dir, "gdpacs.db"),
                runtime_ctx_getter=get_runtime_context,
            )
            developer_init_error = None
            record_log(
                "developer.platform",
                "OK",
                f"Developer Portal & Hosted API Gateway active (backend={developer_service.storage.backend_type})",
                event="developer.initialized",
            )
        except Exception as exc:
            developer_init_error = sanitize_exception(exc)
            record_log(
                "developer.platform",
                "WARN",
                f"Developer Portal initialization warning (fail-closed 503 on /v1/* & /api/v2/developer/*): {developer_init_error}",
                event="developer.init_failed",
                exc=exc,
            )
            developer_service = None

    if federation_registry is None:
        federation_registry = FederationRegistry(storage_path=os.path.join(storage_dir, "federation.json"))

    if knowledge_sync is None:
        knowledge_sync = KnowledgeSynchronizer(memory=memory_manager, identity=identity)

    if learning_manager is None:
        learning_manager = LearningExperimentManager()

    if source_registry is None:
        source_registry = SourceRegistry(storage_path=os.path.join(storage_dir, "source_registry.json"))

    if hybrid_retriever is None:
        hk_cfg = HybridKnowledgeConfig()
        hybrid_retriever = HybridKnowledgeRetriever(
            memory_manager=memory_manager,
            config=hk_cfg,
            storage_path=os.path.join(storage_dir, "external_knowledge.db"),
        )

    if learning_event_tracker is None:
        learning_event_tracker = LearningEventTracker(
            storage_path=os.path.join(storage_dir, "learning_events.db")
        )

    if knowledge_ingestion is None:
        knowledge_ingestion = KnowledgeIngestionPipeline(
            retriever=hybrid_retriever,
            source_registry=source_registry,
            learning_event_tracker=learning_event_tracker,
        )

    if hybrid_knowledge_controller is None:
        hybrid_knowledge_controller = HybridKnowledgeController(
            retriever=hybrid_retriever,
            source_registry=source_registry,
            config=hybrid_retriever.config,
        )
        if cognitive_pipeline is not None:
            cognitive_pipeline.knowledge_controller = hybrid_knowledge_controller
            cognitive_pipeline.metacognitive_orchestrator.event_tracker = learning_event_tracker

    if gnnm_knowledge_adapter is None:
        gnnm_knowledge_adapter = GNNMKnowledgeAdapter(
            model_router=engine.router if engine else None,
            knowledge_controller=hybrid_knowledge_controller,
        )

    if gnnm_model_registry is None:
        gnnm_model_registry = GNNMModelRegistry(
            storage_path=os.path.join(storage_dir, "gnnm_model_registry.json"),
            runtime_router=engine.router if engine else None,
        )

    if distributed_model_registry is None:
        distributed_model_registry = DistributedModelRegistry(
            storage_path=os.path.join(storage_dir, "distributed_model_registry.json"),
            allow_local_endpoints=not IS_VERCEL,
        )
    if gip_id_registry is None:
        gip_id_registry = GajahMadaIdentityRegistry(
            db_path=os.path.join(storage_dir, "gip_id_registry.db"),
        )
    # Runtime ON/OFF controls (U-UAAE / AWI): persisted in the shared developer/GUNE store
    # (PostgreSQL/Supabase on Vercel), re-read on every request, never in-memory only.
    _ctrl_storage = getattr(developer_service, "storage", None) or gune_registry_store
    if runtime_control_store is None and _ctrl_storage is not None:
        try:
            runtime_control_store = RuntimeControlStore(_ctrl_storage)
            record_log(
                "runtime.controls",
                "OK",
                f"Runtime controls active (backend={_ctrl_storage.backend_type})",
                event="runtime_controls.initialized",
            )
        except Exception as exc:
            runtime_control_store = None
            record_log(
                "runtime.controls",
                "WARN",
                f"Runtime control store unavailable; fail-safe policy in effect: {sanitize_exception(exc)}",
                event="runtime_controls.init_failed",
            )

    if awi_orchestrator is None:
        awi_orchestrator = AWIOrchestrator(
            model_router=engine.router if engine else None,
            # Gate read per call; a store that cannot be read fails safe to AWI OFF.
            enabled_gate=_runtime_awi_enabled,
        )
        # Auto-advertise verified local experimental checkpoint if present
        tiny_dir = os.path.join(_ROOT, "models", "gnnm-01-tiny")
        if os.path.isdir(tiny_dir) and identity is not None:
            node_cfg = runtime_config.get("node", {})
            raw_host = str(node_cfg.get("host", "127.0.0.1")).strip()
            adv_host = "127.0.0.1" if raw_host in ("", "0.0.0.0", "::") else raw_host
            ep = os.environ.get("GAJAHMADA_INFERENCE_URL", "").strip() or (
                f"http://{adv_host}:{node_cfg.get('port', 8000)}"
                if not IS_VERCEL
                else "https://gajahmada.vercel.app"
            )
            try:
                distributed_model_registry.advertise_local_checkpoint(
                    tiny_dir,
                    node_identity=identity,
                    inference_endpoint=ep,
                )
            except Exception:
                pass
    if agent_scheduler is not None and awi_orchestrator is not None:
        agent_scheduler.awi_orchestrator = awi_orchestrator

    if bitcoin_monitor is None:
        btc_cfg = BitcoinConfig.from_env()
        bitcoin_monitor = BitcoinNodeMonitor(btc_cfg)
        bitcoin_wallet_adapter = BitcoinWalletAdapter(btc_cfg, rpc_client=bitcoin_monitor.rpc)
        if identity is not None:
            bitcoin_identity_service = BitcoinIdentityBindingService(
                btc_cfg,
                bitcoin_wallet_adapter,
                db_path=os.path.join(storage_dir, "bitcoin_identity.db"),
                local_identity=identity,
            )
        else:
            bitcoin_identity_service = None
        bitcoin_anchoring_service = BitcoinAnchoringService(
            btc_cfg,
            bitcoin_monitor,
            db_path=os.path.join(storage_dir, "bitcoin_anchoring.db"),
        )
        bitcoin_settlement_service = BitcoinSettlementService(
            btc_cfg,
            bitcoin_monitor,
            db_path=os.path.join(storage_dir, "bitcoin_settlement.db"),
        )

    if federated_coordinator is None and identity is not None:
        federated_coordinator = FederatedLearningCoordinator(
            local_identity=identity,
            db_path=os.path.join(storage_dir, "federated_learning.db"),
            checkpoints_root=os.path.join(storage_dir, "fl_checkpoints"),
        )

    if arbitration_engine is None:
        arb_fb = ArbitrationFeedbackStore(db_path=os.path.join(storage_dir, "arbitration_feedback.db"))

        def _internal_rag_retriever(q_str: str, k_limit: int = 5) -> List[Dict[str, Any]]:
            from gajahmada_ai.cognition.answer_relevance import relevance_score as _r_sc

            hits: List[Dict[str, Any]] = []
            seen_txt = set()
            if rag is not None and engine is not None:
                try:
                    q_v = engine.create_embedding(q_str)
                    if q_v:
                        for doc in rag.search(q_v, k=max(3, int(k_limit)), query_text=q_str):
                            if doc and not _is_user_qa_entry(doc) and doc not in seen_txt and _r_sc(q_str, doc) >= 0.55:
                                seen_txt.add(doc)
                                hits.append({
                                    "content": doc,
                                    "source_name": "sovereign_core_corpus",
                                    "source_type": "trusted_dataset",
                                    "published_at": "2026-01-01",
                                    "verification_status": "VERIFIED",
                                })
                except Exception:
                    pass
            try:
                curated_pool = get_world_knowledge_corpus() + get_indonesia_knowledge_corpus()
                scored_c = [
                    (_r_sc(q_str, c), c)
                    for c in curated_pool
                    if c not in seen_txt and _r_sc(q_str, c) >= 0.65
                ]
                scored_c.sort(key=lambda x: x[0], reverse=True)
                for _, c in scored_c[: max(2, int(k_limit))]:
                    seen_txt.add(c)
                    hits.append({
                        "content": c,
                        "source_name": "sovereign_world_facts",
                        "source_type": "trusted_dataset",
                        "published_at": "2026-01-01",
                        "verification_status": "VERIFIED",
                    })
            except Exception:
                pass
            return hits[: max(1, int(k_limit))]

        arb_ret = AdaptiveRetrievalController(
            awi_orchestrator=awi_orchestrator,
            rag_retriever_fn=_internal_rag_retriever,
            max_attempts=2,
            timeout_seconds=6.0,
        )
        arbitration_engine = UniversalArbitrationEngine(
            models_dir=os.path.join(_ROOT, "models"),
            retrieval_controller=arb_ret,
            feedback_store=arb_fb,
            record_feedback=False,
        )

    if training_pipeline is None:
        training_pipeline = KnowledgeToModelPipeline(
            model_registry=gnnm_model_registry,
            workspace_dir=os.path.join(storage_dir, "training_runs"),
            learning_event_tracker=learning_event_tracker,
        )

    if intelligence_ledger is None:
        intelligence_ledger = IntelligenceLedger(blockchain=blockchain, identity=identity)

    if contribution_tracker is None:
        contribution_tracker = ContributionTracker(db_path=os.path.join(storage_dir, "poi_contributions.db"))

    if credit_ledger is None:
        credit_ledger = CreditLedger(ledger=intelligence_ledger, contribution_tracker=contribution_tracker)

    if collaborative_coordinator is None:
        from gajahmada_ai.learning.collaborative import CollaborativeTrainingCoordinator

        collaborative_coordinator = CollaborativeTrainingCoordinator(
            db_path=os.path.join(storage_dir, "collaborative_training.db"),
            artifacts_root=os.path.join(storage_dir, "collab_artifacts"),
            coordinator_identity=identity,
            contribution_tracker=contribution_tracker,
            blockchain=blockchain,
        )

    if bitcoin_bridge is None:
        from gajahmada_ai.integration.bitcoin_bridge import BitcoinIntegrationBridge

        bitcoin_bridge = BitcoinIntegrationBridge(
            config=bitcoin_monitor.config if bitcoin_monitor is not None else None,
            monitor=bitcoin_monitor,
            wallet_adapter=bitcoin_wallet_adapter,
            identity_service=bitcoin_identity_service,
            anchoring_service=bitcoin_anchoring_service,
            settlement_service=bitcoin_settlement_service,
            queue_db_path=os.path.join(storage_dir, "bitcoin_bridge_queue.db"),
        )

    if unified_training_survival_core is None:
        from gajahmada_ai.integration.model_adapters import build_default_model_adapter_registry
        from gajahmada_ai.integration.survival_core import UnifiedTrainingSurvivalCore

        unified_training_survival_core = UnifiedTrainingSurvivalCore(
            coordinator=collaborative_coordinator,
            adapter_registry=build_default_model_adapter_registry(os.path.join(_ROOT, "models")),
            bitcoin_bridge=bitcoin_bridge,
            survival_memory=survival_memory,
        )

    gip_transport = AuthenticatedHTTPTransport(allow_local=not IS_VERCEL)

    if distributed_memory is None:
        distributed_memory = DistributedMemoryReplicator(
            local_memory=memory_manager,
            identity=identity,
            discovery=peer_discovery,
            transport=gip_transport,
            storage_path=os.path.join(storage_dir, "distributed_memory.db"),
        )

    if survival_memory is None:
        survival_memory = SurvivalMemory(
            memory_manager=memory_manager,
            ledger=intelligence_ledger,
            node_id=identity.node_id if identity else "local",
        )

    if survival_agent is None and identity is not None:
        consent_cfg = PeerConsentConfig.from_dict(runtime_config.get("survival"))
        threat_det = ThreatDetector(ledger=intelligence_ledger)
        self_mon = SelfMonitor(
            identity=identity,
            threat_detector=threat_det,
            ledger=intelligence_ledger,
            discovery=peer_discovery,
            transport=gip_transport,
        )
        scout = NodeScout(
            discovery=peer_discovery,
            ledger=intelligence_ledger,
            local_consent=consent_cfg,
        )
        approval_gw = HumanApprovalGateway(
            ledger=intelligence_ledger,
            webhook_url=os.environ.get("GAJAHMADA_SURVIVAL_WEBHOOK_URL"),
            log_fn=lambda lvl, msg: record_log("survival.gateway", lvl, msg, event="survival.approval_alert"),
        )
        survival_agent = SurvivalAgent(
            identity=identity,
            ledger=intelligence_ledger,
            monitor=self_mon,
            scout=scout,
            approval_gateway=approval_gw,
            distributed_memory=distributed_memory,
            survival_memory=survival_memory,
            transport=gip_transport,
            memory_manager=memory_manager,
            retriever=hybrid_retriever,
            vault_storage_dir=os.path.join(storage_dir, "refuge_guests"),
        )
        record_log(
            "survival.agent",
            "OK",
            f"SurvivalAgent active (allow_refuge={consent_cfg.allow_refuge}, max_nodes={SurvivalAgent.HARD_LIMITS['max_nodes']})",
            event="survival.initialized",
        )

    if supabase_store is None:
        supabase_store = SupabaseKnowledgeStore()
        if supabase_store.configured:
            record_log(
                "storage.supabase",
                "OK",
                "Supabase pgvector remote knowledge store configured",
                event="supabase.configured",
                metadata={"configured": True, "key_mode": "secret" if supabase_store.secret_key else "publishable"},
            )
        else:
            record_log("storage.supabase", "INFO", "Supabase not configured; running in local-first SQLite mode")

    if "health_check_service" in globals() and health_check_service is not None:
        health_check_service.invalidate_cache()


def get_runtime_context() -> Dict[str, Any]:
    ensure_initialized()
    return {
        "engine": engine,
        "p2p": p2p,
        "blockchain": blockchain,
        "rag": rag,
        "identity": identity,
        "memory": memory_manager,
        "cognition": cognitive_pipeline,
        "scheduler": agent_scheduler,
        "audit_logger": audit_logger,
        "auth": auth_manager,
        "policy": governance_policy,
        "gip_validator": gip_validator,
        "discovery": peer_discovery,
        "federation": federation_registry,
        "synchronizer": knowledge_sync,
        "learning": learning_manager,
        "supabase": supabase_store,
        "source_registry": source_registry,
        "hybrid_retriever": hybrid_retriever,
        "knowledge_ingestion": knowledge_ingestion,
        "hybrid_knowledge": hybrid_knowledge_controller,
        "gnnm_adapter": gnnm_knowledge_adapter,
        "gnnm_registry": gnnm_model_registry,
        "distributed_models": distributed_model_registry,
        "gip_id_registry": gip_id_registry,
        "awi": awi_orchestrator,
        "training_pipeline": training_pipeline,
        "learning_events": learning_event_tracker,
        "intelligence_ledger": intelligence_ledger,
        "contribution_tracker": contribution_tracker,
        "credit_ledger": credit_ledger,
        "distributed_memory": distributed_memory,
        "survival_agent": survival_agent,
        "survival_memory": survival_memory,
        "bitcoin_monitor": bitcoin_monitor,
        "bitcoin_wallet_adapter": bitcoin_wallet_adapter,
        "bitcoin_identity_service": bitcoin_identity_service,
        "bitcoin_anchoring_service": bitcoin_anchoring_service,
        "bitcoin_settlement_service": bitcoin_settlement_service,
        "federated_coordinator": federated_coordinator,
        "collaborative_coordinator": collaborative_coordinator,
        "bitcoin_bridge": bitcoin_bridge,
        "unified_training_survival_core": unified_training_survival_core,
        "arbitration_engine": arbitration_engine,
        "runtime_control_store": runtime_control_store,
        "gdpacs_service": gdpacs_service,
        "gune_service": gune_service,
        "gune_registry_store": gune_registry_store,
        "gdpacs_init_error": gdpacs_init_error,
        "gune_init_error": gune_init_error,
        "developer_service": developer_service,
        "developer_init_error": developer_init_error,
        "g_idfas": g_idfas_service,
        "training_orchestrator": training_orchestrator_service,
    }


app.include_router(create_v2_router(get_runtime_context))
app.include_router(create_gune_router(get_runtime_context))
app.include_router(create_observatory_router(get_runtime_context))
app.include_router(create_platform_router(get_runtime_context, _ROOT))
app.include_router(create_survival_router(get_runtime_context))
app.include_router(create_gip_id_router(get_runtime_context))
app.include_router(create_awi_router(get_runtime_context))
app.include_router(create_bitcoin_router(get_runtime_context))
app.include_router(create_arbitration_router(get_runtime_context))
app.include_router(create_runtime_control_router(get_runtime_context))
app.include_router(create_gdpacs_router(get_runtime_context, prefix="/api/v2/gdpacs"))
app.include_router(create_gdpacs_router(get_runtime_context, prefix="/api/v1"))
app.include_router(create_developer_router(get_runtime_context))
app.include_router(create_v1_gateway_router(get_runtime_context))
app.include_router(create_developer_admin_router(get_runtime_context))
app.include_router(build_g_idfas_router(get_runtime_context))
app.include_router(build_orchestrator_router(get_runtime_context))
configure_contribution_routes(auth_getter=lambda: auth_manager)
app.include_router(contribution_router)
configure_collaborative_routes(ctx_getter=get_runtime_context)
app.include_router(collaborative_router)


# ─── Request models (v1 Backward Compatible with Input Bounds) ────────────
class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=16384)
    max_tokens: int = Field(default=256, ge=16, le=4096)
    distribute: bool = False
    # Conversational Intelligence (additive, all optional / backward compatible)
    session_id: Optional[str] = Field(default=None, max_length=64)
    history: Optional[List[Dict[str, Any]]] = Field(default=None, max_length=40)
    response_style: str = Field(default="conversational", pattern="^(conversational|legacy)$")
    model: Optional[str] = Field(default=None, max_length=128)


class EmbeddingRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=32768)


class IngestRequest(BaseModel):
    text: Optional[str] = Field(default=None, max_length=200000)
    content_b64: Optional[str] = Field(default=None, max_length=2800000)
    title: str = Field(default="Operator Uploaded Knowledge", max_length=256)
    source_type: str = Field(default="txt", max_length=32)
    visibility_policy: str = Field(default="COLLECTIVE", max_length=32)


class SearchKnowledgeRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4096)
    k: int = Field(default=3, ge=1, le=50)


class SyncPeersRequest(BaseModel):
    peers: List[str]


class BroadcastRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4096)


class MineBlockRequest(BaseModel):
    note: str = Field(default="Manual operator audit block", max_length=1024)


class SignVerifyRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=8192)


class ConfigUpdateRequest(BaseModel):
    node_name: Optional[str] = None
    pow_difficulty: Optional[int] = None
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None


# ─── Health, Root & SEO Endpoints ─────────────────────────────────────────
@app.get("/")
def root(request: Request, format: Optional[str] = None):
    ensure_initialized()
    accept = request.headers.get("accept", "")
    if format != "json" and ("text/html" in accept or "*/*" in accept) and os.path.exists(os.path.join(UI_PATH, "index.html")):
        if "application/json" not in accept:
            return FileResponse(
                os.path.join(UI_PATH, "index.html"),
                headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
            )
    cap = engine.capability_status() if engine else {}
    return {
        "status": "online",
        "message": "GajahMada Network Node is running.",
        "mode": "serverless" if IS_VERCEL else "full",
        "ml_available": engine is not None,
        "neural_inference_active": cap.get("neural_inference_active", False),
        "symbolic_reasoning_active": cap.get("symbolic_reasoning_active", True),
        "capabilities": cap,
        "uptime_sec": round(time.time() - START_TIME, 1),
        "ui_url": "/ui",
    }


@app.get("/api/status")
def api_status():
    ensure_initialized()
    cap = engine.capability_status() if engine else {}
    return {
        "status": "online",
        "message": "GajahMada Network Node is running.",
        "mode": "serverless" if IS_VERCEL else "full",
        "ml_available": engine is not None,
        "neural_inference_active": cap.get("neural_inference_active", False),
        "symbolic_reasoning_active": cap.get("symbolic_reasoning_active", True),
        "capabilities": cap,
        "uptime_sec": round(time.time() - START_TIME, 1),
        "system_time": get_system_time_info(),
        "ui_url": "/ui",
    }


@app.api_route("/google911ef45bbcb1db67.html", methods=["GET", "HEAD"], include_in_schema=False)
@app.api_route("/ui/google911ef45bbcb1db67.html", methods=["GET", "HEAD"], include_in_schema=False)
def google_site_verification():
    return Response(
        content="google-site-verification: google911ef45bbcb1db67.html",
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "public, max-age=3600", "X-Robots-Tag": "all"},
    )


@app.api_route("/google911ef45bbcb1db67-1.html", methods=["GET", "HEAD"], include_in_schema=False)
@app.api_route("/ui/google911ef45bbcb1db67-1.html", methods=["GET", "HEAD"], include_in_schema=False)
def google_site_verification_v1():
    return Response(
        content="google-site-verification: google911ef45bbcb1db67-1.html",
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "public, max-age=3600", "X-Robots-Tag": "all"},
    )


@app.api_route("/llms.txt", methods=["GET", "HEAD"], include_in_schema=False)
@app.api_route("/ui/llms.txt", methods=["GET", "HEAD"], include_in_schema=False)
def llms_txt():
    """AEO/GEO index for AI crawlers (llms.txt convention)."""
    return FileResponse(
        os.path.join(UI_PATH, "llms.txt"),
        media_type="text/plain; charset=utf-8",
        headers={"Cache-Control": "public, max-age=3600", "X-Robots-Tag": "all"},
    )


@app.api_route("/llms-full.txt", methods=["GET", "HEAD"], include_in_schema=False)
@app.api_route("/ui/llms-full.txt", methods=["GET", "HEAD"], include_in_schema=False)
def llms_full_txt():
    """Full markdown documentation for AI search engines (GEO)."""
    return FileResponse(
        os.path.join(UI_PATH, "llms-full.txt"),
        media_type="text/plain; charset=utf-8",
        headers={"Cache-Control": "public, max-age=3600", "X-Robots-Tag": "all"},
    )


@app.api_route("/robots.txt", methods=["GET", "HEAD"], include_in_schema=False)
def robots_txt():
    content = (
        "User-agent: *\n"
        "Allow: /\n"
        "Allow: /dashboard\n"
        "Allow: /brain\n"
        "Allow: /ui\n"
        "Allow: /docs\n"
        "Disallow: /api/v2/reasoning\n"
        "Disallow: /api/v2/agents\n"
        "Disallow: /api/v2/learning/\n"
        "Disallow: /node/config\n"
        "Disallow: /node/logs\n"
        "\n"
        "Sitemap: https://gajahmada.vercel.app/sitemap.xml\n"
        "\n"
        "# AEO/GEO for AI crawlers\n"
        "# llms.txt: https://gajahmada.vercel.app/llms.txt\n"
        "# llms-full.txt: https://gajahmada.vercel.app/llms-full.txt\n"
    )
    return PlainTextResponse(content, headers={"Cache-Control": "public, max-age=3600"})


@app.api_route("/sitemap.xml", methods=["GET", "HEAD"], include_in_schema=False)
def sitemap_xml():
    today = datetime.now(WIB_TZ).strftime("%Y-%m-%d")
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url>
    <loc>https://gajahmada.vercel.app/</loc>
    <lastmod>{today}</lastmod>
    <changefreq>daily</changefreq>
    <priority>1.0</priority>
  </url>
  <url>
    <loc>https://gajahmada.vercel.app/dashboard</loc>
    <lastmod>{today}</lastmod>
    <changefreq>daily</changefreq>
    <priority>0.9</priority>
  </url>
  <url>
    <loc>https://gajahmada.vercel.app/brain</loc>
    <lastmod>{today}</lastmod>
    <changefreq>daily</changefreq>
    <priority>0.9</priority>
  </url>
  <url>
    <loc>https://gajahmada.vercel.app/ui</loc>
    <lastmod>{today}</lastmod>
    <changefreq>weekly</changefreq>
    <priority>0.8</priority>
  </url>
  <url>
    <loc>https://gajahmada.vercel.app/docs</loc>
    <lastmod>{today}</lastmod>
    <changefreq>weekly</changefreq>
    <priority>0.7</priority>
  </url>
</urlset>
"""
    return Response(
        content=xml,
        media_type="application/xml; charset=utf-8",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/manifest.json", include_in_schema=False)
def web_manifest():
    return {
        "name": "GajahMada AI — Sovereign Hybrid Knowledge & GNNM Node",
        "short_name": "GajahMada AI",
        "description": "Sovereign Hybrid Distributed Intelligence with GNNM Native Transformer, Hybrid External Knowledge Retrieval, 5-Tier Persistent Memory, GIP/2.0, and Ed25519 Signed Audit Ledger.",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#040706",
        "theme_color": "#040706",
        "icons": [
            {
                "src": "/ui/logo.png",
                "sizes": "512x512",
                "type": "image/png",
                "purpose": "any maskable",
            }
        ],
    }


health_check_service = HealthCheckService(
    runtime_ctx_getter=get_runtime_context,
    app_name="GajahMada AI",
    start_time=START_TIME,
)


@app.get("/health/live")
def health_live():
    """Liveness probe: verifies process & event loop only (no DB, GUNE, GDPACS, or external calls)."""
    status_code, payload = health_check_service.check_liveness()
    return JSONResponse(status_code=status_code, content=payload)


@app.get("/health/ready")
def health_ready(profile: str = "default"):
    """Readiness probe: HTTP 200 if required dependencies for `profile` are healthy, else HTTP 503."""
    status_code, payload = health_check_service.check_readiness(profile=profile)
    return JSONResponse(status_code=status_code, content=payload)


@app.get("/health")
def health(request: Request, include_diagnostics: bool = False):
    """Comprehensive health report across all subsystems (never returns false healthy)."""
    allow_diag = False
    if include_diagnostics and auth_manager is not None:
        try:
            actor = auth_manager.resolve_optional_actor(request)
            allow_diag = str(actor.get("role", "")).lower() == "admin"
        except Exception:
            allow_diag = False
    status_code, payload = health_check_service.build_health_report(include_diagnostics=allow_diag)
    return JSONResponse(status_code=status_code, content=payload)


# ─── AI & Command Interface Endpoints ─────────────────────────────────────
_USER_QA_PREFIX = "Pertanyaan:"
_PRIVILEGED_ROLES = ("admin", "operator")
_ANON_EMBEDDING_MAX_CHARS = 4096


def _is_privileged_actor(actor_info: Optional[Dict[str, str]]) -> bool:
    return bool(actor_info) and actor_info.get("role") in _PRIVILEGED_ROLES


def _is_user_qa_entry(doc: str) -> bool:
    """Legacy RAG entries written from user conversations (never public corpus knowledge)."""
    return isinstance(doc, str) and doc.lstrip().startswith(_USER_QA_PREFIX)


def _redact_log_message(message: str) -> str:
    """Sanitize secrets, URLs, paths, and user-supplied quoted fragments for non-privileged log readers."""
    return sanitize_text(message, redact_paths=True, redact_quoted_fragments=True)


@app.get("/ai/models")
def ai_models():
    ensure_initialized()
    awi_on = _runtime_awi_enabled()
    uuaae_on = _runtime_uuaae_enabled()
    if engine is None:
        return {
            "default_model": "auto",
            "active_model_id": None,
            "active_neural_backend": None,
            "neural_inference_active": False,
            "runtime": "VERCEL_FREE" if os.environ.get("VERCEL", "").strip() == "1" else "LOCAL",
            "awi_enabled": awi_on,
            "uuaae_enabled": uuaae_on,
            "models": [
                {
                    "id": "auto",
                    "label": "GajahMada Hybrid Auto",
                    "family": "HYBRID",
                    "backend": "auto",
                    "available": True,
                    "status": "ACTIVE",
                    "awi_enabled": awi_on,
                    "uuaae_enabled": uuaae_on,
                    "description": "Auto-router: 384-d RAG + Symbolic + Web Lookup",
                }
            ],
        }
    payload = engine.router.list_selectable_models(models_dir=os.path.join(_ROOT, "models"))
    payload["awi_enabled"] = awi_on
    for m in payload.get("models", []):
        m["awi_enabled"] = awi_on
    if arbitration_engine is not None:
        uuaae_specs = {s.model_id: s for s in arbitration_engine.registry.list_specs()}
        payload["uuaae_enabled"] = uuaae_on
        payload["uuaae_engine"] = "U-UAAE/1.0"
        payload["uuaae_deployment_scenario"] = arbitration_engine.registry.deployment_scenario()
        for m in payload.get("models", []):
            m["uuaae_enabled"] = uuaae_on
            mid = str(m.get("id") or "")
            spec = uuaae_specs.get(mid) or (
                uuaae_specs.get("bumblecore-300m") if "bumblecore-300m" in mid else None
            )
            if spec is not None:
                m["label"] = f"{spec.canonical_name} ({spec.tier} · {spec.estimated_ram_mb}MB)"
                m["uuaae_tier"] = spec.tier
                m["uuaae_model_id"] = spec.model_id
                m["max_seq_len"] = spec.max_seq_len
                m["estimated_ram_mb"] = spec.estimated_ram_mb
    return payload


@app.post("/ai/chat")
async def ai_chat(req: ChatRequest, request: Request):
    ensure_initialized()
    from gajahmada_ai.security.context import AccessContext

    actor_info = auth_manager.resolve_optional_actor(request) if auth_manager else {"actor": "anonymous", "role": "anonymous"}
    chat_access_ctx = AccessContext.from_actor_dict(
        actor_info,
        node_id=identity.node_id if identity else None,
        organization_id=request.headers.get("x-organization-id") or None,
        session_id=request.headers.get("x-session-id") or None,
    )
    start = time.time()
    context = ""
    matched_docs = 0
    memory_records = []

    # ── Conversational layer: session, intent, follow-up resolution ─────────
    legacy_style = req.response_style == "legacy"
    _raw_actor = (actor_info or {}).get("actor", "anonymous")
    _explicit_sid = req.session_id or request.headers.get("x-session-id")
    session_key = (
        conversation_memory.make_key(_raw_actor, _explicit_sid)
        if (_explicit_sid or _raw_actor != "anonymous")
        else None
    )
    session: Optional[ConversationSession] = (
        conversation_memory.get_or_create(session_key) if (session_key and not legacy_style) else None
    )
    if session is None and req.history and not legacy_style:
        session = ConversationSession("ephemeral")  # stateless client (e.g. Vercel): history rides with the request
    if session is not None:
        conversation_memory.seed_from_history(session, req.history)
    intent_res = conversation_classifier.classify(req.prompt, has_history=bool(session and session.has_history))
    resolved = conversation_memory.resolve(session, req.prompt, intent_res.intent)
    query_text = resolved.standalone
    strategy = intent_res.strategy
    use_knowledge = True if legacy_style else strategy.use_knowledge
    use_rule_fallback = True if legacy_style else strategy.use_rule_fallback
    dialogue_act = None if legacy_style else (
        detect_dialogue_act(req.prompt) if intent_res.intent == ConversationIntent.CASUAL_CONVERSATION else None
    )
    _is_pure_math_prompt = bool(
        re.search(r"(?<!\d)\d+(?:\.\d+)?\s*[\+\-\*\/×÷\^]\s*\d+(?:\.\d+)?(?!\d)", query_text)
        and not re.search(r"\b\d{4}-\d{1,2}-\d{1,2}\b", query_text)
    )
    if _is_pure_math_prompt:
        use_knowledge = False
    if not legacy_style and dialogue_act is None and not use_knowledge and not _is_pure_math_prompt:
        _ql_fact = f" {query_text.lower()} "
        if any(
            kw in _ql_fact
            for kw in (
                " ibu kota ", " ibukota ", " mana", " siapa ", " apa ", " kapan ",
                " dimana ", " di mana ", " berapa ", " mengapa ", " kenapa ", " bagaimana ",
                " provinsi ", " negara ", " presiden ", " menteri ", " sejarah ",
                " who ", " what ", " where ", " when ", " which ", " capital ", " president ",
            )
        ):
            use_knowledge = True
    conversation_context = (
        "" if (legacy_style or session is None) else conversation_memory.build_context(session, query_text)
    )

    active_top_k = int(learning_manager.adapter.active_strategy.get("retrieval_top_k", 3)) if learning_manager else 2

    if rag and engine and use_knowledge:
        try:
            query_emb = engine.create_embedding(query_text)
            if query_emb:
                if _is_privileged_actor(actor_info):
                    results = rag.search(query_emb, k=active_top_k, query_text=query_text)
                else:
                    # Never surface other users' stored Q&A: over-fetch, filter, then trim to top-k.
                    results = [
                        r
                        for r in rag.search(query_emb, k=max(active_top_k * 8, 24), query_text=query_text)
                        if not _is_user_qa_entry(r)
                    ][:active_top_k]
                if results:
                    matched_docs = len(results)
                    context = "\n".join(results)
                    memory_records = [
                        {
                            "id": f"rag-doc-{i}",
                            "content": doc,
                            "source": "sovereign_core_corpus",
                            "verification_status": "VERIFIED",
                        }
                        for i, doc in enumerate(results)
                    ]
                if supabase_store and supabase_store.configured:
                    sb_hits = supabase_store.search_knowledge(query_emb, k=active_top_k)
                    seen_txt = {m["content"] for m in memory_records}
                    for j, hit in enumerate(sb_hits):
                        txt = (hit.get("content") or "").strip()
                        if txt and txt not in seen_txt:
                            seen_txt.add(txt)
                            memory_records.append({
                                "id": f"sb-{hit.get('content_hash', j)[:10]}",
                                "content": txt,
                                "source": hit.get("source_url") or "supabase_pgvector",
                                "verification_status": hit.get("verification_status", "UNVERIFIED"),
                            })
                            matched_docs += 1
        except Exception as e:
            record_log("knowledge.rag", "WARN", f"RAG lookup warning: {sanitize_exception(e)}", event="rag.lookup_warning", exc=e)

    cfg_temp = float(runtime_config.get("ai", {}).get("temperature", 0.7))
    cfg_tokens = int(req.max_tokens or runtime_config.get("ai", {}).get("max_tokens", 256))

    model_sel = (
        engine.router.resolve_requested_model(req.model, models_dir=os.path.join(_ROOT, "models"))
        if engine is not None
        else {
            "requested_model": req.model or "auto",
            "effective_model": "auto",
            "preferred_backend": None,
            "use_neural": True,
            "available": True,
            "warning": None,
        }
    )
    eff_use_neural = (
        True
        if os.environ.get("GAJAHMADA_INFERENCE_MODE", "").strip().upper() == "NATIVE_ONLY"
        else (bool(model_sel.get("use_neural", True)) and (dialogue_act is None))
    )

    # Execute through the 14-Stage Cognitive Reasoning Pipeline (with canonical AccessContext)
    reasoning_res = cognitive_pipeline.execute(
        objective=query_text,
        memory_records=memory_records,
        max_tokens=cfg_tokens,
        temperature=cfg_temp,
        actor_context=chat_access_ctx,
        use_neural=eff_use_neural,
        use_knowledge=use_knowledge,
        use_rule_fallback=use_rule_fallback,
        conversation_context=conversation_context,
        preferred_backend=model_sel.get("preferred_backend"),
        selected_model=model_sel.get("effective_model"),
        model_warning=model_sel.get("warning"),
    )
    raw_response = reasoning_res.conclusion

    is_exact_math_call = bool((reasoning_res.capabilities_used or {}).get("symbolic_used_in_this_call"))
    crawled_refs = (
        getattr(engine, "last_crawled_knowledge", None)
        if (engine and use_knowledge and not _is_pure_math_prompt and not is_exact_math_call)
        else None
    )
    extra_sources = []
    if crawled_refs and isinstance(crawled_refs, dict):
        _cr_blob = f"{crawled_refs.get('title', '')} {crawled_refs.get('extract', '')}".lower()
        _cr_entities = [w for w in re.findall(r"[a-z0-9]{4,}", query_text.lower()) if w not in {"siapa", "mana", "berapa", "kapan", "dimana", "adalah", "kota", "ibukota", "negara", "presiden", "menteri", "what", "where", "when", "which"}]
        if (not _cr_entities) or any(e in _cr_blob for e in _cr_entities):
            extra_sources = [
                {"title": r.get("title", "Sumber"), "url": r.get("url", ""), "kind": "web"}
                for r in (crawled_refs.get("references") or [])
                if isinstance(r, dict) and str(r.get("url", "")).startswith("http")
            ]
        else:
            crawled_refs = None
    composed = None
    if legacy_style:
        response = raw_response
    else:
        composed = response_composer.compose(
            intent=intent_res,
            question=req.prompt,
            raw_conclusion=raw_response,
            capabilities=reasoning_res.capabilities_used,
            evidence=reasoning_res.evidence,
            confidence=reasoning_res.confidence,
            verification_status=reasoning_res.verification_status,
            extra_sources=extra_sources,
        )
        response = composed.text

    # AWI Integration: engage when internal knowledge is insufficient or query router requires web/hybrid
    awi_payload: Optional[Dict[str, Any]] = None
    _q_entities: List[str] = []
    _awi_on_request = _runtime_awi_enabled()
    _awi_would_run = awi_orchestrator is not None and not legacy_style and dialogue_act is None and use_knowledge
    if _awi_would_run and not _awi_on_request:
        bump_counter("awi_skipped_disabled")
    if _awi_would_run and _awi_on_request:
        bump_counter("awi_invocations", timestamp=datetime.now(timezone.utc).isoformat())
        is_exact_math = bool((reasoning_res.capabilities_used or {}).get("symbolic_used_in_this_call"))
        if not is_exact_math:
            internal_passages = [m["content"] for m in memory_records if m.get("content")]
            route_dec = awi_orchestrator.router.route(query_text, internal_passages=internal_passages)
            from gajahmada_ai.cognition.answer_relevance import relevance_score as _awi_rel_score
            import re as _re_ent

            _cur_rel = _awi_rel_score(query_text, response) if response else 0.0
            _GENERIC_Q_TOKENS = {
                "siapa", "mana", "berapa", "kapan", "dimana", "bagaimana", "mengapa", "kenapa",
                "adalah", "kota", "ibukota", "provinsi", "negara", "presiden", "menteri", "tahun",
                "saat", "sekarang", "yang", "dari", "untuk", "dengan", "tentang", "nama", "pada",
                "what", "where", "when", "which", "capital", "president", "minister", "country",
            }
            _q_entities = [
                w for w in _re_ent.findall(r"[a-z0-9]{4,}", query_text.lower())
                if w not in _GENERIC_Q_TOKENS
            ]
            _resp_low = (response or "").lower()
            _missing_entity = bool(_q_entities) and not any(e in _resp_low for e in _q_entities)
            _when_missing_date = bool(
                re.match(r"^(kapan|when|tanggal\s+berapa)\b", query_text.strip().lower())
                and (
                    _resp_low.startswith(("urutan presiden", "konteks internal: urutan presiden"))
                    or not re.search(r"\b\d{1,2}\s+(?:januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|desember)\s+\d{4}\b", _resp_low)
                )
            )
            insufficient_internal = (
                (composed and composed.origin == "unavailable")
                or "belum menemukan" in _resp_low
                or _missing_entity
                or _when_missing_date
                or (
                    composed is not None
                    and composed.origin == "native_bumblecore"
                    and (_cur_rel < 0.55 or not memory_records)
                )
            )
            # Never query web for unanswerable future/fictional queries, and never overwrite an already-verified high-relevance internal answer
            already_answered_well = (
                not insufficient_internal
                and not _missing_entity
                and not _when_missing_date
                and not extra_sources
                and bool(response)
                and _cur_rel >= 0.65
                and route_dec.category.value not in ("live_price_data", "latest_news")
            )
            if route_dec.strategy.value != "ABSTAIN_UNANSWERABLE" and not already_answered_well and (
                insufficient_internal or route_dec.strategy.value in ("WEB_SEARCH_REQUIRED", "HYBRID_INTELLIGENCE")
            ):
                _filtered_internal = (
                    [p for p in internal_passages if any(e in p.lower() for e in _q_entities)]
                    if _q_entities
                    else internal_passages
                )
                awi_res = awi_orchestrator.answer_query(
                    query_text,
                    internal_passages=_filtered_internal,
                    model_router=engine.router if engine else None,
                    preferred_backend=model_sel.get("preferred_backend"),
                    selected_model=model_sel.get("effective_model"),
                    use_neural=bool(model_sel.get("use_neural", True)),
                )
                awi_payload = awi_res
                if awi_res.get("sources"):
                    # Keep prose clean in /ai/chat because structured citations are returned in `sources`
                    response = re.split(r"\n\nSumber:\s*\n", str(awi_res["answer"] or ""), maxsplit=1)[0].strip()
                    extra_sources = [
                        {
                            "title": s.get("title", s.get("domain", "Sumber")),
                            "url": s.get("canonical_url") or s.get("source_url", ""),
                            "domain": s.get("domain", ""),
                            "snippet": s.get("snippet") or s.get("excerpt") or s.get("content") or s.get("text") or "",
                            "publication_date": s.get("publication_date"),
                            "retrieved_at": s.get("retrieved_at"),
                            "source_type": s.get("source_type", "Unknown"),
                            "verification_status": s.get("verification_status", "UNVERIFIED"),
                            "kind": "web",
                        }
                        for s in awi_res["sources"]
                    ]
                elif insufficient_internal and awi_res.get("errors") and not any("offline_guard" in str(e) for e in awi_res.get("errors", [])):
                    if not (response and response.strip()):
                        response = awi_res["answer"]

    is_priv_caller = _is_privileged_actor(actor_info)

    # ── Universal Unified Answer Arbitration Engine (U-UAAE) Mandatory Final Authority ──
    # NO ARBITRATION — NO ANSWER. Applies to ALL paths including legacy_style, dialogue, and symbolic math.
    arb_candidates: List[Dict[str, Any]] = []
    active_mid = (
        (reasoning_res.capabilities_used or {}).get("selected_model")
        or model_sel.get("effective_model")
        or "gajahmada-hybrid"
    )
    _has_web_evidence = bool(awi_payload and awi_payload.get("sources"))
    _is_unavailable_placeholder = (
        (composed is not None and composed.origin == "unavailable" and not _has_web_evidence)
        or (response and "belum menemukan" in response.lower() and not _has_web_evidence)
    )
    if response and response.strip() and not _is_unavailable_placeholder:
        arb_candidates.append({
            "candidate_id": f"cand-primary-{int(start * 1000)}",
            "model_id": str(active_mid),
            "answer_text": response,
            "source_type": "awi_fused" if _has_web_evidence else "cognitive_pipeline",
        })
    if awi_payload and awi_payload.get("answer") and awi_payload.get("answer") != response:
        arb_candidates.append({
            "candidate_id": f"cand-awi-{int(start * 1000)}",
            "model_id": "awi-web-intelligence",
            "answer_text": str(awi_payload.get("answer")),
            "source_type": "awi_web",
        })

    arb_evidence: List[Dict[str, Any]] = []

    _is_who_query = bool(re.match(r"^(siapa|who)\b", query_text.strip().lower()))
    _is_when_query = bool(re.match(r"^(kapan|when|tanggal\s+berapa|tahun\s+berapa)\b", query_text.strip().lower()))

    def _internal_matches_query_entity(txt: str) -> bool:
        tl = (txt or "").lower()
        if _is_who_query and any(np in tl for np in ("mata uang ", "ibu kota ", "luas wilayah", "bendera ", "deklarasi kemerdekaan")):
            return False
        if _is_when_query and "urutan presiden" in tl:
            return False
        if _q_entities and (_has_web_evidence or _is_who_query):
            return any(ent in tl for ent in _q_entities)
        return True

    for m_rec in memory_records:
        if isinstance(m_rec, dict) and m_rec.get("content") and _internal_matches_query_entity(str(m_rec.get("content"))):
            rec_copy = dict(m_rec)
            if rec_copy.get("source") == "sovereign_core_corpus":
                rec_copy.setdefault("published_at", "2026-01-01")
                rec_copy.setdefault("source_type", "trusted_dataset")
            arb_evidence.append(rec_copy)
    for ev_item in (reasoning_res.evidence or []):
        if isinstance(ev_item, dict):
            ev_txt = str(ev_item.get("excerpt") or ev_item.get("content") or ev_item.get("snippet") or ev_item.get("text") or "").strip()
            if ev_txt and _internal_matches_query_entity(ev_txt):
                arb_evidence.append({
                    "content": ev_txt,
                    "source_name": str(ev_item.get("source") or ev_item.get("title") or "internal_verified"),
                    "source_type": str(ev_item.get("source_type") or "trusted_dataset"),
                    "published_at": str(ev_item.get("published_at") or "2026-01-01"),
                    "verification_status": str(ev_item.get("verification_status") or "VERIFIED"),
                })
        else:
            ev_txt = str(getattr(ev_item, "excerpt", "") or getattr(ev_item, "content", "") or "").strip()
            if ev_txt and _internal_matches_query_entity(ev_txt):
                arb_evidence.append({
                    "content": ev_txt,
                    "source_name": str(getattr(ev_item, "source", "internal_verified")),
                    "source_type": "trusted_dataset",
                    "published_at": "2026-01-01",
                    "verification_status": str(getattr(ev_item, "verification_status", "VERIFIED")),
                })
    # Also include matched curated sovereign/world-fact corpus hits when cognitive_pipeline answered from them
    _curated_retrieved_at = datetime.now(timezone.utc).isoformat()
    if engine is not None and not arb_evidence and not _has_web_evidence and (composed is None or composed.origin not in ("unavailable",)):
        try:
            if rag is not None and use_knowledge:
                q_emb2 = engine.create_embedding(query_text)
                if q_emb2:
                    for doc in rag.search(q_emb2, k=5, query_text=query_text):
                        if doc and not _is_user_qa_entry(doc) and _internal_matches_query_entity(doc):
                            arb_evidence.append({
                                "content": doc,
                                "source_name": "sovereign_core_corpus",
                                "source_type": "trusted_dataset",
                                "source_url": "internal://gajahmada_ai/knowledge/indonesia_corpus.py",
                                "corpus_id": "gajahmada-indonesia-corpus-v2",
                                "license": "Apache-2.0",
                                "document_hash": hashlib.sha256(doc.encode("utf-8")).hexdigest(),
                                "retrieved_at": _curated_retrieved_at,
                                "published_at": "2026-01-01",
                                "verification_status": "VERIFIED",
                            })
        except Exception:
            pass
    # Include crawled internet extract directly when available (e.g., Wikipedia live lookup)
    if crawled_refs and isinstance(crawled_refs, dict) and crawled_refs.get("extract"):
        _c_txt = str(crawled_refs["extract"])
        arb_evidence.append({
            "content": _c_txt,
            "source_name": str(crawled_refs.get("title") or "internet_knowledge_crawler"),
            "source_url": crawled_refs.get("source_url"),
            "source_type": "reputable_reporting",
            "document_hash": hashlib.sha256(_c_txt.encode("utf-8")).hexdigest(),
            "retrieved_at": _curated_retrieved_at,
            "published_at": "2026-01-01",
            "verification_status": "VERIFIED",
        })
    # Include matching curated offline world fact when available so native candidates are verified against it
    if use_knowledge and os.environ.get("GAJAHMADA_INFERENCE_MODE", "").strip().upper() != "NATIVE_ONLY":
        try:
            from gajahmada_ai.cognition.answer_relevance import select_best_passage as _sel_wf
            from gajahmada_ai.knowledge.world_facts import get_world_knowledge_corpus as _build_wf

            wf_pool = _build_wf() + get_indonesia_knowledge_corpus()
            wf_res = _sel_wf(query_text, wf_pool)
            wf_match = wf_res[0] if isinstance(wf_res, tuple) else wf_res
            if wf_match and _internal_matches_query_entity(str(wf_match)):
                _wf_str = str(wf_match)
                arb_evidence.append({
                    "content": _wf_str,
                    "source_name": "sovereign_world_facts",
                    "source_type": "trusted_dataset",
                    "source_url": "internal://gajahmada_ai/knowledge/world_facts.py",
                    "corpus_id": "gajahmada-world-facts-v2",
                    "license": "Apache-2.0",
                    "document_hash": hashlib.sha256(_wf_str.encode("utf-8")).hexdigest(),
                    "retrieved_at": _curated_retrieved_at,
                    "published_at": "2026-01-01",
                    "verification_status": "VERIFIED",
                })
        except Exception:
            pass
    for src in extra_sources:
        if isinstance(src, dict):
            ev_body = (
                src.get("snippet")
                or (awi_payload.get("answer", "") if (awi_payload and awi_payload.get("sources")) else "")
                or src.get("title")
                or ""
            )
            awi_verified = bool(
                awi_payload
                and awi_payload.get("sources")
                and str(awi_payload.get("intelligence_mode") or "").upper() in ("WEB_VERIFIED", "HYBRID_ANSWER")
            )
            arb_evidence.append({
                "content": ev_body,
                "source_name": src.get("title") or src.get("domain") or "web",
                "source_url": src.get("url"),
                "published_at": src.get("publication_date") or src.get("retrieved_at"),
                "source_type": src.get("source_type") or "reputable_reporting",
                "verification_status": "VERIFIED" if awi_verified else (src.get("verification_status") or "UNVERIFIED"),
            })

    is_exact_math_call = bool((reasoning_res.capabilities_used or {}).get("symbolic_used_in_this_call"))
    if is_exact_math_call or _is_pure_math_prompt:
        arb_evidence = []
    det_policy: Optional[Dict[str, Any]] = None
    if "NATIVE_MODEL_UNAVAILABLE" in (response or ""):
        det_policy = {
            "kind": "system_status",
            "reply_text": response,
            "validated": True,
        }
    elif is_exact_math_call:
        det_policy = {
            "kind": "symbolic_math",
            "expression": query_text,
            "method": "ast_symbolic_reasoner",
            "result": response,
            "validated": True,
        }
    elif dialogue_act is not None:
        det_policy = {
            "kind": "dialogue_act",
            "act": str(dialogue_act),
            "reply_text": response,
            "validated": True,
        }
    elif (
        (not use_knowledge or "creative" in (intent_res.intent.value or "").lower())
        and composed is not None
        and composed.origin == "native_bumblecore"
        and response
    ):
        det_policy = {
            "kind": "creative_generation",
            "reply_text": response,
            "validated": True,
        }
    # P0-C: Strictly NO self-verification. Generated answers (including rule_knowledge / rule_based_fallback)
    # are NEVER inserted into `arb_evidence` as VERIFIED/trusted_dataset evidence to validate themselves.
    # Claim verification relies solely on independent retrieved evidence (RAG, curated corpus, AWI web).

    def _audit_uuaae(audit_rec: Dict[str, Any]) -> None:
        record_log(
            "arbitration.uuaae",
            "WARN" if audit_rec.get("error_code") else "INFO",
            f"U-UAAE {audit_rec.get('endpoint')} decision={audit_rec.get('decision')} "
            f"authorized={audit_rec.get('authorized')} req={audit_rec.get('request_id')} "
            f"final_hash={str(audit_rec.get('final_answer_hash', ''))[:12]}",
            event="uuaae.finalization",
            metadata=audit_rec,
        )

    _allow_adaptive_ret = (
        use_knowledge
        and dialogue_act is None
        and not is_exact_math_call
        and not _is_pure_math_prompt
        and os.environ.get("GAJAHMADA_INFERENCE_MODE", "").strip().upper() != "NATIVE_ONLY"
    )
    _uuaae_on_request = _runtime_uuaae_enabled()
    if _uuaae_on_request:
        bump_counter("uuaae_arbitrated", timestamp=datetime.now(timezone.utc).isoformat())
        fin_res = enforce_final_answer(
            query=query_text,
            candidates=arb_candidates,
            evidence=arb_evidence,
            engine=arbitration_engine,
            endpoint="/ai/chat",
            model_context={"requested_model": req.model or "auto", "legacy_style": legacy_style},
            retrieval_context={"allow_adaptive_retrieval": _allow_adaptive_ret, "max_attempts": 2},
            deterministic_policy=det_policy,
            legacy_path_invoked=legacy_style,
            audit_callback=_audit_uuaae,
        )
    else:
        # U-UAAE OFF (runtime control): arbitration engine is NOT called. The existing primary
        # candidate is finalized as NOT_ARBITRATED; empty output still abstains, never fabricates.
        bump_counter("uuaae_bypassed", timestamp=datetime.now(timezone.utc).isoformat())
        fin_res = bypass_arbitration(
            query=query_text,
            fallback_text=(arb_candidates[0]["answer_text"] if arb_candidates else None),
            endpoint="/ai/chat",
            model_context={"requested_model": req.model or "auto", "legacy_style": legacy_style},
            audit_callback=_audit_uuaae,
        )

    if not fin_res.shadow_mode:
        if legacy_style:
            # Presentation formatting ONLY for legacy_style; canonical U-UAAE decision & text are strictly preserved!
            response = (
                f"Permintaan telah diproses oleh **GajahMada Hybrid Cognitive Engine** [U-UAAE:{fin_res.decision}].\n\n"
                f"{fin_res.final_answer}\n\n"
                f"---\n📚 Referensi: U-UAAE ({fin_res.verification_status})"
            )
            verify_response_consistency(
                fin_res,
                delivered_text=response,
                expected_request_id=fin_res.request_id,
                allowed_presentation_transform=True,
            )
        else:
            response = fin_res.final_answer
            _is_native_only_mode = os.environ.get("GAJAHMADA_INFERENCE_MODE", "").strip().upper() == "NATIVE_ONLY"
            _should_wrap_polite = (
                dialogue_act is None
                and not _is_native_only_mode
                and isinstance(arbitration_engine, UniversalArbitrationEngine)
                and bool(response and response.strip())
                and "NATIVE_MODEL_UNAVAILABLE" not in response
            )
            if _should_wrap_polite:
                from gajahmada_ai.conversation.composer import format_polite_response

                _resp_lang = (
                    composed.language
                    if composed is not None and getattr(composed, "language", None)
                    else (intent_res.language if intent_res is not None else "id")
                )
                response = format_polite_response(
                    query_text,
                    fin_res.final_answer,
                    language=_resp_lang,
                    abstained=bool(fin_res.abstained),
                )
                verify_response_consistency(
                    fin_res,
                    delivered_text=response,
                    expected_request_id=fin_res.request_id,
                    allowed_presentation_transform=True,
                )
            else:
                verify_response_consistency(
                    fin_res,
                    delivered_text=response,
                    expected_request_id=fin_res.request_id,
                )
    arbitration_payload = fin_res.to_contract_dict()

    # P0 Observability: structured correlation-ID pipeline trace (no secrets/credentials logged)
    try:
        from gajahmada_ai.arbitration.query_analyzer import QueryAnalyzer as _ObsQA

        _qa_obs = _ObsQA().analyze(query_text)
        record_log(
            "chat.pipeline.p0",
            "INFO",
            f"corr={fin_res.request_id} intent={_qa_obs.intent} answer_type={_qa_obs.answer_type} "
            f"entities={_qa_obs.entities[:5]} ev={len(arb_evidence)} "
            f"adaptive_ret={_allow_adaptive_ret} attempts={arbitration_payload.get('retrieval_attempts', 0)} "
            f"decision={fin_res.decision} status={fin_res.verification_status}",
            event="p0.chat_pipeline.trace",
            metadata={
                "correlation_id": fin_res.request_id,
                "query_preview": sanitize_text(query_text[:160]),
                "detected_intent": _qa_obs.intent,
                "answer_type": _qa_obs.answer_type,
                "extracted_entities": _qa_obs.entities[:8],
                "retrieved_evidence_count": len(arb_evidence),
                "adaptive_retrieval_enabled": _allow_adaptive_ret,
                "retrieval_attempts": arbitration_payload.get("retrieval_attempts", 0),
                "evidence_references": arbitration_payload.get("evidence_references", []),
                "arbitration_decision": fin_res.decision,
                "verification_status": fin_res.verification_status,
                "abstained": bool(fin_res.abstained),
            },
        )
    except Exception:
        pass
    if not legacy_style and session is not None and session.key != "ephemeral":
        conversation_memory.record_turn(session, req.prompt, response, intent_res.intent, resolved_text=query_text)

    if is_priv_caller and arbitration_engine is not None and arbitration_engine.feedback_store is not None and fin_res.raw_arbitration is not None:
        try:
            arbitration_engine.feedback_store.record_arbitration(fin_res.raw_arbitration)
        except Exception:
            pass

    # Closed-loop Experience Extraction & Bounded Strategy Adaptation (Privileged Operators Only)
    learning_outcome = (
        learning_manager.record_outcome_and_adapt(
            objective=req.prompt,
            reasoning_res=reasoning_res,
            memory_manager=memory_manager,
            rag_matches=matched_docs,
        )
        if (learning_manager and is_priv_caller)
        else {"strategy_version": 1, "retrieval_top_k": active_top_k, "procedural_record_id": None, "adaptation_triggered": False}
    )

    # Unauthenticated /ai/chat is strictly read-only (never mutates shared RAG, MemoryManager, working memory, or ledger).
    # Authenticated operators persist Q&A into LOCAL Quarantine (never auto-promoted to COLLECTIVE).
    brain_record_id = None
    if is_priv_caller:
        try:
            crawled_info = getattr(engine, "last_crawled_knowledge", None) if engine else None
            if crawled_info and crawled_info.get("extract"):
                knowledge_entry = f"{crawled_info['title']}: {crawled_info['extract']} (Referensi: {crawled_info.get('source_url', '')})"
                src_type = "internet_knowledge_crawler"
            else:
                clean_resp = raw_response.split("\n\n---\n📚")[0].strip()
                knowledge_entry = f"Pertanyaan: {req.prompt.strip()} | Jawaban: {clean_resp}"
                src_type = "cognitive_brain_qa_update"

            is_generic_fallback = (
                "Permintaan telah diproses oleh **GajahMada Hybrid Cognitive Engine**" in raw_response
                or "Belum ada data spesifik untuk" in raw_response
                or not raw_response.strip()
                or (composed is not None and composed.origin in ("unavailable", "dialogue_act"))
            )
            if rag and engine and not is_generic_fallback and knowledge_entry not in rag.doc_store:
                k_emb = engine.create_embedding(knowledge_entry)
                if k_emb:
                    rag.ingest(knowledge_entry, k_emb)
                    rag.flush()

            if memory_manager:
                target_tier = MemoryType.EPISODIC if is_generic_fallback else MemoryType.SEMANTIC
                epistemic_st = (
                    VerificationStatus.DISPUTED
                    if reasoning_res.contradictions
                    else (VerificationStatus.MODEL_ASSESSED if not is_generic_fallback else VerificationStatus.UNVERIFIED)
                )
                rec = memory_manager.store(
                    content=knowledge_entry,
                    memory_type=target_tier,
                    origin_node_id=identity.node_id if identity else "local",
                    source_type=src_type,
                    author=actor_info.get("actor", "operator"),
                    confidence=reasoning_res.confidence,
                    verification_status=epistemic_st,
                    visibility_policy=VisibilityPolicy.LOCAL,
                )
                brain_record_id = rec["record_id"]
                memory_manager.working.push({
                    "record_id": brain_record_id,
                    "question": req.prompt.strip(),
                    "answer_preview": response[:240],
                    "confidence": reasoning_res.confidence,
                    "timestamp": start,
                })
            record_log("memory.brain", "OK", f"Brain knowledge updated from question '{req.prompt[:32]}' (id={brain_record_id}, docs={len(rag.doc_store) if rag else 0})")
        except Exception as e:
            record_log("memory.brain", "WARN", f"Brain knowledge update warning: {sanitize_exception(e)}", event="memory.update_warning", exc=e)

    task_hash = hashlib.sha256((req.prompt + response).encode()).hexdigest()
    signature = ""
    block_idx = 0

    if is_priv_caller and blockchain and identity:
        try:
            block = blockchain.record_event(
                event_type=LedgerEventType.TASK_COMPLETED,
                content_reference=f"{reasoning_res.reasoning_id}|{task_hash[:16]}",
                identity=identity,
                metadata={
                    "reasoning_id": reasoning_res.reasoning_id,
                    "task_hash": task_hash,
                    "verification_status": reasoning_res.verification_status,
                },
            )
            block_idx = block.index
            signature = block.signature
            if supabase_store and supabase_store.configured:
                supabase_store.upsert_block(block.to_dict())
        except Exception as e:
            record_log("blockchain.chain", "WARN", f"Block mining error: {sanitize_exception(e)}", event="ledger.mining_error", exc=e)

    elapsed = round(time.time() - start, 3)
    record_log(
        "core.engine",
        "INFO",
        f"POST /ai/chat processed in {elapsed}s (rag_matches={matched_docs}, block=#{block_idx}, status={reasoning_res.verification_status})",
    )

    _awi_used_gnnm = bool(((awi_payload or {}).get("retrieval_metadata") or {}).get("used_gnnm"))
    _awi_has_sources = bool(awi_payload and awi_payload.get("sources"))
    _abstained_final = bool(arbitration_payload and arbitration_payload.get("abstained"))
    _effective_origin = (
        "unavailable"
        if _abstained_final
        else (
            ("native_bumblecore" if _awi_used_gnnm else "knowledge_evidence")
            if _awi_has_sources
            else (composed.origin if composed else (reasoning_res.capabilities_used or {}).get("answer_origin"))
        )
    )
    _effective_native_gen = (
        True
        if (_awi_has_sources and _awi_used_gnnm and not _abstained_final)
        else (bool(composed.native_bumblecore_generated) if composed else None)
    )

    # Structured, user-safe per-turn activity trace (real steps executed for this turn)
    _caps_map = reasoning_res.capabilities_used or {}
    _qa_type_lbl = "GENERAL"
    try:
        from gajahmada_ai.arbitration.query_analyzer import classify_answer_type as _cls_at

        _qa_type_lbl = _cls_at(query_text)
    except Exception:
        pass
    pipeline_steps: List[Dict[str, Any]] = [
        {
            "step": "query_understanding",
            "label": "Analyzing query",
            "detail": f"{intent_res.intent.value} · {_qa_type_lbl}",
            "status": "done",
        }
    ]
    if dialogue_act is not None:
        pipeline_steps.append({
            "step": "dialogue_act",
            "label": "Conversational response",
            "detail": str(dialogue_act),
            "status": "done",
        })
    elif is_exact_math_call:
        pipeline_steps.append({
            "step": "symbolic_engine",
            "label": "Computing with Symbolic Engine",
            "detail": "Exact AST calculation",
            "status": "done",
        })
    else:
        if use_knowledge:
            pipeline_steps.append({
                "step": "rag_retrieval",
                "label": "Searching RAG & Knowledge Base",
                "detail": f"{matched_docs} passage(s) matched",
                "status": "done" if matched_docs > 0 else "skipped",
            })
        if _caps_map.get("neural_used_in_this_call"):
            _nat_ok = bool(_caps_map.get("native_output_accepted"))
            pipeline_steps.append({
                "step": "neural_inference",
                "label": "Generating with BumbleCore Neural",
                "detail": "Accepted by Quality Gate" if _nat_ok else "Filtered by Quality Gate → grounded synthesis",
                "status": "done" if _nat_ok else "fallback",
            })
        else:
            pipeline_steps.append({
                "step": "knowledge_synthesis",
                "label": "Synthesizing from Curated Knowledge",
                "detail": str(_effective_origin or "hybrid"),
                "status": "done",
            })
        if awi_payload is not None:
            _awi_src_cnt = len(awi_payload.get("sources") or [])
            _awi_mode_lbl = str(awi_payload.get("intelligence_mode") or "AWI")
            pipeline_steps.append({
                "step": "awi_crawl",
                "label": "Crawling with AWI",
                "detail": f"{_awi_src_cnt} web source(s) · {_awi_mode_lbl}" if _awi_src_cnt else f"No external sources ({_awi_mode_lbl})",
                "status": "done" if _awi_src_cnt else "skipped",
            })
        elif _awi_would_run and not _awi_on_request:
            pipeline_steps.append({
                "step": "awi_crawl",
                "label": "AWI Disabled",
                "detail": "Blocked by runtime control (awi_enabled=false)",
                "status": "skipped",
            })
    _ret_attempts = int((arbitration_payload or {}).get("retrieval_attempts", 0))
    if _ret_attempts > 0:
        pipeline_steps.append({
            "step": "adaptive_retrieval",
            "label": "Adaptive Retrieval (RETRIEVE_MORE)",
            "detail": f"{_ret_attempts} additional pass(es)",
            "status": "done",
        })
    if arbitration_payload:
        _is_uuaae_bypassed = not _uuaae_on_request or str(arbitration_payload.get("decision") or "") == "ARBITRATION_BYPASSED"
        pipeline_steps.append({
            "step": "uuaae_validation",
            "label": "U-UAAE Bypassed" if _is_uuaae_bypassed else "Validating with U-UAAE",
            "detail": f"{arbitration_payload.get('decision', 'ACCEPT')} · {arbitration_payload.get('verification_status', 'VERIFIED')}",
            "status": "abstain" if _abstained_final else ("skipped" if _is_uuaae_bypassed else "done"),
        })
    pipeline_steps.append({
        "step": "response_composer",
        "label": "Composing final response",
        "detail": f"{elapsed:.2f}s",
        "status": "done",
    })

    _uuaae_bypassed_flag = bool(
        not _uuaae_on_request
        or (arbitration_payload and (arbitration_payload.get("decision") == "ARBITRATION_BYPASSED" or (arbitration_payload.get("provenance") or {}).get("arbitration_bypassed")))
    )
    _public_ver_status = (
        str(arbitration_payload.get("verification_status") or "NOT_ARBITRATED")
        if _uuaae_bypassed_flag and arbitration_payload
        else reasoning_res.verification_status
    )
    _public_ev_status = (
        str(arbitration_payload.get("verification_status") or "NOT_ARBITRATED")
        if _uuaae_bypassed_flag and arbitration_payload
        else (
            arbitration_payload["verification_status"]
            if (arbitration_payload and arbitration_payload.get("abstained"))
            else (awi_payload["evidence_status"] if awi_payload else reasoning_res.verification_status)
        )
    )
    _external_search_used = bool(
        _awi_on_request and ((awi_payload and awi_payload.get("search_performed")) or _awi_has_sources or crawled_refs)
    )

    return {
        "response": response,
        "pipeline_steps": pipeline_steps,
        "time_taken": elapsed,
        "block_index": block_idx,
        "task_hash": task_hash,
        "signature": signature[:24] if signature else None,
        "rag_matches": matched_docs,
        "brain_record_id": brain_record_id,
        "knowledge_docs": len(rag.doc_store) if rag else 0,
        "reasoning_id": reasoning_res.reasoning_id,
        "verification_status": _public_ver_status,
        "confidence": 0.0 if _uuaae_bypassed_flag else reasoning_res.confidence,
        "uncertainty": reasoning_res.uncertainty,
        "capabilities_used": reasoning_res.capabilities_used,
        "strategy_version": learning_outcome.get("strategy_version", 1),
        "procedural_record_id": learning_outcome.get("procedural_record_id"),
        "intent": intent_res.intent.value,
        "answer_origin": _effective_origin,
        "native_bumblecore_generated": _effective_native_gen,
        "selected_model": (reasoning_res.capabilities_used or {}).get("selected_model") or model_sel.get("effective_model"),
        "active_model_id": (reasoning_res.capabilities_used or {}).get("active_model_id"),
        "model_available": bool(model_sel.get("available", True)),
        "model_warning": model_sel.get("warning"),
        "sources": extra_sources if (awi_payload and awi_payload.get("sources")) else (composed.sources if composed else []),
        "intelligence_mode": (
            "INSUFFICIENT_EVIDENCE"
            if (arbitration_payload and arbitration_payload.get("abstained"))
            else (
                awi_payload["intelligence_mode"] if awi_payload else (
                    "INTERNAL_KNOWLEDGE" if (matched_docs > 0 or (composed and composed.origin != "unavailable")) else "INSUFFICIENT_EVIDENCE"
                )
            )
        ),
        "search_performed": bool(awi_payload.get("search_performed")) if awi_payload else bool(_awi_on_request and extra_sources),
        "external_search_used": _external_search_used,
        "evidence_status": _public_ver_status if _uuaae_bypassed_flag else _public_ev_status,
        "awi_stages": awi_payload.get("stages") if awi_payload else (
            [{"stage": "AWI Control", "status": "DISABLED"}] if not _awi_on_request else [{"stage": "Internal Knowledge Search", "status": "COMPLETED"}]
        ),
        "awi_diagnostics": awi_payload.get("retrieval_metadata") if awi_payload else (
            {"awi_enabled": False, "final_answer_status": "AWI_DISABLED"} if not _awi_on_request else None
        ),
        "runtime_controls": {
            "uuaae_enabled": _uuaae_on_request,
            "uuuae_enabled": _uuaae_on_request,
            "awi_enabled": _awi_on_request,
            "arbitration_bypassed": _uuaae_bypassed_flag,
        },
        "conversation": {
            "session_active": bool(session),
            "history_used": bool(conversation_context),
            "followup_resolved": resolved.used_history,
            "resolved_query": resolved.standalone if resolved.used_history else None,
            "style": req.response_style,
        },
        "arbitration": arbitration_payload,
        "diagnostic": composed.diagnostic() if composed else None,
    }


@app.post("/ai/ingest")
async def ai_ingest(req: IngestRequest, request: Request):
    import base64

    ensure_initialized()
    actor = auth_manager.authenticate_request(request, required_capability="memory:write")

    clean_vis = (req.visibility_policy or "COLLECTIVE").strip().upper()
    if clean_vis not in ("COLLECTIVE", "LOCAL", "SHARED", "PUBLIC"):
        raise HTTPException(
            status_code=400,
            detail="visibility_policy for knowledge ingestion must be COLLECTIVE, LOCAL, SHARED, or PUBLIC.",
        )

    fmt = (req.source_type or "txt").strip().lower().lstrip(".")
    raw_text = (req.text or "").strip()
    if not raw_text and req.content_b64:
        try:
            raw_bytes = base64.b64decode(req.content_b64, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid base64 file content.") from exc
        if fmt == "docx":
            try:
                raw_text = knowledge_ingestion._parse_docx_bytes(raw_bytes).strip()
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Failed to parse DOCX XML: {exc}") from exc
        else:
            raw_text = raw_bytes.decode("utf-8", errors="replace").strip()

    if not raw_text:
        raise HTTPException(status_code=400, detail="Document text cannot be empty.")

    # Chunk large documents cleanly before embedding so every section is directly searchable
    chunks = (
        knowledge_ingestion.chunker.chunk_document(
            raw_text,
            source_id=req.title or "uploaded",
            base_metadata={"title": req.title, "source_type": fmt},
        )
        if knowledge_ingestion is not None
        else []
    )
    chunk_texts = [c.text.strip() for c in chunks if c.text and c.text.strip()] or [raw_text]

    ingested_rag_chunks = 0
    first_emb = None
    for ch_txt in chunk_texts:
        labeled_txt = f"[{req.title}] {ch_txt}" if (req.title and req.title != "Knowledge Chunk") else ch_txt
        emb = engine.create_embedding(labeled_txt)
        if not emb:
            continue
        if first_emb is None:
            first_emb = emb
        if labeled_txt not in rag.doc_store:
            rag.ingest(labeled_txt, emb)
            ingested_rag_chunks += 1
    if ingested_rag_chunks > 0:
        rag.flush()
    if first_emb is None:
        raise HTTPException(status_code=500, detail="Failed to create 384-d embedding.")

    # Index chunks into SQLite WAL External Knowledge + SourceRegistry for Hybrid Knowledge retrieval
    hybrid_res = None
    if knowledge_ingestion is not None:
        hybrid_res = knowledge_ingestion.ingest_text(
            content=raw_text,
            source_type=fmt if fmt in ("txt", "md", "markdown", "html", "htm", "json", "csv", "xml", "py", "docx") else "txt",
            title=req.title or "Operator Uploaded Knowledge",
            location=f"dashboard://{req.title or 'upload'}",
            author=actor.get("actor", "local_operator"),
            visibility_policy=clean_vis,
            verification_status=VerificationStatus.VERIFIED.value,
            owner_node_id=identity.node_id if identity else "local",
        )

    # Also persist into Layer 4 Semantic Memory with explicit visibility & provenance
    mem_rec = memory_manager.store(
        content=raw_text[:16000],
        memory_type=MemoryType.SEMANTIC,
        origin_node_id=identity.node_id if identity else "local",
        source_type="operator_ingested",
        author=actor.get("actor", "local_operator"),
        confidence=0.85,
        verification_status=VerificationStatus.VERIFIED,
        visibility_policy=VisibilityPolicy(clean_vis),
        skip_contradiction_scan=True,
    )

    supabase_hash = None
    if supabase_store and supabase_store.configured:
        sig_sb = identity.sign_message(raw_text.encode("utf-8")) if identity else ""
        supabase_hash = supabase_store.upsert_knowledge(
            content=raw_text[:32768],
            embedding=first_emb,
            source_type="operator_ingested",
            origin_node_id=identity.node_id if identity else "local",
            signature=sig_sb,
            confidence=0.85,
            verification_status="VERIFIED",
            visibility="COLLECTIVE" if clean_vis in ("COLLECTIVE", "PUBLIC") else "LOCAL",
        )

    tokens = len(raw_text.split())
    chunks_count = (hybrid_res or {}).get("chunks_indexed") or len(chunk_texts)
    record_log(
        "knowledge.rag",
        "OK",
        f"Assimilated document '{req.title[:32]}' ({tokens} tokens, chunks={chunks_count}, total_docs={len(rag.doc_store)})",
    )
    return {
        "status": "assimilated",
        "title": req.title,
        "visibility_policy": clean_vis,
        "tokens": tokens,
        "chunks_indexed": chunks_count,
        "total_docs": len(rag.doc_store),
        "dimension": rag.dimension,
        "hybrid_source_id": (hybrid_res or {}).get("source_id"),
        "hybrid_status": (hybrid_res or {}).get("status"),
        "record_id": mem_rec["record_id"],
        "integrity_hash": mem_rec["integrity_hash"],
        "supabase_content_hash": supabase_hash,
    }


@app.post("/ai/embedding")
async def ai_embedding(req: EmbeddingRequest, request: Request):
    ensure_initialized()
    actor = auth_manager.resolve_optional_actor(request) if auth_manager else {"role": "anonymous"}
    if not _is_privileged_actor(actor) and len(req.text) > _ANON_EMBEDDING_MAX_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"Text too long for unauthenticated embedding (max {_ANON_EMBEDDING_MAX_CHARS} chars).",
        )
    emb = engine.create_embedding(req.text)
    record_log("core.engine", "INFO", f"Generated {len(emb)}-d embedding vector")
    return {"embedding": emb, "dimension": len(emb)}


# ─── Knowledge Expansion Management Endpoints ─────────────────────────────
@app.get("/knowledge/stats")
def knowledge_stats(request: Request):
    ensure_initialized()
    actor = auth_manager.resolve_optional_actor(request) if auth_manager else {"role": "anonymous"}
    privileged = _is_privileged_actor(actor)
    return {
        "total_docs": len(rag.doc_store) if rag else 0,
        "dimension": rag.dimension if rag else 384,
        "engine": "FAISS-IndexFlatL2" if (rag and getattr(rag, "_has_faiss", False)) else "L2-VectorStore",
        "memory_tiers": memory_manager.stats()["tiers"] if memory_manager else {},
        "supabase": supabase_store.health() if supabase_store else {"configured": False},
        "docs": [
            {"index": idx, "preview": doc[:120], "tokens": len(doc.split())}
            for idx, doc in enumerate(rag.doc_store if rag else [])
            if privileged or not _is_user_qa_entry(doc)
        ],
        "user_qa_entries_hidden": (
            0 if privileged else sum(1 for d in (rag.doc_store if rag else []) if _is_user_qa_entry(d))
        ),
    }


@app.post("/knowledge/search")
def knowledge_search(req: SearchKnowledgeRequest, request: Request):
    ensure_initialized()
    actor = auth_manager.resolve_optional_actor(request) if auth_manager else {"role": "anonymous"}
    emb = engine.create_embedding(req.query)
    if not rag:
        results = []
    elif _is_privileged_actor(actor):
        results = rag.search(emb, k=req.k, query_text=req.query)
    else:
        results = [
            r
            for r in rag.search(emb, k=max(req.k * 8, 24), query_text=req.query)
            if not _is_user_qa_entry(r)
        ][: req.k]
    record_log("knowledge.rag", "INFO", f"Semantic search query='{req.query[:30]}' -> {len(results)} match(es)")
    return {"query": req.query, "results": results, "count": len(results)}


class CrawlKnowledgeRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4096)
    assimilate: bool = True


@app.post("/knowledge/crawl")
@app.post("/api/v2/knowledge/crawl")
def knowledge_crawl(req: CrawlKnowledgeRequest, request: Request):
    ensure_initialized()
    auth_manager.authenticate_request(request, required_capability="memory:write")
    if not _runtime_awi_enabled():
        bump_counter("awi_skipped_disabled")
        raise HTTPException(
            status_code=503,
            detail="AWI is disabled by runtime control (awi_enabled=false); external crawling is blocked.",
        )
    now_ts = datetime.now(timezone.utc).isoformat()
    bump_counter("awi_invocations", timestamp=now_ts)
    bump_counter("awi_crawl_count", timestamp=now_ts)
    crawled = crawl_internet_knowledge(req.query)
    if not crawled:
        raise HTTPException(status_code=404, detail=f"No internet knowledge found for query: {req.query}")
    bump_counter("awi_success", timestamp=now_ts)

    refs = crawled.get("references") or [{"title": crawled["title"], "url": crawled.get("source_url", "")}]
    formatted_answer = (
        f"**{crawled['title']}** *(Hasil Crawling Pengetahuan Internet)*:\n\n"
        f"{crawled['extract']}"
        + format_references_footer(refs)
    )
    record_id = None
    if req.assimilate and rag and engine:
        crawl_doc = f"{crawled['title']}: {crawled['extract']} (Referensi: {crawled.get('source_url', '')})"
        emb = engine.create_embedding(crawl_doc)
        if emb:
            rag.ingest(crawl_doc, emb)
            rag.flush()
        if memory_manager:
            # P2 Quarantine Policy: incoming web-crawled data enters LOCAL Quarantine (UNVERIFIED)
            # until independently verified and promoted via /api/v2/knowledge/promote/{record_id}.
            rec = memory_manager.store(
                content=crawl_doc,
                memory_type=MemoryType.SEMANTIC,
                origin_node_id=identity.node_id if identity else "local",
                source_type="internet_knowledge_crawler",
                author="autonomous_crawler",
                confidence=0.55,
                verification_status=VerificationStatus.UNVERIFIED,
                visibility_policy=VisibilityPolicy.LOCAL,
            )
            record_id = rec["record_id"]

    record_log("knowledge.crawler", "OK", f"POST /knowledge/crawl query='{req.query[:30]}' -> title='{crawled['title']}'")
    return {
        "status": "crawled",
        "query": req.query,
        "title": crawled["title"],
        "extract": crawled["extract"],
        "source_url": crawled.get("source_url", ""),
        "references": refs,
        "formatted_response": formatted_answer,
        "record_id": record_id,
        "total_docs": len(rag.doc_store) if rag else 0,
    }


@app.delete("/knowledge/docs/{doc_idx}")
def delete_knowledge_doc(doc_idx: int, request: Request):
    ensure_initialized()
    auth_manager.authenticate_request(request, required_capability="memory:delete")
    if not rag or doc_idx < 0 or doc_idx >= len(rag.doc_store):
        raise HTTPException(status_code=404, detail="Document index not found.")
    removed = rag.remove_at(doc_idx)
    record_log("knowledge.rag", "WARN", f"Removed document #{doc_idx} ({removed[:30]}...)")
    return {"status": "deleted", "total_docs": len(rag.doc_store)}


# ─── Node, Network, Config, Dependencies & Diagnostics Endpoints ──────────
@app.get("/node/info")
def node_info(request: Request):
    ensure_initialized()
    actor = auth_manager.resolve_optional_actor(request) if auth_manager else {"role": "anonymous"}
    priv = _is_privileged_actor(actor)
    cap = engine.capability_status() if engine else {}
    return {
        "node_id": identity.node_id if identity else "uninitialized",
        "node_name": runtime_config.get("node", {}).get("name", "gajahmada-alpha"),
        "peers": list(p2p.peers) if (p2p and priv) else [],
        "peers_count": len(p2p.peers) if p2p else 0,
        "blockchain_height": len(blockchain.chain) if blockchain else 0,
        "blockchain_valid": blockchain.is_chain_valid() if blockchain else True,
        "ledger_status": blockchain.status if blockchain else "UNKNOWN",
        "pow_difficulty": blockchain.difficulty if blockchain else 2,
        "knowledge_docs": len(rag.doc_store) if rag else 0,
        "mode": "serverless" if IS_VERCEL else "full",
        "ml_ready": engine is not None,
        "neural_inference_active": cap.get("neural_inference_active", False),
        "symbolic_reasoning_active": True,
        "active_neural_backend": cap.get("active_neural_backend"),
        "active_model_id": cap.get("active_model_id"),
        "supabase_configured": supabase_store.configured if supabase_store else False,
        "memory_tiers": memory_manager.stats()["tiers"] if memory_manager else {},
        "uptime_sec": round(time.time() - START_TIME, 1),
        "system_time": get_system_time_info(),
    }


@app.get("/node/peers")
def get_peers(request: Request):
    ensure_initialized()
    auth_manager.authenticate_request(request, required_capability="memory:read")
    return {"peers": list(p2p.peers) if p2p else []}


@app.post("/node/sync")
def sync_node(req: SyncPeersRequest, request: Request):
    ensure_initialized()
    auth_manager.authenticate_request(request, required_capability="network:manage")
    added = []
    for peer_url in req.peers:
        clean = peer_url.strip()
        ok, reason_or_clean = validate_peer_url(clean, allow_local=governance_policy.allow_local_peers)
        if not ok:
            audit_logger.record(
                event_type="SSRF_PEER_BLOCKED",
                severity="HIGH",
                actor="api:/node/sync",
                action=f"register_peer:{clean}",
                outcome="BLOCKED",
                details={"reason": reason_or_clean},
            )
            raise HTTPException(status_code=400, detail=f"Invalid or blocked peer URL: {reason_or_clean}")
        p2p.add_peer(reason_or_clean)
        added.append(reason_or_clean)
    record_log("network.p2p", "OK", f"Synced peer(s): {', '.join(added)} (total={len(p2p.peers)})")
    return {"status": "ok", "added": added, "peers_known": list(p2p.peers)}


@app.delete("/node/peers")
def remove_peer(peer: str, request: Request):
    ensure_initialized()
    auth_manager.authenticate_request(request, required_capability="network:manage")
    p2p.remove_peer(peer.strip())
    record_log("network.p2p", "WARN", f"Unlinked peer: {peer}")
    return {"status": "removed", "peers_known": list(p2p.peers)}


@app.post("/node/broadcast")
async def broadcast_to_peers(req: BroadcastRequest, request: Request):
    ensure_initialized()
    auth_manager.authenticate_request(request, required_capability="network:manage")
    gip_msg = GIPMessage(
        message_type=GIPMessageType.GIP_DISCOVERY,
        sender_node_id=identity.node_id,
        recipient_node_id="*",
        payload={
            "message": req.message,
            "node_name": runtime_config.get("node", {}).get("name", "gajahmada-alpha"),
        },
    ).sign(identity)

    results = await p2p.broadcast("/api/v2/network/gip", gip_msg.model_dump())
    reachable = sum(1 for r in results if not isinstance(r, Exception))
    record_log("network.p2p", "INFO", f"GIP/2.0 Broadcast '{req.message[:30]}' to {len(p2p.peers)} peer(s) ({reachable} reachable)")
    return {
        "status": "broadcast_sent",
        "protocol": "GIP/2.0",
        "message_id": gip_msg.message_id,
        "peers_targeted": len(p2p.peers),
        "peers_reachable": reachable,
        "signature": gip_msg.signature[:24],
    }


@app.get("/node/metrics")
def node_metrics():
    ensure_initialized()
    try:
        import psutil
        cpu = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory().percent
        disk = psutil.disk_io_counters()
        disk_read_mb = round(disk.read_bytes / (1024 * 1024), 2) if disk else 0
    except Exception:
        cpu, mem, disk_read_mb = 12, 38, 0

    return {
        "cpu_usage": cpu,
        "memory_usage": mem,
        "disk_read_mb": disk_read_mb,
        "knowledge_docs": len(rag.doc_store) if rag else 0,
        "chain_height": len(blockchain.chain) if blockchain else 1,
        "pow_difficulty": blockchain.difficulty if blockchain else 2,
        "peers_count": len(p2p.peers) if p2p else 0,
        "neural_inference_active": engine.is_neural_active() if engine else False,
        "time": time.time(),
    }


@app.get("/node/chain")
def get_chain():
    ensure_initialized()
    valid = blockchain.is_chain_valid()
    return {
        "chain": [b.to_dict() for b in blockchain.chain],
        "valid": valid,
        "height": len(blockchain.chain),
        "difficulty": blockchain.difficulty,
    }


@app.post("/node/chain/mine")
def mine_manual_block(req: MineBlockRequest, request: Request):
    ensure_initialized()
    auth_manager.authenticate_request(request, required_capability="system:admin")
    t0 = time.time()
    block = blockchain.record_event(
        event_type=LedgerEventType.AUDIT_BLOCK,
        content_reference=req.note,
        identity=identity,
    )
    elapsed = round(time.time() - t0, 4)
    record_log("blockchain.chain", "OK", f"Mined manual Block #{block.index} (nonce={block.nonce}, {elapsed}s)")
    return {"status": "mined", "block": block.to_dict(), "time_taken": elapsed}


@app.post("/node/chain/verify")
def verify_full_chain():
    ensure_initialized()
    is_valid = blockchain.is_chain_valid(verify_signatures=True)
    sig_verified = 0
    for b in blockchain.chain[1:]:
        if b.signature and blockchain.verify_block_signature(b):
            sig_verified += 1
    record_log(
        "blockchain.chain",
        "OK" if is_valid else "ERR",
        f"Chain audit complete: valid={is_valid}, height={len(blockchain.chain)}, verified_sigs={sig_verified}",
    )
    return {
        "valid": is_valid,
        "height": len(blockchain.chain),
        "difficulty": blockchain.difficulty,
        "verified_signatures": sig_verified,
    }


@app.post("/security/sign-verify")
def security_sign_verify(req: SignVerifyRequest):
    """
    P0 Security Remediation (Signing Oracle Eliminated):
    Verifies Ed25519 (RFC 8032) cryptographic primitives using an isolated ephemeral
    self-test keypair and a domain-separated server nonce. The node's real private key
    is NEVER exposed as an arbitrary signing oracle.
    """
    ensure_initialized()
    import secrets as _secrets
    ephemeral = NodeIdentity(key_path=None)
    msg_digest = hashlib.sha256(req.message.encode("utf-8")).hexdigest()
    challenge = f"GAJAHMADA_SELFTEST_V2|{_secrets.token_hex(16)}|{msg_digest}".encode("utf-8")
    signature = ephemeral.sign_message(challenge)
    verified = ephemeral.verify_message(challenge, signature, ephemeral.node_id)
    record_log("security.crypto", "OK", f"Ed25519 isolated self-test: verified={verified}")
    return {
        "node_id": identity.node_id,
        "selftest_ephemeral_key_id": ephemeral.node_id,
        "message_sha256": msg_digest,
        "signature": signature,
        "verified": verified,
        "algorithm": "Ed25519 (RFC 8032)",
        "oracle_protected": True,
    }


@app.get("/node/config")
def get_node_config(request: Request):
    ensure_initialized()
    actor = auth_manager.resolve_optional_actor(request) if auth_manager else {"role": "anonymous"}
    if _is_privileged_actor(actor):
        return runtime_config
    # Public view: only non-sensitive tunables (no filesystem paths, hosts, or peer URLs).
    return {
        "node": {"name": runtime_config.get("node", {}).get("name")},
        "ai": {
            "max_tokens": runtime_config.get("ai", {}).get("max_tokens"),
            "temperature": runtime_config.get("ai", {}).get("temperature"),
        },
        "blockchain": {"difficulty": runtime_config.get("blockchain", {}).get("difficulty")},
        "redacted": True,
    }


@app.post("/node/config")
def update_node_config(req: ConfigUpdateRequest, request: Request):
    ensure_initialized()
    auth_manager.authenticate_request(request, required_capability="config:write")
    if req.node_name:
        runtime_config["node"]["name"] = req.node_name.strip()
    if req.pow_difficulty is not None and 1 <= req.pow_difficulty <= 4:
        runtime_config["blockchain"]["difficulty"] = req.pow_difficulty
        blockchain.difficulty = req.pow_difficulty
    if req.max_tokens is not None and 64 <= req.max_tokens <= 4096:
        runtime_config["ai"]["max_tokens"] = req.max_tokens
    if req.temperature is not None and 0.0 <= req.temperature <= 2.0:
        runtime_config["ai"]["temperature"] = round(req.temperature, 2)

    record_log(
        "cli.config",
        "OK",
        f"Updated runtime config: name={runtime_config['node']['name']}, diff={blockchain.difficulty}, max_tokens={runtime_config['ai']['max_tokens']}",
    )
    return {"status": "updated", "config": runtime_config}


@app.get("/node/dependencies")
def get_dependencies(request: Request):
    ensure_initialized()
    actor = auth_manager.resolve_optional_actor(request) if auth_manager else {"role": "anonymous"}
    privileged = _is_privileged_actor(actor)
    pkgs = [
        "fastapi", "uvicorn", "pydantic", "cryptography",
        "httpx", "psutil", "PyYAML", "click",
        "numpy", "sqlalchemy", "psycopg",
        "faiss-cpu", "llama-cpp-python", "sentence-transformers", "onnxruntime",
    ]
    installed = {}
    for p in pkgs:
        try:
            ver = importlib.metadata.version(p)
            installed[p] = ver if privileged else "installed"
        except importlib.metadata.PackageNotFoundError:
            installed[p] = "not-installed (optional)"
    return {
        "python_version": sys.version.split()[0] if privileged else f"{sys.version_info.major}.{sys.version_info.minor}",
        "packages": installed,
        "endpoints_count": len(app.routes),
        "redacted": not privileged,
    }


@app.get("/node/logs")
def get_system_logs(
    request: Request,
    level: Optional[str] = None,
    service: Optional[str] = None,
    module: Optional[str] = None,
    node_id: Optional[str] = None,
    limit: int = 50,
):
    """Operator View: sanitized, allowlisted system telemetry logs with severity/service/node filters."""
    ensure_initialized()
    actor = auth_manager.resolve_optional_actor(request) if auth_manager else {"role": "anonymous"}
    privileged = _is_privileged_actor(actor)
    logs = security_logger.query(
        limit=max(1, min(int(limit), 100)),
        level=level,
        service=service,
        module=module,
        node_id=node_id,
        include_debug=False,
        redact_quoted=not privileged,
    )
    return {
        "view": "operator",
        "credentials_exposed": False,
        "count": len(logs),
        "logs": logs,
    }


@app.get("/node/logs/debug")
def get_debug_system_logs(
    request: Request,
    level: Optional[str] = None,
    service: Optional[str] = None,
    module: Optional[str] = None,
    node_id: Optional[str] = None,
    limit: int = 50,
):
    """Secure Debug View: admin-only detailed diagnostics (still fully secret-redacted + audit-logged)."""
    ensure_initialized()
    actor = auth_manager.authenticate_request(request, required_capability="system:admin")
    if audit_logger is not None:
        audit_logger.record(
            event_type="ADMIN_DEBUG_LOGS_ACCESSED",
            severity="INFO",
            actor=actor.get("actor", "admin"),
            action="GET /node/logs/debug",
            outcome="ALLOWED",
            details={
                "level_filter": level,
                "service_filter": service,
                "module_filter": module,
                "node_filter": node_id,
                "limit": limit,
            },
        )
    logs = security_logger.query(
        limit=max(1, min(int(limit), 100)),
        level=level,
        service=service,
        module=module,
        node_id=node_id,
        include_debug=True,
        redact_quoted=False,
    )
    return {
        "view": "secure_debug",
        "credentials_exposed": False,
        "count": len(logs),
        "logs": logs,
    }


@app.delete("/node/logs")
def clear_system_logs(request: Request):
    ensure_initialized()
    auth_manager.authenticate_request(request, required_capability="logs:clear")
    security_logger.clear()
    system_logs.clear()
    record_log("api.server", "INFO", "System telemetry log buffer cleared by operator.", event="logs.cleared")
    return {"status": "cleared", "logs": security_logger.query(limit=10, redact_quoted=False)}


# ─── Active Rate-Limiting Middleware (P0 Security Remediation) ────────────
@app.middleware("http")
async def enforce_rate_limit(request: Request, call_next):
    path = request.url.path
    client_ip = resolve_client_ip(request)
    if g_idfas_service is not None and not path.startswith("/api/v2/admin/security"):
        correlation_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
        try:
            g_idfas_res = g_idfas_service.inspect_http_request(
                method=request.method,
                path=path,
                query=request.url.query or "",
                headers=dict(request.headers),
                source_ip=client_ip,
                target_host=request.headers.get("host", ""),
            )
            if (
                g_idfas_res
                and g_idfas_res.get("action") == "BLOCK"
                and g_idfas_service.mode in ("CONTROLLED", "FULL")
                and not (request.method == "POST" and path == "/")
            ):
                return Response(
                    content='{"detail":"Blocked by G-IDFAS security policy."}',
                    status_code=403,
                    media_type="application/json",
                )
        except Exception as exc:
            record_log(
                "security.g_idfas",
                "ERROR",
                f"G-IDFAS detector failure on {path}: {type(exc).__name__}",
                event="g_idfas.detector_error",
                correlation_id=correlation_id,
            )
            g_idfas_service.record_detector_failure(exc, path=path, correlation_id=correlation_id)
            if (
                os.environ.get("GAJAHMADA_GIDFAS_FAIL_CLOSED_SENSITIVE", "0").strip() == "1"
                and path.startswith(("/api/v2/admin/", "/api/v2/system/", "/api/v2/survival/"))
            ):
                return Response(
                    content='{"detail":"Security inspection unavailable for sensitive endpoint."}',
                    status_code=503,
                    media_type="application/json",
                )
    if rate_limiter is not None and (
        path.startswith(("/ai/", "/knowledge/", "/node/", "/api/v2/", "/security/"))
    ):
        bucket_key = f"{client_ip}:{path.split('/')[1]}"
        allowed, _remaining = rate_limiter.check(bucket_key)
        if not allowed:
            return Response(
                content='{"detail":"Rate limit exceeded. Please retry later."}',
                status_code=429,
                media_type="application/json",
                headers={"Retry-After": str(int(rate_limiter.window_seconds))},
            )
    return await call_next(request)


# ─── Static UI (Guaranteed No-Cache on both Vercel Serverless & Localhost) ─
@app.middleware("http")
async def disable_ui_cache(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/ui") or request.url.path.endswith((".html", ".css", ".js", ".png")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


@app.get("/logo.png", include_in_schema=False)
@app.get("/ui/logo.png", include_in_schema=False)
def serve_logo():
    return FileResponse(
        os.path.join(UI_PATH, "logo.png"),
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/screenshot.jpg", include_in_schema=False)
@app.get("/ui/screenshot.jpg", include_in_schema=False)
def serve_screenshot():
    return FileResponse(
        os.path.join(UI_PATH, "screenshot.jpg"),
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/style.css", include_in_schema=False)
def serve_root_css():
    return FileResponse(
        os.path.join(UI_PATH, "style.css"),
        media_type="text/css",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.get("/app.js", include_in_schema=False)
def serve_root_js():
    return FileResponse(
        os.path.join(UI_PATH, "app.js"),
        media_type="application/javascript",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


# ── User-Interaction Learning Pipeline (Quarantine → Review → BumbleCore SFT/DPO Export) ──
class UserStatementSubmitRequest(BaseModel):
    statement: str = Field(..., min_length=3, max_length=4000)
    topic: str = Field(default="", max_length=500)
    expected_answer: str = Field(default="", max_length=4000)
    source_ref: str = Field(default="", max_length=1000)
    verification_status: str = Field(default="UNVERIFIED", max_length=40)


class InteractionApproveRequest(BaseModel):
    dataset_version: str = Field(default="bumblecore-sft-v1", max_length=64)


class InteractionRejectRequest(BaseModel):
    reason: str = Field(default="", max_length=240)


class InteractionExportRequest(BaseModel):
    mode: str = Field(default="sft", pattern="^(sft|dpo)$")
    limit: int = Field(default=500, ge=1, le=2000)
    include_polite_format: bool = Field(default=False)
    write_to_disk: bool = Field(default=False)


def _get_interaction_learning_pipeline():
    ensure_initialized()
    fb = getattr(arbitration_engine, "feedback_store", None) if arbitration_engine is not None else None
    if fb is None:
        raise HTTPException(status_code=503, detail="Arbitration feedback store is unavailable.")
    from gajahmada_ai.learning.user_interaction_pipeline import UserInteractionLearningPipeline

    return UserInteractionLearningPipeline(fb)


@app.get("/api/v2/learning/interactions")
def list_learning_interactions(
    request: Request,
    review_status: Optional[str] = None,
    limit: int = 100,
):
    ensure_initialized()
    auth_manager.authenticate_request(request, required_capability="memory:write")
    pipe = _get_interaction_learning_pipeline()
    return pipe.list_interactions(review_status=review_status, limit=limit)


@app.post("/api/v2/learning/interactions/statement")
def submit_learning_statement(req: UserStatementSubmitRequest, request: Request):
    ensure_initialized()
    auth_manager.authenticate_request(request, required_capability="memory:write")
    pipe = _get_interaction_learning_pipeline()
    return pipe.submit_user_statement(
        req.statement,
        topic=req.topic,
        expected_answer=req.expected_answer,
        source_ref=req.source_ref,
        verification_status=req.verification_status,
    )


@app.post("/api/v2/learning/interactions/{feedback_id}/approve")
def approve_learning_interaction(feedback_id: str, req: InteractionApproveRequest, request: Request):
    ensure_initialized()
    actor = auth_manager.authenticate_request(request, required_capability="memory:write")
    reviewer_id = str((actor or {}).get("actor_id") or (actor or {}).get("role") or "operator")
    pipe = _get_interaction_learning_pipeline()
    res = pipe.approve_interaction(
        feedback_id,
        reviewer_id=reviewer_id,
        dataset_version=req.dataset_version,
    )
    if not res["approved"]:
        raise HTTPException(
            status_code=400,
            detail="Interaction not found or verification_status is not verified (cannot approve unverified data).",
        )
    return res


@app.post("/api/v2/learning/interactions/{feedback_id}/reject")
def reject_learning_interaction(feedback_id: str, req: InteractionRejectRequest, request: Request):
    ensure_initialized()
    actor = auth_manager.authenticate_request(request, required_capability="memory:write")
    reviewer_id = str((actor or {}).get("actor_id") or (actor or {}).get("role") or "operator")
    pipe = _get_interaction_learning_pipeline()
    res = pipe.reject_interaction(feedback_id, reviewer_id=reviewer_id, reason=req.reason)
    if not res["rejected"]:
        raise HTTPException(status_code=404, detail="Interaction feedback_id not found.")
    return res


@app.get("/api/v2/learning/interactions/knowledge-gaps")
def get_learning_knowledge_gaps(request: Request, limit: int = 100):
    ensure_initialized()
    auth_manager.authenticate_request(request, required_capability="memory:write")
    pipe = _get_interaction_learning_pipeline()
    return pipe.knowledge_gap_report(limit=limit)


@app.post("/api/v2/learning/interactions/export")
def export_learning_interactions(req: InteractionExportRequest, request: Request):
    ensure_initialized()
    auth_manager.authenticate_request(request, required_capability="memory:write")
    pipe = _get_interaction_learning_pipeline()
    out_dir = None
    if req.write_to_disk:
        base_dir = "/tmp/gajahmada_exports" if os.environ.get("VERCEL", "").strip() == "1" else "./data/learning_exports"
        out_dir = os.path.join(base_dir, req.mode)
    if req.mode == "dpo":
        return pipe.export_dpo_dataset(output_dir=out_dir, limit=req.limit)
    return pipe.export_sft_dataset(
        output_dir=out_dir,
        limit=req.limit,
        include_polite_format=req.include_polite_format,
    )


@app.get("/brain", include_in_schema=False)
@app.get("/brain/", include_in_schema=False)
@app.get("/brain/activity", include_in_schema=False)
@app.get("/brain/knowledge", include_in_schema=False)
@app.get("/brain/memory", include_in_schema=False)
@app.get("/brain/reasoning", include_in_schema=False)
@app.get("/brain/learning", include_in_schema=False)
def serve_brain_observatory():
    return FileResponse(
        os.path.join(UI_PATH, "brain.html"),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/chat", include_in_schema=False)
@app.get("/knowledge", include_in_schema=False)
@app.get("/memory", include_in_schema=False)
@app.get("/models", include_in_schema=False)
@app.get("/models/bumblecore", include_in_schema=False)
@app.get("/models/opticore", include_in_schema=False)
@app.get("/models/titanforge", include_in_schema=False)
@app.get("/models/neurox", include_in_schema=False)
@app.get("/models/codestrike", include_in_schema=False)
@app.get("/models/knowtron", include_in_schema=False)
@app.get("/model-factory", include_in_schema=False)
@app.get("/training", include_in_schema=False)
@app.get("/benchmarks", include_in_schema=False)
@app.get("/infrastructure", include_in_schema=False)
@app.get("/nexus", include_in_schema=False)
@app.get("/settings", include_in_schema=False)
@app.get("/documentation", include_in_schema=False)
def serve_platform_pages():
    return FileResponse(
        os.path.join(UI_PATH, "platform.html"),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/developer", include_in_schema=False)
@app.get("/developer/", include_in_schema=False)
@app.get("/developer/login", include_in_schema=False)
@app.get("/login", include_in_schema=False)
@app.get("/register", include_in_schema=False)
@app.get("/admin", include_in_schema=False)
@app.get("/admin/", include_in_schema=False)
@app.get("/admin/login", include_in_schema=False)
def serve_developer_portal():
    return FileResponse(
        os.path.join(UI_PATH, "developer.html"),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/dashboard", include_in_schema=False)
@app.get("/dashboard/", include_in_schema=False)
@app.get("/ui", include_in_schema=False)
@app.get("/ui/", include_in_schema=False)
def serve_ui_root():
    return FileResponse(
        os.path.join(UI_PATH, "index.html"),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


if os.path.isdir(UI_PATH):
    app.mount("/ui", StaticFiles(directory=UI_PATH, html=True), name="ui")
