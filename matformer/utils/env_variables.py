# matformer/utils/env_variables.py
import configparser
import os

from matformer.utils import preferences

_defaults = configparser.ConfigParser(interpolation=None)
_defaults.optionxform = str
_defaults.read(preferences.path("default_env_vars"), encoding="utf-8")
for _name, _value in _defaults.items("env") if _defaults.has_section("env") else ():
    os.environ.setdefault(_name, _value)


def _bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    return default if val is None else val.strip().lower() not in ("0", "false", "no", "")


def _int(name: str, default: int) -> int:
    val = os.environ.get(name)
    return default if val is None or not val.strip() else int(val)


def _float(name: str, default: float) -> float:
    val = os.environ.get(name)
    return default if val is None or not val.strip() else float(val)


# --- Training ---
# TORCH_MATMUL_PRECISION: torch float32 matmul precision ("highest", "high", "medium")
matmul_precision = os.environ.get("TORCH_MATMUL_PRECISION", "high")
# IGNORE_TRAINING_EXCEPTION: continue training loop when a non-fatal step exception occurs (default: true)
IGNORE_TRAINING_EXCEPTION = _bool("IGNORE_TRAINING_EXCEPTION", True)
# IGNORE_INDEX: cross-entropy ignore target index (default: -100)
IGNORE_INDEX = _int("MATFORMER_IGNORE_INDEX", -100)

# --- Logging ---
# LOG_PROGRESS_BAR_STEPS: how often the tqdm progress bar refreshes, in optimizer steps
progress_bar_steps = _int("LOG_PROGRESS_BAR_STEPS", 100)
# LOG_WANDB: enable the wandb backend when the training config asks for it (default: true)
use_wandb = _bool("LOG_WANDB", True)
# LOG_TQDM: enable the tqdm progress bar (default: true)
use_tqdm = _bool("LOG_TQDM", True)
# MATFORMER_SQLITE_FLUSH_ROWS: pending rows before SQLiteLogger flushes (default: 1024)
SQLITE_FLUSH_ROWS = _int("MATFORMER_SQLITE_FLUSH_ROWS", 1024)
# MATFORMER_SQLITE_FLUSH_SECONDS: seconds before SQLiteLogger flushes (default: 1.0)
SQLITE_FLUSH_SECONDS = _float("MATFORMER_SQLITE_FLUSH_SECONDS", 1.0)
# MATFORMER_RUNDB_TIMEOUT: SQLite busy timeout in seconds for RunDB (default: 5.0)
RUNDB_SQLITE_TIMEOUT = _float("MATFORMER_RUNDB_TIMEOUT", 5.0)
# MATFORMER_RUNDB_CACHE_KB: SQLite page cache size in KiB for RunDB (default: 64000)
RUNDB_SQLITE_CACHE_KB = _int("MATFORMER_RUNDB_CACHE_KB", 64000)
# MATFORMER_RUNDB_RECORDS_LIMIT: default page limit for RunDB.records (default: 100)
RUNDB_RECORDS_LIMIT = _int("MATFORMER_RUNDB_RECORDS_LIMIT", 100)
# MATFORMER_RUNS_EXPORT_TEXT_CHUNK_CHARS: chunk size in chars for in-memory JSONL export (default: 65536)
RUNS_EXPORT_TEXT_CHUNK_CHARS = _int("MATFORMER_RUNS_EXPORT_TEXT_CHUNK_CHARS", 65536)
# MATFORMER_RUNS_EXPORT_RECORD_PAGE_SIZE: DB page size when exporting task records (default: 500)
RUNS_EXPORT_RECORD_PAGE_SIZE = _int("MATFORMER_RUNS_EXPORT_RECORD_PAGE_SIZE", 500)
# MATFORMER_PROFILER_MIN_SECONDS: denominator floor for profiler time fractions (default: 1e-9)
PROFILER_MIN_SECONDS = _float("MATFORMER_PROFILER_MIN_SECONDS", 1e-9)
# MATFORMER_PROFILER_EVENT_FLUSH: max buffered CUDA event records before flushing in ComponentProfiler (default: 4096)
PROFILER_EVENT_FLUSH = _int("MATFORMER_PROFILER_EVENT_FLUSH", 4096)

# --- Presentations, Schema & Generation ---
# MATFORMER_TABLE_CELL_MAX_CHARS: max displayed characters per table cell (default: 80)
TABLE_CELL_MAX_CHARS = _int("MATFORMER_TABLE_CELL_MAX_CHARS", 80)
# MATFORMER_PROGRESS_MIN_INTERVAL: minimum allowed heartbeat update interval in seconds (default: 0.05)
PROGRESS_MIN_INTERVAL = _float("MATFORMER_PROGRESS_MIN_INTERVAL", 0.05)
# MATFORMER_PLOT_DEFAULT_DPI: default DPI for matplotlib plot exports (default: 150)
PLOT_DEFAULT_DPI = _int("MATFORMER_PLOT_DEFAULT_DPI", 150)
# MATFORMER_PLOT_PNG_DPI: default DPI for headless PNG plot bytes (default: 130)
PLOT_PNG_DPI = _int("MATFORMER_PLOT_PNG_DPI", 130)
# MATFORMER_PLOT3D_ELEVATION: default 3D plot elevation angle in degrees (default: 24.0)
PLOT3D_DEFAULT_ELEVATION = _float("MATFORMER_PLOT3D_ELEVATION", 24.0)
# MATFORMER_PLOT3D_AZIMUTH: default 3D plot azimuth angle in degrees (default: 35.0)
PLOT3D_DEFAULT_AZIMUTH = _float("MATFORMER_PLOT3D_AZIMUTH", 35.0)
# MATFORMER_SCHEMA_SCIENTIFIC_THRESHOLD: absolute float threshold below which scientific format is used (default: 1e-2)
SCHEMA_SCIENTIFIC_THRESHOLD = _float("MATFORMER_SCHEMA_SCIENTIFIC_THRESHOLD", 1e-2)
# MATFORMER_KV_CACHE_PAGE_SIZE: default tokens per KV-cache page (default: 16)
KV_CACHE_PAGE_SIZE = _int("MATFORMER_KV_CACHE_PAGE_SIZE", 16)
# MATFORMER_KV_CACHE_MAX_TOKENS: default total token capacity for PagedKVCache (default: 32768)
KV_CACHE_MAX_TOKENS = _int("MATFORMER_KV_CACHE_MAX_TOKENS", 32768)
# MATFORMER_RPC_FAILURE_TIMEOUT: seconds to wait when fetching last server traceback (default: 10.0)
RPC_FAILURE_TIMEOUT = _float("MATFORMER_RPC_FAILURE_TIMEOUT", 10.0)

# --- DDP ---
# DDP_GRADIENT_AS_BUCKET: pass gradient_as_bucket_view to the DDP strategy (default: false)
ddp_gradient_as_bucket = _bool("DDP_GRADIENT_AS_BUCKET", False)
# DDP_FIND_UNUSED_PARAMETERS: pass find_unused_parameters to the DDP strategy (default: true)
ddp_find_unused_parameters = _bool("DDP_FIND_UNUSED_PARAMETERS", True)
# MATFORMER_DIST_RECORD_FLUSH_BATCHES: batches buffered per rank before gathering non-sharded task records (default: 8)
DIST_RECORD_FLUSH_BATCHES = _int("MATFORMER_DIST_RECORD_FLUSH_BATCHES", 8)

# --- Chat templates ---
# MISSING_TEMPLATE_ROLE_WARNING: warn when a lazy dataset row has no role column value (default: false)
template_role_warning = _bool("MISSING_TEMPLATE_ROLE_WARNING", False)

# --- Diagnostics & tensor stats ---
# MATFORMER_SPECTRAL_MAX_ELEMENTS: max tensor numel for automatic SVD in tensor_stats (default: 4_000_000)
SPECTRAL_MAX_ELEMENTS = _int("MATFORMER_SPECTRAL_MAX_ELEMENTS", 4_000_000)
# MATFORMER_QUANTILE_SAMPLE: max sample count for quantile estimation in tensor_stats (default: 1_000_000)
QUANTILE_SAMPLE_SIZE = _int("MATFORMER_QUANTILE_SAMPLE", 1_000_000)
# MATFORMER_REDUCTION_CACHE_SIZE: LRU capacity for fitted store/vector reductions (default: 32)
REDUCTION_CACHE_SIZE = _int("MATFORMER_REDUCTION_CACHE_SIZE", 32)
# MATFORMER_SUMMARY_CACHE_SIZE: LRU capacity for store activation summaries (default: 64)
SUMMARY_CACHE_SIZE = _int("MATFORMER_SUMMARY_CACHE_SIZE", 64)
# MATFORMER_TRAJECTORY_CACHE_SIZE: LRU capacity for projected generation trajectories (default: 32)
TRAJECTORY_CACHE_SIZE = _int("MATFORMER_TRAJECTORY_CACHE_SIZE", 32)
# MATFORMER_STORE_MAX_POINTS: default display cap for scatter reductions (default: 5000)
STORE_DEFAULT_MAX_POINTS = _int("MATFORMER_STORE_MAX_POINTS", 5000)

# --- Server, FS & MDAT ---
# MATFORMER_FS_MAX_READ: max bytes returned by server fs.read (default: 2_000_000)
FS_MAX_READ = _int("MATFORMER_FS_MAX_READ", 2_000_000)
# MATFORMER_MDAT_PREVIEW_MAX_BYTES: max bytes returned when previewing a document in MDAT commands (default: 65536)
MDAT_PREVIEW_MAX_BYTES = _int("MATFORMER_MDAT_PREVIEW_MAX_BYTES", 65536)
# MATFORMER_MDAT_PEEK_CHARS: max preview characters per row in MDAT peek/doc summaries (default: 400)
MDAT_PEEK_CHARS = _int("MATFORMER_MDAT_PEEK_CHARS", 400)
# USE_ZLIB: compress LMDB stores with zlib instead of default zstd backend (default: false)
USE_ZLIB = _bool("USE_ZLIB", False)
# MATFORMER_MDAT_LMDB_MAP_SIZE: default LMDB map_size in bytes when not otherwise specified (default: 1 << 44)
MDAT_LMDB_DEFAULT_MAP_SIZE = _int("MATFORMER_MDAT_LMDB_MAP_SIZE", 1 << 44)
# MATFORMER_LMDB_MAX_READERS: max concurrent LMDB readers per environment (default: 126)
LMDB_MAX_READERS = _int("MATFORMER_LMDB_MAX_READERS", 126)
# MATFORMER_MDAT_LMDB_BATCH_SIZE: write buffer flush threshold for LMDBDataset (default: 50000)
MDAT_LMDB_BATCH_SIZE = _int("MATFORMER_MDAT_LMDB_BATCH_SIZE", 50000)
# MATFORMER_MDAT_COMPRESSION_RETRIES: transient zstd/zlib decompression retries before failing (default: 100)
MDAT_COMPRESSION_RETRIES = _int("MATFORMER_MDAT_COMPRESSION_RETRIES", 100)
# MATFORMER_MDAT_STORAGE_MAP_SIZE: default map_size for raw data/meta LMDB stores (default: 1 << 33)
MDAT_STORAGE_MAP_SIZE = _int("MATFORMER_MDAT_STORAGE_MAP_SIZE", 1 << 33)
# MATFORMER_MDAT_PRETOK_MAP_SIZE: default map_size for pretokenization LMDB stores (default: 1 << 41)
MDAT_PRETOK_MAP_SIZE = _int("MATFORMER_MDAT_PRETOK_MAP_SIZE", 1 << 41)
# MATFORMER_MDAT_MIN_MAP_SIZE: minimum inferred LMDB map_size for small datasets (default: 1 << 30)
MDAT_MIN_MAP_SIZE = _int("MATFORMER_MDAT_MIN_MAP_SIZE", 1 << 30)
# MATFORMER_MDAT_PRETOK_DISK_MULTIPLIER: raw_data_bytes multiplier for pretok map_size estimation (default: 4)
MDAT_PRETOK_DISK_MULTIPLIER = _int("MATFORMER_MDAT_PRETOK_DISK_MULTIPLIER", 4)
# MATFORMER_MDAT_INGEST_MAP_MULTIPLIER: input file_size multiplier for ingest map_size estimation (default: 5)
MDAT_INGEST_MAP_MULTIPLIER = _int("MATFORMER_MDAT_INGEST_MAP_MULTIPLIER", 5)
# MATFORMER_MDAT_MAP_SIZE_HEADROOM: headroom factor over disk_size when reopening LMDB stores (default: 1.2)
MDAT_MAP_SIZE_HEADROOM = _float("MATFORMER_MDAT_MAP_SIZE_HEADROOM", 1.2)
# MATFORMER_MDAT_MAX_PRECOMPUTED_MULTIPLIER: chunk multipliers precomputed during pretokenization (default: 100)
MDAT_MAX_PRECOMPUTED_MULTIPLIER = _int("MATFORMER_MDAT_MAX_PRECOMPUTED_MULTIPLIER", 100)
# MATFORMER_MDAT_CHECKPOINT_EVERY: rows between durable checkpoints in ingest/pretokenize (default: 100_000)
MDAT_CHECKPOINT_EVERY = _int("MATFORMER_MDAT_CHECKPOINT_EVERY", 100_000)
# MATFORMER_MDAT_PRETOK_BATCH_SIZE: default sub-batch size per worker during pretokenization (default: 256)
MDAT_PRETOK_BATCH_SIZE = _int("MATFORMER_MDAT_PRETOK_BATCH_SIZE", 256)
# MATFORMER_MDAT_MIN_DOC_BYTES: minimum raw text bytes for ingestion filtering (default: 10)
MDAT_MIN_DOC_BYTES = _int("MATFORMER_MDAT_MIN_DOC_BYTES", 10)
# MATFORMER_MDAT_PREFETCH_BUFFER: default document prefetch queue size for MDatContainer (default: 32768)
MDAT_PREFETCH_BUFFER = _int("MATFORMER_MDAT_PREFETCH_BUFFER", 32768)
# MATFORMER_MDAT_PREFETCH_TIMEOUT: seconds to wait on prefetch queue before checking thread health (default: 15)
MDAT_PREFETCH_TIMEOUT = _int("MATFORMER_MDAT_PREFETCH_TIMEOUT", 15)
# MATFORMER_MDAT_DSMAP_BITS: default bit-width for dataset IDs in shuffle pointers (8 or 16, default: 8)
MDAT_DEFAULT_DSMAP_BITS = _int("MATFORMER_MDAT_DSMAP_BITS", 8)
# MATFORMER_MDAT_DIST_WORKERS: default highly composite worker count for precompute_chunks_distributed (default: 840)
MDAT_DIST_PRECOMPUTE_WORKERS = _int("MATFORMER_MDAT_DIST_WORKERS", 840)
# MATFORMER_MDAT_JSONL_READ_BYTES: read buffer size in bytes for JSONIterator (default: 16 MiB)
MDAT_JSONL_READ_BYTES = _int("MATFORMER_MDAT_JSONL_READ_BYTES", 16 * 1024 * 1024)

GENERATIVE_THREAD_QUEUE = _int("MATFORMER_GENERATIVE_THREAD_QUEUE", 64)
# MATFORMER_MDAT_MAX_SENTENCES_PER_CALL: max sentences encoded per tokenizer batch in NLTK splitter (default: 200_000)
MDAT_MAX_SENTENCES_PER_CALL = _int("MATFORMER_MDAT_MAX_SENTENCES_PER_CALL", 200_000)
# MATFORMER_MDAT_EXACT_RESUME_SCAN_LIMIT: max remaining docs scanned for exact chunk budget on world-size change (default: 50_000)
MDAT_EXACT_RESUME_SCAN_LIMIT = _int("MATFORMER_MDAT_EXACT_RESUME_SCAN_LIMIT", 50_000)

# --- Registry ---
# MATFORMER_REGISTRY_VERBOSE: print registry selection notices (default: true)
registry_verbose = _bool("MATFORMER_REGISTRY_VERBOSE", True)
# MATFORMER_<CATEGORY>_<VARIANT>: force one implementation of a registry variant, e.g. MATFORMER_ATTENTION_NORMAL=sdpa

# --- Server ---
SERVER_DEFAULT_HOST = os.environ.get("MATFORMER_SERVER_HOST", "127.0.0.1")
# MATFORMER_SERVER_DEFAULT_PORT: default TCP port for server and client (default: 8765)
SERVER_DEFAULT_PORT = _int("MATFORMER_SERVER_DEFAULT_PORT", 8765)
SERVER_START_TIMEOUT = float(os.environ.get("MATFORMER_SERVER_START_TIMEOUT", "30.0"))
# MATFORMER_SERVER_SHUTDOWN_TIMEOUT: seconds to wait for open connections/tasks during shutdown (default: 2.0)
SERVER_SHUTDOWN_TIMEOUT = _float("MATFORMER_SERVER_SHUTDOWN_TIMEOUT", 2.0)
# MATFORMER_SERVER_MAX_INFLIGHT: max concurrent RPC dispatches per connection (default: 16)
SERVER_MAX_INFLIGHT = _int("MATFORMER_SERVER_MAX_INFLIGHT", 16)
# MATFORMER_SERVER_FAILURES_MAX: max stored server RPC failures (default: 100)
SERVER_FAILURES_MAX = _int("MATFORMER_SERVER_FAILURES_MAX", 100)
# MATFORMER_SERVER_LINE_LIMIT: max NDJSON line bytes accepted by server (default: 16 MiB)
SERVER_LINE_LIMIT = _int("MATFORMER_SERVER_LINE_LIMIT", 16 * 1024 * 1024)
# MATFORMER_CLIENT_CONNECT_TIMEOUT: TCP connect timeout in seconds for RPC clients (default: 10.0)
CLIENT_CONNECT_TIMEOUT = _float("MATFORMER_CLIENT_CONNECT_TIMEOUT", 10.0)
# MATFORMER_CLIENT_REQUEST_TIMEOUT: default sync RPC request timeout in seconds (default: 300.0)
CLIENT_REQUEST_TIMEOUT = _float("MATFORMER_CLIENT_REQUEST_TIMEOUT", 300.0)
# MATFORMER_CLIENT_QUEUE_MAX: max offline queued calls retained by async client (default: 40)
CLIENT_QUEUE_MAX = _int("MATFORMER_CLIENT_QUEUE_MAX", 40)
# MATFORMER_CLIENT_RECONNECT_MAX: max reconnect backoff seconds for async client (default: 10.0)
CLIENT_RECONNECT_MAX = _float("MATFORMER_CLIENT_RECONNECT_MAX", 10.0)
# MATFORMER_SSH_TIMEOUT: default SSH command/connect timeout in seconds (default: 15.0)
SSH_TIMEOUT = _float("MATFORMER_SSH_TIMEOUT", 15.0)
# MATFORMER_SSH_KEEPALIVE: SSH transport keepalive interval in seconds (default: 15)
SSH_KEEPALIVE = _int("MATFORMER_SSH_KEEPALIVE", 15)
# MATFORMER_SSH_PUMP_BYTES: socket buffer size for paramiko tunnel forwarding (default: 65536)
SSH_PUMP_BYTES = _int("MATFORMER_SSH_PUMP_BYTES", 65536)
# MATFORMER_INSTALL_TIMEOUT: timeout in seconds for remote install steps (default: 900.0)
INSTALL_TIMEOUT = _float("MATFORMER_INSTALL_TIMEOUT", 900.0)
# MATFORMER_RSYNC_TIMEOUT: seconds before an rsync command times out (default: 600)
RSYNC_TIMEOUT = _int("MATFORMER_RSYNC_TIMEOUT", 600)
# MATFORMER_PROGRESS_INTERVAL: minimum seconds between progress heartbeat writes (default: 0.5)
PROGRESS_UPDATE_INTERVAL = _float("MATFORMER_PROGRESS_INTERVAL", 0.5)
# MATFORMER_JOBS_MAX_CPU: default max concurrent CPU jobs (default: 2)
JOBS_MAX_CPU = _int("MATFORMER_JOBS_MAX_CPU", 2)
# MATFORMER_JOBS_HISTORY_MAX: maximum finished jobs retained in jobs_history.json (default: 500)
JOBS_HISTORY_MAX = _int("MATFORMER_JOBS_HISTORY_MAX", 500)
# MATFORMER_JOBS_LOG_BYTES: default tail bytes returned by jobs.log (default: 64_000)
JOBS_LOG_BYTES = _int("MATFORMER_JOBS_LOG_BYTES", 64_000)
# MATFORMER_JOBS_FAILURE_SCAN_BYTES: tail bytes scanned for failure reason extraction (default: 32_768)
JOBS_FAILURE_SCAN_BYTES = _int("MATFORMER_JOBS_FAILURE_SCAN_BYTES", 32_768)
# MATFORMER_JOBS_KILL_GRACE: seconds before SIGTERM escalates to SIGKILL for jobs (default: 5.0)
JOBS_KILL_GRACE = _float("MATFORMER_JOBS_KILL_GRACE", 5.0)
# MATFORMER_JOBS_POLL_INTERVAL: local machine queue poll interval in seconds (default: 0.5)
JOBS_POLL_INTERVAL = _float("MATFORMER_JOBS_POLL_INTERVAL", 0.5)
# MATFORMER_SLURM_POLL_INTERVAL: SLURM cluster poll interval in seconds (default: 10.0)
SLURM_POLL_INTERVAL = _float("MATFORMER_SLURM_POLL_INTERVAL", 10.0)
# MATFORMER_SLURM_CMD_TIMEOUT: timeout in seconds for read-only SLURM queries (default: 20)
SLURM_CMD_TIMEOUT = _int("MATFORMER_SLURM_CMD_TIMEOUT", 20)
# MATFORMER_SLURM_SUBMIT_TIMEOUT: timeout in seconds for sbatch/scancel/scontrol mutations (default: 120)
SLURM_SUBMIT_TIMEOUT = _int("MATFORMER_SLURM_SUBMIT_TIMEOUT", 120)
# MATFORMER_SLURM_PROBE_TIMEOUT: default timeout in seconds for synchronous probe/pip jobs (default: 900)
SLURM_PROBE_TIMEOUT = _int("MATFORMER_SLURM_PROBE_TIMEOUT", 900)
# MATFORMER_SLURM_CACHE_TTL: cache TTL in seconds for nodes/status/detail queries (default: 5)
SLURM_CACHE_TTL = _int("MATFORMER_SLURM_CACHE_TTL", 5)
# MATFORMER_SLURM_PARTITIONS_TTL: cache TTL in seconds for partition discovery (default: 15)
SLURM_PARTITIONS_TTL = _int("MATFORMER_SLURM_PARTITIONS_TTL", 15)
# MATFORMER_SLURM_VENVS_TTL: cache TTL in seconds for virtualenv discovery (default: 300)
SLURM_VENVS_TTL = _int("MATFORMER_SLURM_VENVS_TTL", 300)
# MATFORMER_SLURM_SIGNAL_WARN: default seconds before walltime limit to send SIGUSR1 (default: 180)
SLURM_SIGNAL_WARN = _int("MATFORMER_SLURM_SIGNAL_WARN", 180)
# MATFORMER_SLURM_DEFAULT_CPUS: default cpus_per_task for SLURM jobs (default: 8)
SLURM_DEFAULT_CPUS = _int("MATFORMER_SLURM_DEFAULT_CPUS", 8)
# MATFORMER_SLURM_GATEWAY_PORT: default port for compute-node matformer server gateway (default: 8766)
SLURM_GATEWAY_PORT = _int("MATFORMER_SLURM_GATEWAY_PORT", 8766)
# MATFORMER_SLURM_MAX_REQUEUES: maximum automatic requeues or chained segments per run (default: 10)
SLURM_MAX_REQUEUES = _int("MATFORMER_SLURM_MAX_REQUEUES", 10)
# MATFORMER_SLURM_CRASH_RESTARTS: in-allocation retries on non-zero exit (default: 1)
SLURM_CRASH_RESTARTS = _int("MATFORMER_SLURM_CRASH_RESTARTS", 1)
# MATFORMER_SLURM_ERRORS_MAX: maximum recent SLURM command errors kept in memory (default: 12)
SLURM_ERRORS_MAX = _int("MATFORMER_SLURM_ERRORS_MAX", 12)
# MATFORMER_SLURM_LOG_TAIL_BYTES: default max tail bytes read from SLURM job logs (default: 400_000)
SLURM_LOG_TAIL_BYTES = _int("MATFORMER_SLURM_LOG_TAIL_BYTES", 400_000)
# MATFORMER_SLURM_AUTOTUNE_WAIT_SEC: default pending seconds before opt-in auto-tuner acts (default: 1200)
SLURM_AUTOTUNE_WAIT_SEC = _int("MATFORMER_SLURM_AUTOTUNE_WAIT_SEC", 1200)
# MATFORMER_SLURM_REQUEUE_WAIT_SEC: seconds requeue(checkpoint=True) waits for saved.json (default: 180)
SLURM_REQUEUE_WAIT_SEC = _int("MATFORMER_SLURM_REQUEUE_WAIT_SEC", 180)
# MATFORMER_SLURM_DU_TIMEOUT: timeout in seconds for du venv disk footprint checks (default: 90)
SLURM_DU_TIMEOUT = _int("MATFORMER_SLURM_DU_TIMEOUT", 90)
# MATFORMER_SLURM_PROBE_OUTPUT_CHARS: max trailing characters returned by probe/pip output (default: 14000)
SLURM_PROBE_OUTPUT_CHARS = _int("MATFORMER_SLURM_PROBE_OUTPUT_CHARS", 14000)
# MATFORMER_SLURM_PROBE_POLL_INTERVAL: poll interval in seconds while waiting for a probe job (default: 5.0)
SLURM_PROBE_POLL_INTERVAL = _float("MATFORMER_SLURM_PROBE_POLL_INTERVAL", 5.0)
# MATFORMER_SLURM_MAX_AUTO_CPUS: ceiling for auto-discovered cpus_per_task per partition (default: 16)
SLURM_MAX_AUTO_CPUS = _int("MATFORMER_SLURM_MAX_AUTO_CPUS", 16)
# MATFORMER_SLURM_AUTO_TIME_CAP_SEC: upper bound in seconds when walltime='auto' is resolved (default: 14400)
SLURM_AUTO_TIME_CAP_SEC = _int("MATFORMER_SLURM_AUTO_TIME_CAP_SEC", 14400)
# MATFORMER_SLURM_AUTO_MAX_NODES: fallback upper bound when nodes='auto' and partition has no cap (default: 4)
SLURM_AUTO_MAX_NODES = _int("MATFORMER_SLURM_AUTO_MAX_NODES", 4)
# MATFORMER_SLURM_MIN_SAFE_WALLTIME: walltime below which preflight warns about checkpoint safety (default: 120)
SLURM_MIN_SAFE_WALLTIME = _int("MATFORMER_SLURM_MIN_SAFE_WALLTIME", 120)
# MATFORMER_SLURM_MASTER_PORT_BASE: base port for deterministic SLURM_JOB_ID rendezvous port derivation (default: 20000)
SLURM_MASTER_PORT_BASE = _int("MATFORMER_SLURM_MASTER_PORT_BASE", 20000)
# MATFORMER_SLURM_NCCL_HEARTBEAT_SEC: multi-node TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC default (default: 1800)
SLURM_NCCL_HEARTBEAT_SEC = _int("MATFORMER_SLURM_NCCL_HEARTBEAT_SEC", 1800)
# MATFORMER_SLURM_RETRY_DELAY: seconds between in-allocation crash retries (default: 5)
SLURM_RETRY_DELAY = _int("MATFORMER_SLURM_RETRY_DELAY", 5)
# MATFORMER_SLURM_PRIORITY_BOOST: default priority increment for slurm.prioritize (default: 1000)
SLURM_PRIORITY_BOOST = _int("MATFORMER_SLURM_PRIORITY_BOOST", 1000)
# MATFORMER_GIT_TIMEOUT: subprocess timeout in seconds for git version checks (default: 3)
GIT_TIMEOUT = _int("MATFORMER_GIT_TIMEOUT", 3)

# --- Commands & Inspection Defaults ---
# MATFORMER_COMMAND_PREVIEW_CHARS: default character truncation for compact value previews (default: 120)
COMMAND_PREVIEW_CHARS = _int("MATFORMER_COMMAND_PREVIEW_CHARS", 120)
# MATFORMER_COMMAND_DETAIL_CHARS: default character truncation for record detail views (default: 2000)
COMMAND_DETAIL_CHARS = _int("MATFORMER_COMMAND_DETAIL_CHARS", 2000)
# MATFORMER_COMMAND_JSON_DETAIL_CHARS: default JSON truncation in non-full record details (default: 1000)
COMMAND_JSON_DETAIL_CHARS = _int("MATFORMER_COMMAND_JSON_DETAIL_CHARS", 1000)
# MATFORMER_PARAM_MAP_MAX_BLOCKS: default channel-norm blocks per parameter in model_channel_map (default: 64)
PARAM_MAP_MAX_BLOCKS = _int("MATFORMER_PARAM_MAP_MAX_BLOCKS", 64)
# MATFORMER_PARAM_VALUES_LIMIT: default page size for ParameterEditor.channel_values (default: 128)
PARAM_VALUES_LIMIT = _int("MATFORMER_PARAM_VALUES_LIMIT", 128)
# MATFORMER_SAE_TOPK_DEFAULT: default top-k SAE features returned in inspection (default: 25)
SAE_TOPK_DEFAULT = _int("MATFORMER_SAE_TOPK_DEFAULT", 25)
# MATFORMER_STORE_SUMMARY_LIMIT: default sample count for activation store summaries (default: 64)
STORE_SUMMARY_LIMIT = _int("MATFORMER_STORE_SUMMARY_LIMIT", 64)
# MATFORMER_EMBED_BATCH_SIZE: default batch size for text embedding extraction (default: 32)
EMBED_BATCH_SIZE = _int("MATFORMER_EMBED_BATCH_SIZE", 32)
# MATFORMER_DATA_SCHEMA_SCAN_LIMIT: default max rows scanned when inferring dataset schema (default: 5000)
DATA_SCHEMA_SCAN_LIMIT = _int("MATFORMER_DATA_SCHEMA_SCAN_LIMIT", 5000)
# MATFORMER_RUNS_EXPORT_CHUNK_SIZE: batch size for streaming RunDB JSONL exports (default: 5000)
RUNS_EXPORT_CHUNK_SIZE = _int("MATFORMER_RUNS_EXPORT_CHUNK_SIZE", 5000)
# MATFORMER_RUNS_PLOT_MAX_POINTS: default downsampling target for run metric plots (default: 2000)
RUNS_PLOT_MAX_POINTS = _int("MATFORMER_RUNS_PLOT_MAX_POINTS", 2000)
# MATFORMER_PROBE_REPORTS_LIMIT: default max saved memory probe reports returned (default: 40)
PROBE_REPORTS_LIMIT = _int("MATFORMER_PROBE_REPORTS_LIMIT", 40)
# MATFORMER_MEMORY_PROBE_FILL: default fraction of device VRAM targeted by batch_size='auto' memory probe (default: 0.88)
MEMORY_PROBE_FILL = _float("MATFORMER_MEMORY_PROBE_FILL", 0.88)

# --- Runtime-evaluated env helpers (respect os.environ changes after import) ---
def allow_weight_tying() -> bool:
    """ALLOW_WEIGHT_TYING: allow tying embedding and LM-head weights (default: true)."""
    return _bool("ALLOW_WEIGHT_TYING", True)


def legacy_tokenizer() -> str | None:
    """LEGACY_TOKENIZER: override tokenizer name for legacy checkpoints."""
    return os.environ.get("LEGACY_TOKENIZER") or None


def server_enabled() -> bool:
    """MATFORMER_SERVER: auto-start embedded server on import (default: true; set 0 to disable)."""
    return _bool("MATFORMER_SERVER", True)


def server_address(default: str = "127.0.0.1:8765") -> str:
    """MATFORMER_SERVER_ADDRESS: host:port the CLI/remote client dials."""
    return os.environ.get("MATFORMER_SERVER_ADDRESS", default)


def server_port() -> int | None:
    """MATFORMER_SERVER_PORT: port the embedded server binds when set."""
    val = os.environ.get("MATFORMER_SERVER_PORT")
    return int(val) if val else None


def api_key() -> str | None:
    """MATFORMER_API_KEY: shared secret for server RPC authentication."""
    return os.environ.get("MATFORMER_API_KEY") or None


def mdat_root() -> str | None:
    """MATFORMER_MDAT_ROOT: base directory for resolving portable relative MDAT paths."""
    return os.environ.get("MATFORMER_MDAT_ROOT") or None


def assets_root() -> str | None:
    """MATFORMER_ASSETS: shared assets directory used as fallback for portable MDAT paths."""
    return os.environ.get("MATFORMER_ASSETS") or None


def matformer_root() -> str | None:
    """MATFORMER_ROOT: repository root path used by publishing helpers."""
    return os.environ.get("MATFORMER_ROOT") or None


def memory_report_path() -> str | None:
    """MATFORMER_MEMORY_REPORT: optional JSON path written after memory probes."""
    return os.environ.get("MATFORMER_MEMORY_REPORT") or None


# --- Control, Slurm & CUDA (documented reference) ---
# MATFORMER_ASSETS: shared assets folder (wins over configuration.yaml `assets:`)
# MATFORMER_CONTROL: path of the control mailbox the trainer polls
# MATFORMER_STATUS: path of the heartbeat JSON the trainer writes
# MATFORMER_JOB: job name recorded in the heartbeat
# MATFORMER_JOB_SPEC / MATFORMER_JOB_SPEC_FILE: launched job spec payload/file
# SLURM_PARTITION / SLURM_PROCID: Slurm helper defaults
# MATFORMER_ACCELERATOR: override active accelerator backend (e.g. cuda, mps, xpu, cpu, or custom device type)
# HF_HOME / CUDA_VISIBLE_DEVICES: standard cache & device selection


def documented_vars() -> list[dict]:
    """Parse documented env vars and descriptions directly from this module (single source of truth)."""
    import re
    from pathlib import Path

    seen: dict[str, dict] = {}
    section = "General"
    comment_re = re.compile(r"^#\s+([A-Z][A-Z0-9_]{2,})\s*:\s*(.+)$")
    section_re = re.compile(r"^#\s*---\s*(.+?)\s*---\s*$")
    default_re = re.compile(r"\(default:\s*([^)]+)\)", re.IGNORECASE)
    for raw in Path(__file__).read_text("utf-8").splitlines():
        line = raw.strip()
        if m := section_re.match(line):
            section = m.group(1)
            continue
        if m := comment_re.match(line):
            name, desc = m.group(1), m.group(2).strip()
            dm = default_re.search(desc)
            seen[name] = {
                "name": name,
                "section": section,
                "description": desc,
                "default": dm.group(1).strip() if dm else "",
            }
        elif line.startswith('"""') and ":" in line:
            head, _, tail = line.strip('"').partition(":")
            if re.match(r"^[A-Z][A-Z0-9_]{2,}$", head.strip()):
                name, desc = head.strip(), tail.strip().rstrip(".")
                dm = default_re.search(desc)
                seen[name] = {
                    "name": name,
                    "section": section,
                    "description": desc,
                    "default": dm.group(1).strip() if dm else "",
                }
    return list(seen.values())
