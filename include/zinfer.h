/*
 * zinfer.h — Stable C11 ABI for the zinfer Zero-Decode Internal-State Engine & Plugin System.
 *
 * Two complementary surfaces in one header:
 *   1. Engine-Hosted Plugin ABI (`zf_plugin_descriptor_t`, loaded via `--plugin foo.so` or
 *      `zf_engine_load_plugin`): runs INSIDE the single GPU worker thread with direct device
 *      pointers (`hidden_dev`, `spotlight_scores_dev`, `cuda_stream`), zero extra Hua-35B copies,
 *      and zero HTTP/JSON overhead.
 *   2. Embeddable Engine C ABI (`libzinfer.so`, `zf_engine_t*`): embeds zinfer directly in
 *      C, C++, Rust, Bun (`bun:ffi`), Python (`ctypes`), or Zig processes using raw token/float
 *      buffers.
 *
 * ABI versioning rules:
 *   - Every versioned struct carries `struct_size = sizeof(T)` as its first field.
 *   - Breaking layout changes bump `ZF_ABI_VERSION` / `ZF_PLUGIN_ABI_VERSION`.
 *   - All functions return `ZF_OK` (0) on success or a negative `zf_status_t` error code; call
 *     `zf_last_error()` on the same thread for a human-readable diagnostic string.
 */

#ifndef ZINFER_H
#define ZINFER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ZF_ABI_VERSION        1u
#define ZF_PLUGIN_ABI_VERSION 1u
#define ZF_PLUGIN_ENTRY_SYMBOL "zf_plugin_descriptor"

/* Status codes */
typedef enum zf_status {
    ZF_OK                 =  0,
    ZF_ERR_INVALID_ARG    = -1,
    ZF_ERR_ABI_MISMATCH   = -2,
    ZF_ERR_NOT_FOUND      = -3,
    ZF_ERR_UNSUPPORTED    = -4,
    ZF_ERR_RUNTIME        = -5,
    ZF_ERR_OOM            = -6
} zf_status_t;

/* KV cache format codes (matches internal Engine KvDtype) */
typedef enum zf_kv_dtype {
    ZF_KV_DTYPE_F16         = 0,
    ZF_KV_DTYPE_Q8          = 1,
    ZF_KV_DTYPE_Q4          = 2,
    ZF_KV_DTYPE_SEALKV3     = 3,
    ZF_KV_DTYPE_SEALKV2     = 4,
    ZF_KV_DTYPE_SEALKV4       = 5,
    ZF_KV_DTYPE_SEALKV2_QJL   = 6,
    ZF_KV_DTYPE_SEALKV25_POLAR = 7
} zf_kv_dtype_t;


/* Spotlight early-exit depth presets (or pass >= 0 layer via `explicit_stop_layer`) */
typedef enum zf_spotlight_depth {
    ZF_DEPTH_LOW  = 0, /* L11 (12/40 layers on Hua-35B) */
    ZF_DEPTH_MED  = 1, /* L19 (20/40) */
    ZF_DEPTH_HIGH = 2, /* L27 (28/40) */
    ZF_DEPTH_MAX  = 3, /* L35 (36/40) */
    ZF_DEPTH_FULL = 4  /* L39 (40/40) */
} zf_spotlight_depth_t;

/* Spotlight signal source */
typedef enum zf_spotlight_signal {
    ZF_SIGNAL_ATTN   = 0, /* Dense Q_query @ K_ctx GQA attention heads */
    ZF_SIGNAL_QSA    = 1, /* Native Qwen4 QSA lightning indexer */
    ZF_SIGNAL_HYBRID = 2  /* Weighted GQA + QSA fusion */
} zf_spotlight_signal_t;

/* Span pooling mode */
typedef enum zf_span_pool {
    ZF_POOL_MAX           = 0,
    ZF_POOL_MEAN          = 1,
    ZF_POOL_TOP3_MEAN     = 2,
    ZF_POOL_MAX_PLUS_MEAN = 3
} zf_span_pool_t;

/* Embedding mode */
typedef enum zf_embed_mode {
    ZF_EMBED_AUTO        = 0, /* embed_sidecar -> NCM concept -> hidden_last */
    ZF_EMBED_CONCEPT     = 1, /* NCM sidecar target_encoder / predictor (512-d S^511) */
    ZF_EMBED_SIDECAR     = 2, /* Frozen-backbone --embed-sidecar contrastive head */
    ZF_EMBED_HIDDEN_LAST = 3, /* Last-token L2-normalized hidden state */
    ZF_EMBED_HIDDEN_MEAN = 4  /* Mean-pooled L2-normalized hidden state */
} zf_embed_mode_t;

/* Plugin capability flags */
enum zf_plugin_caps {
    ZF_PLUGIN_CAP_HIDDEN_HOOK    = 1u << 0, /* Consumes hidden_dev / hidden_host */
    ZF_PLUGIN_CAP_SPOTLIGHT_HOOK = 1u << 1, /* Consumes spotlight_scores_dev / span_scores */
    ZF_PLUGIN_CAP_LATENT_HOOK    = 1u << 2, /* Consumes NCM latent_signals / embedding */
    ZF_PLUGIN_CAP_CUSTOM_CALL    = 1u << 3  /* Callable via /v1/plugins/{name} & zf_invoke_plugin */
};

/* Plugin invocation phase */
enum zf_plugin_phase {
    ZF_PHASE_STATE_PROBE = 0, /* Invoked inside /v1/state/probe after prefill/spotlight */
    ZF_PHASE_PLUGIN_CALL = 1  /* Invoked directly via /v1/plugins/{name} or zf_invoke_plugin */
};

/* ======================================================================================
 * Shared Zero-Decode Telemetry Structs
 * ====================================================================================== */

typedef struct zf_spatial_hotspot {
    float   x;
    float   y;
    float   box_xyxy[4];
    int32_t row;
    int32_t col;
    float   score;
    float   raw_score;
} zf_spatial_hotspot_t;

typedef struct zf_latent_signals {
    float halt_logit;
    float halt_prob;
    float drift_energy;
    float surprise_energy;
    float ebm_energy;
    float cram_energy;
} zf_latent_signals_t;

typedef struct zf_span {
    uint32_t tok_start; /* Inclusive start position in context_ids */
    uint32_t tok_end;   /* Exclusive end position in context_ids */
} zf_span_t;

/* ======================================================================================
 * Part A: Engine-Hosted C ABI Plugin System (`--plugin <path.so[:config_json]>`)
 * ====================================================================================== */

typedef struct zf_engine_meta {
    uint32_t struct_size;
    int32_t  hidden_size;
    int32_t  num_layers;
    int32_t  num_q_heads;
    int32_t  num_kv_heads;
    int32_t  vocab_size;
    int32_t  d_concept;          /* 0 if NCM sidecar is not loaded */
    int32_t  embed_dim;          /* 0 if embed sidecar is not loaded */
    int32_t  has_ncm;
    int32_t  has_decision;
    int32_t  has_embed_sidecar;
    int32_t  kv_dtype;
    void*    cuda_stream;        /* Engine's CUDA stream handle (cudaStream_t) */
} zf_engine_meta_t;

/* Host callbacks supplied to plugin->init(). Plugins can inspect device pointers without
 * linking libcudart directly by calling host->d2h_sync(), or launch custom CUDA kernels on
 * ctx->cuda_stream directly. */
typedef struct zf_host_api {
    uint32_t         abi_version;
    uint32_t         struct_size;
    zf_engine_meta_t meta;
    void*            host_ctx;
    int32_t (*d2h_sync)(void* host_ctx, void* host_dst, const void* dev_src, size_t bytes);
    void    (*log_msg)(void* host_ctx, int32_t level, const char* msg);
} zf_host_api_t;

typedef struct zf_plugin_ctx {
    uint32_t struct_size;
    uint32_t phase;                       /* zf_plugin_phase */
    int32_t  slot;
    int32_t  stop_layer;
    int32_t  layers_run;
    int32_t  hidden_size;
    int32_t  hidden_rows;
    const float* hidden_dev;              /* GPU ptr [hidden_rows, hidden_size] (nullable) */
    const float* hidden_host;             /* Host ptr [hidden_size] of final token (nullable) */
    int32_t  ctx_len;
    const float* spotlight_scores_dev;    /* GPU ptr [ctx_len] (nullable) */
    const float* spotlight_scores_host;   /* Host ptr [ctx_len] (nullable) */
    int32_t  n_spans;
    const float* span_scores;             /* Host ptr [n_spans] normalized [0,1] (nullable) */
    const float* span_raw_scores;         /* Host ptr [n_spans] raw mass (nullable) */
    int32_t  n_vision_hotspots;
    const zf_spatial_hotspot_t* vision_hotspots; /* Nullable */
    int32_t  has_latent_signals;
    zf_latent_signals_t latent_signals;
    int32_t  embed_dim;
    const float* embedding;               /* Host ptr [embed_dim] unit vector (nullable) */
    void*    cuda_stream;                 /* Engine's cudaStream_t */
    const char* params_json;              /* Optional UTF-8 JSON params (nullable) */
} zf_plugin_ctx_t;

/* Output written by plugin->invoke(). Engine copies both buffers immediately and invokes
 * plugin->free_output(state, &out) if non-NULL, so plugins manage their own heap cleanly. */
typedef struct zf_plugin_output {
    float*  values;    /* Optional typed float vector (nullable) */
    size_t  n_values;
    char*   json;      /* Optional UTF-8 JSON object/value string (nullable) */
    size_t  json_len;  /* 0 -> use strlen(json) */
    void*   user_data; /* Opaque pointer preserved for free_output() */
} zf_plugin_output_t;

typedef struct zf_plugin_descriptor {
    uint32_t    abi_version;          /* Must equal ZF_PLUGIN_ABI_VERSION */
    uint32_t    struct_size;          /* Must equal sizeof(zf_plugin_descriptor_t) */
    const char* name;                 /* Unique ASCII identifier (e.g. "cua_actionability") */
    const char* version;              /* Semantic version string */
    uint32_t    caps;                 /* Bitmask of zf_plugin_caps */
    int32_t     preferred_stop_layer; /* -1 = use caller depth; >= 0 = hint stop layer */

    int32_t (*init)(const zf_host_api_t* host, const char* config_json, void** out_state);
    void    (*destroy)(void* state);
    int32_t (*invoke)(void* state, const zf_plugin_ctx_t* ctx, zf_plugin_output_t* out);
    void    (*free_output)(void* state, zf_plugin_output_t* out);
} zf_plugin_descriptor_t;

typedef const zf_plugin_descriptor_t* (*zf_plugin_entry_fn)(void);

/* ======================================================================================
 * Part B: Embeddable Engine C ABI (`libzinfer.so`)
 * ====================================================================================== */

typedef struct zf_engine zf_engine_t;

typedef struct zf_engine_config {
    uint32_t    struct_size;
    const char* bundle_dir;           /* Required path to zinfer bundle directory */
    int32_t     gpu_device;           /* CUDA GPU index (default 0) */
    int32_t     kv_dtype;             /* zf_kv_dtype_t (default ZF_KV_DTYPE_SEALKV3) */
    uint32_t    max_seqs;             /* Default 1 */
    uint32_t    max_seq_len;          /* Default 131072 */
    uint32_t    max_tokens;           /* Prefill chunk size (default 512) */
    uint32_t    kv_pool_tokens;       /* Default 131072 */
    int32_t     cuda_graphs;          /* 0/1 (default 0 for embedded zero-decode) */
    int32_t     disable_loop;         /* 0/1 */
    const char* ncm_sidecar;          /* Nullable */
    const char* decision_sidecar;     /* Nullable */
    const char* spotlight_profile;    /* Nullable */
    const char* embed_sidecar;        /* Nullable */
} zf_engine_config_t;

typedef struct zf_spotlight_req {
    uint32_t        struct_size;
    const uint32_t* context_ids;
    size_t          context_len;
    uint32_t        ctx_start;            /* Sink boundary; tokens [ctx_start, ctx_end) are scored */
    uint32_t        ctx_end;              /* 0 -> context_len */
    const uint32_t* query_ids;
    size_t          query_len;
    uint32_t        query_score_offset;   /* Skip framing prefix inside query_ids */
    const zf_span_t* spans;               /* Optional spans to pool onto (nullable) */
    size_t          n_spans;
    int32_t         depth;                /* zf_spotlight_depth_t */
    int32_t         explicit_stop_layer;  /* < 0 -> use `depth`; >= 0 -> exact physical layer */
    int32_t         signal;               /* zf_spotlight_signal_t */
    int32_t         pool;                 /* zf_span_pool_t */
    int32_t         return_token_scores;  /* 0/1 */
} zf_spotlight_req_t;

typedef struct zf_spotlight_res {
    float*  span_scores;      /* [n_spans] normalized [0, 1] (NULL if n_spans == 0) */
    float*  span_raw_scores;  /* [n_spans] raw mass (NULL if n_spans == 0) */
    size_t  n_spans;
    float*  token_scores;     /* [n_tokens] if return_token_scores != 0, else NULL */
    size_t  n_tokens;
    int32_t layers_run;
    int32_t total_layers;
    double  prefill_ms;
    double  score_ms;
} zf_spotlight_res_t;

typedef struct zf_embed_req {
    uint32_t        struct_size;
    const uint32_t* token_ids;
    size_t          n_tokens;
    int32_t         mode;                 /* zf_embed_mode_t */
    int32_t         explicit_stop_layer;  /* < 0 -> default */
    uint32_t        dimensions;           /* 0 -> full dim; > 0 -> Matryoshka truncate + re-norm */
} zf_embed_req_t;

typedef struct zf_embed_res {
    float*  vector;       /* [dimensions] unit-normalized L2 vector */
    size_t  dimensions;
    int32_t layers_run;
    double  prefill_ms;
} zf_embed_res_t;

typedef struct zf_plugin_call {
    uint32_t        struct_size;
    const uint32_t* context_ids;          /* Required token sequence */
    size_t          context_len;
    uint32_t        ctx_start;
    uint32_t        ctx_end;              /* 0 -> context_len */
    const uint32_t* query_ids;            /* Optional: if non-NULL/non-empty, also runs Spotlight */
    size_t          query_len;
    uint32_t        query_score_offset;
    const zf_span_t* spans;               /* Optional spans for Spotlight */
    size_t          n_spans;
    int32_t         depth;                /* zf_spotlight_depth_t */
    int32_t         explicit_stop_layer;  /* < 0 -> plugin preferred_stop_layer or depth */
    int32_t         signal;               /* zf_spotlight_signal_t */
    int32_t         include_hidden;       /* 0/1 (default 1 when plugin has HIDDEN_HOOK) */
    int32_t         include_embedding;    /* 0/1 */
    int32_t         embed_mode;           /* zf_embed_mode_t */
    const char*     params_json;          /* Optional UTF-8 JSON params (nullable) */
} zf_plugin_call_t;

typedef struct zf_plugin_call_res {
    float*  values;
    size_t  n_values;
    char*   json;
    size_t  json_len;
    int32_t layers_run;
    double  prefill_ms;
    double  plugin_ms;
} zf_plugin_call_res_t;

/* Core lifecycle & utility exports from libzinfer.so */
uint32_t    zf_abi_version(void);
const char* zf_last_error(void);
void        zf_string_free(char* s);

void    zf_engine_config_default(zf_engine_config_t* out);
int32_t zf_engine_open(const zf_engine_config_t* cfg, zf_engine_t** out);
void    zf_engine_close(zf_engine_t* eng);
int32_t zf_engine_info_json(const zf_engine_t* eng, char** out_json);

int32_t zf_engine_load_plugin(zf_engine_t* eng, const char* so_path, const char* config_json);
int32_t zf_engine_list_plugins(const zf_engine_t* eng, char** out_json);

int32_t zf_spotlight_tokens(zf_engine_t* eng, const zf_spotlight_req_t* req, zf_spotlight_res_t* out);
void    zf_spotlight_res_free(zf_spotlight_res_t* res);

int32_t zf_embed_tokens(zf_engine_t* eng, const zf_embed_req_t* req, zf_embed_res_t* out);
void    zf_embed_res_free(zf_embed_res_t* res);

int32_t zf_invoke_plugin(zf_engine_t* eng, const char* plugin_name, const zf_plugin_call_t* req, zf_plugin_call_res_t* out);
void    zf_plugin_call_res_free(zf_plugin_call_res_t* res);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ZINFER_H */
