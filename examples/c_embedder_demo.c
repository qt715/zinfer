/*
 * c_embedder_demo.c — Standalone C11 host program linking libzinfer.so directly.
 *
 * Verifies ABI version, engine open, dynamic plugin loading, zero-decode Spotlight,
 * shared-backbone Embeddings, and direct C ABI plugin invocation with GPU device pointers.
 */

#include "zinfer.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr)                                                                     \
    do {                                                                                \
        int32_t _rc = (expr);                                                           \
        if (_rc != ZF_OK) {                                                             \
            fprintf(stderr, "FAIL %s -> %d: %s\n", #expr, _rc, zf_last_error());        \
            return 1;                                                                   \
        }                                                                               \
    } while (0)

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <bundle_dir> <plugin.so> <gpu_id>\n", argv[0]);
        return 2;
    }
    const char* bundle_dir = argv[1];
    const char* plugin_so  = argv[2];
    int32_t     gpu_id     = atoi(argv[3]);

    if (zf_abi_version() != ZF_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch: lib=%u header=%u\n", zf_abi_version(), ZF_ABI_VERSION);
        return 1;
    }

    zf_engine_config_t cfg;
    zf_engine_config_default(&cfg);
    cfg.bundle_dir     = bundle_dir;
    cfg.gpu_device     = gpu_id;
    cfg.kv_dtype       = ZF_KV_DTYPE_SEALKV3;
    cfg.max_seqs       = 1;
    cfg.max_seq_len    = 256;
    cfg.max_tokens     = 64;
    cfg.kv_pool_tokens = 256;
    cfg.cuda_graphs    = 0;
    cfg.disable_loop   = 1;

    zf_engine_t* eng = NULL;
    CHECK(zf_engine_open(&cfg, &eng));

    CHECK(zf_engine_load_plugin(eng, plugin_so, "{\"min_peak\":0.005}"));

    char* plugins_json = NULL;
    CHECK(zf_engine_list_plugins(eng, &plugins_json));
    if (!strstr(plugins_json, "cua_actionability")) {
        fprintf(stderr, "expected cua_actionability in plugins_json: %s\n", plugins_json);
        zf_string_free(plugins_json);
        zf_engine_close(eng);
        return 1;
    }
    printf("PLUGINS: %s\n", plugins_json);
    zf_string_free(plugins_json);

    uint32_t ctx_ids[36];
    for (uint32_t i = 0; i < 36; ++i) ctx_ids[i] = (i * 23 + 11) % 400;
    uint32_t q_ids[8];
    for (uint32_t i = 0; i < 8; ++i) q_ids[i] = (i * 19 + 77) % 400;
    zf_span_t spans[4] = {{4, 12}, {12, 20}, {20, 28}, {28, 36}};

    /* 1. Direct C ABI Spotlight */
    zf_spotlight_req_t sreq = {
        .struct_size         = (uint32_t)sizeof(zf_spotlight_req_t),
        .context_ids         = ctx_ids,
        .context_len         = 36,
        .ctx_start           = 4,
        .ctx_end             = 36,
        .query_ids           = q_ids,
        .query_len           = 8,
        .query_score_offset  = 1,
        .spans               = spans,
        .n_spans             = 4,
        .depth               = ZF_DEPTH_LOW,
        .explicit_stop_layer = -1,
        .signal              = ZF_SIGNAL_ATTN,
        .pool                = ZF_POOL_MAX_PLUS_MEAN,
        .return_token_scores = 1,
    };
    zf_spotlight_res_t sres = {0};
    CHECK(zf_spotlight_tokens(eng, &sreq, &sres));
    if (sres.n_spans != 4 || sres.n_tokens != 32 || sres.layers_run <= 0) {
        fprintf(stderr, "unexpected spotlight result n_spans=%zu n_tokens=%zu\n", sres.n_spans, sres.n_tokens);
        return 1;
    }
    printf("SPOTLIGHT: layers=%d/%d spans=[%.3f,%.3f,%.3f,%.3f] prefill=%.2fms score=%.2fms\n",
           sres.layers_run, sres.total_layers,
           sres.span_scores[0], sres.span_scores[1], sres.span_scores[2], sres.span_scores[3],
           sres.prefill_ms, sres.score_ms);
    zf_spotlight_res_free(&sres);

    /* 2. Direct C ABI Embeddings (Matryoshka 32-d) */
    zf_embed_req_t ereq = {
        .struct_size         = (uint32_t)sizeof(zf_embed_req_t),
        .token_ids           = ctx_ids,
        .n_tokens            = 24,
        .mode                = ZF_EMBED_HIDDEN_LAST,
        .explicit_stop_layer = -1,
        .dimensions          = 32,
    };
    zf_embed_res_t eres = {0};
    CHECK(zf_embed_tokens(eng, &ereq, &eres));
    double norm_sq = 0.0;
    for (size_t i = 0; i < eres.dimensions; ++i) norm_sq += (double)eres.vector[i] * (double)eres.vector[i];
    double norm = sqrt(norm_sq);
    if (eres.dimensions != 32 || fabs(norm - 1.0) > 1e-3) {
        fprintf(stderr, "bad embed dim=%zu norm=%.6f\n", eres.dimensions, norm);
        return 1;
    }
    printf("EMBED: dim=%zu norm=%.6f layers=%d prefill=%.2fms\n", eres.dimensions, norm, eres.layers_run, eres.prefill_ms);
    zf_embed_res_free(&eres);

    /* 3. Direct C ABI Plugin Invoke (reads live GPU hidden_dev + spotlight_scores_dev) */
    zf_plugin_call_t pcall = {
        .struct_size         = (uint32_t)sizeof(zf_plugin_call_t),
        .context_ids         = ctx_ids,
        .context_len         = 36,
        .ctx_start           = 4,
        .ctx_end             = 36,
        .query_ids           = q_ids,
        .query_len           = 8,
        .query_score_offset  = 1,
        .spans               = spans,
        .n_spans             = 4,
        .depth               = ZF_DEPTH_FULL,
        .explicit_stop_layer = -1,
        .signal              = ZF_SIGNAL_ATTN,
        .include_hidden      = 1,
        .include_embedding   = 1,
        .embed_mode          = ZF_EMBED_HIDDEN_LAST,
        .params_json         = "{\"source\":\"c_embedder_demo\"}",
    };
    zf_plugin_call_res_t pres = {0};
    CHECK(zf_invoke_plugin(eng, "cua_actionability", &pcall, &pres));
    if (pres.n_values != 4 || !pres.json || !strstr(pres.json, "\"d2h_hidden\":true") || !strstr(pres.json, "\"d2h_scores\":true")) {
        fprintf(stderr, "plugin output validation failed: n_values=%zu json=%s\n", pres.n_values, pres.json ? pres.json : "NULL");
        return 1;
    }
    printf("PLUGIN: values=[%.4f,%.4f,%.4f,%.1f] plugin_ms=%.3f json=%s\n",
           pres.values[0], pres.values[1], pres.values[2], pres.values[3], pres.plugin_ms, pres.json);
    zf_plugin_call_res_free(&pres);

    zf_engine_close(eng);
    printf("C_ABI_EMBEDDER_OK\n");
    return 0;
}
