/*
 * c_plugin_actionability.c — Reference C11 zero-decode plugin for zinfer (`--plugin`).
 *
 * Build:
 *   cc -O2 -shared -fPIC -Iinclude examples/c_plugin_actionability.c -o libcua_actionability.so -lm
 *
 * Run inside zinfer serve:
 *   zinfer serve --bundle ... --plugin ./libcua_actionability.so:'{"min_peak":0.02}'
 *
 * Demonstrates:
 *   1. Direct GPU device pointer inspection (`ctx->hidden_dev` & `ctx->spotlight_scores_dev`)
 *      via `host->d2h_sync` — zero libcudart linkage required in the plugin (or launch custom
 *      CUDA kernels directly on `ctx->cuda_stream`).
 *   2. Zero-decode actionability scoring combining hidden norm, Spotlight attention concentration,
 *      vision hotspot coordinates, and optional NCM latent halt/surprise signals.
 *   3. Allocator-safe dual output: typed `float values[4]` + structured JSON freed via `free_output`.
 */

#include "zinfer.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct plugin_state {
    zf_host_api_t host;
    float         min_peak;
} plugin_state_t;

static int32_t plugin_init(const zf_host_api_t* host, const char* config_json, void** out_state) {
    if (!host || host->abi_version != ZF_ABI_VERSION || !out_state) {
        return ZF_ERR_ABI_MISMATCH;
    }
    plugin_state_t* st = (plugin_state_t*)calloc(1, sizeof(plugin_state_t));
    if (!st) return ZF_ERR_OOM;
    st->host = *host;
    st->min_peak = 0.01f;
    if (config_json && strstr(config_json, "min_peak")) {
        const char* p = strstr(config_json, "min_peak");
        const char* colon = strchr(p, ':');
        if (colon) {
            float v = strtof(colon + 1, NULL);
            if (v > 0.0f && isfinite(v)) st->min_peak = v;
        }
    }
    *out_state = st;
    return ZF_OK;
}

static void plugin_destroy(void* state) {
    free(state);
}

static int32_t plugin_invoke(void* state, const zf_plugin_ctx_t* ctx, zf_plugin_output_t* out) {
    plugin_state_t* st = (plugin_state_t*)state;
    if (!st || !ctx || !out || ctx->struct_size != sizeof(zf_plugin_ctx_t)) {
        return ZF_ERR_INVALID_ARG;
    }

    /* 1. Verify direct GPU device pointer read (`hidden_dev`, final row) via host->d2h_sync. */
    float hidden_l2 = 0.0f;
    int   d2h_hidden_ok = 0;
    if (ctx->hidden_dev && ctx->hidden_rows > 0 && ctx->hidden_size > 0 && st->host.d2h_sync) {
        size_t n = (size_t)ctx->hidden_size;
        float* buf = (float*)malloc(n * sizeof(float));
        if (!buf) return ZF_ERR_OOM;
        const float* last_row_dev = ctx->hidden_dev + (size_t)(ctx->hidden_rows - 1) * n;
        if (st->host.d2h_sync(st->host.host_ctx, buf, last_row_dev, n * sizeof(float)) == ZF_OK) {
            double sq = 0.0;
            for (size_t i = 0; i < n; ++i) sq += (double)buf[i] * (double)buf[i];
            hidden_l2 = (float)sqrt(sq);
            d2h_hidden_ok = 1;
        }
        free(buf);
    } else if (ctx->hidden_host && ctx->hidden_size > 0) {
        double sq = 0.0;
        for (int i = 0; i < ctx->hidden_size; ++i) sq += (double)ctx->hidden_host[i] * (double)ctx->hidden_host[i];
        hidden_l2 = (float)sqrt(sq);
    }

    /* 2. Inspect Spotlight scores directly from GPU device buffer if present. */
    float attn_mass = 0.0f;
    float peak_tok = 0.0f;
    int   d2h_scores_ok = 0;
    if (ctx->spotlight_scores_dev && ctx->ctx_len > 0 && st->host.d2h_sync) {
        size_t n = (size_t)ctx->ctx_len;
        float* sbuf = (float*)malloc(n * sizeof(float));
        if (!sbuf) return ZF_ERR_OOM;
        if (st->host.d2h_sync(st->host.host_ctx, sbuf, ctx->spotlight_scores_dev, n * sizeof(float)) == ZF_OK) {
            for (size_t i = 0; i < n; ++i) {
                attn_mass += sbuf[i];
                if (sbuf[i] > peak_tok) peak_tok = sbuf[i];
            }
            d2h_scores_ok = 1;
        }
        free(sbuf);
    }

    /* 3. Find hottest span and optional vision hotspot. */
    int   best_span = -1;
    float best_span_raw = 0.0f;
    if (ctx->span_raw_scores && ctx->n_spans > 0) {
        for (int i = 0; i < ctx->n_spans; ++i) {
            if (ctx->span_raw_scores[i] > best_span_raw) {
                best_span_raw = ctx->span_raw_scores[i];
                best_span = i;
            }
        }
    }

    float click_x = -1.0f, click_y = -1.0f;
    if (ctx->vision_hotspots && ctx->n_vision_hotspots > 0) {
        click_x = ctx->vision_hotspots[0].x;
        click_y = ctx->vision_hotspots[0].y;
    }

    int actionable = (peak_tok >= st->min_peak || best_span_raw >= st->min_peak || hidden_l2 > 0.0f);
    if (ctx->has_latent_signals && ctx->latent_signals.halt_prob < 0.3f) {
        actionable = 0;
    }
    const char* rec_action = (click_x >= 0.0f && actionable) ? "click"
                           : (actionable ? "select_span" : "escalate_text");

    /* Emit typed float[4] + JSON summary. */
    float* vals = (float*)malloc(4 * sizeof(float));
    char*  js   = (char*)malloc(512);
    if (!vals || !js) {
        free(vals);
        free(js);
        return ZF_ERR_OOM;
    }
    vals[0] = hidden_l2;
    vals[1] = peak_tok;
    vals[2] = attn_mass;
    vals[3] = actionable ? 1.0f : 0.0f;

    int written = snprintf(
        js,
        512,
        "{\"actionable\":%s,\"recommended_action\":\"%s\",\"best_span\":%d,"
        "\"hidden_l2\":%.6f,\"peak_tok_score\":%.6f,\"attn_mass\":%.6f,"
        "\"click_x\":%.4f,\"click_y\":%.4f,\"d2h_hidden\":%s,\"d2h_scores\":%s,"
        "\"layers_run\":%d,\"embed_dim\":%d}",
        actionable ? "true" : "false",
        rec_action,
        best_span,
        hidden_l2,
        peak_tok,
        attn_mass,
        click_x,
        click_y,
        d2h_hidden_ok ? "true" : "false",
        d2h_scores_ok ? "true" : "false",
        ctx->layers_run,
        ctx->embed_dim);

    out->values    = vals;
    out->n_values  = 4;
    out->json      = js;
    out->json_len  = written > 0 ? (size_t)written : 0;
    out->user_data = NULL;
    return ZF_OK;
}

static void plugin_free_output(void* state, zf_plugin_output_t* out) {
    (void)state;
    if (!out) return;
    free(out->values);
    free(out->json);
    out->values = NULL;
    out->n_values = 0;
    out->json = NULL;
    out->json_len = 0;
}

static const zf_plugin_descriptor_t kDesc = {
    .abi_version          = ZF_PLUGIN_ABI_VERSION,
    .struct_size          = (uint32_t)sizeof(zf_plugin_descriptor_t),
    .name                 = "cua_actionability",
    .version              = "0.1.0",
    .caps                 = ZF_PLUGIN_CAP_HIDDEN_HOOK | ZF_PLUGIN_CAP_SPOTLIGHT_HOOK |
                            ZF_PLUGIN_CAP_LATENT_HOOK | ZF_PLUGIN_CAP_CUSTOM_CALL,
    .preferred_stop_layer = -1,
    .init                 = plugin_init,
    .destroy              = plugin_destroy,
    .invoke               = plugin_invoke,
    .free_output          = plugin_free_output,
};

const zf_plugin_descriptor_t* zf_plugin_descriptor(void) {
    return &kDesc;
}
