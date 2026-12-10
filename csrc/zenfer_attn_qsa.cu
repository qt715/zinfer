                ? k[size_t(start + rel) * ld_k + size_t(h) * dim + i]
                ? v[size_t(start + rel) * ld_v + size_t(h) * dim + i]
    float* out, int ld_out) {
    const int tail_blk = kIsSeal ? (positions[cu_seqlens[b + 1] - 1] + 1) / ZF_KV_BLOCK : -1;
                    const size_t off_k = ((size_t(slot) * 2 + 0) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                    const size_t off_v = ((size_t(slot) * 2 + 1) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                    stage_kv<ZF_KV_F16>(reinterpret_cast<const uint8_t*>(sealkv_tail) + off_k, dim, lane, tile_k[warp]);
                    stage_kv<ZF_KV_F16>(reinterpret_cast<const uint8_t*>(sealkv_tail) + off_v, dim, lane, tile_v[warp]);
                  int Hq, int Hkv, int head_dim, float scale, const void* sealkv_sink, const void* sealkv_tail, float* out,
                  int ld_out, cudaStream_t stream) {
                head_dim, scale, sk, st, out, ld_out);
                head_dim, scale, sk, st, out, ld_out);
                head_dim, scale, sk, st, out, ld_out);
                head_dim, scale, sk, st, out, ld_out);
                head_dim, scale, sk, st, out, ld_out);