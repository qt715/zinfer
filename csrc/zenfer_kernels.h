                  int Hq, int Hkv, int head_dim, float scale, const void* sealkv_sink, const void* sealkv_tail, float* out,
                  int ld_out, cudaStream_t stream);