// Build against the pinned upstream llama2.c run.c (see README).
#define TESTING
#include "run.c"
#include <errno.h>
#include <limits.h>

static void write_vector(FILE *out, const float *vector, int n) {
    for (int i = 0; i < n; ++i) {
        fprintf(out, i == 0 ? "%.9g" : " %.9g", vector[i]);
    }
    fputc('\n', out);
}

int main(int argc, char **argv) {
    if (argc != 7) {
        fprintf(stderr, "usage: capture_llama2c MODEL TOKENIZER PROMPT HEAD QKV_TXT WEIGHTS_TXT\n");
        return 2;
    }
    Transformer model;
    build_transformer(&model, argv[1]);
    Config p = model.config;
    char *end = NULL;
    errno = 0;
    long head = strtol(argv[4], &end, 10);
    if (errno || end == argv[4] || *end || head < 0 || head >= p.n_heads) return 2;
    Tokenizer tokenizer;
    build_tokenizer(&tokenizer, argv[2], p.vocab_size);
    size_t prompt_bytes = strlen(argv[3]);
    if (prompt_bytes > INT_MAX - 3) return 2;
    int *ids = calloc(prompt_bytes + 3, sizeof(int));
    if (!ids) return 1;
    int tokens = 0;
    encode(&tokenizer, argv[3], 1, 0, ids, &tokens);
    if (tokens < 2 || tokens > p.seq_len) {
        fprintf(stderr, "invalid prompt token count %d (context %d)\n", tokens, p.seq_len);
        return 2;
    }
    for (int t = 0; t < tokens; ++t) forward(&model, ids[t], t);
    FILE *out = fopen(argv[5], "w");
    FILE *check = fopen(argv[6], "w");
    if (!out || !check) { perror("capture output"); return 1; }
    const int d = p.dim / p.n_heads;
    const int stride = p.n_kv_heads * d;
    const int kv_head = (int)head / (p.n_heads / p.n_kv_heads);
    const size_t offset = (size_t)(p.n_layers - 1) * p.seq_len * stride + kv_head * d;
    fprintf(out, "QOZQKV1 %d %d\n", tokens, d);
    write_vector(out, model.state.q + head * d, d);
    for (int t = 0; t < tokens; ++t) write_vector(out, model.state.key_cache + offset + t * stride, d);
    for (int t = 0; t < tokens; ++t) write_vector(out, model.state.value_cache + offset + t * stride, d);
    write_vector(check, model.state.att + head * p.seq_len, tokens);
    fprintf(stderr, "tokens=%d head_dim=%d layer=%d query_head=%ld kv_head=%d\nids=", tokens, d, p.n_layers - 1, head, kv_head);
    for (int i = 0; i < tokens; ++i) fprintf(stderr, i ? ",%d" : "%d", ids[i]);
    fputc('\n', stderr);
    free(ids);
    free_tokenizer(&tokenizer);
    free_transformer(&model);
    if (fclose(out) || fclose(check)) return 1;
    return 0;
}
