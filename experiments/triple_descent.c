// Descent for repeating circuits of three-input gates (8-entry tables). See triple_descent.py
// A gate reads wires a, b, c and gives bit (x + 2y + 4z) of its table t. For one slot the flip effects
// q[case] (loss drop if the gate gives 1 instead of 0, exact for each cell and case) give, for any three
// wires, the best table: entry p is 1 iff the effects of the cases with pattern p sum to more than 0.
// Proposals: the current wires, one wire replaced by any signal, two wires replaced (pairs of the best
// singles); each with its best table; the best `many` (with Gumbel noise of the heat) are scored exactly.
// gcc -O3 -march=native -ffast-math -shared -fPIC. Cases: up to 512, w words of 64.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef int64_t I;
typedef uint64_t U;
enum { KMAX = 64, JMAX = 256, WMAX = 8, CAND = 256 };

typedef struct { uint64_t s[2]; } R;
static inline uint64_t next(R *r) {
    uint64_t a = r->s[0], b = r->s[1], x = a + b;
    b ^= a; r->s[0] = ((a << 24) | (a >> 40)) ^ b ^ (b << 16); r->s[1] = (b << 37) | (b >> 27);
    return x;
}
static inline I below(R *r, I n) { return (I)(((unsigned __int128)next(r) * (uint64_t)n) >> 64); }
static inline double uniform(R *r) { return ((next(r) >> 11) + .5) * 0x1p-53; }

typedef struct {
    I M, K, codes, base, votes, J, d, w, prefix;
    const I *ad, *vote; const U *Y; U mask[WMAX]; const double *L;
    I nc, cells[JMAX];
    I a[KMAX], b[KMAX], c[KMAX], t[KMAX]; uint8_t used[KMAX], fixed[KMAX]; I ks[KMAX], nk;
    U *V, *N; uint8_t *live, *moved; float *base0;  // base0: loss of each case as it is
} S;

static inline int needs(I t) {  // which of the three wires the table reads
    int q = 0;
    for (int p = 0; p < 8; p++) {
        if ((t >> p & 1) != (t >> (p ^ 1) & 1)) q |= 1;
        if ((t >> p & 1) != (t >> (p ^ 2) & 1)) q |= 2;
        if ((t >> p & 1) != (t >> (p ^ 4) & 1)) q |= 4;
    }
    return q;
}
static inline U gate(U x, U y, U z, I t) {
    U m[8]; for (int p = 0; p < 8; p++) m[p] = -(U)(t >> p & 1);
    U f0 = (y & ((x & m[3]) | (~x & m[2]))) | (~y & ((x & m[1]) | (~x & m[0])));
    U f1 = (y & ((x & m[7]) | (~x & m[6]))) | (~y & ((x & m[5]) | (~x & m[4])));
    return (z & f1) | (~z & f0);
}
static I closure(S *s) {
    I st[KMAX], m = 0, K = s->K; memset(s->used, 0, K);
    for (I k = K - s->votes; k < K; k++) s->used[k] = 1, st[m++] = k;
    while (m) {
        I k = st[--m]; int q = needs(s->t[k]); I w3[3] = {s->a[k], s->b[k], s->c[k]};
        for (int j = 0; j < 3; j++) if ((q >> j & 1) && w3[j] >= s->base) { I z = (w3[j] - s->base) % K; if (!s->used[z]) s->used[z] = 1, st[m++] = z; }
    }
    s->nk = 0; for (I k = 0; k < K; k++) if (s->used[k]) s->ks[s->nk++] = k;
    return s->nk;
}
#define SIG(i) (s->V + (i) * s->w)
static void forward(S *s, int all) {
    I K = s->K, n = all ? K : s->nk, w = s->w;
    for (I i = 0; i < s->M; i++) {
        const I *ad = s->ad + i * s->codes;
        for (I z = 0; z < n; z++) {
            I k = all ? z : s->ks[z]; U *o = SIG(s->d + i * K + k), *x = SIG(ad[s->a[k]]), *y = SIG(ad[s->b[k]]), *v = SIG(ad[s->c[k]]);
            for (I u = 0; u < w; u++) o[u] = gate(x[u], y[u], v[u], s->t[k]);
        }
    }
}
// loss of every case, with votes read through get(cell, slot): cases after their first wrong output count raw bits (prefix)
static double cases(S *s, U *(*get)(S *, I, I), float *out) {
    I K = s->K, w = s->w; double e = 0; U ok[WMAX]; memcpy(ok, s->mask, sizeof ok);
    if (out) for (I n = 0; n < 64 * w; n++) out[n] = 0;
    for (I v = 0; v < s->nc; v++) {
        I i = s->cells[v], j = s->vote[i * K + K - 1]; const U *Y = s->Y + j * WMAX;
        for (I u = 0; u < w; u++) {
            U p0 = 0, p1 = 0, p2 = 0;  // count of right votes, bit-sliced
            for (I k = K - s->votes; k < K; k++) { U x = ~(get(s, i, k)[u] ^ Y[u]), a0 = p0 & x; p0 ^= x; U a1 = p1 & a0; p1 ^= a0; p2 ^= a1; }
            U bad = 0, m = s->mask[u];
            for (int z = 0; z <= s->votes; z++) {
                U e0 = (z & 1 ? p0 : ~p0) & (z & 2 ? p1 : ~p1) & (z & 4 ? p2 : ~p2) & m;
                U live = e0 & ok[u], dead = e0 & ~ok[u];
                double lz = s->L[2 * z], lr = s->prefix ? s->L[s->votes] : lz;
                e += __builtin_popcountll(live) * lz + __builtin_popcountll(dead) * lr;
                if (out) for (U x = live; x; x &= x - 1) out[64 * u + __builtin_ctzll(x)] += lz;
                if (out) for (U x = dead; x; x &= x - 1) out[64 * u + __builtin_ctzll(x)] += lr;
                if (2 * z <= s->votes) bad |= e0;
            }
            if (s->prefix) ok[u] &= ~bad;
        }
    }
    return e;
}
static U *plain(S *s, I i, I k) { return SIG(s->d + i * s->K + k); }
static U *flipped(S *s, I i, I k) { I g = s->d + i * s->K + k; return s->moved[g] ? s->N + g * s->w : SIG(g); }
static double loss(S *s) { return cases(s, plain, 0); }
static void mark(S *s) {
    I K = s->K; memset(s->live, 0, s->d + s->M * K);
    for (I i = s->M - 1; i >= 0; i--)
        for (I z = s->nk - 1; z >= 0; z--) {
            I k = s->ks[z]; uint8_t *l = s->live + s->d + i * K + k;
            if (s->vote[i * K + k] >= 0) *l = 1;
            if (*l) { const I *ad = s->ad + i * s->codes; int q = needs(s->t[k]); if (q & 1) s->live[ad[s->a[k]]] = 1; if (q & 2) s->live[ad[s->b[k]]] = 1; if (q & 4) s->live[ad[s->c[k]]] = 1; }
        }
}
// q[case]: loss drop if gate (i0, k0) gives 1 instead of 0. base0 must hold the loss of each case
static int flip(S *s, I i0, I k0, float *q) {
    I K = s->K, w = s->w, g0 = s->d + i0 * K + k0; int any = 0;
    memset(s->moved, 0, s->d + s->M * K);
    for (I u = 0; u < w; u++) s->N[g0 * w + u] = ~SIG(g0)[u];
    s->moved[g0] = 1; if (s->vote[i0 * K + k0] >= 0) any = 1;
    for (I i = i0; i < s->M; i++) {
        const I *ad = s->ad + i * s->codes;
        for (I z = 0; z < s->nk; z++) {
            I k = s->ks[z], g = s->d + i * K + k;
            if (g <= g0 || !s->live[g]) continue;
            I x = ad[s->a[k]], y = ad[s->b[k]], v = ad[s->c[k]];
            if (!(s->moved[x] | s->moved[y] | s->moved[v])) continue;
            U *X = s->moved[x] ? s->N + x * w : SIG(x), *Y = s->moved[y] ? s->N + y * w : SIG(y), *Z = s->moved[v] ? s->N + v * w : SIG(v), dif = 0;
            for (I u = 0; u < w; u++) { U n = gate(X[u], Y[u], Z[u], s->t[k]); s->N[g * w + u] = n; dif |= n ^ SIG(g)[u]; }
            if (!dif) continue;
            s->moved[g] = 1; if (s->vote[i * K + k] >= 0) any = 1;
        }
    }
    if (!any) return 0;
    float f[64 * WMAX]; cases(s, flipped, f);
    for (I n = 0; n < 64 * w; n++) { int bit = SIG(g0)[n >> 6] >> (n & 63) & 1, in = s->mask[n >> 6] >> (n & 63) & 1; q[n] = !in ? 0 : bit ? f[n] - s->base0[n] : s->base0[n] - f[n]; }
    return 1;
}
static S *make(I M, I K, I codes, I base, I votes, I J, I d, const I *ad, const I *vote, const U *X, const U *Y, const U *mask, const double *L, I prefix, const I *a, const I *b, const I *c, const I *t) {
    S *s = calloc(1, sizeof(S)); I w = 0; for (int u = 0; u < WMAX; u++) if (mask[u]) w = u + 1;
    s->M = M; s->K = K; s->codes = codes; s->base = base; s->votes = votes; s->J = J; s->d = d; s->w = w; s->prefix = prefix & 1;
    s->ad = ad; s->vote = vote; s->Y = Y; memcpy(s->mask, mask, sizeof s->mask); s->L = L;
    I Sg = d + M * K; s->V = calloc(Sg * w, 8); s->N = calloc(Sg * w, 8); s->live = calloc(Sg, 1); s->moved = calloc(Sg, 1); s->base0 = calloc(64 * WMAX, 4);
    for (I i = 0; i < d; i++) for (I u = 0; u < w; u++) s->V[i * w + u] = X[i * WMAX + u];
    for (I i = 0; i < M; i++) if (vote[i * K + K - 1] >= 0) s->cells[s->nc++] = i;
    memcpy(s->a, a, K * 8); memcpy(s->b, b, K * 8); memcpy(s->c, c, K * 8); memcpy(s->t, t, K * 8);
    return s;
}
static void drop(S *s) { free(s->V); free(s->N); free(s->live); free(s->moved); free(s->base0); free(s); }

typedef struct { float v; I x, y, z, t; } Cand;
static inline float worst(Cand *c, int n, int *w) { *w = 0; for (int i = 1; i < n; i++) if (c[i].v < c[*w].v) *w = i; return c[*w].v; }
static inline void offer(Cand *cs, int many, int *at, float *low, Cand x) { if (x.v > *low) { cs[*at] = x; *low = worst(cs, many, at); } }
// best table and its first-order value from the sums of q by pattern
static inline float best8(const float *sp, I *t) { float v = 0; *t = 0; for (int p = 0; p < 8; p++) if (sp[p] > 0) v += sp[p], *t |= 1 << p; return v; }

// The cases of slot k: q and the bits of every readable signal, from live cells in random order until `cap` cases
typedef struct { I m; float *q; uint8_t *B; I room; } Bank;
static void bank(S *s, R *r, I k, I cap, Bank *bk, I *order) {
    I K = s->K, w = s->w, own = s->codes - K, nk = own + k, ln = 0; float q[64 * WMAX];
    forward(s, 1); cases(s, plain, s->base0); mark(s); bk->m = 0;
    for (I i = 0; i < s->M; i++) if (s->live[s->d + i * K + k]) { I z = below(r, ln + 1); order[ln++] = order[z]; order[z] = i; }
    for (I e = 0; e < ln && bk->m < cap; e++) {
        I i = order[e]; if (!flip(s, i, k, q)) continue; const I *ad = s->ad + i * s->codes;
        for (I n = 0; n < 64 * w; n++) {
            if (q[n] == 0 || bk->m >= bk->room) continue;
            I m = bk->m++; bk->q[m] = q[n];
            for (I x = 0; x < nk; x++) bk->B[x * bk->room + m] = SIG(ad[x])[n >> 6] >> (n & 63) & 1;
        }
    }
}
// first-order proposals for slot k from the bank: keep the `many` best (value + heat * Gumbel)
static int propose(S *s, R *r, I k, Bank *bk, double h, int many, int T, Cand *cs) {
    I own = s->codes - s->K, nk = own + k, m = bk->m, wk[3] = {s->a[k], s->b[k], s->c[k]};
    float *q = bk->q; int at = 0; float low = -1e30f; for (int z = 0; z < many; z++) cs[z].v = -1e30f;
    if (!m) return 0;
    float cur = 0; for (I n = 0; n < m; n++) { int p = bk->B[wk[0] * bk->room + n] | bk->B[wk[1] * bk->room + n] << 1 | bk->B[wk[2] * bk->room + n] << 2; cur += (s->t[k] >> p & 1) * q[n]; }
    float *wp = malloc(sizeof(float) * 4 * m), *D = malloc(sizeof(float) * 3 * 4 * nk), tot[3][4];
    I top[3][32]; float topv[3][32]; if (T > 32) T = 32;
    for (int j = 0; j < 3; j++) {  // replace wire j: classes by the other two wires
        int o1 = (j + 1) % 3, o2 = (j + 2) % 3;
        for (int p = 0; p < 4; p++) tot[j][p] = 0;
        for (I n = 0; n < m; n++) { int p = bk->B[wk[o1] * bk->room + n] | bk->B[wk[o2] * bk->room + n] << 1; for (int z = 0; z < 4; z++) wp[z * m + n] = z == p ? q[n] : 0; tot[j][p] += q[n]; }
        for (int z = 0; z < T; z++) topv[j][z] = -1e30f, top[j][z] = -1;
        for (I x = 0; x < nk; x++) {
            const uint8_t *bx = bk->B + x * bk->room; float sp[8], *Dx = D + (j * nk + x) * 4;
            for (int p = 0; p < 4; p++) { float a = 0; const float *wq = wp + p * m; for (I n = 0; n < m; n++) a += bx[n] * wq[n]; Dx[p] = a; }
            for (int p = 0; p < 4; p++) {  // pattern bits: wire j, o1, o2
                for (int b = 0; b < 2; b++) {
                    int pat = b << j | (p & 1) << o1 | (p >> 1) << o2;
                    sp[pat] = b ? Dx[p] : tot[j][p] - Dx[p];
                }
            }
            I t; float v = best8(sp, &t) - cur;
            int ww = 0; for (int z = 1; z < T; z++) if (topv[j][z] < topv[j][ww]) ww = z;
            if (v > topv[j][ww]) topv[j][ww] = v, top[j][ww] = x;
            I w3[3] = {wk[0], wk[1], wk[2]}; w3[j] = x;
            if (x == wk[j] && t == s->t[k]) continue;
            offer(cs, many, &at, &low, (Cand){v + h * -logf(-logf(uniform(r))), w3[0], w3[1], w3[2], t});
        }
    }
    for (int j = 0; j < 3; j++) {  // replace wires j and j2 (pairs of the best singles), keep wire r3
        int j2 = (j + 1) % 3, r3 = (j + 2) % 3;
        for (int e1 = 0; e1 < T; e1++) for (int e2 = 0; e2 < T; e2++) {
            I x = top[j][e1], y = top[j2][e2]; if (x < 0 || y < 0) continue;
            const uint8_t *bx = bk->B + x * bk->room, *by = bk->B + y * bk->room, *br = bk->B + wk[r3] * bk->room;
            float sp[8] = {0};
            for (I n = 0; n < m; n++) sp[bx[n] << j | by[n] << j2 | br[n] << r3] += q[n];
            I t; float v = best8(sp, &t) - cur; I w3[3]; w3[j] = x; w3[j2] = y; w3[r3] = wk[r3];
            offer(cs, many, &at, &low, (Cand){v + h * -logf(-logf(uniform(r))), w3[0], w3[1], w3[2], t});
        }
    }
    free(wp); free(D);
    return 1;
}
static void keep(S *s, I *ka, I *kb, I *kc, I *kt) { memcpy(ka, s->a, KMAX * 8); memcpy(kb, s->b, KMAX * 8); memcpy(kc, s->c, KMAX * 8); memcpy(kt, s->t, KMAX * 8); }

double climb(I seed, I M, I K, I codes, I base, I votes, I J, I d, const I *ad, const I *vote, const U *X, const U *Y, const U *mask, const double *L, I prefix,
             double unit, double h, I sweeps, I many, I T, I cap, I *fixed, I *a, I *b, I *c, I *t, double *state) {
    R r = {{0x9E3779B97F4A7C15ull * (seed + 1), 0xD1B54A32D192ED03ull ^ (uint64_t)seed}}; for (int i = 0; i < 20; i++) next(&r);
    S *s = make(M, K, codes, base, votes, J, d, ad, vote, X, Y, mask, L, prefix, a, b, c, t); for (I k = 0; k < K; k++) s->fixed[k] = fixed[k];
    I own = codes - K; if (many > CAND) many = CAND;
    Bank bk; bk.room = cap + 64 * WMAX; bk.q = malloc(4 * bk.room); bk.B = malloc(codes * bk.room); I *order = malloc(8 * M); Cand cs[CAND];
    I n = closure(s); forward(s, 0); double lo = loss(s), E = lo + unit * n, top = E;
    I ka[KMAX], kb[KMAX], kc[KMAX], kt[KMAX]; keep(s, ka, kb, kc, kt); I kn = n; double kl = lo;
    for (I sweep = 0; sweep < sweeps; sweep++) {
        for (I k = 0; k < K; k++) if (!s->used[k] && !s->fixed[k]) s->a[k] = below(&r, own + k), s->b[k] = below(&r, own + k), s->c[k] = below(&r, own + k), s->t[k] = 1 + below(&r, 254);
        I perm[KMAX]; for (I k = 0; k < K; k++) { I z = below(&r, k + 1); perm[k] = perm[z]; perm[z] = k; }
        for (I p = 0; p < K; p++) {
            I k = perm[p]; if (!s->used[k] || s->fixed[k]) continue;
            bank(s, &r, k, cap, &bk, order);
            if (!propose(s, &r, k, &bk, h, many, T, cs)) continue;
            I o[4] = {s->a[k], s->b[k], s->c[k], s->t[k]}; double eb = 1e300; int wb = -1; I nb = n;
            for (int z = 0; z < many; z++) {
                if (cs[z].v < -1e29f) continue;
                s->a[k] = cs[z].x; s->b[k] = cs[z].y; s->c[k] = cs[z].z; s->t[k] = cs[z].t;
                I nn = closure(s); forward(s, 0); double e = loss(s) + unit * nn;
                if (e < eb) eb = e, wb = z, nb = nn;
            }
            if (wb >= 0 && (eb <= E || uniform(&r) < exp((E - eb) / h))) { s->a[k] = cs[wb].x; s->b[k] = cs[wb].y; s->c[k] = cs[wb].z; s->t[k] = cs[wb].t; E = eb; n = nb; }
            else { s->a[k] = o[0]; s->b[k] = o[1]; s->c[k] = o[2]; s->t[k] = o[3]; }
            closure(s); lo = E - unit * n;
            if (E < top) { top = E; kn = n; kl = lo; keep(s, ka, kb, kc, kt); }
        }
    }
    memcpy(a, ka, K * 8); memcpy(b, kb, K * 8); memcpy(c, kc, K * 8); memcpy(t, kt, K * 8);
    state[0] = kl; state[1] = kn;
    free(bk.q); free(bk.B); free(order); drop(s);
    return top;
}
// loss of a circuit, and (if q) the flip effects of gate (i, k)
double probe(I M, I K, I codes, I base, I votes, I J, I d, const I *ad, const I *vote, const U *X, const U *Y, const U *mask, const double *L, I prefix, const I *a, const I *b, const I *c, const I *t, I i, I k, float *q) {
    S *s = make(M, K, codes, base, votes, J, d, ad, vote, X, Y, mask, L, prefix, a, b, c, t);
    closure(s); forward(s, 1); double l = cases(s, plain, s->base0); mark(s);
    if (q) { memset(q, 0, 4 * 512); if (s->live[d + i * K + k]) flip(s, i, k, q); }
    drop(s); return l;
}
// one bit per case: some output wrong
void grade(I M, I K, I codes, I base, I votes, I J, I d, const I *ad, const I *vote, const U *X, const U *Y, const U *mask, const double *L, I prefix, const I *a, const I *b, const I *c, const I *t, U *wrong) {
    S *s = make(M, K, codes, base, votes, J, d, ad, vote, X, Y, mask, L, 1, a, b, c, t); closure(s); forward(s, 1);
    for (I u = 0; u < WMAX; u++) wrong[u] = 0;
    for (I v = 0; v < s->nc; v++) {
        I i = s->cells[v], j = vote[i * K + K - 1];
        for (I u = 0; u < s->w; u++) { int cnt[64] = {0}; for (I k = K - votes; k < K; k++) { U x = ~(plain(s, i, k)[u] ^ Y[j * WMAX + u]); for (int n = 0; n < 64; n++) cnt[n] += x >> n & 1; } for (int n = 0; n < 64; n++) if (2 * cnt[n] <= votes) wrong[u] |= 1ull << n; }
    }
    for (I u = 0; u < WMAX; u++) wrong[u] &= mask[u];
    drop(s);
}
// Diagnosis. steepest: the best single-slot change over every free used slot. For each slot all triples of signals it can
// read are screened by first-order value (each with its best table); the best `many` are scored exactly.
// Returns the new energy, writes the change to out[5] (slot, a, b, c, t; slot -1: none better).
double steepest(I M, I K, I codes, I base, I votes, I J, I d, const I *ad, const I *vote, const U *X, const U *Y, const U *mask, const double *L, I prefix, const I *a, const I *b, const I *c, const I *t, const I *fixed, double unit, I many, I *out) {
    S *s = make(M, K, codes, base, votes, J, d, ad, vote, X, Y, mask, L, prefix, a, b, c, t);
    I own = codes - K, n0 = closure(s); forward(s, 0); double best = loss(s) + unit * n0; out[0] = -1; if (many > CAND) many = CAND;
    Bank bk; bk.room = 64 * s->w * M + 64; bk.q = malloc(4 * bk.room); bk.B = malloc(codes * bk.room); I *order = malloc(8 * M); R r = {{1, 2}}; Cand cs[CAND];
    I ks[KMAX], nks = s->nk; memcpy(ks, s->ks, sizeof ks);
    for (I z = 0; z < nks; z++) {
        I k = ks[z]; if (fixed[k]) continue;
        closure(s); bank(s, &r, k, bk.room, &bk, order); I nk = own + k, m = bk.m; if (!m) continue;
        I o[4] = {s->a[k], s->b[k], s->c[k], s->t[k]}; int at = 0; float low = -1e30f; for (int e = 0; e < many; e++) cs[e].v = -1e30f;
        for (I x = 0; x < nk; x++) for (I y = x + 1; y < nk; y++) {
            const uint8_t *bx = bk.B + x * bk.room, *by = bk.B + y * bk.room; float base4[4] = {0};
            for (I e = 0; e < m; e++) base4[bx[e] | by[e] << 1] += bk.q[e];
            for (I v = y + 1; v < nk; v++) {
                const uint8_t *bv = bk.B + v * bk.room; float sp[8] = {0};
                for (I e = 0; e < m; e++) if (bv[e]) sp[4 | bx[e] | by[e] << 1] += bk.q[e];
                for (int p = 0; p < 4; p++) sp[p] = base4[p] - sp[4 | p];
                I tt; float val = best8(sp, &tt); if (!tt || tt == 255) continue;
                offer(cs, many, &at, &low, (Cand){val, x, y, v, tt});
            }
        }
        for (int e = 0; e < many; e++) {
            if (cs[e].v < -1e29f) continue;
            s->a[k] = cs[e].x; s->b[k] = cs[e].y; s->c[k] = cs[e].z; s->t[k] = cs[e].t; I nn = closure(s); forward(s, 0); double en = loss(s) + unit * nn;
            if (en < best - 1e-9) best = en, out[0] = k, out[1] = cs[e].x, out[2] = cs[e].y, out[3] = cs[e].z, out[4] = cs[e].t;
        }
        s->a[k] = o[0]; s->b[k] = o[1]; s->c[k] = o[2]; s->t[k] = o[3]; closure(s); forward(s, 1);
    }
    free(bk.q); free(bk.B); free(order); drop(s);
    return best;
}
// Diagnosis. rank of the gate (x, y, v, tt) in slot k among all triples by first-order value (with each triple's best table)
I rank(I M, I K, I codes, I base, I votes, I J, I d, const I *ad, const I *vote, const U *X, const U *Y, const U *mask, const double *L, I prefix, const I *a, const I *b, const I *c, const I *t, I k, I x0, I y0, I v0, I t0, I *total) {
    S *s = make(M, K, codes, base, votes, J, d, ad, vote, X, Y, mask, L, prefix, a, b, c, t);
    I own = codes - K, nk = own + k; closure(s); Bank bk; bk.room = 64 * s->w * M + 64; bk.q = malloc(4 * bk.room); bk.B = malloc(codes * bk.room); I *order = malloc(8 * M); R r = {{1, 2}};
    bank(s, &r, k, bk.room, &bk, order); I m = bk.m;
    float truth = 0; for (I e = 0; e < m; e++) { int p = bk.B[x0 * bk.room + e] | bk.B[y0 * bk.room + e] << 1 | bk.B[v0 * bk.room + e] << 2; truth += (t0 >> p & 1) * bk.q[e]; }
    I better = 0, all = 0;
    for (I x = 0; x < nk; x++) for (I y = x + 1; y < nk; y++) {
        const uint8_t *bx = bk.B + x * bk.room, *by = bk.B + y * bk.room; float base4[4] = {0};
        for (I e = 0; e < m; e++) base4[bx[e] | by[e] << 1] += bk.q[e];
        for (I v = y + 1; v < nk; v++) {
            const uint8_t *bv = bk.B + v * bk.room; float sp[8] = {0};
            for (I e = 0; e < m; e++) if (bv[e]) sp[4 | bx[e] | by[e] << 1] += bk.q[e];
            for (int p = 0; p < 4; p++) sp[p] = base4[p] - sp[4 | p];
            I tt; float val = best8(sp, &tt); all++; if (val > truth + 1e-3f) better++;
        }
    }
    *total = all; free(bk.q); free(bk.B); free(order); drop(s);
    return better;
}
