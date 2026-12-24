// pair_descent.c with protected slots: a slot with table MAJ (16) is the majority of the three slots before it in the
// same cell (fixed, set up by protected_descent.py). Otherwise unchanged. See protected_descent.py
// Structure gradient of second depth, for circuits whose cells all have the same pattern.
// gcc -O3 -march=native -ffast-math -shared -fPIC. Needs AVX-512. One register holds one signal in 512 cases.
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef __m512i Z;
typedef int64_t I;
enum { KMAX = 96, JMAX = 256, SIDE = 64, MAJ = 16 };

typedef struct { uint64_t s[2]; } R;
static inline uint64_t next(R *r) {  // xoroshiro128+
    uint64_t a = r->s[0], b = r->s[1], x = a + b;
    b ^= a; r->s[0] = ((a << 24) | (a >> 40)) ^ b ^ (b << 16); r->s[1] = (b << 37) | (b >> 27);
    return x;
}
static inline I below(R *r, I n) { return (I)(((unsigned __int128)next(r) * (uint64_t)n) >> 64); }
static inline double uniform(R *r) { return ((next(r) >> 11) + .5) * 0x1p-53; }

typedef struct {
    I M, K, codes, base, votes, J, d;      // cells, slots, codes, first gate code, votes per output, outputs, first gate signal
    const I *ad, *vote; const Z *Y; Z mask; const double *L;
    I nc; I cells[JMAX]; I prefix, force; Z *A, *NA; I turn[4096];  // A: the votes themselves, turn[cell]: which output it votes on, or -1
                      // cells that vote
    I a[KMAX], b[KMAX], t[KMAX]; uint8_t used[KMAX], fixed[KMAX]; I ks[KMAX], nk;
    Z *V, *N; uint8_t *live, *moved; Z cnt[JMAX][3];
} C_;

static inline int needs(I t) { return (((t ^ (t >> 1)) & 5) ? 1 : 0) | (((t ^ (t >> 2)) & 3) ? 2 : 0); }
static inline I swap(I t) { return (t & 9) | ((t & 2) << 1) | ((t & 4) >> 1); }
static inline Z apply(Z x, Z y, const Z *t) {
    return _mm512_ternarylogic_epi64(x, _mm512_ternarylogic_epi64(y, t[3], t[1], 0xCA), _mm512_ternarylogic_epi64(y, t[2], t[0], 0xCA), 0xCA);
}
static inline void masks(I t, Z *m) { for (int i = 0; i < 4; i++) m[i] = _mm512_set1_epi64(-(t >> i & 1)); }

static I closure(C_ *c) {  // slots the votes depend on
    I st[KMAX], m = 0, K = c->K;
    memset(c->used, 0, K);
    for (I k = K - c->votes; k < K; k++) c->used[k] = 1, st[m++] = k;
    while (m) {
        I k = st[--m]; int q = needs(c->t[k]);
        if (c->t[k] == MAJ) { for (I z = k - 3; z < k; z++) if (!c->used[z]) c->used[z] = 1, st[m++] = z; continue; }
        for (int s = 0; s < 2; s++) {
            I x = s ? c->b[k] : c->a[k];
            if ((q >> s & 1) && x >= c->base) { I z = (x - c->base) % K; if (!c->used[z]) c->used[z] = 1, st[m++] = z; }
        }
    }
    c->nk = 0;
    for (I k = 0; k < K; k++) if (c->used[k]) c->ks[c->nk++] = k;
    return c->nk;
}
// The votes of a cell are counted, then later cells see the right output instead (teacher forcing)
static inline void show(C_ *c, I i, Z *o) {
    Z *A = c->A + c->turn[i] * 8; I j = c->vote[i * c->K + c->K - 1];
    for (I v = 0; v < c->votes; v++) { A[v] = o[c->K - c->votes + v]; if (c->force) o[c->K - c->votes + v] = c->Y[j]; }
}
static void forward(C_ *c, int all) {
    Z t[KMAX][4]; I K = c->K, n = all ? K : c->nk;
    for (I k = 0; k < K; k++) masks(c->t[k], t[k]);
    for (I i = 0; i < c->M; i++) {
        const I *ad = c->ad + i * c->codes; Z *o = c->V + c->d + i * K;
        for (I z = 0; z < n; z++) { I k = all ? z : c->ks[z]; o[k] = c->t[k] == MAJ ? _mm512_ternarylogic_epi64(o[k - 3], o[k - 2], o[k - 1], 0xE8) : apply(c->V[ad[c->a[k]]], c->V[ad[c->b[k]]], t[k]); }
        if (c->turn[i] >= 0) show(c, i, o);
    }
}
static inline void add(Z *p, Z x) {
    Z a = _mm512_and_si512(p[0], x); p[0] = _mm512_xor_si512(p[0], x);
    Z b = _mm512_and_si512(p[1], a); p[1] = _mm512_xor_si512(p[1], a); p[2] = _mm512_xor_si512(p[2], b);
}
static inline Z agree(const Z *p, int z) {  // cases with exactly z right votes
    return _mm512_and_si512(_mm512_and_si512(_mm512_xor_si512(p[0], _mm512_set1_epi64((z & 1) - 1)), _mm512_xor_si512(p[1], _mm512_set1_epi64((z >> 1 & 1) - 1))), _mm512_xor_si512(p[2], _mm512_set1_epi64((z >> 2 & 1) - 1)));
}
static inline I ones(Z x) { return _mm512_reduce_add_epi64(_mm512_popcnt_epi64(x)); }
static inline void ballot(const C_ *c, const Z *o, I j, Z *p) {
    Z one = _mm512_set1_epi64(-1); p[0] = p[1] = p[2] = _mm512_setzero_si512();
    for (I k = c->K - c->votes; k < c->K; k++) add(p, _mm512_xor_si512(one, _mm512_xor_si512(o[k], c->Y[j])));
}
// Loss of one output for the cases in *ok. With `prefix` the cases it gets wrong leave *ok: what follows their first mistake is written as raw bits
static inline double output(const C_ *c, const Z *p, Z *ok) {
    double e = 0; Z bad = _mm512_setzero_si512(); I left = ones(*ok);
    for (int z = 0; z <= c->votes && left; z++) {
        Z x = _mm512_and_si512(agree(p, z), *ok); I n = ones(x); left -= n; e += n * c->L[2 * z];
        if (2 * z <= c->votes) bad = _mm512_or_si512(bad, x);
    }
    if (c->prefix) *ok = _mm512_andnot_si512(bad, *ok);
    return e;
}
static double loss(C_ *c) {
    double e = 0; Z ok = c->mask; I total = ones(ok);
    for (I v = 0; v < c->nc; v++) {
        I i = c->cells[v], j = c->vote[i * c->K + c->K - 1];
        ballot(c, c->A + 8 * v - (c->K - c->votes), j, c->cnt[j]);
        if (c->prefix) e += (total - ones(ok)) * c->L[c->votes];
        e += output(c, c->cnt[j], &ok);
    }
    return e;
}
static void mark(C_ *c) {
    I K = c->K; memset(c->live, 0, c->d + c->M * K);
    int q[KMAX]; for (I k = 0; k < K; k++) q[k] = needs(c->t[k]);
    for (I i = c->M - 1; i >= 0; i--)
        for (I z = c->nk - 1; z >= 0; z--) {
            I k = c->ks[z]; uint8_t *l = c->live + c->d + i * K + k;
            if (c->vote[i * K + k] >= 0) *l = 1;
            if (*l && c->t[k] == MAJ) { l[-1] = l[-2] = l[-3] = 1; continue; }
            if (*l) { const I *ad = c->ad + i * c->codes; if (q[k] & 1) c->live[ad[c->a[k]]] = 1; if (q[k] & 2) c->live[ad[c->b[k]]] = 1; }
        }
}
// q[case]: loss drop if gate (i0, k0) gives 1 instead of 0
static int flip(C_ *c, I i0, I k0, const Z (*t)[4], float *q) {
    I K = c->K, g0 = c->d + i0 * K + k0; Z one = _mm512_set1_epi64(-1); uint8_t far[JMAX] = {0}; int any = 0;
    memset(c->moved, 0, c->d + c->M * K);
    c->N[g0] = _mm512_xor_si512(c->V[g0], one); c->moved[g0] = 1;
    if (c->vote[i0 * K + k0] >= 0) far[c->vote[i0 * K + k0]] = 1, any = 1;
    if (c->force && c->turn[i0] >= 0 && k0 >= K - c->votes) c->N[g0] = _mm512_xor_si512(c->A[8 * c->turn[i0] + k0 - K + c->votes], one);
    for (I i = i0; i < c->M; i++) {
        const I *ad = c->ad + i * c->codes; I tn = c->turn[i]; Z *vs = c->V + c->d + i * K + K - c->votes;
        if (c->force && tn >= 0) for (I v = 0; v < c->votes; v++) vs[v] = c->A[8 * tn + v];
        for (I z = 0; z < c->nk; z++) {
            I k = c->ks[z], g = c->d + i * K + k;
            if (g <= g0 || !c->live[g]) continue;
            Z n;
            if (c->t[k] == MAJ) {
                if (!(c->moved[g - 1] | c->moved[g - 2] | c->moved[g - 3])) continue;
#define NV(s) (c->moved[s] ? c->N[s] : c->V[s])
                n = _mm512_ternarylogic_epi64(NV(g - 3), NV(g - 2), NV(g - 1), 0xE8);
            } else {
                I x = ad[c->a[k]], y = ad[c->b[k]];
                if (!(c->moved[x] | c->moved[y])) continue;
                n = apply(c->moved[x] ? c->N[x] : c->V[x], c->moved[y] ? c->N[y] : c->V[y], t[k]);
            }
            if (!_mm512_cmpneq_epi64_mask(n, c->V[g])) continue;
            c->N[g] = n; c->moved[g] = 1;
            if (c->vote[i * K + k] >= 0) far[c->vote[i * K + k]] = 1, any = 1;
        }
        if (tn >= 0) for (I v = 0; v < c->votes; v++) {
            I g = c->d + i * K + K - c->votes + v; c->NA[8 * tn + v] = c->moved[g] ? c->N[g] : vs[v];
            if (c->force) vs[v] = c->Y[c->vote[i * K + K - 1]], c->moved[g] = 0;
        }
    }
    if (!any) return 0;
    memset(q, 0, 512 * sizeof(float));
    float tab[16] = {0}; for (int z = 0; z <= c->votes; z++) tab[z] = c->L[2 * z];
    tab[8] = c->L[c->votes];  // raw
    __m512 T = _mm512_loadu_ps(tab); Z ok0 = c->mask, ok1 = c->mask;
    for (I v = 0; v < c->nc; v++) {
        I i = c->cells[v], j = c->vote[i * K + K - 1]; Z p[3] = {c->cnt[j][0], c->cnt[j][1], c->cnt[j][2]};
        if (far[j]) {
            ballot(c, c->NA + 8 * v - (K - c->votes), j, p);
        }
        if (c->prefix && !far[j] && !_mm512_cmpneq_epi64_mask(ok0, ok1)) {  // no difference yet
            for (int z = 0; 2 * z <= c->votes; z++) ok0 = _mm512_andnot_si512(agree(p, z), ok0);
            ok1 = ok0; continue;
        }
        if (!c->prefix && !far[j]) continue;
        __mmask16 o[3][32], w[3][32], k0[32], k1[32];
        memcpy(o, c->cnt[j], sizeof o); memcpy(w, p, sizeof w); memcpy(k0, &ok0, 64); memcpy(k1, &ok1, 64);
        for (int r = 0; r < 32; r++) {
            if (!(k0[r] | k1[r])) continue;
            Z u = _mm512_or_si512(_mm512_or_si512(_mm512_maskz_set1_epi32(o[0][r], 1), _mm512_maskz_set1_epi32(o[1][r], 2)), _mm512_maskz_set1_epi32(o[2][r], 4));
            Z n = _mm512_or_si512(_mm512_or_si512(_mm512_maskz_set1_epi32(w[0][r], 1), _mm512_maskz_set1_epi32(w[1][r], 2)), _mm512_maskz_set1_epi32(w[2][r], 4));
            u = _mm512_mask_mov_epi32(_mm512_set1_epi32(8), k0[r], u); n = _mm512_mask_mov_epi32(_mm512_set1_epi32(8), k1[r], n);
            _mm512_storeu_ps(q + 16 * r, _mm512_add_ps(_mm512_loadu_ps(q + 16 * r), _mm512_sub_ps(_mm512_permutexvar_ps(u, T), _mm512_permutexvar_ps(n, T))));
        }
        if (c->prefix) {
            for (int z = 0; 2 * z <= c->votes; z++) ok0 = _mm512_andnot_si512(agree(c->cnt[j], z), ok0), ok1 = _mm512_andnot_si512(agree(p, z), ok1);
            if (!_mm512_test_epi64_mask(ok0, ok0) && !_mm512_test_epi64_mask(ok1, ok1)) break;
        }
    }
    __mmask16 v[32], m[32]; memcpy(v, c->force && c->turn[i0] >= 0 && k0 >= K - c->votes ? c->A + 8 * c->turn[i0] + k0 - K + c->votes : c->V + g0, 64); memcpy(m, &c->mask, 64);
    for (int r = 0; r < 32; r++) { __m512 x = _mm512_maskz_loadu_ps(m[r], q + 16 * r); _mm512_storeu_ps(q + 16 * r, _mm512_mask_sub_ps(x, v[r], _mm512_setzero_ps(), x)); }
    return 1;
}
static void reorder(C_ *c, R *r) {  // random order of the slots that respects the wires within a cell: the same circuit
    for (I k = 0; k < c->K; k++) if (c->t[k] == MAJ) return;  // protected slots keep their places
    I K = c->K, n = K - c->votes, own = c->codes - K, new[KMAX], at = 0; uint8_t done[KMAX] = {0}, u[KMAX]; I a[KMAX], b[KMAX], t[KMAX]; uint8_t fx[KMAX]; memcpy(fx, c->fixed, sizeof fx);
    for (I k = n; k < K; k++) new[k] = k;
    while (at < n) {
        I k = below(r, n);
        for (I z = 0; z < n; z++, k = (k + 1) % n) {
            if (done[k] || (c->a[k] >= own && !done[c->a[k] - own]) || (c->b[k] >= own && !done[c->b[k] - own])) continue;
            if (next(r) & 1) new[k] = at++, done[k] = 1;
        }
    }
    memcpy(a, c->a, sizeof a); memcpy(b, c->b, sizeof b); memcpy(t, c->t, sizeof t); memcpy(u, c->used, sizeof u);
    for (I k = 0; k < K; k++) {
        I x = a[k], y = b[k], z = new[k];
        if (x >= c->base) { I s = (x - c->base) % K; x += new[s] - s; }
        if (y >= c->base) { I s = (y - c->base) % K; y += new[s] - s; }
        c->a[z] = x; c->b[z] = y; c->t[z] = t[k]; c->used[z] = u[k]; c->fixed[z] = fx[k];
    }
}
typedef struct { float v; I x, y, h, t; float g; } Cand;
static inline float worst(Cand *s, int n, int *w) { *w = 0; for (int i = 1; i < n; i++) if (s[i].v < s[*w].v) *w = i; return s[*w].v; }
#define POS(x) ((x) > 0 ? (x) : 0)

// Exact loss of a tied change, cell after cell, given up as soon as it must exceed `limit`: outputs that come early rule out most changes
static double bounded(C_ *c, Z *V, double limit) {
    Z t[KMAX][4], ok = c->mask; I K = c->K, v = 0, total = ones(ok); double e = 0, least = total * c->L[2 * c->votes], rest = least * c->nc;
    for (I z = 0; z < c->nk; z++) masks(c->t[c->ks[z]], t[z]);
    for (I i = 0; i < c->M && v < c->nc; i++) {
        const I *ad = c->ad + i * c->codes; Z *o = V + c->d + i * K;
        for (I z = 0; z < c->nk; z++) { I k = c->ks[z]; o[k] = apply(V[ad[c->a[k]]], V[ad[c->b[k]]], t[z]); }
        if (c->cells[v] == i) {
            I j = c->vote[i * K + K - 1]; Z p[3]; ballot(c, o, j, p); if (c->force) for (I k = K - c->votes; k < K; k++) o[k] = c->Y[j];
            v++; rest -= least; if (c->prefix) e += (total - ones(ok)) * c->L[c->votes];
            e += output(c, p, &ok);
            if (e + rest > limit) return 1e30;
        }
    }
    return e;
}
// Metropolis steps with random tied changes of one or two slots
static void explore(C_ *c, R *r, Z *V, I tries, double unit, double h, double *lo, I *n, I *counts) {
    I K = c->K, own = c->codes - K; I a0[KMAX], b0[KMAX], t0[KMAX]; uint8_t u0[KMAX]; I ks[KMAX], nk;
    for (I x = 0; x < tries; x++) {
        nk = c->nk; memcpy(ks, c->ks, sizeof ks); memcpy(u0, c->used, sizeof u0);
        I back[4], nb = 0;
#define KEEP(k) (back[nb] = (k), a0[nb] = c->a[k], b0[nb] = c->b[k], t0[nb] = c->t[k], nb++)
        I moves = 1 + (below(r, 10) < 3);
        for (I m = 0; m < moves; m++) {
            I k = ks[below(r, nk)], q = below(r, 100), lim = own + k; KEEP(k);
            if (q < 30) { if (next(r) & 1) c->a[k] = below(r, lim); else c->b[k] = below(r, lim); }
            else if (q < 40) c->t[k] = below(r, 16);
            else if (q < 50) c->t[k] ^= 1 << below(r, 4);
            else if (q < 75) { if (next(r) & 1) c->a[k] = below(r, lim); else c->b[k] = below(r, lim); c->t[k] = below(r, 16); }
            else if (q < 80) { c->a[k] = below(r, lim); c->b[k] = below(r, lim); c->t[k] = below(r, 16); }
            else {  // a new gate on a wire
                I idle[KMAX], s = 0; for (I z = 0; z < k; z++) if (!u0[z]) idle[s++] = z;
                if (!s) continue;
                I z = idle[below(r, s)], side = next(r) & 1, w = side ? c->b[k] : c->a[k];
                if (w >= own + z || nb > 2) continue;
                KEEP(z); c->a[z] = w; c->b[z] = below(r, own + z); c->t[z] = 1 + below(r, 14);
                if (side) c->b[k] = own + z; else c->a[k] = own + z;
            }
        }
        I nn = closure(c); double limit = *lo + unit * *n - h * log(uniform(r)) - unit * nn, e = bounded(c, V, limit);
        if (e <= limit) { if (e != *lo || nn != *n) counts[3]++; *lo = e; *n = nn; }
        else {
            while (nb) nb--, c->a[back[nb]] = a0[nb], c->b[back[nb]] = b0[nb], c->t[back[nb]] = t0[nb];
            c->nk = nk; memcpy(c->ks, ks, sizeof ks); memcpy(c->used, u0, sizeof u0);
        }
    }
}
typedef unsigned __int128 Set;
static inline int size(Set s) { return __builtin_popcountll((uint64_t)s) + __builtin_popcountll((uint64_t)(s >> 64)); }
// All gates on any two signals for slot k, changed in all cells at once and followed exactly in 64 of the cases, 8 gates at a time.
// Keeps the `many` best of -energy / h + Gumbel noise in cs: a draw from the exact distribution of the gate given the others. G: room for all signals
static void whole(C_ *c, R *r, I k, double unit, double h, int many, Cand *cs, const float *gum, Z *G, I words) {
    I K = c->K, own = c->codes - K, nk = own + k, w = below(r, words); const uint64_t *V = (const uint64_t *)c->V;
    Set reach[KMAX], from[512], keep; I per = 0;
    for (I z = 0; z < K; z++) {
        reach[z] = (Set)1 << z;
        if (z == k) continue;
        int q = needs(c->t[z]);
        if ((q & 1) && c->a[z] >= c->base) reach[z] |= (Set)1 << (c->a[z] - c->base) % K;
        if ((q & 2) && c->b[z] >= c->base) reach[z] |= (Set)1 << (c->b[z] - c->base) % K;
    }
    for (int more = 1; more;) { more = 0; for (I z = 0; z < K; z++) { Set x = reach[z]; for (I v = 0; v < K; v++) if (reach[z] >> v & 1) x |= reach[v]; if (x != reach[z]) reach[z] = x, more = 1; } }
    keep = 0; for (I z = K - c->votes; z < K; z++) keep |= reach[z];
    for (I x = 0; x < nk; x++) from[x] = x >= c->base ? reach[(x - c->base) % K] : 0;
    Z t[KMAX][4], mask = _mm512_set1_epi64(((const uint64_t *)&c->mask)[w]), Y[JMAX]; for (I z = 0; z < K; z++) masks(c->t[z], t[z]);
    for (I i = 0; i < c->d; i++) G[i] = _mm512_set1_epi64(V[8 * i + w]);
    for (I j = 0; j < c->J; j++) Y[j] = _mm512_set1_epi64(((const uint64_t *)(c->Y + j))[w]);
    static const int AO[8] = {8, 4, 2, 1, 7, 11, 13, 14}; Z ta[4], tx[4];
    for (int b = 0; b < 4; b++) { int64_t m[8], n[8]; for (int l = 0; l < 8; l++) m[l] = -(AO[l] >> b & 1), n[l] = -((l & 1 ? 9 : 6) >> b & 1); ta[b] = _mm512_loadu_si512(m); tx[b] = _mm512_loadu_si512(n); }
    int at = 0; double low = -1e30, f = 8. * words / 8; int full = __builtin_popcountll(((const uint64_t *)&c->mask)[w]); f = (double)ones(c->mask) / full;
    __m512d Lz[8]; for (int z = 0; z <= c->votes; z++) Lz[z] = _mm512_set1_pd(c->L[2 * z] * f / h);
    __m512d raw = _mm512_set1_pd(c->L[c->votes] * f / h); (void)per;
    Z one = _mm512_set1_epi64(-1);
    for (I x = 0; x < nk; x++) for (I y = 0, step; y < x || (x == 0 && y == 0); y += step) {
        for (int kind = 0; kind < 2; kind++) {
            I ys[8]; Set need = keep | from[x]; int wide = 1;
            if (kind) { if (y % 4) continue; for (int l = 0; l < 8; l++) { ys[l] = y + l / 2 < x ? y + l / 2 : 0; } wide = 4; }
            else for (int l = 0; l < 8; l++) ys[l] = y;
            double cost[8], noise[8]; Set all = need; uint32_t g = next(r) & 65535;
            for (int l = 0; l < 8; l++) { Set n = need | from[ys[l]]; all |= n; cost[l] = size(n) * unit / h; noise[l] = gum[g + l]; }
            I ks[KMAX], n = 0; for (I z = 0; z < K; z++) if (all >> z & 1) ks[n++] = z;
            __m512d limit = _mm512_sub_pd(_mm512_sub_pd(_mm512_loadu_pd(noise), _mm512_loadu_pd(cost)), _mm512_set1_pd(low)), e = _mm512_setzero_pd();  // v > low <=> e < limit
            if (!_mm512_cmp_pd_mask(e, limit, _CMP_LT_OQ)) continue;
            Z ok = mask; __mmask8 alive = 255; I v = 0; (void)wide;
            for (I i = 0; i < c->M && v < c->nc; i++) {
                const I *ad = c->ad + i * c->codes; Z *o = G + c->d + i * K;
                for (I q = 0; q < n; q++) {
                    I z = ks[q];
                    if (z != k) o[z] = apply(G[ad[c->a[z]]], G[ad[c->b[z]]], t[z]);
                    else if (!kind) o[z] = apply(G[ad[x]], G[ad[y]], ta);
                    else { int64_t m[8]; for (int l = 0; l < 8; l += 2) m[l] = ((int64_t *)(G + ad[ys[l]]))[l], m[l + 1] = ((int64_t *)(G + ad[ys[l]]))[l + 1]; o[z] = apply(G[ad[x]], _mm512_loadu_si512(m), tx); }
                }
                if (c->cells[v] == i) {
                    I j = c->vote[i * K + K - 1]; Z p[3] = {_mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512()}, bad = p[0];
                    for (I z = K - c->votes; z < K; z++) add(p, _mm512_xor_si512(one, _mm512_xor_si512(o[z], Y[j])));
                    if (c->force) for (I z = K - c->votes; z < K; z++) o[z] = Y[j];
                    if (c->prefix) e = _mm512_fmadd_pd(_mm512_cvtepi64_pd(_mm512_popcnt_epi64(_mm512_andnot_si512(ok, mask))), raw, e);
                    for (int z = 0; z <= c->votes; z++) {
                        Z a = _mm512_and_si512(agree(p, z), ok); e = _mm512_fmadd_pd(_mm512_cvtepi64_pd(_mm512_popcnt_epi64(a)), Lz[z], e);
                        if (2 * z <= c->votes) bad = _mm512_or_si512(bad, a);
                    }
                    if (c->prefix) ok = _mm512_andnot_si512(bad, ok);
                    v++; alive = _mm512_cmp_pd_mask(e, limit, _CMP_LT_OQ);
                    if (!alive) break;
                }
            }
            if (!alive) continue;
            double le[8]; _mm512_storeu_pd(le, e);
            for (int l = 0; l < 8; l++) {
                if (kind && l > 1 && ys[l] == 0) continue;
                double val = noise[l] - cost[l] - le[l];
                if (val > low) { cs[at] = (Cand){val, x, ys[l], 0, kind ? (l & 1 ? 9 : 6) : AO[l]}; cs[at].g = noise[l]; low = worst(cs, many, &at); }
            }
        }
        step = 1;
    }
}
// One chain. pair: share of the steps that also score all pairs of signals. counts: accepted single, inserted, replaced
double climb(I seed, I M, I K, I codes, I base, I votes, I J, I d, const I *ad, const I *vote, const uint64_t *X, const uint64_t *Y0, const uint64_t *mask0, const double *L, I prefix,
             double price0, double price1, double h0, double h1, I sweeps, I many, double pair, I cap, I tries, double scan, double exact, I *fixed, I *a, I *b, I *t, double *state, I *counts) {
    R r = {{0x9E3779B97F4A7C15ull * (seed + 1), 0xD1B54A32D192ED03ull ^ (uint64_t)seed}}; for (int i = 0; i < 20; i++) next(&r);
    for (I k = 0; k < K; k++) if (t[k] == MAJ) exact = 0, tries = 0;  // whole() and explore() don't know protected slots
    C_ *c = aligned_alloc(64, (sizeof(C_) + 63) / 64 * 64); memset(c, 0, sizeof *c);
    c->M = M; c->K = K; c->codes = codes; c->base = base; c->votes = votes; c->J = J; c->d = d; c->ad = ad; c->vote = vote; c->L = L; c->prefix = prefix & 1; c->force = prefix >> 1 & 1; c->A = aligned_alloc(64, 64 * 8 * (J + 1)); c->NA = aligned_alloc(64, 64 * 8 * (J + 1)); for (I z = 0; z < M; z++) c->turn[z] = -1;
    I S = d + M * K, own = codes - K; cap = (cap + 63) / 64 * 64; I room = cap + 576;
    c->V = aligned_alloc(64, S * 64); c->N = aligned_alloc(64, S * 64); c->live = calloc(S, 1); c->moved = calloc(S, 1); memset(c->V, 0, S * 64);
    Z *Y = aligned_alloc(64, J * 64); memcpy(Y, Y0, J * 64); c->Y = Y; memcpy(&c->mask, mask0, 64); memcpy(c->V, X, d * 64);
    for (I i = 0; i < M; i++) if (vote[i * K + K - 1] >= 0) c->turn[i] = c->nc, c->cells[c->nc++] = i;
    memcpy(c->a, a, K * 8); memcpy(c->b, b, K * 8); memcpy(c->t, t, K * 8); for (I k = 0; k < K; k++) c->fixed[k] = fixed[k]; uint8_t kf[KMAX]; memcpy(kf, c->fixed, sizeof kf);
    float *gum = malloc(4 * (65536 + 1024)); for (int i = 0; i < 65536 + 1024; i++) gum[i] = -logf(-logf(uniform(&r)));
    float *qv = aligned_alloc(64, 4 * room), *q = aligned_alloc(64, 2048);
    uint8_t *B = aligned_alloc(64, codes * room); int8_t *B1 = aligned_alloc(64, codes * room), *B0 = aligned_alloc(64, codes * room), *w1 = aligned_alloc(64, room), *w0 = aligned_alloc(64, room);
    float *s1 = aligned_alloc(64, 4 * (codes + 16)), *s0 = aligned_alloc(64, 4 * (codes + 16)), *best = aligned_alloc(64, 4 * (codes + 16));
    float *e3 = aligned_alloc(64, 4 * (codes + 16)), *f3 = aligned_alloc(64, 4 * (codes + 16));
    Z *G = aligned_alloc(64, S * 64); memset(G, 0, S * 64); I words = 0; for (int z = 0; z < 8; z++) words += mask0[z] != 0;
    I *order = malloc(8 * M); Cand cs[256]; if (many > 256) many = 256;
    I n = closure(c); forward(c, 0); double lo = loss(c), E, top = 1e30, nats = 2 * log(codes) + log(16.);
    I ka[KMAX], kb[KMAX], kt[KMAX], kn = n; double kl = lo;
    for (I sweep = 0; sweep < sweeps; sweep++) {
        double f = (double)sweep / sweeps, h = h0 * pow(h1 / h0, f), g = f / .8; if (g > 1) g = 1;
        double unit = price0 * pow(price1 / price0, g) * nats; E = lo + unit * n;
        if (g < 1) top = 1e30;  // keep the best at the final price only
        for (I k = 0; k < K; k++) if (!c->used[k] && !c->fixed[k]) c->a[k] = below(&r, own + k), c->b[k] = below(&r, own + k), c->t[k] = 1 + below(&r, 14);
        reorder(c, &r); closure(c);
        if (tries) {
            explore(c, &r, c->V, tries, unit, h, &lo, &n, counts); E = lo + unit * n;
            if (E < top) { top = E; kn = n; kl = lo; memcpy(ka, c->a, sizeof ka); memcpy(kb, c->b, sizeof kb); memcpy(kt, c->t, sizeof kt); memcpy(kf, c->fixed, sizeof kf); }
        }
        if (pair < 0) continue;  // no gradient at all, a control
        I perm[KMAX]; for (I k = 0; k < K; k++) { I z = below(&r, k + 1); perm[k] = perm[z]; perm[z] = k; }
        double sb = 1e30; I sn = 0, sa[KMAX], sbb[KMAX], st[KMAX];  // look first: the best change of any slot from here
        for (int look = uniform(&r) < scan; look >= 0; look--) {
        for (I p = 0; p < K; p++) {
            I k = perm[p]; if (!c->used[k] || c->fixed[k]) continue;
            if (!look && uniform(&r) < exact) {
                for (int z = 0; z < many; z++) cs[z].v = -1e30;
                whole(c, &r, k, unit, h, many, cs, gum, G, words);
                I o[3] = {c->a[k], c->b[k], c->t[k]}, bn = n; double bv = -E / h - log(-log(uniform(&r))), be = E; int wb = -1;
                for (int z = 0; z < many; z++) if (cs[z].v > -1e29) {
                    c->a[k] = cs[z].x; c->b[k] = cs[z].y; c->t[k] = cs[z].t; I nn = closure(c); forward(c, 0); double e = loss(c) + unit * nn;
                    if (cs[z].g - e / h > bv) bv = cs[z].g - e / h, be = e, bn = nn, wb = z;
                }
                if (wb < 0) c->a[k] = o[0], c->b[k] = o[1], c->t[k] = o[2];
                else c->a[k] = cs[wb].x, c->b[k] = cs[wb].y, c->t[k] = cs[wb].t, counts[5]++;
                closure(c); n = bn; E = be; lo = E - unit * n;
                if (E < top) { top = E; kn = n; kl = lo; memcpy(ka, c->a, sizeof ka); memcpy(kb, c->b, sizeof kb); memcpy(kt, c->t, sizeof kt); memcpy(kf, c->fixed, sizeof kf); }
                forward(c, 1);
                continue;
            }
            forward(c, 1); loss(c); mark(c);
            Z tm[KMAX][4]; for (I z = 0; z < K; z++) masks(c->t[z], tm[z]);
            I ln = 0; for (I i = 0; i < M; i++) if (c->live[d + i * K + k]) { I z = below(&r, ln + 1); order[ln++] = order[z]; order[z] = i; }
            I m = 0, seen = 0, nk = own + k;
            for (; seen < ln && m < cap; seen++) {
                I i = order[seen]; if (!flip(c, i, k, (const Z(*)[4])tm, q)) continue;
                I from = m; uint64_t sel[8]; __mmask16 *sm = (__mmask16 *)sel;
                for (int z = 0; z < 32; z++) { __m512 x = _mm512_loadu_ps(q + 16 * z); sm[z] = _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_NEQ_OQ); _mm512_mask_compressstoreu_ps(qv + m, sm[z], x); m += __builtin_popcount(sm[z]); }
                const I *A = ad + i * codes; Z one = _mm512_set1_epi8(1), Sel = _mm512_loadu_si512(sel); uint64_t *se = sel;
                (void)Sel;
                for (I s = 0; s < nk; s++) { uint64_t *v = (uint64_t *)(c->force && s >= own + K - votes && c->turn[i] >= 0 ? c->A + 8 * c->turn[i] + s - own - K + votes : c->V + A[s]); uint8_t *o = B + s * room + from; for (int z = 0; z < 8; z++) if (se[z]) { _mm512_storeu_si512(o, _mm512_maskz_mov_epi8(_pext_u64(v[z], se[z]), one)); o += __builtin_popcountll(se[z]); } }
            }
            if (!m) continue;
            I m64 = (m + 63) / 64 * 64; for (I z = m; z < m64; z++) qv[z] = 0;  // the padding has weight 0
            for (I s = 0; s < nk; s++) memset(B + s * room + m, 0, m64 - m);
            int side = next(&r) & 1; I other = side ? c->a[k] : c->b[k], wire = side ? c->b[k] : c->a[k], tk = side ? swap(c->t[k]) : c->t[k];
            float big = 0; for (I z = 0; z < m; z++) big = fmaxf(big, fabsf(qv[z]));
            float scale = big / 127 * ln / seen; uint8_t *bo = B + other * room;
            for (I z = 0; z < m64; z++) { int8_t x = (int8_t)lrintf(qv[z] * 127 / big); w1[z] = bo[z] ? x : 0; w0[z] = bo[z] ? 0 : x; }
#define DOT(u, s) ({ Z x_ = _mm512_setzero_si512(); for (I z_ = 0; z_ < m64; z_ += 64) x_ = _mm512_dpbusd_epi32(x_, _mm512_load_si512((u) + z_), _mm512_load_si512((s) + z_)); scale * _mm512_reduce_add_epi32(x_); })
            float a1 = 0, a0 = 0; { I x = 0, y = 0; for (I z = 0; z < m64; z++) x += w1[z], y += w0[z]; a1 = x * scale; a0 = y * scale; }
            for (I s = 0; s < nk; s++) s1[s] = DOT(B + s * room, w1), s0[s] = DOT(B + s * room, w0);
            float cur = (a0 - s0[wire]) * (tk & 1) + s0[wire] * (tk >> 1 & 1) + (a1 - s1[wire]) * (tk >> 2 & 1) + s1[wire] * (tk >> 3 & 1);
            for (int z = 0; z < many; z++) cs[z].v = -1e30;
            int w = 0; float low = -1e30, hf = h; uint32_t at;
            for (I s = 0; s < nk; s++) {
                float g0 = a0 - s0[s], g1 = s0[s], g2 = a1 - s1[s], g3 = s1[s]; at = next(&r) & 65535;
                for (int x = 0; x < 16; x++) {
                    float v = g0 * (x & 1) + g1 * (x >> 1 & 1) + g2 * (x >> 2 & 1) + g3 * (x >> 3 & 1) - cur + hf * gum[at + x];
                    if (v > low && !(s == wire && x == tk)) { cs[w] = (Cand){v, s, -1, 0, x}; low = worst(cs, many, &w); }
                }
            }
            I z0 = -1;
            if (uniform(&r) < pair) {
                I slots[KMAX], sn = 0; for (I z = 0; z < k; z++) if (!c->used[z] && !c->fixed[z]) slots[sn++] = z;
                if (sn) z0 = slots[sn - 1];
                I nz = z0 >= 0 ? own + z0 : 0; float un = unit;  // z0: an idle slot below k for the new gate
                for (I s = 0; s < nk; s++) {
                    uint8_t *u = B + s * room; int8_t *p1 = B1 + s * room, *p0 = B0 + s * room;
                    for (I z = 0; z < m64; z += 64) { __mmask64 e = _mm512_test_epi8_mask(_mm512_load_si512(u + z), _mm512_load_si512(u + z)); _mm512_store_si512(p1 + z, _mm512_maskz_mov_epi8(e, _mm512_load_si512(w1 + z))); _mm512_store_si512(p0 + z, _mm512_maskz_mov_epi8(e, _mm512_load_si512(w0 + z))); }
                }
                for (I x = 1; x < nk; x++) {
                    for (I y = 0; y < x; y++) f3[y] = DOT(B + y * room, B1 + x * room), e3[y] = DOT(B + y * room, B0 + x * room);
                    float X0 = s0[x], X1 = s1[x], un2 = x < nz ? un : 1e30f; at = next(&r) & 65535;
#pragma GCC ivdep
                    for (I y = 0; y < x; y++) {
                        float e1 = X0 - e3[y], e2 = s0[y] - e3[y], e0 = a0 - e1 - e2 - e3[y], f1 = X1 - f3[y], f2 = s1[y] - f3[y], f0 = a1 - f1 - f2 - f3[y];
#define TWO(e, f) (POS(e) + POS(a0 - (e)) + POS(f) + POS(a1 - (f)))
                        float v = fmaxf(fmaxf(fmaxf(TWO(e0, f0), TWO(e1, f1)), fmaxf(TWO(e2, f2), TWO(e3[y], f3[y]))), TWO(e1 + e2, f1 + f2)) - un2;
                        float whole = POS(e0 + f0) + POS(e1 + f1) + POS(e2 + f2) + POS(e3[y] + f3[y]);  // the gate reads x and y only
                        best[y] = fmaxf(v, whole) - cur + hf * gum[at + y];
                    }
                    for (I y = 0; y < x; y++) if (best[y] > low) {
                        float e1 = X0 - e3[y], e2 = s0[y] - e3[y], e0 = a0 - e1 - e2 - e3[y], f1 = X1 - f3[y], f2 = s1[y] - f3[y], f0 = a1 - f1 - f2 - f3[y];
                        float e[5] = {e0, e1, e2, e3[y], e1 + e2}, f_[5] = {f0, f1, f2, f3[y], f1 + f2}; static const int H[5] = {1, 2, 4, 8, 6};
                        float whole = POS(e0 + f0) + POS(e1 + f1) + POS(e2 + f2) + POS(e3[y] + f3[y]); int z = 0; float v = -1e30;
                        for (int s = 0; s < 5; s++) if (TWO(e[s], f_[s]) > v) v = TWO(e[s], f_[s]), z = s;
                        if (x < nz && v - un > whole) cs[w] = (Cand){best[y], x, y, H[z], (a0 - e[z] > 0) | (e[z] > 0) << 1 | (a1 - f_[z] > 0) << 2 | (f_[z] > 0) << 3};
                        else cs[w] = (Cand){best[y], x, y, 0, (e0 + f0 > 0) | (e1 + f1 > 0) << 1 | (e2 + f2 > 0) << 2 | (e3[y] + f3[y] > 0) << 3};
                        low = worst(cs, many, &w);
                    }
                }
            }
            I oa[KMAX], ob[KMAX], ot[KMAX]; memcpy(oa, c->a, sizeof oa); memcpy(ob, c->b, sizeof ob); memcpy(ot, c->t, sizeof ot);
            double eb = 1e30; int wb = -1;
            for (int z = 0; z <= many; z++) {  // all candidates for real, then the best of them once more if it is taken
                int final = z == many; Cand *s = cs + (final ? wb : z);
                if (final && look) { closure(c); break; }
                if (final && (wb < 0 || !(eb <= E || uniform(&r) < exp((E - eb) / h)))) { closure(c); break; }
                if (s->v < -1e29) continue;
                I x = s->x;
                if (s->y >= 0 && !s->h) c->a[k] = x, c->b[k] = s->y, c->t[k] = s->t;
                else {
                    if (s->y >= 0) c->a[z0] = x, c->b[z0] = s->y, c->t[z0] = s->h, x = own + z0;
                    if (side) c->b[k] = x, c->t[k] = swap(s->t); else c->a[k] = x, c->t[k] = s->t;
                }
                I nn = closure(c);
                if (final) { E = eb; n = nn; counts[s->y < 0 ? 0 : s->h ? 1 : 2]++; break; }
                forward(c, 0); double e = loss(c) + unit * nn;
                if (e < eb) eb = e, wb = z;
                if (look && e < sb) { sb = e; sn = nn; memcpy(sa, c->a, sizeof sa); memcpy(sbb, c->b, sizeof sa); memcpy(st, c->t, sizeof sa); }
                memcpy(c->a, oa, sizeof oa); memcpy(c->b, ob, sizeof ob); memcpy(c->t, ot, sizeof ot);
            }
            if (look) continue;
            lo = E - unit * n;
            if (E < top) { top = E; kn = n; kl = lo; memcpy(ka, c->a, sizeof ka); memcpy(kb, c->b, sizeof kb); memcpy(kt, c->t, sizeof kt); memcpy(kf, c->fixed, sizeof kf); }
        }
        if (look && sb < E) {
            E = sb; n = sn; lo = E - unit * n; memcpy(c->a, sa, sizeof sa); memcpy(c->b, sbb, sizeof sa); memcpy(c->t, st, sizeof sa); closure(c); counts[4]++;
            if (E < top) { top = E; kn = n; kl = lo; memcpy(ka, c->a, sizeof ka); memcpy(kb, c->b, sizeof kb); memcpy(kt, c->t, sizeof kt); memcpy(kf, c->fixed, sizeof kf); }
        }
        }
    }
    if (top < 1e29) { memcpy(a, ka, K * 8); memcpy(b, kb, K * 8); memcpy(t, kt, K * 8); memcpy(c->fixed, kf, sizeof kf); }
    else { memcpy(a, c->a, K * 8); memcpy(b, c->b, K * 8); memcpy(t, c->t, K * 8); kl = lo; kn = n; }
    for (I k = 0; k < K; k++) fixed[k] = c->fixed[k];
    state[0] = kl; state[1] = kn;
    free(c->V); free(c->N); free(c->live); free(c->moved); free(Y); free(gum); free(qv); free(q); free(B); free(B1); free(B0); free(w1); free(w0); free(s1); free(s0); free(best); free(e3); free(f3); free(order); free(G); free(c->A); free(c->NA); free(c);
    return top;
}
// for the tests: loss of the circuit and the flip effect of one gate
double probe(I M, I K, I codes, I base, I votes, I J, I d, const I *ad, const I *vote, const uint64_t *X, const uint64_t *Y0, const uint64_t *mask0, const double *L, I prefix, const I *a, const I *b, const I *t, I i, I k, float *q) {
    C_ *c = aligned_alloc(64, (sizeof(C_) + 63) / 64 * 64); memset(c, 0, sizeof *c); I S = d + M * K;
    c->M = M; c->K = K; c->codes = codes; c->base = base; c->votes = votes; c->J = J; c->d = d; c->ad = ad; c->vote = vote; c->L = L; c->prefix = prefix & 1; c->force = prefix >> 1 & 1; c->A = aligned_alloc(64, 64 * 8 * (J + 1)); c->NA = aligned_alloc(64, 64 * 8 * (J + 1)); for (I z = 0; z < M; z++) c->turn[z] = -1;
    c->V = aligned_alloc(64, S * 64); c->N = aligned_alloc(64, S * 64); c->live = calloc(S, 1); c->moved = calloc(S, 1);
    Z *Y = aligned_alloc(64, J * 64); memcpy(Y, Y0, J * 64); c->Y = Y; memcpy(&c->mask, mask0, 64); memcpy(c->V, X, d * 64);
    for (I z = 0; z < M; z++) if (vote[z * K + K - 1] >= 0) c->turn[z] = c->nc, c->cells[c->nc++] = z;
    memcpy(c->a, a, K * 8); memcpy(c->b, b, K * 8); memcpy(c->t, t, K * 8);
    closure(c); forward(c, 1); double l = loss(c); mark(c); Z tm[KMAX][4]; for (I z = 0; z < K; z++) masks(c->t[z], tm[z]);
    memset(q, 0, 2048); if (c->live[d + i * K + k]) flip(c, i, k, (const Z(*)[4])tm, q);
    free(c->V); free(c->N); free(c->live); free(c->moved); free(Y); free(c->A); free(c->NA); free(c); return l;
}
// for the tests: the best gates for slot k, as x, y, table and exact energy
void draw(I M, I K, I codes, I base, I votes, I J, I d, const I *ad, const I *vote, const uint64_t *X, const uint64_t *Y0, const uint64_t *mask0, const double *L, I prefix, const I *a, const I *b, const I *t, I k, double unit, double h, I many, I *found, double *energy) {
    C_ *c = aligned_alloc(64, (sizeof(C_) + 63) / 64 * 64); memset(c, 0, sizeof *c); I S = d + M * K; R r = {{1, 2}};
    c->M = M; c->K = K; c->codes = codes; c->base = base; c->votes = votes; c->J = J; c->d = d; c->ad = ad; c->vote = vote; c->L = L; c->prefix = prefix & 1; c->force = prefix >> 1 & 1; c->A = aligned_alloc(64, 64 * 8 * (J + 1)); c->NA = aligned_alloc(64, 64 * 8 * (J + 1)); for (I z = 0; z < M; z++) c->turn[z] = -1;
    c->V = aligned_alloc(64, S * 64); memset(c->V, 0, S * 64); Z *G = aligned_alloc(64, S * 64); memset(G, 0, S * 64);
    Z *Y = aligned_alloc(64, J * 64); memcpy(Y, Y0, J * 64); c->Y = Y; memcpy(&c->mask, mask0, 64); memcpy(c->V, X, d * 64);
    for (I z = 0; z < M; z++) if (vote[z * K + K - 1] >= 0) c->turn[z] = c->nc, c->cells[c->nc++] = z;
    memcpy(c->a, a, K * 8); memcpy(c->b, b, K * 8); memcpy(c->t, t, K * 8); closure(c);
    static float gum[66560]; Cand cs[256]; for (int z = 0; z < many; z++) cs[z].v = -1e30;
    whole(c, &r, k, unit, h, many, cs, gum, G, 1);
    for (int z = 0; z < many; z++) { found[3 * z] = cs[z].x; found[3 * z + 1] = cs[z].y; found[3 * z + 2] = cs[z].t; energy[z] = -cs[z].v * h; }
    free(c->V); free(G); free(Y); free(c->A); free(c->NA); free(c);
}
// wrong: one bit per case, set if any output of the circuit is wrong (never forced)
void grade(I M, I K, I codes, I base, I votes, I J, I d, const I *ad, const I *vote, const uint64_t *X, const uint64_t *Y0, const uint64_t *mask0, const double *L, I prefix, const I *a, const I *b, const I *t, uint64_t *wrong) {
    C_ *c = aligned_alloc(64, (sizeof(C_) + 63) / 64 * 64); memset(c, 0, sizeof *c); I S = d + M * K; prefix = 1;
    c->M = M; c->K = K; c->codes = codes; c->base = base; c->votes = votes; c->J = J; c->d = d; c->ad = ad; c->vote = vote; c->L = L; c->prefix = prefix & 1; c->force = prefix >> 1 & 1; c->A = aligned_alloc(64, 64 * 8 * (J + 1)); c->NA = aligned_alloc(64, 64 * 8 * (J + 1)); for (I z = 0; z < M; z++) c->turn[z] = -1;
    c->V = aligned_alloc(64, S * 64); memset(c->V, 0, S * 64);
    Z *Y = aligned_alloc(64, J * 64); memcpy(Y, Y0, J * 64); c->Y = Y; memcpy(&c->mask, mask0, 64); memcpy(c->V, X, d * 64);
    for (I z = 0; z < M; z++) if (vote[z * K + K - 1] >= 0) c->turn[z] = c->nc, c->cells[c->nc++] = z;
    memcpy(c->a, a, K * 8); memcpy(c->b, b, K * 8); memcpy(c->t, t, K * 8); closure(c); forward(c, 0);
    Z ok = c->mask; for (I v = 0; v < c->nc; v++) { Z p[3]; I j = vote[c->cells[v] * K + K - 1]; ballot(c, c->A + 8 * v - (K - votes), j, p); output(c, p, &ok); }
    ok = _mm512_andnot_si512(ok, c->mask); memcpy(wrong, &ok, 64);
    free(c->V); free(Y); free(c->A); free(c->NA); free(c);
}
