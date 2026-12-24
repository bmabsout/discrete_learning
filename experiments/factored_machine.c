// Annealing of a factored state machine: every state bit has its own small table over the signals it reads.
// See many_states.py. gcc -O3 -march=native -shared -fPIC. Needs AVX-512. One register: one signal in 512 cases.
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
typedef __m512i Z;
typedef int64_t I;
enum { BMAX = 40, RMAX = 6, OMAX = 12, SMAX = 128, NMAX = 64 };

typedef struct { uint64_t s[2]; } R;
static inline uint64_t next(R *r) {  // xoroshiro128+
    uint64_t a = r->s[0], b = r->s[1], x = a + b;
    b ^= a; r->s[0] = ((a << 24) | (a >> 40)) ^ b ^ (b << 16); r->s[1] = (b << 37) | (b >> 27);
    return x;
}
static inline I below(R *r, I n) { return (I)(((unsigned __int128)next(r) * (uint64_t)n) >> 64); }
static inline double uniform(R *r) { return ((next(r) >> 11) + .5) * 0x1p-53; }

// Table z reads sig[z][0..r[z]), entry = sum of bit e of the reads << e. Table B is the output: its entries are counted, not kept
typedef struct { I r[BMAX + 1], sig[BMAX + 1][OMAX], tab[BMAX + 1]; } M;
typedef struct {
    I n, U, B, own; const Z *X, *Y; Z mask; const double *la, *lb; const double *cost, *ocost;  // own: tables may read each other in the same step
    Z now[BMAX], old[BMAX];
} C;
// signals: U inputs, U inputs of the step before, B tables of the step before, B tables of this step
static inline I signals(const C *c, I z) { return 2 * c->U + c->B + (z == c->B ? c->B : c->own ? z : 0); }

static void closure(const C *c, const M *m, uint8_t *live) {
    memset(live, 0, c->B + 1); I todo[BMAX + 1], n = 0; todo[n++] = c->B; live[c->B] = 1;
    while (n) { I z = todo[--n]; for (I e = 0; e < m->r[z]; e++) { I g = m->sig[z][e] - 2 * c->U; if (g >= 0) { g %= c->B; if (!live[g]) live[g] = 1, todo[n++] = g; } } }
}
static inline Z table(I tab, I r, const Z *in) {
    Z v[64]; if (!r) return _mm512_set1_epi64(-(tab & 1));
    for (I i = 0; i < 1 << (r - 1); i++) { I a = tab >> (2 * i) & 1, b = tab >> (2 * i + 1) & 1; v[i] = _mm512_or_si512(_mm512_andnot_si512(in[0], _mm512_set1_epi64(-a)), _mm512_and_si512(in[0], _mm512_set1_epi64(-b))); }
    for (I e = 1; e < r; e++) for (I i = 0; i < 1 << (r - 1 - e); i++) v[i] = _mm512_ternarylogic_epi64(in[e], v[2 * i + 1], v[2 * i], 0xCA);
    return v[0];
}
static void count(const Z *in, I r, Z in_, Z y, int32_t *n, I at) {  // cases per entry, all and those with output 1
    if (_mm512_test_epi64_mask(in_, in_) == 0) return;
    if (!r) { n[2 * at] += _mm512_reduce_add_epi64(_mm512_popcnt_epi64(in_)); n[2 * at + 1] += _mm512_reduce_add_epi64(_mm512_popcnt_epi64(_mm512_and_si512(in_, y))); return; }
    count(in, r - 1, _mm512_andnot_si512(in[r - 1], in_), y, n, at); count(in, r - 1, _mm512_and_si512(in[r - 1], in_), y, n, at | 1 << (r - 1));
}
static double energy(C *c, const M *m, int32_t *n, double *fit) {
    uint8_t live[BMAX + 1]; closure(c, m, live); I U = c->U, B = c->B, ks[BMAX], nk = 0; double e = c->ocost[m->r[B]];
    for (I z = 0; z < B; z++) if (live[z]) ks[nk++] = z, e += c->cost[z * (RMAX + 1) + m->r[z]];
    memset(n, 0, 8 << m->r[B]); memset(c->old, 0, sizeof c->old); Z none[SMAX]; memset(none, 0, U * 64);
    for (I i = 0; i < c->n; i++) {
        const Z *x = c->X + i * U, *p = i ? x - U : none; Z in[OMAX];
#define READ(s) ((s) < U ? x[s] : (s) < 2 * U ? p[(s) - U] : (s) < 2 * U + B ? c->old[(s) - 2 * U] : c->now[(s) - 2 * U - B])
        for (I q = 0; q < nk; q++) { I z = ks[q]; for (I j = 0; j < m->r[z]; j++) in[j] = READ(m->sig[z][j]); c->now[z] = table(m->tab[z], m->r[z], in); }
        for (I j = 0; j < m->r[B]; j++) in[j] = READ(m->sig[B][j]);
        count(in, m->r[B], c->mask, c->Y[i], n, 0);
        for (I q = 0; q < nk; q++) c->old[ks[q]] = c->now[ks[q]];
    }
    double f = 0; for (I a = 0; a < 1 << m->r[B]; a++) if (n[2 * a]) f += c->lb[n[2 * a]] - c->la[n[2 * a + 1]] - c->la[n[2 * a] - n[2 * a + 1]];
    *fit = f; return e + f;
}
static int reads(const M *m, I z, I s) { for (I e = 0; e < m->r[z]; e++) if (m->sig[z][e] == s) return 1; return 0; }
static void drop(M *m, I z, I e, I side, I out) {  // read e fixed to `side`
    I r = m->r[z], t = 0; if (!out) for (I v = 0; v < 1 << (r - 1); v++) { I w = (v & ((1 << e) - 1)) | (v >> e) << (e + 1) | side << e; t |= (m->tab[z] >> w & 1) << v; }
    for (I j = e; j + 1 < r; j++) m->sig[z][j] = m->sig[z][j + 1];
    m->r[z]--; if (!out) m->tab[z] = t;
}
// steps proposals at one heat, changes m in place and keeps the best in top. la, lb: Beta-binomial nats of an entry
double anneal(I seed, I n, I U, I B, I own, const uint64_t *X, const uint64_t *Y, const uint64_t *mask, const double *la, const double *lb, const double *cost, const double *ocost, I rmax, I omax,
              double heat, I steps, M *m, M *top, double *best) {
    R r = {{0x9E3779B97F4A7C15ull * (seed + 1), 0xD1B54A32D192ED03ull ^ (uint64_t)seed}}; for (int i = 0; i < 20; i++) next(&r);
    C *c = aligned_alloc(64, (sizeof(C) + 63) / 64 * 64); c->n = n; c->U = U; c->B = B; c->own = own; c->la = la; c->lb = lb; c->cost = cost; c->ocost = ocost;
    Z *x = aligned_alloc(64, n * U * 64), *y = aligned_alloc(64, n * 64); memcpy(x, X, n * U * 64); memcpy(y, Y, n * 64); memcpy(&c->mask, mask, 64); c->X = x; c->Y = y;
    static __thread int32_t cnt[2 << OMAX]; double fit, E = energy(c, m, cnt, &fit); uint8_t live[BMAX + 1]; closure(c, m, live); M was;
    for (I step = 0; step < steps; step++) {
        memcpy(&was, m, sizeof was);
        I ks[BMAX + 1], nk = 0; for (I z = 0; z <= B; z++) if (live[z]) ks[nk++] = z;
        I z = uniform(&r) < .25 ? B : ks[below(&r, nk)], out = z == B, S = signals(c, z), most = out ? omax : rmax; double u = uniform(&r);
        if (!out && u < .4) m->tab[z] ^= (I)1 << below(&r, 1 << m->r[z]);
        else {
            I s = below(&r, S), e = m->r[z] ? below(&r, m->r[z]) : -1, was_s = e >= 0 ? m->sig[z][e] : -1, g = s - 2 * U;
            if (g >= 0 && !live[g % B] && g % B != z) {  // an idle table becomes a new small one, or a copy of the signal it replaces
                g %= B; I Sg = signals(c, g);
                if (e >= 0 && was_s < Sg && uniform(&r) < .3) m->r[g] = 1, m->sig[g][0] = was_s, m->tab[g] = 2;
                else { m->r[g] = 0; for (I j = 1 + below(&r, 3); j; j--) { I v = below(&r, Sg); if (!reads(m, g, v)) m->sig[g][m->r[g]++] = v; } m->tab[g] = next(&r) & (((I)1 << (1 << m->r[g])) - 1); }
            }
            if (u < .7) { if (e < 0 || reads(m, z, s)) continue; m->sig[z][e] = s; }  // another signal
            else if (u < .85) { if (m->r[z] == most || reads(m, z, s)) continue;  // one more
                I q = m->r[z]++; m->sig[z][q] = s; if (!out) m->tab[z] |= m->tab[z] << (1 << q), m->tab[z] ^= (I)1 << ((1 << q) + below(&r, 1 << q)); }
            else { if (e < 0) continue; drop(m, z, e, next(&r) & 1, out); }
        }
        double E2 = energy(c, m, cnt, &fit);
        if (E2 <= E || uniform(&r) < exp((E - E2) / heat)) { E = E2; closure(c, m, live); if (E < *best - 1e-9) *best = E, memcpy(top, m, sizeof *m); }
        else memcpy(m, &was, sizeof was);
    }
    free(x); free(y); free(c); return E;
}
double value(I n, I U, I B, I own, const uint64_t *X, const uint64_t *Y, const uint64_t *mask, const double *la, const double *lb, const double *cost, const double *ocost, const M *m, int32_t *cnt, double *fit) {
    C *c = aligned_alloc(64, (sizeof(C) + 63) / 64 * 64); c->n = n; c->U = U; c->B = B; c->own = own; c->la = la; c->lb = lb; c->cost = cost; c->ocost = ocost;
    Z *x = aligned_alloc(64, n * U * 64), *y = aligned_alloc(64, n * 64); memcpy(x, X, n * U * 64); memcpy(y, Y, n * 64); memcpy(&c->mask, mask, 64); c->X = x; c->Y = y;
    double e = energy(c, m, cnt, fit); free(x); free(y); free(c); return e;
}
