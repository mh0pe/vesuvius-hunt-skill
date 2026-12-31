/*
 * Optional accelerated inner loops for language/rowsearch.py and language/search.py.
 *
 * Uses AVX-512 when compiled with __AVX512F__ (e.g. -march=native on AVX-512 CPUs),
 * and a portable C99 scalar fallback otherwise. Both compute the exact same float32
 * row scores and float64 exp2 sums.
 *
 * Build:
 *   cc -O3 -std=c99 -shared -fPIC -o language/libfast_search.so language/fast_search.c -lm
 * Or on AVX-512 hosts:
 *   cc -O3 -std=c99 -march=native -shared -fPIC -o language/libfast_search.so language/fast_search.c -lm
 */
#include <math.h>
#include <stdint.h>

#ifdef __AVX512F__
#include <immintrin.h>

void rowsum(const float* T, const uint8_t* has, const int32_t* ln, int nv, int ns,
            const uint8_t* u, long n, long s, long e, float* a) {
  for (int v = 0; v < nv; v++) {
    const float* TV = T + (long)v * ns * 32;
    const uint8_t* hv = has + (long)v * ns;
    int L = ln[v], m = 0, ix[64];
    __m512 lo[64], hi[64];
    for (int i = 0; i < L; i++) {
      if (hv[i]) {
        lo[m] = _mm512_loadu_ps(TV + i * 32);
        hi[m] = _mm512_loadu_ps(TV + i * 32 + 16);
        ix[m++] = i;
      }
    }
    long p = s, safe = n - L;
    if (safe > e) safe = e;
    for (; p + 16 <= safe; p += 16) {
      __m512 x = _mm512_setzero_ps();
      for (int j = 0; j < m; j++) {
        x = _mm512_add_ps(
            x,
            _mm512_permutex2var_ps(
                lo[j],
                _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(u + p + ix[j]))),
                hi[j]));
      }
      if (v) x = _mm512_max_ps(x, _mm512_loadu_ps(a + p - s));
      _mm512_storeu_ps(a + p - s, x);
    }
    for (; p < e; p++) {
      float x = 0.0f;
      for (int i = 0; i < L; i++) {
        if (hv[i]) x += (p + i < n) ? TV[i * 32 + u[p + i]] : -9.0f;
      }
      if (v && a[p - s] > x) x = a[p - s];
      a[p - s] = x;
    }
  }
}

static inline __m512 e2_vec(__m512 x) {
  __m512 k = _mm512_roundscale_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 f = _mm512_mul_ps(_mm512_sub_ps(x, k), _mm512_set1_ps(0.6931471805599453f));
  __m512 y = _mm512_set1_ps(1.0f / 5040.0f);
  const float q[7] = {1.0f / 720.0f, 1.0f / 120.0f, 1.0f / 24.0f, 1.0f / 6.0f, 0.5f, 1.0f, 1.0f};
  for (int i = 0; i < 7; i++) y = _mm512_fmadd_ps(y, f, _mm512_set1_ps(q[i]));
  return _mm512_scalef_ps(y, k);
}

float top_and_sum(const float* v, long n, double* m) {
  __m512 b = _mm512_set1_ps(-1e9f);
  __m512d A = _mm512_setzero_pd(), B = A;
  long p = 0;
  for (; p + 16 <= n; p += 16) {
    __m512 x = _mm512_loadu_ps(v + p), y = e2_vec(x);
    b = _mm512_max_ps(b, x);
    A = _mm512_add_pd(A, _mm512_cvtps_pd(_mm512_castps512_ps256(y)));
    B = _mm512_add_pd(B, _mm512_cvtps_pd(_mm512_extractf32x8_ps(y, 1)));
  }
  float r = _mm512_reduce_max_ps(b);
  double z = _mm512_reduce_add_pd(A) + _mm512_reduce_add_pd(B);
  if (p < n) {
    float t[16];
    for (int i = 0; i < 16; i++) t[i] = p + i < n ? v[p + i] : -1000.0f;
    __m512 x = _mm512_loadu_ps(t), y = e2_vec(x);
    float q = _mm512_reduce_max_ps(x);
    if (q > r) r = q;
    z += _mm512_reduce_add_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(y))) +
         _mm512_reduce_add_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps(y, 1)));
  }
  *m += z;
  return r;
}

#else /* Portable C99 fallback */

void rowsum(const float* T, const uint8_t* has, const int32_t* ln, int nv, int ns,
            const uint8_t* u, long n, long s, long e, float* a) {
  for (int v = 0; v < nv; v++) {
    const float* TV = T + (long)v * ns * 32;
    const uint8_t* hv = has + (long)v * ns;
    int L = ln[v];
    for (long p = s; p < e; p++) {
      float x = 0.0f;
      for (int i = 0; i < L; i++) {
        if (hv[i]) x += (p + i < n) ? TV[i * 32 + u[p + i]] : -9.0f;
      }
      if (v && a[p - s] > x) x = a[p - s];
      a[p - s] = x;
    }
  }
}

float top_and_sum(const float* v, long n, double* m) {
  float r = -1e9f;
  double z = 0.0;
  for (long p = 0; p < n; p++) {
    float x = v[p];
    if (x > r) r = x;
    z += exp2((double)x);
  }
  *m += z;
  return r;
}

#endif

void widen(const float* restrict a, long n, float* restrict b) {
#define MAX2(x, y) ((x) > (y) ? (x) : (y))
  for (long p = 2; p < n - 2; p++) {
    float x = MAX2(a[p - 2], a[p - 1]);
    float y = MAX2(a[p + 1], a[p + 2]);
    x = MAX2(x, a[p]);
    b[p] = MAX2(x, y);
  }
  for (long p = 0; p < n; p++) {
    if (p < 2 || p >= n - 2) {
      float x = -50.0f;
      for (long q = p - 2; q <= p + 2; q++) {
        if (q >= 0 && q < n) x = MAX2(x, a[q]);
      }
      b[p] = x;
    }
  }
#undef MAX2
}

void together(const float* a, const float* B, long stride, const int64_t* k,
              const int64_t* dx, int nr, long n, int lo, int hi, float* restrict best) {
  enum { S = 4096 };
  float c[S];
  for (long p = 0; p < n; p++) best[p] = -99.0f;
  for (long s = 0; s < n; s += S) {
    long e = s + S < n ? s + S : n;
    long w = e - s;
    for (int L = lo; L <= hi; L++) {
      for (long i = 0; i < w; i++) c[i] = a[s + i];
      for (int r = 0; r < nr; r++) {
        long h = k[r] * L + dx[r];
        long x = -h - s;
        long y = n - h - s;
        if (x < 0) x = 0;
        if (x > w) x = w;
        if (y > w) y = w;
        if (y < x) y = x;
        const float* b = B + (long)r * stride + s + h;
        for (long i = 0; i < x; i++) c[i] = -99.0f;
        for (long i = x; i < y; i++) c[i] += b[i];
        for (long i = y; i < w; i++) c[i] = -99.0f;
      }
      float* q = best + s;
      for (long i = 0; i < w; i++) q[i] = q[i] > c[i] ? q[i] : c[i];
    }
  }
}

long atleast(const float* v, long n, float lim) {
  long k = 0;
  for (long p = 0; p < n; p++) k += v[p] >= lim;
  return k;
}

float single(const float* T, const uint8_t* has, const int32_t* ln, int nv, int ns,
             const uint8_t* u, long n, long c, double* m) {
  enum { S = 8192 };
  float a[S], b = -1e9f;
  for (long s = 0; s < c; s += S) {
    long e = s + S < c ? s + S : c;
    rowsum(T, has, ln, nv, ns, u, n, s, e, a);
    float q = top_and_sum(a, e - s, m);
    if (q > b) b = q;
  }
  return b;
}
