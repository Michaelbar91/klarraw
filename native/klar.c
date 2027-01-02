/* KlarRaw native helpers. GPL-3.0-or-later.
 * - klar_block_stats: per-block mean and noise residual (after greycard's estimate_noise)
 * - klar_hot_pixels:  isolated hot photosites, any CFA with a period of up to 6
 * - klar_settle:      colour of areas as the sensor saw it, after denoising
 * - klar_register:    red and blue laid onto green where the picture shows them apart
 * - klar_violet:      light from beside that the lens left in dark places, violet
 * - klar_seam:        the narrow seam of it that stays beside bright edges
 * - klar_ljpeg:       lossless JPEG (SOF3, predictor 1, 3 components, 16 bit) for DNG tiles
 */
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

#define PERIOD 6
#define MAXTAPS 24

/* taps: for each of the 36 phases up to MAXTAPS (dy, dx) and weights, scale per phase.
 * Block rows [by0, by1). Outputs indexed [by][bx][c]. */
API void klar_block_stats(const float *x, int h, int w, const uint8_t *cfa,
                          const int32_t *ntaps, const int32_t *tdy, const int32_t *tdx,
                          const float *tw, const float *tscale, int block, float clip,
                          int nbx, int by0, int by1,
                          float *mean, float *var, int32_t *count, uint8_t *clipped)
{
    (void)h;
    for (int by = by0; by < by1; by++)
        for (int bx = 0; bx < nbx; bx++) {
            double sm[3] = {0}, sv[3] = {0};
            int n[3] = {0}, cl = 0;
            int oy = 2 + by * block, ox = 2 + bx * block;
            for (int yy = oy; yy < oy + block; yy++) {
                const float *row = x + (size_t)yy * w;
                for (int xx = ox; xx < ox + block; xx++) {
                    int ph = (yy % PERIOD) * PERIOD + xx % PERIOD, c = cfa[ph];
                    float v = row[xx], m = 0;
                    if (v >= clip) cl = 1;
                    for (int t = 0; t < ntaps[ph]; t++)
                        m += tw[ph * MAXTAPS + t] *
                             x[(size_t)(yy + tdy[ph * MAXTAPS + t]) * w + xx + tdx[ph * MAXTAPS + t]];
                    float r = v - m;
                    sm[c] += v; sv[c] += (double)(r * r) * tscale[ph]; n[c]++;
                }
            }
            size_t o = ((size_t)by * nbx + bx);
            clipped[o] = (uint8_t)cl;
            for (int c = 0; c < 3; c++) {
                count[o * 3 + c] = n[c];
                mean[o * 3 + c] = n[c] ? (float)(sm[c] / n[c]) : 0;
                var[o * 3 + c] = n[c] ? (float)(sv[c] / n[c]) : 0;
            }
        }
}

static int cmpf(const void *a, const void *b)
{
    float d = *(const float *)a - *(const float *)b;
    return d < 0 ? -1 : d > 0;
}

/* Excess of a photosite over the mean of its same-colour neighbours. */
static float excess(const float *x, int h, int w, int yy, int xx, const int32_t *ntaps,
                    const int32_t *tdy, const int32_t *tdx)
{
    int ph = (yy % PERIOD) * PERIOD + xx % PERIOD, n = 0;
    float s = 0;
    for (int t = 0; t < ntaps[ph]; t++) {
        int y2 = yy + tdy[ph * MAXTAPS + t], x2 = xx + tdx[ph * MAXTAPS + t];
        if (y2 < 0 || x2 < 0 || y2 >= h || x2 >= w) continue;
        s += x[(size_t)y2 * w + x2]; n++;
    }
    return n ? x[(size_t)yy * w + xx] - s / n : 0;
}

/* A photosite is hot when it stands k sigma above every same-colour neighbour while the
 * photosites touching it (other colours) show next to nothing: a star or a specular point
 * lights those up as well. Writes positions and replacement values; returns the number. */
API int klar_hot_pixels(const float *x, int h, int w, const uint8_t *cfa,
                        const int32_t *ntaps, const int32_t *tdy, const int32_t *tdx,
                        const float *a, const float *b, float k, float touch,
                        int y0, int y1, int64_t *pos, float *val, int cap)
{
    int found = 0;
    for (int yy = y0; yy < y1; yy++)
        for (int xx = 0; xx < w; xx++) {
            size_t i = (size_t)yy * w + xx;
            int ph = (yy % PERIOD) * PERIOD + xx % PERIOD, c = cfa[ph], n = 0;
            float v = x[i], nb[MAXTAPS], mx = -1e9f, s = 0;
            for (int t = 0; t < ntaps[ph]; t++) {
                int y2 = yy + tdy[ph * MAXTAPS + t], x2 = xx + tdx[ph * MAXTAPS + t];
                if (y2 < 0 || x2 < 0 || y2 >= h || x2 >= w) continue;
                float q = x[(size_t)y2 * w + x2];
                if (q >= v) { n = -1; break; }
                nb[n++] = q; s += q; if (q > mx) mx = q;
            }
            if (n < 3) continue;
            float lvl = s / n; if (lvl < 0) lvl = 0;
            float sig = sqrtf(a[c] * lvl + b[c]);
            if (v - mx <= k * sig || v - mx < 0.004f) continue;
            float e = v - s / n, lim = touch * e + 3 * sig; int ok = 1;
            static const int oy[4] = {-1, 1, 0, 0}, ox[4] = {0, 0, -1, 1};
            for (int t = 0; t < 4 && ok; t++) {
                int y2 = yy + oy[t], x2 = xx + ox[t];
                if (y2 < 0 || x2 < 0 || y2 >= h || x2 >= w) continue;
                /* a touching site of the same colour (X-Trans green) counts as well */
                if (excess(x, h, w, y2, x2, ntaps, tdy, tdx) > lim) ok = 0;
            }
            if (!ok) continue;
            if (found < cap) {
                qsort(nb, n, sizeof(float), cmpf);
                pos[found] = (int64_t)i;
                val[found] = n & 1 ? nb[n / 2] : 0.5f * (nb[n / 2 - 1] + nb[n / 2]);
            }
            found++;
        }
    return found;
}

/* ---- lossless JPEG ---------------------------------------------------- */

typedef struct { uint8_t *p, *end; uint64_t acc; int n; int over; } Bits;

static inline void put(Bits *b, uint32_t code, int len)
{
    b->acc = (b->acc << len) | code; b->n += len;
    while (b->n >= 8) {
        uint8_t v = (uint8_t)(b->acc >> (b->n - 8));
        b->n -= 8;
        if (b->p + 2 > b->end) { b->over = 1; return; }
        *b->p++ = v;
        if (v == 0xFF) *b->p++ = 0;
    }
}

static inline int category(int d)
{
    unsigned u = d < 0 ? (unsigned)-d : (unsigned)d;
    int s = 0;
    while (u) { s++; u >>= 1; }
    return s;
}

/* JPEG Huffman lengths (Annex K.2) for the 17 categories, no all-ones code. */
static void huff(const uint32_t *freq_in, uint8_t bits[17], uint8_t vals[17], int *nv)
{
    int freq[18], codesize[18] = {0}, others[18], count[33] = {0};
    for (int i = 0; i < 17; i++) { freq[i] = (int)freq_in[i]; others[i] = -1; }
    freq[17] = 1; others[17] = -1;
    for (;;) {
        int c1 = -1, c2 = -1;
        for (int i = 0; i < 18; i++) if (freq[i] && (c1 < 0 || freq[i] <= freq[c1])) c1 = i;
        for (int i = 0; i < 18; i++) if (i != c1 && freq[i] && (c2 < 0 || freq[i] <= freq[c2])) c2 = i;
        if (c2 < 0) break;
        freq[c1] += freq[c2]; freq[c2] = 0;
        codesize[c1]++;
        while (others[c1] >= 0) { c1 = others[c1]; codesize[c1]++; }
        others[c1] = c2; codesize[c2]++;
        while (others[c2] >= 0) { c2 = others[c2]; codesize[c2]++; }
    }
    for (int i = 0; i < 18; i++) if (codesize[i]) count[codesize[i]]++;
    for (int i = 32; i > 16; i--)
        while (count[i] > 0) {
            int j = i - 2; while (count[j] == 0) j--;
            count[i] -= 2; count[i - 1]++; count[j + 1] += 2; count[j]--;
        }
    int i = 16; while (count[i] == 0) i--;
    count[i]--;
    bits[0] = 0;
    for (int l = 1; l <= 16; l++) bits[l] = (uint8_t)count[l];
    int k = 0;
    for (int l = 1; l <= 32; l++)
        for (int j = 0; j < 17; j++) if (codesize[j] == l) vals[k++] = (uint8_t)j;
    *nv = k;
}

/* src: interleaved RGB, tile tw x th read from an image of iw x ih at (x0, y0); samples past
 * the image repeat its last column and row. Returns the bytes written, or -1. */
API int64_t klar_ljpeg(const uint16_t *src, int iw, int ih, int x0, int y0, int tw, int th,
                       uint8_t *out, int64_t cap)
{
    size_t row_n = (size_t)tw * 3;
    uint16_t *buf = malloc(row_n * th * sizeof(uint16_t));
    if (!buf) return -1;
    for (int y = 0; y < th; y++) {
        int sy = y0 + y < ih ? y0 + y : ih - 1;
        const uint16_t *s = src + ((size_t)sy * iw) * 3;
        int have = iw - x0 < tw ? iw - x0 : tw;
        memcpy(buf + y * row_n, s + (size_t)x0 * 3, (size_t)have * 6);
        for (int x = have; x < tw; x++)
            memcpy(buf + y * row_n + (size_t)x * 3, s + (size_t)(iw - 1) * 3, 6);
    }
    uint32_t freq[17] = {0};
    for (int pass = 0; pass < 2; pass++) {
        uint32_t code[17] = {0}; uint8_t size[17] = {0};
        Bits b = {0};
        if (pass) {
            uint8_t bits[17], vals[17]; int nv;
            huff(freq, bits, vals, &nv);
            int k = 0; uint32_t c = 0;
            for (int l = 1; l <= 16; l++) { for (int j = 0; j < bits[l]; j++) { code[vals[k]] = c++; size[vals[k]] = (uint8_t)l; k++; } c <<= 1; }
            if (cap < 128) { free(buf); return -1; }
            uint8_t *p = out;
            #define B(v) (*p++ = (uint8_t)(v))
            #define W(v) (B((v) >> 8), B(v))
            W(0xFFD8);
            W(0xFFC4); W(2 + 17 + nv); B(0);
            for (int l = 1; l <= 16; l++) B(bits[l]);
            for (int j = 0; j < nv; j++) B(vals[j]);
            W(0xFFC3); W(8 + 9); B(16); W(th); W(tw); B(3);
            for (int c2 = 0; c2 < 3; c2++) { B(c2); B(0x11); B(0); }
            W(0xFFDA); W(6 + 6); B(3);
            for (int c2 = 0; c2 < 3; c2++) { B(c2); B(0); }
            B(1); B(0); B(0);
            b.p = p; b.end = out + cap - 8;
        }
        for (int y = 0; y < th; y++) {
            const uint16_t *r = buf + y * row_n;
            for (size_t i = 0; i < row_n; i++) {
                int pred = i >= 3 ? r[i - 3] : y ? r[(ptrdiff_t)i - (ptrdiff_t)row_n] : 32768;
                int d = (int16_t)(uint16_t)(r[i] - pred);   /* modulo 65536 */
                int s = category(d);
                if (!pass) { freq[s]++; continue; }
                put(&b, code[s], size[s]);
                if (s && s < 16) put(&b, (uint32_t)(d < 0 ? d - 1 : d) & ((1u << s) - 1), s);
                if (b.over) { free(buf); return -1; }
            }
        }
        if (pass) {
            if (b.n) put(&b, (1u << (8 - b.n)) - 1, 8 - b.n);
            if (b.over) { free(buf); return -1; }
            *b.p++ = 0xFF; *b.p++ = 0xD9;
            free(buf);
            return b.p - out;
        }
    }
    free(buf);
    return -1;
}

/* ---- sharpening ---------------------------------------------------------- */

#define TAPS 5 /* centre and four to each side */

static void gauss(float s, float *k) {
    float sum = 0;
    for (int i = 0; i < TAPS; i++) {
        k[i] = s > 0.05f ? expf(-0.5f * i * i / (s * s)) : (i == 0);
        sum += i ? 2 * k[i] : k[i];
    }
    for (int i = 0; i < TAPS; i++) k[i] /= sum;
}

/* n x n patch, mirrored by repeating the edge; t is scratch of the same size */
static void blur(const float *in, float *out, float *t, int n, const float *k) {
    for (int y = 0; y < n; y++) {
        const float *a = in + (size_t)y * n;
        float *b = t + (size_t)y * n;
        for (int x = 0; x < n; x++) {
            if (x >= TAPS - 1 && x < n - TAPS + 1) continue;
            float v = k[0] * a[x];
            for (int i = 1; i < TAPS; i++)
                v += k[i] * (a[x - i < 0 ? 0 : x - i] + a[x + i >= n ? n - 1 : x + i]);
            b[x] = v;
        }
        for (int x = TAPS - 1; x < n - TAPS + 1; x++)
            b[x] = k[0] * a[x] + k[1] * (a[x - 1] + a[x + 1]) + k[2] * (a[x - 2] + a[x + 2]) +
                   k[3] * (a[x - 3] + a[x + 3]) + k[4] * (a[x - 4] + a[x + 4]);
    }
    for (int y = 0; y < n; y++) {
        const float *r[2 * TAPS - 1];
        for (int i = -TAPS + 1; i < TAPS; i++) {
            int q = y + i < 0 ? 0 : y + i >= n ? n - 1 : y + i;
            r[i + TAPS - 1] = t + (size_t)q * n;
        }
        float *b = out + (size_t)y * n;
        for (int x = 0; x < n; x++)
            b[x] = k[0] * r[4][x] + k[1] * (r[3][x] + r[5][x]) + k[2] * (r[2][x] + r[6][x]) +
                   k[3] * (r[1][x] + r[7][x]) + k[4] * (r[0][x] + r[8][x]);
    }
}

/* Richardson-Lucy deconvolution of a positive picture, tile rows [r0, r1); every tile has
 * its own blur radius (sigma, tiles row by row). Returns -1 without memory. */
API int klar_deconvolve(const float *in, float *out, int h, int w, int tile, const float *sigma,
                        int iterations, int r0, int r1) {
    const int pad = 16, n = tile + 2 * pad, nx = (w + tile - 1) / tile;
    const size_t size = (size_t)n * n;
    float *m = malloc(5 * size * sizeof(float));
    if (!m) return -1;
    float *o = m, *e = m + size, *b = e + size, *c = b + size, *t = c + size;
    for (int ty = r0; ty < r1; ty++)
        for (int tx = 0; tx < nx; tx++) {
            const int oy = ty * tile, ox = tx * tile;
            float k[TAPS];
            gauss(sigma[ty * nx + tx], k);
            for (int y = 0; y < n; y++) {
                int q = oy + y - pad;
                q = q < 0 ? 0 : q >= h ? h - 1 : q;
                const float *a = in + (size_t)q * w;
                for (int x = 0; x < n; x++) {
                    int p = ox + x - pad;
                    o[(size_t)y * n + x] = a[p < 0 ? 0 : p >= w ? w - 1 : p];
                }
            }
            memcpy(e, o, size * sizeof(float));
            for (int i = 0; i < iterations; i++) {
                blur(e, b, t, n, k);
                for (size_t j = 0; j < size; j++) b[j] = o[j] / (b[j] > 1e-9f ? b[j] : 1e-9f);
                blur(b, c, t, n, k);
                for (size_t j = 0; j < size; j++) e[j] *= c[j];
            }
            for (int y = 0; y < tile && oy + y < h; y++) {
                int len = w - ox < tile ? w - ox : tile;
                memcpy(out + (size_t)(oy + y) * w + ox, e + (size_t)(y + pad) * n + pad, len * sizeof(float));
            }
        }
    free(m);
    return 0;
}

/* Rows [r0, r1): how much structure (standard deviation of the detail in 7x7) stands above
 * the picture's noise a * level + b decides how much of the sharpening is taken (weight, 0 to 1); the result
 * keeps within the 3x3 surroundings widened by `over` of their range (no halos). */
API int klar_gate(const float *lum, const float *sharp, float *out, float *weight, int h, int w, float a, float b,
                  float lo, float hi, float amount, float over, int r0, int r1) {
    const int R = 5; /* 2 for the mean, 3 for the variance */
    const int rows = r1 - r0 + 2 * R, pw = w + 2 * R;
    float *m = calloc((size_t)rows * pw * 2 + pw, sizeof(float));
    double *acc = malloc(sizeof(double) * pw);
    if (!m || !acc) {
        free(m), free(acc);
        return -1;
    }
    float *p = m, *d = m + (size_t)rows * pw, *lv = d + (size_t)rows * pw;
    for (int y = 0; y < rows; y++) {
        int q = r0 + y - R;
        q = q < 0 ? 0 : q >= h ? h - 1 : q;
        const float *s = lum + (size_t)q * w;
        float *t = p + (size_t)y * pw;
        memcpy(t + R, s, w * sizeof(float));
        for (int x = 0; x < R; x++) t[x] = s[0], t[w + R + x] = s[w - 1];
    }
    /* squared detail: the pixel less its 5x5 mean */
    for (int y = 2; y < rows - 2; y++) {
        for (int x = 0; x < pw; x++) {
            float v = 0;
            for (int j = -2; j <= 2; j++) v += p[(size_t)(y + j) * pw + x];
            lv[x] = v;
        }
        for (int x = 2; x < pw - 2; x++) {
            float v = p[(size_t)y * pw + x] - (lv[x - 2] + lv[x - 1] + lv[x] + lv[x + 1] + lv[x + 2]) / 25;
            d[(size_t)y * pw + x] = v * v;
        }
    }
    for (int y = r0; y < r1; y++) {
        const int c = y - r0 + R;
        for (int x = 0; x < pw; x++) {
            float v = 0;
            for (int j = -3; j <= 3; j++) v += d[(size_t)(c + j) * pw + x];
            acc[x] = v;
        }
        const float *u = p + (size_t)(c - 1) * pw + R, *s = p + (size_t)c * pw + R, *l = p + (size_t)(c + 1) * pw + R;
        for (int x = 0; x < w; x++) {
            double v = 0;
            for (int j = -3; j <= 3; j++) v += acc[x + R + j];
            float level = s[x] > 0 ? s[x] : 0;
            float t = (sqrtf((float)v / 49 / (a * level + b)) - lo) / (hi - lo);
            t = t < 0 ? 0 : t > 1 ? 1 : t;
            t = t * t * (3 - 2 * t);
            weight[(size_t)y * w + x] = t;
            t *= amount;
            float mn = s[x], mx = s[x];
            for (int j = -1; j <= 1; j++) {
                mn = fminf(mn, fminf(u[x + j], fminf(s[x + j], l[x + j])));
                mx = fmaxf(mx, fmaxf(u[x + j], fmaxf(s[x + j], l[x + j])));
            }
            float g = s[x] + t * (sharp[(size_t)y * w + x] - s[x]), o = over * (mx - mn);
            g = g < mn - o ? mn - o : g > mx + o ? mx + o : g;
            out[(size_t)y * w + x] = g;
        }
    }
    free(m), free(acc);
    return 0;
}

API int klar_smooth(const float *in, float *out, int h, int w, float sigma) {
    float k[TAPS], *t = malloc((size_t)h * w * sizeof(float));
    if (!t) return -1;
    gauss(sigma, k);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            const float *a = in + (size_t)y * w;
            float v = k[0] * a[x];
            for (int i = 1; i < TAPS; i++) v += k[i] * (a[x < i ? 0 : x - i] + a[x + i >= w ? w - 1 : x + i]);
            t[(size_t)y * w + x] = v;
        }
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            float v = k[0] * t[(size_t)y * w + x];
            for (int i = 1; i < TAPS; i++)
                v += k[i] * (t[(size_t)(y < i ? 0 : y - i) * w + x] + t[(size_t)(y + i >= h ? h - 1 : y + i) * w + x]);
            out[(size_t)y * w + x] = v;
        }
    free(t);
    return 0;
}

/* ---- lens correction ----------------------------------------------------- */

#define LUT 512 /* steps of the radius, 0 centre to 1 corner; tables hold LUT + 1 values */

static void lanczos(float t, float *k) {
    float sum = 0;
    for (int i = 0; i < 6; i++) {
        float x = 3.14159265f * (t + 2 - i);
        k[i] = fabsf(x) < 1e-4f ? 1 : 3 * sinf(x) * sinf(x / 3) / (x * x);
        sum += k[i];
    }
    for (int i = 0; i < 6; i++) k[i] /= sum;
}

static float bilinear(const float *in, int h, int w, float y, float x, int c) {
    y = y < 0 ? 0 : y > h - 1.001f ? h - 1.001f : y;
    x = x < 0 ? 0 : x > w - 1.001f ? w - 1.001f : x;
    const int j = (int)y, i = (int)x;
    const float fy = y - j, fx = x - i, *a = in + ((size_t)j * w + i) * 3 + c, *b = a + (size_t)w * 3;
    return (1 - fy) * (a[0] + fx * (a[3] - a[0])) + fy * (b[0] + fx * (b[3] - b[0]));
}

/* Lays red and blue onto green, rows r0 to r1 of an h x w picture that starts at (oy, ox) of an
 * fh x fw one. Red belonging to a point lies `shift` (y, x) and, measured from the centre, the share
 * tilt[radius] further on; blue likewise with the second half of both. `near`, wr, wb: as below. */
API int klar_align(const float *in, float *out, int h, int w, int oy, int ox, int fh, int fw, const float *tilt,
                   const float *shift, const float *near, float wr, float wb, int r0, int r1) {
    const float cy = (fh - 1) * 0.5f, cx = (fw - 1) * 0.5f, R = hypotf(fh * 0.5f, fw * 0.5f);
    enum { FINE = 1024 };
    float (*K)[6] = malloc(sizeof(float[6]) * (FINE + 1));
    if (!K) return -1;
    for (int i = 0; i <= FINE; i++) lanczos((float)i / FINE, K[i]);
    for (int y = r0; y < r1; y++)
        for (int x = 0; x < w; x++) {
            const float *a = in + ((size_t)y * w + x) * 3, dy = oy + y - cy, dx = ox + x - cx;
            float *o = out + ((size_t)y * w + x) * 3, r = sqrtf(dy * dy + dx * dx) / R * LUT;
            if (r > LUT - 0.001f) r = LUT - 0.001f;
            const int q = (int)r;
            o[1] = a[1];
            for (int n = 0; n < 2; n++) {
                const float *t = tilt + n * (LUT + 1), s = t[q] + (r - q) * (t[q + 1] - t[q]);
                const int c = 2 * n;
                float sy = y + dy * s + shift[c], sx = x + dx * s + shift[c + 1];
                sy = sy < 0 ? 0 : sy > h - 1 ? h - 1 : sy;
                sx = sx < 0 ? 0 : sx > w - 1 ? w - 1 : sx;
                const int py = (int)sy, px = (int)sx;
                const float *ky = K[(int)((sy - py) * FINE + 0.5f)], *kx = K[(int)((sx - px) * FINE + 0.5f)];
                float v = 0, lo = 1e9f, hi = -1e9f;
                for (int j = 0; j < 6; j++) {
                    const int b = py + j - 2;
                    const float *row = in + (size_t)(b < 0 ? 0 : b >= h ? h - 1 : b) * w * 3 + c;
                    float u = 0;
                    for (int i = 0; i < 6; i++) {
                        const int e = px + i - 2;
                        const float g = row[3 * (e < 0 ? 0 : e >= w ? w - 1 : e)];
                        u += kx[i] * g;
                        if (i > 0 && i < 5 && j > 0 && j < 5) lo = g < lo ? g : lo, hi = g > hi ? g : hi;
                    }
                    v += ky[j] * u;
                }
                v = v < lo ? lo : v > hi ? hi : v;
                const float white = near ? near[(size_t)y * w + x] : 0;
                if (white > 0) {
                    const float d = v - a[c], grey = 0.5f * (a[1] / (n ? wb : wr) - a[c]);
                    v += white * ((grey * d <= 0 ? 0 : fabsf(d) < fabsf(grey) ? d : grey) - d);
                }
                o[c] = v;
            }
        }
    free(K);
    return 0;
}

/* Corrects RGB: point (y, x) of the h x w cut-out at (oy, ox) of an fh x fw picture comes from
 * its radius times warp[1][radius]. `in` is ih x iw and starts at (iy, ix) of that picture.
 * Red and blue lie elsewhere, at warp[0] and warp[2], but only their coarse part `soft`: fine
 * detail follows green since the demosaic. `gain` brightens by radius; bright values bend so
 * that white stays white, and below the level `dark` it fades. Where `near` (0 to 1, may be null)
 * says that clipped places are close, their true colour is unknown: there red and blue, weighted
 * by wr and wb, may only move towards grey, half the way (the light itself may be coloured).
 * `shift`: how far red (y, x) and blue (y, x) lie off as a whole, in pixels. */
API int klar_lens(const float *in, const float *soft, int ih, int iw, int iy, int ix, float *out, int h,
                  int w, int oy, int ox, int fh, int fw, const float *warp, const float *gain, float dark,
                  const float *near, float wr, float wb, const float *shift) {
    const float cy = (fh - 1) * 0.5f, cx = (fw - 1) * 0.5f, R = hypotf(fh * 0.5f, fw * 0.5f), knee = 0.7f;
    enum { FINE = 1024 };
    float (*K)[6] = malloc(sizeof(float[6]) * (FINE + 1));
    if (!K) return -1;
    for (int i = 0; i <= FINE; i++) lanczos((float)i / FINE, K[i]);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            const float dy = oy + y - cy, dx = ox + x - cx;
            float r = sqrtf(dy * dy + dx * dx) / R * LUT;
            if (r > LUT - 0.001f) r = LUT - 0.001f;
            const int q = (int)r;
            const float f = r - q;
            float s[3], *o = out + ((size_t)y * w + x) * 3;
            for (int c = 0; c < 3; c++) {
                const float *t = warp + c * (LUT + 1);
                s[c] = t[q] + f * (t[q + 1] - t[q]);
            }
            float sy = cy + dy * s[1] - iy, sx = cx + dx * s[1] - ix;
            sy = sy < 0 ? 0 : sy > ih - 1 ? ih - 1 : sy;
            sx = sx < 0 ? 0 : sx > iw - 1 ? iw - 1 : sx;
            const int py = (int)sy, px = (int)sx;
            const float *ky = K[(int)((sy - py) * FINE + 0.5f)], *kx = K[(int)((sx - px) * FINE + 0.5f)];
            float v[3] = {0, 0, 0}, lo[3] = {1e9f, 1e9f, 1e9f}, hi[3] = {-1e9f, -1e9f, -1e9f};
            for (int j = 0; j < 6; j++) {
                const int a = py + j - 2;
                const float *row = in + (size_t)(a < 0 ? 0 : a >= ih ? ih - 1 : a) * iw * 3;
                for (int i = 0; i < 6; i++) {
                    const int b = px + i - 2;
                    const float *g = row + 3 * (b < 0 ? 0 : b >= iw ? iw - 1 : b), k = ky[j] * kx[i];
                    for (int c = 0; c < 3; c++) v[c] += k * g[c];
                    if (i > 0 && i < 5 && j > 0 && j < 5)
                        for (int c = 0; c < 3; c++) {
                            lo[c] = g[c] < lo[c] ? g[c] : lo[c];
                            hi[c] = g[c] > hi[c] ? g[c] : hi[c];
                        }
                }
            }
            for (int c = 0; c < 3; c++) o[c] = v[c] < lo[c] ? lo[c] : v[c] > hi[c] ? hi[c] : v[c];
            const float white = near ? near[(size_t)(sy + 0.5f) * iw + (size_t)(sx + 0.5f)] : 0;
            for (int c = 0; c < 3; c += 2)
                if (soft && fabsf(s[c] - s[1]) * r * R / LUT + fabsf(shift[c]) + fabsf(shift[c + 1]) > 0.05f) {
                    float d = bilinear(soft, ih, iw, cy + dy * s[c] + shift[c] - iy, cx + dx * s[c] + shift[c + 1] - ix, c) -
                              bilinear(soft, ih, iw, sy, sx, c);
                    if (white > 0) {
                        const float grey = 0.5f * (o[1] / (c ? wb : wr) - o[c]);
                        const float m = grey * d <= 0 ? 0 : fabsf(d) < fabsf(grey) ? d : grey;
                        d += white * (m - d);
                    }
                    o[c] += d;
                }
            const float top = fmaxf(fmaxf(o[0], o[1]), fmaxf(o[2], 0));
            float g = gain[q] + f * (gain[q + 1] - gain[q]);
            /* black is never quite black: do not lift the last trace of it */
            if (dark > 0 && soft) {
                const float l = bilinear(soft, ih, iw, sy, sx, 1) / dark;
                g = 1 + (g - 1) * (l <= 0 ? 0 : l >= 1 ? 1 : l * l * (3 - 2 * l));
            }
            if (g > 1 && top * g > knee) {
                const float t0 = knee / g, u = fminf((top - t0) / (1 - t0), 1), e = g * (1 - t0) / (1 - knee);
                g = top >= 1 ? 1 : (knee + (1 - knee) * e * u / (1 + (e - 1) * u)) / top;
            }
            for (int c = 0; c < 3; c++) o[c] *= g;
        }
    free(K);
    return 0;
}

/* ---- colour of areas ----------------------------------------------------- */

#define CELL 4      /* pixels */
#define STEP 2.0f   /* stops within 5 x 5 cells from which a place counts as an edge */
#define BRAKE 16.0f /* how far a difference must stand above the noise */
#define MOST 0.3f   /* of an area's light, the farthest its colour is moved */

static void blur_cells(const float *in, float *out, float *t, int ny, int nx, const float *k, int r) {
    for (int y = 0; y < ny; y++) {
        const float *a = in + (size_t)y * nx;
        float *b = t + (size_t)y * nx;
        for (int x = 0; x < nx; x++) b[x] = k[0] * a[x];
        for (int i = 1; i <= r; i++) {
            for (int x = i; x < nx; x++) b[x] += k[i] * a[x - i];
            for (int x = 0; x < nx - i; x++) b[x] += k[i] * a[x + i];
        }
    }
    for (int y = 0; y < ny; y++) {
        float *b = out + (size_t)y * nx;
        memset(b, 0, nx * sizeof(float));
        for (int i = -r; i <= r; i++) {
            if (y + i < 0 || y + i >= ny) continue;
            const float *a = t + (size_t)(y + i) * nx;
            const float q = k[i < 0 ? -i : i];
            for (int x = 0; x < nx; x++) b[x] += q * a[x];
        }
    }
}

static int bell(float s, float *k) {
    const int r = (int)(3 * s + 1);
    float sum = 0;
    for (int i = 0; i <= r; i++) sum += (i ? 2 : 1) * (k[i] = expf(-0.5f * i * i / (s * s)));
    for (int i = 0; i <= r; i++) k[i] /= sum;
    return r;
}

/* Rows of cells [r0, r1): red and blue of the denoised picture shifted against green so that the
 * mean colour of an area is that of the sensor data x. Each stop of brightness goes by itself,
 * hard edges hardly count (the lens's fringes sit there), and what noise explains stays. */
API int klar_settle(const float *x, const float *img, float *out, int h, int w, const uint8_t *cfa,
                    const float *a, const float *b, const float *wb, float base, float sigma, int r0, int r1) {
    float kw[64], kn[64];
    const float s = sigma / CELL, share = 1 / (4 * 3.14159265f * s * s * CELL * CELL);
    const int rw = bell(s, kw), rn = bell(s / sqrtf(2), kn), all = (h + CELL - 1) / CELL, nx = (w + CELL - 1) / CELL;
    const int c0 = r0 - rw - 1 < 0 ? 0 : r0 - rw - 1, c1 = r1 + rw + 1 > all ? all : r1 + rw + 1;
    const int e0 = c0 - 2 < 0 ? 0 : c0 - 2, e1 = c1 + 2 > all ? all : c1 + 2; /* the edges look further */
    const int ny = c1 - c0, rows = (c1 * CELL < h ? c1 * CELL : h) - c0 * CELL;
    const size_t n = (size_t)ny * nx, ne = (size_t)(e1 - e0) * nx, np = (size_t)rows * w;
    float *m = malloc((np + 3 * ne + 19 * n) * sizeof(float));
    if (!m) return -1;
    float *l = m, *mean = l + np, *lo = mean + ne, *hi = lo + ne, *flat = hi + ne, *g = flat + n, *f = g + 9 * n;
    float *t = NULL, *put = NULL;
    float least = 1e9f, most = -1e9f;
    for (int cy = e0; cy < e1; cy++)
        for (int cx = 0; cx < nx; cx++) {
            float sum = 0, mn = 1e9f, mx = -1e9f;
            int k = 0;
            for (int y = cy * CELL; y < (cy + 1) * CELL && y < h; y++)
                for (int q = cx * CELL; q < (cx + 1) * CELL && q < w; q++) {
                    const float *v = img + 3 * ((size_t)y * w + q);
                    float e = (v[0] * wb[0] + 2 * v[1] + v[2] * wb[2]) / 4;
                    e = log2f((e > 0 ? e : 0) + base);
                    if (cy >= c0 && cy < c1) l[(size_t)(y - c0 * CELL) * w + q] = e;
                    sum += e, k++;
                    if (e < mn) mn = e;
                    if (e > mx) mx = e;
                }
            const size_t o = (size_t)(cy - e0) * nx + cx;
            mean[o] = sum / k, lo[o] = mn, hi[o] = mx;
            if (cy >= c0 && cy < c1) {
                if (mn < least) least = mn;
                if (mx > most) most = mx;
            }
        }
    for (int cy = c0; cy < c1; cy++)
        for (int cx = 0; cx < nx; cx++) {
            float mn = 1e9f, mx = -1e9f;
            for (int y = cy - 2 < e0 ? e0 : cy - 2; y <= cy + 2 && y < e1; y++)
                for (int q = cx - 2 < 0 ? 0 : cx - 2; q <= cx + 2 && q < nx; q++) {
                    const float e = mean[(size_t)(y - e0) * nx + q];
                    if (e < mn) mn = e;
                    if (e > mx) mx = e;
                }
            const float q = (mx - mn) / STEP;
            flat[(size_t)(cy - c0) * nx + cx] = 1 / (1 + q * q * q * q);
        }
    const int i0 = (int)floorf(least), levels = (int)ceilf(most) - i0 + 1;
    t = malloc(n * sizeof(float));
    put = calloc(2 * n * levels, sizeof(float));
    if (!t || !put) {
        free(m), free(t), free(put);
        return -1;
    }
    for (int i = 0; i < levels; i++) {
        int any = 0;
        memset(g, 0, 9 * n * sizeof(float));
        for (int cy = c0; cy < c1; cy++)
            for (int cx = 0; cx < nx; cx++) {
                const size_t o = (size_t)(cy - c0) * nx + cx, e = (size_t)(cy - e0) * nx + cx;
                if (hi[e] <= i0 + i - 1 || lo[e] >= i0 + i + 1) continue;
                float k[3] = {0}, d[3] = {0}, u[3] = {0};
                for (int y = cy * CELL; y < (cy + 1) * CELL && y < h; y++)
                    for (int q = cx * CELL; q < (cx + 1) * CELL && q < w; q++) {
                        const size_t p = (size_t)y * w + q;
                        const float z = 1 - fabsf(l[p - (size_t)c0 * CELL * w] - (i0 + i));
                        if (z <= 0 || x[p] >= 0.95f) continue;
                        const int c = cfa[(y % PERIOD) * PERIOD + q % PERIOD];
                        const float v = img[3 * p + c];
                        k[c] += z, d[c] += z * (x[p] - v), u[c] += z * z * (a[c] * (v > 0 ? v : 0) + b[c]);
                    }
                const float r = flat[o] / (CELL * CELL);
                for (int c = 0; c < 3; c++)
                    g[c * n + o] = k[c] * r, g[(3 + c) * n + o] = d[c] * r, g[(6 + c) * n + o] = u[c] * r * flat[o];
                any = 1;
            }
        if (!any) continue;
        for (int c = 0; c < 9; c++) blur_cells(g + c * n, f + c * n, t, ny, nx, c < 6 ? kw : kn, c < 6 ? rw : rn);
        float *pr = put + 2 * n * i, *pb = pr + n;
        /* near black, chance finds colours as strong as the light itself */
        const float top = MOST * fmaxf(exp2f((float)(i0 + i)) - base, 1e-7f);
        for (size_t o = 0; o < n; o++) {
            float d[3], u[3];
            for (int c = 0; c < 3; c++) {
                const float q = wb[c] / (f[c * n + o] + 1e-4f);
                d[c] = f[(3 + c) * n + o] * q, u[c] = f[(6 + c) * n + o] * share * q * q;
            }
            const float r = d[0] - d[1], e = d[2] - d[1], z = r * r + e * e, v = BRAKE * (u[0] + u[2] + 2 * u[1]);
            const float take = z * z / (z * z + v * v + 1e-20f) * (f[n + o] / (f[n + o] + 2e-3f));
            const float far = z / (top * top), held = take / sqrtf(sqrtf(1 + far * far));
            pr[o] = r * held, pb[o] = e * held;
        }
    }
    for (int y = r0 * CELL; y < r1 * CELL && y < h; y++) {
        float fy = (y + 0.5f) / CELL - 0.5f;
        fy = fy < 0 ? 0 : fy > all - 1 ? all - 1 : fy;
        const int y0 = (int)fy, y1 = y0 + 1 < all ? y0 + 1 : y0;
        const size_t ya = (size_t)(y0 - c0) * nx, yb = (size_t)(y1 - c0) * nx;
        fy -= y0;
        for (int q = 0; q < w; q++) {
            const size_t p = (size_t)y * w + q;
            float fx = (q + 0.5f) / CELL - 0.5f, shift[2] = {0};
            fx = fx < 0 ? 0 : fx > nx - 1 ? nx - 1 : fx;
            const int x0 = (int)fx, x1 = x0 + 1 < nx ? x0 + 1 : x0;
            fx -= x0;
            const float e = l[p - (size_t)c0 * CELL * w];
            for (int i = (int)floorf(e); i <= (int)floorf(e) + 1; i++) {
                const float z = 1 - fabsf(e - i);
                if (z <= 0 || i - i0 >= levels) continue;
                for (int c = 0; c < 2; c++) {
                    const float *v = put + 2 * n * (i - i0) + c * n;
                    shift[c] += z * ((1 - fy) * ((1 - fx) * v[ya + x0] + fx * v[ya + x1]) +
                                     fy * ((1 - fx) * v[yb + x0] + fx * v[yb + x1]));
                }
            }
            out[3 * p] = img[3 * p] + shift[0] / wb[0];
            out[3 * p + 1] = img[3 * p + 1];
            out[3 * p + 2] = img[3 * p + 2] + shift[1] / wb[2];
        }
    }
    free(m), free(t), free(put);
    return 0;
}

/* ---- violet beside bright places ------------------------------------------ */

#define STRAY 0.2f /* of the light around, at most so much is stray */
#define NEAR 12    /* pixels to the brighter place */
#define GUARD 10   /* cells around violet that is real */

static inline float ramp(float x, float a, float b) {
    x = (x - a) / (b - a);
    x = x < 0 ? 0 : x > 1 ? 1 : x;
    return x * x * (3 - 2 * x);
}

/* Gaussian blur of h x w, the edges repeated; `t` holds (h + 2r) x w, `k` comes from bell(). */
static void soften(const float *in, float *out, float *t, int h, int w, float sigma) {
    float k[32];
    const int r = bell(sigma, k);
    for (int y = 0; y < h; y++) {
        const float *a = in + (size_t)y * w;
        float *b = t + (size_t)y * w;
        for (int x = 0; x < w; x++) b[x] = k[0] * a[x];
        for (int i = 1; i <= r; i++) {
            const int m = i < w ? i : w;
            for (int x = 0; x < m; x++) b[x] += k[i] * a[0];
            for (int x = i; x < w; x++) b[x] += k[i] * a[x - i];
            for (int x = 0; x < w - i; x++) b[x] += k[i] * a[x + i];
            for (int x = w - m; x < w; x++) b[x] += k[i] * a[w - 1];
        }
    }
    for (int y = 0; y < h; y++) {
        float *b = out + (size_t)y * w;
        for (int x = 0; x < w; x++) b[x] = k[0] * t[(size_t)y * w + x];
        for (int i = 1; i <= r; i++) {
            const float *u = t + (size_t)(y - i < 0 ? 0 : y - i) * w, *d = t + (size_t)(y + i >= h ? h - 1 : y + i) * w;
            for (int x = 0; x < w; x++) b[x] += k[i] * (u[x] + d[x]);
        }
    }
}

/* Largest value within n to each side, of values from 0; `t` holds (h + 2n) x (w + 2n). */
static void most_near(const float *in, float *out, float *t, int h, int w, int n) {
    const int ww = w + 2 * n, hh = h + 2 * n, all = 2 * n + 1;
    memset(t, 0, (size_t)hh * ww * sizeof(float));
    for (int y = 0; y < h; y++) {
        float *b = t + (size_t)(y + n) * ww;
        memcpy(b + n, in + (size_t)y * w, w * sizeof(float));
        for (int span = 1, step; span < all; span += step) {
            step = span < all - span ? span : all - span;
            for (int x = 0; x < ww - step; x++) b[x] = b[x] > b[x + step] ? b[x] : b[x + step];
        }
    }
    for (int span = 1, step; span < all; span += step) {
        step = span < all - span ? span : all - span;
        for (int y = 0; y < hh - step; y++) {
            float *a = t + (size_t)y * ww;
            const float *b = a + (size_t)step * ww;
            for (int x = 0; x < w; x++) a[x] = a[x] > b[x] ? a[x] : b[x];
        }
    }
    for (int y = 0; y < h; y++) memcpy(out + (size_t)y * w, t + (size_t)y * ww, w * sizeof(float));
}

/* Mean of every cell of 4 x 4, the edge repeated where the last one is cut. */
static void to_cells(const float *in, float *out, int h, int w, int ny, int nx) {
    for (int cy = 0; cy < ny; cy++)
        for (int cx = 0; cx < nx; cx++) {
            float s = 0;
            for (int j = 0; j < CELL; j++)
                for (int i = 0; i < CELL; i++) {
                    const int y = cy * CELL + j, x = cx * CELL + i;
                    s += in[(size_t)(y < h ? y : h - 1) * w + (x < w ? x : w - 1)];
                }
            out[(size_t)cy * nx + cx] = s / (CELL * CELL);
        }
}

static inline float from_cells(const float *in, int ny, int nx, int y, int x) {
    float fy = (y + 0.5f) / CELL - 0.5f, fx = (x + 0.5f) / CELL - 0.5f;
    fy = fy < 0 ? 0 : fy > ny - 1 ? ny - 1 : fy, fx = fx < 0 ? 0 : fx > nx - 1 ? nx - 1 : fx;
    const int y0 = (int)fy, x0 = (int)fx, y1 = y0 + 1 < ny ? y0 + 1 : y0, x1 = x0 + 1 < nx ? x0 + 1 : x0;
    const float *a = in + (size_t)y0 * nx, *b = in + (size_t)y1 * nx;
    fy -= y0, fx -= x0;
    return (1 - fy) * ((1 - fx) * a[x0] + fx * a[x1]) + fy * ((1 - fx) * b[x0] + fx * b[x1]);
}

/* 0 to 1: does `top` outshine `l` by `lo` stops, or by `hi`? */
static inline float brighter(float top, float l, float lo, float hi) {
    return ramp(log2f((top + 1e-4f) / (l + 1e-4f)), lo, hi);
}

/* Red or blue against green in the dark ground around, from the sums `far` of klar_seam. */
static inline float ground_colour(const float *far, int c, size_t nc, int ny, int nx, int y, int x) {
    const float g = from_cells(far + nc, ny, nx, y, x), v = from_cells(far + c * nc, ny, nx, y, x) / (g > 1e-6f ? g : 1e-6f);
    return v > 1e-3f ? v : 1e-3f;
}

/* A lens wide open spreads red and blue of a bright sky into the twigs before it, green hardly:
 * they come out violet. What the light around explains of it is taken off red and blue, green
 * stays. Left alone is violet that stray light does not explain, with what lies around it (a
 * flower), and a place where few of the dark spots beside something bright are violet.
 * For the part [y0, y1) x [x0, x1) of the picture; y0 and x0 are multiples of 4. */
API int klar_violet(const float *img, float *out, int fh, int fw, const float *wb, int around, int y0, int y1, int x0, int x1) {
    const int a = y0 - around < 0 ? 0 : (y0 - around) / CELL * CELL, b = x0 - around < 0 ? 0 : (x0 - around) / CELL * CELL;
    const int h = (y1 + around < fh ? y1 + around : fh) - a, w = (x1 + around < fw ? x1 + around : fw) - b;
    const int ny = (h + CELL - 1) / CELL, nx = (w + CELL - 1) / CELL;
    const size_t n = (size_t)h * w, nc = (size_t)ny * nx;
    float *m = malloc((8 * n + (size_t)(h + 2 * NEAR) * (w + 2 * NEAR) + 6 * nc + (size_t)(ny + 2 * GUARD) * (nx + 2 * GUARD)) * sizeof(float));
    if (!m) return -1;
    float *l = m, *e = l + n, *white = e + n, *stray = white + n, *top = stray + n, *edge = top + n, *q = edge + n, *t = q + n;
    float *real = t + n + (size_t)(h + 2 * NEAR) * (w + 2 * NEAR), *dark = real + nc, *wide = dark + nc, *seen = wide + nc, *tc = seen + nc;
    float brightest = 0;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            const float *v = img + 3 * ((size_t)(a + y) * fw + b + x);
            const float r = v[0] * wb[0], g = v[1], u = v[2] * wb[2], low = r < u ? r : u;
            const size_t o = (size_t)y * w + x;
            const float s = (r + 2 * g + u) / 4, k = low < g ? low : g;
            l[o] = s > 0 ? s : 0, e[o] = low - g, white[o] = k < 0 ? 0 : k > 1 ? 1 : k;
            if (white[o] > brightest) brightest = white[o];
        }
    for (int y = y0; y < y1; y++) memcpy(out + 3 * ((size_t)y * fw + x0), img + 3 * ((size_t)y * fw + x0), 3 * (x1 - x0) * sizeof(float));
    if (brightest <= 0.005f) { /* nothing bright enough */
        free(m);
        return 0;
    }
    soften(white, stray, t, h, w, 4);
    soften(white, edge, t, h, w, 1.5f);
    most_near(edge, top, t, h, w, NEAR);
    for (size_t o = 0; o < n; o++) {
        const float ratio = (top[o] + 1e-4f) / (l[o] + 1e-4f);
        edge[o] = ratio <= 2 ? 0 : ratio >= 4 ? 1 : ramp(log2f(ratio), 1, 2);
        q[o] = e[o] - STRAY * stray[o] * edge[o];
    }
    to_cells(q, wide, h, w, ny, nx), soften(wide, real, tc, ny, nx, 1);
    to_cells(l, wide, h, w, ny, nx), soften(wide, dark, tc, ny, nx, 1);
    for (size_t o = 0; o < nc; o++) {
        const float v = real[o] / (dark[o] + 1e-3f);
        wide[o] = v < 0.05f ? 0 : ((v > 1 ? 1 : v) - 0.05f) / 0.95f;
    }
    most_near(wide, dark, tc, ny, nx, GUARD);
    soften(dark, real, tc, ny, nx, GUARD / 3.0f);
    for (size_t o = 0; o < n; o++) {
        white[o] = edge[o] * ramp(stray[o] / (top[o] + 1e-4f), 0.05f, 0.2f) * ramp(top[o], 0.005f, 0.02f);
        q[o] = white[o] * ramp(e[o] / (l[o] + 1e-4f), 0.05f, 0.15f);
    }
    to_cells(q, wide, h, w, ny, nx), soften(wide, seen, tc, ny, nx, 6);
    to_cells(white, wide, h, w, ny, nx), soften(wide, dark, tc, ny, nx, 6);
    for (size_t o = 0; o < nc; o++) seen[o] = ramp(seen[o] / (dark[o] + 0.03f), 0.25f, 0.5f);
    for (int y = y0 - a; y < y1 - a; y++)
        for (int x = x0 - b; x < x1 - b; x++) {
            const size_t o = (size_t)y * w + x;
            const float most = STRAY * stray[o] * edge[o];
            if (e[o] <= 0 || most <= 0) continue;
            const float often = from_cells(seen, ny, nx, y, x);
            if (often <= 0) continue;
            const float spare = e[o] - 1.5f * from_cells(real, ny, nx, y, x) * l[o];
            float off = e[o] < most ? e[o] : most;
            off = (off < spare ? off : spare > 0 ? spare : 0) * often;
            float *v = out + 3 * ((size_t)(a + y) * fw + b + x);
            /* where violet went, so does the blue that is left above red */
            float blue = v[2] * wb[2] - v[1] - e[o];
            blue = blue < most - off ? blue : most - off;
            blue = (blue > 0 ? blue : 0) * off / (e[o] + 1e-6f);
            v[0] -= off / wb[0], v[2] -= (off + blue) / wb[2];
        }
    free(m);
    return 0;
}

/* What is left then is a seam of a few pixels beside bright edges, red and blue for themselves.
 * It is told by the same dark ground a little further away, where no light from beside falls:
 * only what exceeds the colour there goes, no more than the light around explains, where most
 * of the dark rims around have it, and not near strong colour. The arguments are klar_violet's. */
#define RIM 8    /* pixels from something bright */
#define FIELD 20 /* pixels, how far from there dark ground tells its colour */
API int klar_seam(const float *img, float *out, int fh, int fw, const float *wb, int around, int y0, int y1, int x0, int x1) {
    const int a = y0 - around < 0 ? 0 : (y0 - around) / CELL * CELL, b = x0 - around < 0 ? 0 : (x0 - around) / CELL * CELL;
    const int h = (y1 + around < fh ? y1 + around : fh) - a, w = (x1 + around < fw ? x1 + around : fw) - b;
    const int ny = (h + CELL - 1) / CELL, nx = (w + CELL - 1) / CELL;
    const size_t n = (size_t)h * w, nc = (size_t)ny * nx;
    float *m = malloc((8 * n + (size_t)(h + 2 * FIELD) * (w + 2 * FIELD) + 9 * nc + (size_t)(ny + 2 * GUARD) * (nx + 2 * GUARD)) * sizeof(float));
    if (!m) return -1;
    float *l = m, *white = l + n, *stray = white + n, *edge = stray + n, *rim = edge + n, *ground = rim + n, *fine = ground + n, *q = fine + n, *t = q + n;
    float *far = t + (size_t)(h + 2 * FIELD) * (w + 2 * FIELD), *calm = far + 4 * nc, *often = calm + nc, *wide = often + 3 * nc, *tc = wide + nc;
    float brightest = 0;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            const float *v = img + 3 * ((size_t)(a + y) * fw + b + x);
            const float r = v[0] * wb[0], g = v[1], u = v[2] * wb[2], low = r < u ? r : u, high = r > u ? r : u;
            const size_t o = (size_t)y * w + x;
            const float s = (r + 2 * g + u) / 4, k = low < g ? low : g;
            l[o] = s > 0 ? s : 0, white[o] = k < 0 ? 0 : k > 1 ? 1 : k, ground[o] = (high > g ? high : g) - (low < g ? low : g);
            if (white[o] > brightest) brightest = white[o];
        }
    for (int y = y0; y < y1; y++) memcpy(out + 3 * ((size_t)y * fw + x0), img + 3 * ((size_t)y * fw + x0), 3 * (x1 - x0) * sizeof(float));
    if (brightest <= 0.005f) { /* nothing bright enough */
        free(m);
        return 0;
    }
    soften(white, stray, t, h, w, 3);
    soften(white, q, t, h, w, 1.5f);
    most_near(q, edge, t, h, w, RIM);
    for (size_t o = 0; o < n; o++) {
        edge[o] = brighter(edge[o], l[o], 1, 2) * ramp(edge[o], 0.005f, 0.02f);
        q[o] = ground[o] - 0.25f * stray[o] * edge[o]; /* colour that stray light does not explain */
    }
    soften(q, rim, t, h, w, 3), soften(l, fine, t, h, w, 3);
    for (int cy = 0; cy < ny; cy++)
        for (int cx = 0; cx < nx; cx++) {
            const size_t o = (size_t)cy * CELL * w + cx * CELL;
            wide[(size_t)cy * nx + cx] = ramp(rim[o] / (fine[o] + 0.002f), 0.3f, 0.5f);
        }
    most_near(wide, often, tc, ny, nx, GUARD), soften(often, calm, tc, ny, nx, 3);
    soften(white, fine, t, h, w, 1);
    most_near(fine, rim, t, h, w, 3);
    most_near(fine, q, t, h, w, 6);
    most_near(q, fine, t, h, w, FIELD);
    for (size_t o = 0; o < n; o++) {
        rim[o] = edge[o] > 0 ? edge[o] * brighter(rim[o], l[o], 1, 2) : 0;
        /* dark ground that belongs to something bright, but lies out of its light */
        ground[o] = (1 - brighter(q[o], l[o], 0.5f, 1)) * brighter(fine[o], l[o], 1, 2);
    }
    for (int c = 0; c < 4; c++) {
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                const size_t o = (size_t)y * w + x;
                q[o] = ground[o] * (c < 3 ? img[3 * ((size_t)(a + y) * fw + b + x) + c] * wb[c] : 1);
            }
        to_cells(q, wide, h, w, ny, nx), soften(wide, far + c * nc, tc, ny, nx, 3);
    }
    for (int c = 0; c < 3; c++) { /* how many of the dark rims around have too much red, blue */
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                const size_t o = (size_t)y * w + x;
                q[o] = rim[o];
                if (c == 1 || rim[o] <= 0) continue;
                const float *v = img + 3 * ((size_t)(a + y) * fw + b + x);
                q[o] *= ramp((v[c] * wb[c] - ground_colour(far, c, nc, ny, nx, y, x) * v[1]) / (l[o] + 1e-4f), 0.01f, 0.03f);
            }
        to_cells(q, wide, h, w, ny, nx), soften(wide, often + c * nc, tc, ny, nx, 5);
    }
    for (size_t o = 0; o < nc; o++)
        for (int c = 0; c < 3; c += 2) often[c * nc + o] = ramp(often[c * nc + o] / (often[nc + o] + 0.01f), 0.25f, 0.5f);
    for (int y = y0 - a; y < y1 - a; y++)
        for (int x = x0 - b; x < x1 - b; x++) {
            const size_t o = (size_t)y * w + x;
            const float most = STRAY * stray[o] * edge[o];
            if (most <= 0) continue;
            const float sure = ramp(from_cells(far + 3 * nc, ny, nx, y, x), 0.02f, 0.08f) * (1 - from_cells(calm, ny, nx, y, x));
            if (sure <= 0) continue;
            float *v = out + 3 * ((size_t)(a + y) * fw + b + x);
            for (int c = 0; c < 3; c += 2) {
                const float e = v[c] * wb[c] - ground_colour(far, c, nc, ny, nx, y, x) * v[1];
                if (e > 0) v[c] -= (e < most ? e : most) * sure * from_cells(often + c * nc, ny, nx, y, x) / wb[c];
            }
        }
    free(m);
    return 0;
}

/* Cubic convolution (-0.75): the four weights for a place `f` beyond the second sample. */
static inline void cubic(float f, float *k) {
    const float a = -0.75f, g = 1 - f, s = 1 + f;
    k[0] = ((a * s - 5 * a) * s + 8 * a) * s - 4 * a;
    k[1] = ((a + 2) * f - (a + 3)) * f * f + 1;
    k[2] = ((a + 2) * g - (a + 3)) * g * g + 1;
    k[3] = 1 - k[0] - k[1] - k[2];
}

/* A network that takes the lens's lateral fringes away does so unevenly, and no shift of the
 * whole picture can mend the rest. Here red and blue are measured against green in the
 * surroundings of each place, on fine detail: colour = share * green + shift * its slope. Where
 * the shift explains much of what differs they are moved by it, at most FURTHEST pixels; nothing
 * is damped. The arguments are klar_violet's, and it comes before that. */
#define FURTHEST 1.2f
#define FAINTEST 0.004f /* detail, relative to the brightness around */
API int klar_register(const float *img, float *out, int fh, int fw, const float *wb, int around, int y0, int y1, int x0, int x1) {
    const int a = y0 - around < 0 ? 0 : (y0 - around) / CELL * CELL, b = x0 - around < 0 ? 0 : (x0 - around) / CELL * CELL;
    const int h = (y1 + around < fh ? y1 + around : fh) - a, w = (x1 + around < fw ? x1 + around : fw) - b;
    const int ny = (h + CELL - 1) / CELL, nx = (w + CELL - 1) / CELL;
    const size_t n = (size_t)h * w, nc = (size_t)ny * nx;
    float *m = malloc((7 * n + 20 * nc) * sizeof(float));
    if (!m) return -1;
    float *band[3] = {m, m + n, m + 2 * n}, *v = m + 3 * n, *wide = v + n, *t = wide + n, *even = t + n;
    float *sum = even + n, *shift = sum + 14 * nc, *cell = shift + 4 * nc, *tc = cell + nc;
    for (int c = 0; c < 3; c++) {
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) v[(size_t)y * w + x] = img[3 * ((size_t)(a + y) * fw + b + x) + c] * wb[c];
        soften(v, band[c], t, h, w, 0.6f), soften(v, wide, t, h, w, 3);
        for (size_t o = 0; o < n; o++) band[c][o] -= wide[o], even[o] = (c ? even[o] : 0) + v[o] / 3;
    }
    for (size_t o = 0; o < n; o++) v[o] = even[o] > 0 ? even[o] : 0;
    soften(v, even, t, h, w, 4);
    for (size_t o = 0; o < n; o++) even[o] = 1 / ((even[o] + 0.002f) * (even[o] + 0.002f));
    const float *g = band[1];
    for (int cy = 0; cy < ny; cy++)
        for (int cx = 0; cx < nx; cx++) {
            float s[14] = {0};
            int count = 0;
            for (int y = cy * CELL; y < (cy + 1) * CELL && y < h; y++)
                for (int x = cx * CELL; x < (cx + 1) * CELL && x < w; x++, count++) {
                    const size_t o = (size_t)y * w + x;
                    float gy = 0, gx = 0;
                    if (y > 1 && y + 2 < h) gy = (8 * (g[o - w] - g[o + w]) - (g[o - 2 * w] - g[o + 2 * w])) / 12;
                    if (x > 1 && x + 2 < w) gx = (8 * (g[o - 1] - g[o + 1]) - (g[o - 2] - g[o + 2])) / 12;
                    const float k = even[o], f = g[o], p = band[0][o], q = band[2][o];
                    s[0] += k * f * f, s[1] += k * f * gy, s[2] += k * f * gx, s[3] += k * gy * gy, s[4] += k * gy * gx, s[5] += k * gx * gx;
                    s[6] += k * f * p, s[7] += k * gy * p, s[8] += k * gx * p, s[9] += k * p * p;
                    s[10] += k * f * q, s[11] += k * gy * q, s[12] += k * gx * q, s[13] += k * q * q;
                }
            for (int i = 0; i < 14; i++) sum[i * nc + (size_t)cy * nx + cx] = s[i] / count;
        }
    for (int i = 0; i < 14; i++) {
        memcpy(cell, sum + i * nc, nc * sizeof(float));
        soften(cell, sum + i * nc, tc, ny, nx, 2); /* 8 pixels */
    }
    const double least = 0.25 * FAINTEST * FAINTEST;
    float any = 0;
    for (size_t o = 0; o < nc; o++) {
        const double ff = sum[o] + least, fy = sum[nc + o], fx = sum[2 * nc + o], yy = sum[3 * nc + o] + least, yx = sum[4 * nc + o], xx = sum[5 * nc + o] + least;
        const double c0 = yy * xx - yx * yx, c1 = fx * yx - fy * xx, c2 = fy * yx - fx * yy, det = ff * c0 + fy * c1 + fx * c2;
        for (int c = 0; c < 2; c++) {
            const float *s = sum + (6 + 4 * c) * nc + o;
            const double p = s[0], q = s[nc], r = s[2 * nc], all = s[3 * nc];
            const double share = (c0 * p + c1 * q + c2 * r) / det;
            const double down = (c1 * p + (ff * xx - fx * fx) * q + (fy * fx - ff * yx) * r) / det;
            const double right = (c2 * p + (fy * fx - ff * yx) * q + (ff * yy - fy * fy) * r) / det;
            float *dy = shift + 2 * c * nc + o, *dx = dy + nc;
            *dy = *dx = 0;
            if (!(share > 0.05)) continue;
            const double before = all - p * p / ff, after = all - share * p - down * q - right * r;
            const float far = (float)(sqrt(down * down + right * right) / share);
            const float sure = ramp((float)(1 - after / (before + 0.09 * FAINTEST * FAINTEST)), 0.2f, 0.5f) * (far > FURTHEST ? FURTHEST / far : 1);
            *dy = (float)(down / share) * sure, *dx = (float)(right / share) * sure;
            any += sure;
        }
    }
    for (int y = y0; y < y1; y++) memcpy(out + 3 * ((size_t)y * fw + x0), img + 3 * ((size_t)y * fw + x0), 3 * (x1 - x0) * sizeof(float));
    for (int y = y0 - a; any > 0 && y < y1 - a; y++)
        for (int x = x0 - b; x < x1 - b; x++)
            for (int c = 0; c < 3; c += 2) {
                const float dy = from_cells(shift + c * nc, ny, nx, y, x), dx = from_cells(shift + (c + 1) * nc, ny, nx, y, x);
                if (dy * dy + dx * dx <= 1e-6f) continue;
                const int iy = (int)floorf(dy), ix = (int)floorf(dx);
                float ky[4], kx[4], got = 0, lo = 1e9f, hi = -1e9f;
                cubic(dy - iy, ky), cubic(dx - ix, kx);
#define AT(j, i) img[3 * ((size_t)(a + y + (j) < 0 ? 0 : a + y + (j) >= fh ? fh - 1 : a + y + (j)) * fw + (b + x + (i) < 0 ? 0 : b + x + (i) >= fw ? fw - 1 : b + x + (i))) + c]
                for (int j = 0; j < 4; j++)
                    for (int i = 0; i < 4; i++) got += ky[j] * kx[i] * AT(iy + j - 1, ix + i - 1);
                for (int j = -2; j <= 2; j++) /* no overshoot */
                    for (int i = -2; i <= 2; i++) {
                        const float z = AT(j, i);
                        lo = z < lo ? z : lo, hi = z > hi ? z : hi;
                    }
#undef AT
                out[3 * ((size_t)(a + y) * fw + b + x) + c] = got < lo ? lo : got > hi ? hi : got;
            }
    free(m);
    return 0;
}
