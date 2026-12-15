// Z-buffered flat-shaded triangle rasterizer with shadow mapping, for Whyzzle's low-poly renderer.
#include <stdint.h>
#include <math.h>

static inline float edge(float ax, float ay, float bx, float by, float px, float py) {
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

// Depth map seen from the light (orthographic). tris: n*9 (x, y in map pixels, z = depth along light). Smaller z = nearer.
void shadow_depth(float *smap, int S, const float *tris, int n) {
    for (int t = 0; t < n; t++) {
        const float *v = tris + t * 9;
        float x0 = v[0], y0 = v[1], z0 = v[2], x1 = v[3], y1 = v[4], z1 = v[5], x2 = v[6], y2 = v[7], z2 = v[8];
        float area = edge(x0, y0, x1, y1, x2, y2);
        if (fabsf(area) < 1e-6f) continue;
        if (area < 0) { float a = x1, b = y1, c = z1; x1 = x2; y1 = y2; z1 = z2; x2 = a; y2 = b; z2 = c; area = -area; }
        int minx = (int)floorf(fminf(x0, fminf(x1, x2))), maxx = (int)ceilf(fmaxf(x0, fmaxf(x1, x2)));
        int miny = (int)floorf(fminf(y0, fminf(y1, y2))), maxy = (int)ceilf(fmaxf(y0, fmaxf(y1, y2)));
        if (minx < 0) minx = 0; if (miny < 0) miny = 0; if (maxx > S - 1) maxx = S - 1; if (maxy > S - 1) maxy = S - 1;
        float inv = 1.f / area;
        for (int y = miny; y <= maxy; y++) for (int x = minx; x <= maxx; x++) {
            float px = x + .5f, py = y + .5f;
            float w0 = edge(x1, y1, x2, y2, px, py), w1 = edge(x2, y2, x0, y0, px, py), w2 = edge(x0, y0, x1, y1, px, py);
            if (w0 < 0 || w1 < 0 || w2 < 0) continue;
            float z = (w0 * z0 + w1 * z1 + w2 * z2) * inv;
            if (z < smap[y * S + x]) smap[y * S + x] = z;
        }
    }
}

// Main pass. tris: n*9 screen (x, y, camera depth). lpos: n*9 light-space (map x, map y, depth) per vertex.
// lit/shd: n*3 colors when lit / in shadow. smap may be 0 (no shadows). img: W*H*4 rgba, izb: W*H (1/z, 0 = empty).
void raster(uint8_t *img, float *izb, int W, int H, const float *tris, const float *lpos,
            const uint8_t *lit, const uint8_t *shd, int n, const float *smap, int S, float bias) {
    for (int t = 0; t < n; t++) {
        const float *v = tris + t * 9; const float *l = lpos + t * 9;
        float x0 = v[0], y0 = v[1], x1 = v[3], y1 = v[4], x2 = v[6], y2 = v[7];
        float iz0 = 1.f / v[2], iz1 = 1.f / v[5], iz2 = 1.f / v[8];
        const float *L0 = l, *L1 = l + 3, *L2 = l + 6;
        float area = edge(x0, y0, x1, y1, x2, y2);
        if (fabsf(area) < 1e-6f) continue;
        if (area < 0) {
            float a = x1, b = y1, c = iz1; x1 = x2; y1 = y2; iz1 = iz2; x2 = a; y2 = b; iz2 = c;
            const float *T = L1; L1 = L2; L2 = T; area = -area;
        }
        int minx = (int)floorf(fminf(x0, fminf(x1, x2))), maxx = (int)ceilf(fmaxf(x0, fmaxf(x1, x2)));
        int miny = (int)floorf(fminf(y0, fminf(y1, y2))), maxy = (int)ceilf(fmaxf(y0, fmaxf(y1, y2)));
        if (minx < 0) minx = 0; if (miny < 0) miny = 0; if (maxx > W - 1) maxx = W - 1; if (maxy > H - 1) maxy = H - 1;
        if (minx > maxx || miny > maxy) continue;
        const uint8_t *cl = lit + t * 3, *cs = shd + t * 3;
        int same = cl[0] == cs[0] && cl[1] == cs[1] && cl[2] == cs[2];
        float inv = 1.f / area;
        for (int y = miny; y <= maxy; y++) {
            float py = y + .5f;
            for (int x = minx; x <= maxx; x++) {
                float px = x + .5f;
                float w0 = edge(x1, y1, x2, y2, px, py), w1 = edge(x2, y2, x0, y0, px, py), w2 = edge(x0, y0, x1, y1, px, py);
                if (w0 < 0 || w1 < 0 || w2 < 0) continue;
                float a0 = w0 * iz0, a1 = w1 * iz1, a2 = w2 * iz2, s = a0 + a1 + a2;
                float iz = s * inv;
                int i = y * W + x;
                if (iz <= izb[i]) continue;
                izb[i] = iz;
                float k = 1.f;
                if (smap && !same) {
                    float lx = (a0 * L0[0] + a1 * L1[0] + a2 * L2[0]) / s;
                    float ly = (a0 * L0[1] + a1 * L1[1] + a2 * L2[1]) / s;
                    float lz = (a0 * L0[2] + a1 * L1[2] + a2 * L2[2]) / s;
                    int cx = (int)lx, cy = (int)ly, hit = 0, tot = 0;
                    for (int dy = -2; dy <= 2; dy++) for (int dx = -2; dx <= 2; dx++) {
                        int sx = cx + dx * 2, sy = cy + dy * 2;
                        if (sx < 0 || sy < 0 || sx >= S || sy >= S) continue;
                        tot++; if (smap[sy * S + sx] + bias < lz) hit++;
                    }
                    k = tot ? 1.f - (float)hit / tot : 1.f;
                }
                uint8_t *p = img + i * 4;
                p[0] = (uint8_t)(cs[0] + (cl[0] - cs[0]) * k);
                p[1] = (uint8_t)(cs[1] + (cl[1] - cs[1]) * k);
                p[2] = (uint8_t)(cs[2] + (cl[2] - cs[2]) * k);
                p[3] = 255;
            }
        }
    }
}
