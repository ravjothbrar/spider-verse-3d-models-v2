#include <cmath>
#include <cstdint>
#include <algorithm>

extern "C" void rasterize_uv(
    const float* pos,       // [V, 3]
    const float* nrm,       // [V, 3]
    const float* uv,        // [V, 2] glTF UV (v=0 top, v=1 bottom)
    const int32_t* faces,   // [F, 3]
    int32_t num_faces,
    int32_t width,
    int32_t height,
    float* out_pos,         // [H, W, 3]
    float* out_nrm,         // [H, W, 3]
    uint8_t* out_valid      // [H, W]
) {
    const int64_t npix = static_cast<int64_t>(width) * static_cast<int64_t>(height);
    float* best_margin = new float[npix];
    for (int64_t i = 0; i < npix; ++i) {
        best_margin[i] = -1.0f;
        out_valid[i] = 0;
        out_pos[i * 3 + 0] = 0.0f;
        out_pos[i * 3 + 1] = 0.0f;
        out_pos[i * 3 + 2] = 0.0f;
        out_nrm[i * 3 + 0] = 0.0f;
        out_nrm[i * 3 + 1] = 0.0f;
        out_nrm[i * 3 + 2] = 1.0f;
    }

    const float fw = static_cast<float>(width);
    const float fh = static_cast<float>(height);
    const float eps = -1.0e-3f;

    for (int32_t f = 0; f < num_faces; ++f) {
        const int32_t i0 = faces[f * 3 + 0];
        const int32_t i1 = faces[f * 3 + 1];
        const int32_t i2 = faces[f * 3 + 2];

        const float x0 = uv[i0 * 2 + 0] * fw - 0.5f;
        const float y0 = uv[i0 * 2 + 1] * fh - 0.5f;
        const float x1 = uv[i1 * 2 + 0] * fw - 0.5f;
        const float y1 = uv[i1 * 2 + 1] * fh - 0.5f;
        const float x2 = uv[i2 * 2 + 0] * fw - 0.5f;
        const float y2 = uv[i2 * 2 + 1] * fh - 0.5f;

        const float area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
        if (std::fabs(area) < 1.0e-8f) {
            continue;
        }
        const float inv_area = 1.0f / area;

        int32_t min_x = std::max<int32_t>(0, static_cast<int32_t>(std::floor(std::min({x0, x1, x2}) - 0.5f)));
        int32_t max_x = std::min<int32_t>(width - 1, static_cast<int32_t>(std::ceil(std::max({x0, x1, x2}) + 0.5f)));
        int32_t min_y = std::max<int32_t>(0, static_cast<int32_t>(std::floor(std::min({y0, y1, y2}) - 0.5f)));
        int32_t max_y = std::min<int32_t>(height - 1, static_cast<int32_t>(std::ceil(std::max({y0, y1, y2}) + 0.5f)));

        const float p0x = pos[i0 * 3 + 0], p0y = pos[i0 * 3 + 1], p0z = pos[i0 * 3 + 2];
        const float p1x = pos[i1 * 3 + 0], p1y = pos[i1 * 3 + 1], p1z = pos[i1 * 3 + 2];
        const float p2x = pos[i2 * 3 + 0], p2y = pos[i2 * 3 + 1], p2z = pos[i2 * 3 + 2];

        const float n0x = nrm[i0 * 3 + 0], n0y = nrm[i0 * 3 + 1], n0z = nrm[i0 * 3 + 2];
        const float n1x = nrm[i1 * 3 + 0], n1y = nrm[i1 * 3 + 1], n1z = nrm[i1 * 3 + 2];
        const float n2x = nrm[i2 * 3 + 0], n2y = nrm[i2 * 3 + 1], n2z = nrm[i2 * 3 + 2];

        for (int32_t r = min_y; r <= max_y; ++r) {
            const float py = static_cast<float>(r);
            const int64_t row_off = static_cast<int64_t>(r) * width;
            for (int32_t c = min_x; c <= max_x; ++c) {
                const float px = static_cast<float>(c);
                const float w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv_area;
                const float w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv_area;
                const float w2 = 1.0f - w0 - w1;
                if (w0 < eps || w1 < eps || w2 < eps) {
                    continue;
                }
                const float margin = std::min({w0, w1, w2});
                const int64_t idx = row_off + c;
                if (margin <= best_margin[idx]) {
                    continue;
                }
                best_margin[idx] = margin;
                out_valid[idx] = 1;

                float cw0 = std::max(0.0f, w0);
                float cw1 = std::max(0.0f, w1);
                float cw2 = std::max(0.0f, w2);
                const float wsum = cw0 + cw1 + cw2;
                const float iw = (wsum > 1.0e-8f) ? (1.0f / wsum) : 1.0f;
                cw0 *= iw;
                cw1 *= iw;
                cw2 *= iw;

                out_pos[idx * 3 + 0] = cw0 * p0x + cw1 * p1x + cw2 * p2x;
                out_pos[idx * 3 + 1] = cw0 * p0y + cw1 * p1y + cw2 * p2y;
                out_pos[idx * 3 + 2] = cw0 * p0z + cw1 * p1z + cw2 * p2z;

                float nx = cw0 * n0x + cw1 * n1x + cw2 * n2x;
                float ny = cw0 * n0y + cw1 * n1y + cw2 * n2y;
                float nz = cw0 * n0z + cw1 * n1z + cw2 * n2z;
                const float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (nlen > 1.0e-8f) {
                    const float inlen = 1.0f / nlen;
                    nx *= inlen;
                    ny *= inlen;
                    nz *= inlen;
                } else {
                    nx = 0.0f;
                    ny = 0.0f;
                    nz = 1.0f;
                }
                out_nrm[idx * 3 + 0] = nx;
                out_nrm[idx * 3 + 1] = ny;
                out_nrm[idx * 3 + 2] = nz;
            }
        }
    }

    delete[] best_margin;
}
