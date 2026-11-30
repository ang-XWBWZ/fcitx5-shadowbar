#include <stdint.h>

#include <aie_api/aie.hpp>

#ifndef M_CORE
#define M_CORE 64
#endif
#ifndef B_TOKENS
#define B_TOKENS 64
#endif

static_assert(M_CORE % 8 == 0, "M_CORE must be multiple of 8");
static_assert(B_TOKENS % 8 == 0, "B_TOKENS must be multiple of 8");

// Tiled layout per 256-column quantization group:
// - w_slice:
//     float row_scales[M_CORE]                 (M_CORE * 4 bytes)
//     uint8 packed_qs[(M_CORE/8) * 8 * 64]     (each 64B = four 8x8 A tiles for k32=0..7)
// - x_slice:
//     float gscales[B_TOKENS]                  (B_TOKENS * 4 bytes)
//     float neg3[B_TOKENS]                     (B_TOKENS * 4 bytes)
//     int8  x_tiles[32 * (B_TOKENS/8) * 64]    (k8=0..31, b8=0..B8-1, 8x8 B tile row-major)
// - y_acc:
//     float y_tiles[(M_CORE/8) * (B_TOKENS/8) * 64]

extern "C" {

void q2_0c_gemm_zero(float *__restrict y_acc) {
  constexpr int N = M_CORE * B_TOKENS;
  const aie::vector<float, 16> z = aie::zeros<float, 16>();
  for (int i = 0; i < N; i += 16) {
    aie::store_v(y_acc + i, z);
  }
}

void q2_0c_gemm_kgrp(const uint8_t *__restrict w_slice,
                     const uint8_t *__restrict x_slice,
                     float *__restrict y_acc,
                     int32_t is_last_kgrp) {
  using MMUL = aie::mmul<8, 8, 8, int8_t, int8_t>;
  constexpr int M8 = M_CORE / 8;
  constexpr int B8 = B_TOKENS / 8;

  const float *__restrict row_scales = reinterpret_cast<const float *>(w_slice);
  const uint8_t *__restrict w_qs = w_slice + M_CORE * 4;
  const float *__restrict gscales = reinterpret_cast<const float *>(x_slice);
  const float *__restrict neg3 = gscales + B_TOKENS;
  const int8_t *__restrict x_tiles = reinterpret_cast<const int8_t *>(x_slice + B_TOKENS * 8);
  const aie::vector<uint16_t, 32> m03 = aie::broadcast<uint16_t, 32>(0x0303u);

  for (int m8 = 0; m8 < M8; ++m8) {
    for (int b8 = 0; b8 < B8; ++b8) {
      MMUL C00;
      for (int k32 = 0; k32 < 8; ++k32) {
        const aie::vector<uint16_t, 32> r0 =
            aie::load_v<64>(w_qs + (m8 * 8 + k32) * 64).cast_to<uint16_t>();
        const aie::vector<int8_t, 64> a0 =
            aie::bit_and(r0, m03).cast_to<int8_t>();
        const aie::vector<int8_t, 64> a1 =
            aie::bit_and(aie::downshift(r0, 2), m03).cast_to<int8_t>();
        const aie::vector<int8_t, 64> a2 =
            aie::bit_and(aie::downshift(r0, 4), m03).cast_to<int8_t>();
        const aie::vector<int8_t, 64> a3 =
            aie::bit_and(aie::downshift(r0, 6), m03).cast_to<int8_t>();

        const int8_t *__restrict bp = x_tiles + ((k32 * 4) * B8 + b8) * 64;
        const aie::vector<int8_t, 64> b0 = aie::load_v<64>(bp);
        const aie::vector<int8_t, 64> b1 = aie::load_v<64>(bp + B8 * 64);
        const aie::vector<int8_t, 64> b2 = aie::load_v<64>(bp + 2 * B8 * 64);
        const aie::vector<int8_t, 64> b3 = aie::load_v<64>(bp + 3 * B8 * 64);

        if (k32 == 0) {
          C00.mul(a0, b0);
        } else {
          C00.mac(a0, b0);
        }
        C00.mac(a1, b1);
        C00.mac(a2, b2);
        C00.mac(a3, b3);
      }

      const aie::vector<float, 16> g16 = aie::concat(
          aie::load_v<8>(gscales + b8 * 8), aie::load_v<8>(gscales + b8 * 8));
      const aie::vector<float, 16> two_gs =
          aie::mul(g16, aie::broadcast<float, 16>(2.0f)).to_vector<float>();
      const aie::vector<float, 16> n16 = aie::concat(
          aie::load_v<8>(neg3 + b8 * 8), aie::load_v<8>(neg3 + b8 * 8));

      float *__restrict yp = y_acc + (m8 * B8 + b8) * 64;
      const aie::vector<float, 64> vf = aie::to_float(C00.to_vector<int32_t>());
      for (int q = 0; q < 4; ++q) {
        aie::accum<accfloat, 16> acc;
        acc.from_vector(aie::load_v<16>(yp + q * 16));
        acc = aie::mac(acc, vf.extract<16>(q), two_gs);
        aie::vector<float, 16> res = acc.to_vector<float>();
        if (is_last_kgrp != 0) {
          res = aie::add(res, n16);
          const aie::vector<float, 16> rs16 = aie::concat(
              aie::broadcast<float, 8>(row_scales[m8 * 8 + q * 2]),
              aie::broadcast<float, 8>(row_scales[m8 * 8 + q * 2 + 1]));
          res = aie::mul(res, rs16).to_vector<float>();
        }
        aie::store_v(yp + q * 16, res);
      }
    }
  }
}

} // extern "C"
