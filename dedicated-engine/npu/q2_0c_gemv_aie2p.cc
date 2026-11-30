#include <stdint.h>

#include <aie_api/aie.hpp>

#ifndef DIM_K
#define DIM_K 2048
#endif
#ifndef R_TILE
#define R_TILE 16
#endif

static_assert(DIM_K % 256 == 0, "DIM_K must be divisible by 256");
static_assert(R_TILE % 16 == 0, "R_TILE must be divisible by 16");

extern "C" {

/// Vectorized AIE2p Q2_0C GEMV micro-kernel for `R_TILE` output rows of length `DIM_K`.
/// `w_chunk` holds `R_TILE` FP32 row scales followed by `R_TILE * (DIM_K / 4)` de-interleaved bytes.
/// `x_buf` holds `DIM_K` quantized `int8_t` activations, `DIM_K / 256` FP32 group scales, and `neg3`.
void q2_0c_gemv_tile(const uint8_t *__restrict w_chunk,
                     const uint8_t *__restrict x_buf,
                     float *__restrict out) {
  constexpr int K = DIM_K;
  constexpr int N_TILES = K / 256;
  constexpr int ROW_BYTES = K / 4;

  const float *__restrict row_scales =
      reinterpret_cast<const float *>(w_chunk);
  const uint8_t *__restrict qs_base = w_chunk + R_TILE * 4;

  const int8_t *__restrict xq = reinterpret_cast<const int8_t *>(x_buf);
  const float *__restrict gscales =
      reinterpret_cast<const float *>(x_buf + K);
  const float neg3 = gscales[N_TILES];

  const aie::vector<uint16_t, 32> m03 = aie::broadcast<uint16_t, 32>(0x0303u);

  for (int rb = 0; rb < R_TILE; rb += 16) {
    aie::accum<accfloat, 16> pos2_acc = aie::zeros<accfloat, 16>();

    for (int t = 0; t < N_TILES; ++t) {
      const int8_t *__restrict xt = xq + t * 256;
      const aie::vector<int8_t, 64> x0 = aie::load_v<64>(xt);
      const aie::vector<int8_t, 64> x1 = aie::load_v<64>(xt + 64);
      const aie::vector<int8_t, 64> x2 = aie::load_v<64>(xt + 128);
      const aie::vector<int8_t, 64> x3 = aie::load_v<64>(xt + 192);

      alignas(64) int32_t tile_dots[16];
      const uint8_t *__restrict col_qs = qs_base + rb * ROW_BYTES + t * 64;

      for (int r = 0; r < 16; ++r) {
        const aie::vector<uint8_t, 64> raw =
            aie::load_v<64>(col_qs + r * ROW_BYTES);
        const aie::vector<uint16_t, 32> raw16 = raw.cast_to<uint16_t>();
        const aie::vector<int8_t, 64> q0 =
            aie::bit_and(raw16, m03).cast_to<int8_t>();
        const aie::vector<int8_t, 64> q1 =
            aie::bit_and(aie::downshift(raw16, 2), m03).cast_to<int8_t>();
        const aie::vector<int8_t, 64> q2 =
            aie::bit_and(aie::downshift(raw16, 4), m03).cast_to<int8_t>();
        const aie::vector<int8_t, 64> q3 =
            aie::bit_and(aie::downshift(raw16, 6), m03).cast_to<int8_t>();

        aie::accum<acc32, 64> acc = aie::mul(q0, x0);
        acc = aie::mac(acc, q1, x1);
        acc = aie::mac(acc, q2, x2);
        acc = aie::mac(acc, q3, x3);

        tile_dots[r] = aie::reduce_add(acc.to_vector<int32_t>());
      }

      const aie::vector<int32_t, 16> vdots = aie::load_v<16>(tile_dots);
      const aie::vector<float, 16> fdots = aie::to_float(vdots);
      pos2_acc = aie::mac(pos2_acc, fdots, aie::broadcast<float, 16>(gscales[t]));
    }

    const aie::vector<float, 16> r_scales = aie::load_v<16>(row_scales + rb);
    aie::accum<accfloat, 16> neg_acc;
    neg_acc.from_vector(aie::broadcast<float, 16>(neg3));
    const aie::vector<float, 16> total_sum =
        aie::mac(neg_acc, pos2_acc.to_vector<float>(),
                 aie::broadcast<float, 16>(2.0f))
            .to_vector<float>();
    const aie::vector<float, 16> y_out =
        aie::mul(r_scales, total_sum).to_vector<float>();
    aie::store_v(out + rb, y_out);
  }
}

} // extern "C"
