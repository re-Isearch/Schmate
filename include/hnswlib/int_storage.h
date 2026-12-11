#pragma once
#include <vector>
#include <cstdint>
#include <fstream>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <type_traits>


#if defined(__AVX2__) || defined(__AVX512BF16__) || defined(__AVX512FP16__)
  #include <immintrin.h>
#endif

#if defined(__AVX2__)
  #define USE_SIMD 1
#endif

#if defined(__AVX512FP16__)
  #define HAS_AVX512FP16 1
  #define USE_SIMD 1
#elif defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC__) || defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC__)
  #define HAS_NEON_FP16 1
#endif

#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
# define HAS_NEON 1
# define USE_SIMD 1
# include <arm_neon.h>
#endif

namespace hnswlib {

// ------------------------------------------------------------------
// Supported formats
// ------------------------------------------------------------------
enum class StorageType : uint32_t {
    BIN1,     // 1-bit
    INT2,     // 2-bit
    INT3,     // 3-bit
    INT4,     // 4-bit
    FP4,      // 4-bit float 
    INT5,     // 5-bit
    INT6,     // 6-bit
    INT8,     // 8-bit
    INT16,    // 16-bit
    INT32,    // 32-bit (NOT SUPPORTED)
    INT64,    // 64-bit (NOT SUPPORTED)
    FP16,     // 16-bit float
    BF16,     // 16-bit float (but 8-bit exponent, 7-bit mantissa, 1-bit sign)
    FLOAT32,  // 32-bit float
    FLOAT64,  // 64-bit float (NOT SUPPORTED)
    FP8_E4M3  // OCP E4M3FN: 1 sign, 4 exponent, 3 mantissa bits
};



// ------------------------------------------------------------------
// IntStorage class
// ------------------------------------------------------------------
class IntStorage {
public:
    // INT8 PASS stores normalized float embeddings as signed fixed-point bytes.
    // Model-weight quantization (for example GGUF Q8_0) is independent of this.
    static constexpr float INT8_SCALE = 127.0f;


    // Signed fixed-point PASS codecs for unit-normalized embeddings.
    // The sqrt(dim) factor keeps low-bit codes useful at 384, 768 and 1024D.
    // Use symmetric ranges [-max, max] (the extra negative code is reserved).
    // INT4 and INT8 retain their established scales and byte layouts.
    static double signed_scale(int bits, size_t dim) {
        const double root_dim = std::sqrt(static_cast<double>(dim));
        switch (bits) {
            case 2: return 0.75 * root_dim;
            case 3: return 1.5 * root_dim;
            case 4: return 64.0;
            case 5: return 5.0 * root_dim;
            case 6: return 8.0 * root_dim;
            case 8: return INT8_SCALE;
            default: throw std::invalid_argument("No signed PASS scale for this bit width");
        }
    }

    StorageType type;
    size_t dim;
    std::vector<uint8_t> data;

    IntStorage(StorageType t = StorageType::FLOAT32, size_t d = 0)
        : type(t), dim(d) { resize_bytes(); }

    // ---------------------------------------------------------------
    // Memory / info helpers
    // ---------------------------------------------------------------
    void resize(size_t new_dim) { dim = new_dim; resize_bytes(); }

    void resize_bytes() {
        data.resize( bytes_per_vector() );
    }

    size_t bits_per_element() const noexcept {
       return bits_per_element(type);
    }

    static size_t bits_per_element(StorageType typ) {
        switch (typ) {
            case StorageType::BIN1: return 1;
            case StorageType::INT2: return 2;
            case StorageType::INT3: return 3;
            case StorageType::INT4: return 4;
	    case StorageType::FP4:  return 4;
            case StorageType::INT5: return 5;
            case StorageType::INT6: return 6;
            case StorageType::INT8: return 8;
            case StorageType::FP8_E4M3: return 8;
            case StorageType::INT16:return 16;
            case StorageType::FP16: return 16;
            case StorageType::BF16: return 16;
            case StorageType::INT32: return 32;
            case StorageType::FLOAT32: return 32;
            case StorageType::INT64: return 64;
            case StorageType::FLOAT64: return 64;
        }
        return 0;
    }

    size_t bytes_per_vector() const noexcept {
        return (dim * bits_per_element() + 7) / 8;
    }

    // Supported byte-aligned floating PASS formats. Their bit widths alone
    // cannot select an integer decoder (FP16 and INT16 have different values).
    static bool is_floating_storage(StorageType type) noexcept {
        return type == StorageType::FP8_E4M3 || type == StorageType::FP16 ||
               type == StorageType::BF16 || type == StorageType::FLOAT32;
    }

    static double floating_inner_product(StorageType type, const uint8_t* a,
                                         const uint8_t* b, size_t dim) {
        return accumulate_floating<false>(type, a, b, dim);
    }

    static double floating_squared_l2(StorageType type, const uint8_t* a,
                                      const uint8_t* b, size_t dim) {
        return accumulate_floating<true>(type, a, b, dim);
    }

    // Decode raw FP8 PASS bytes for callers that need the original signs,
    // including the sign of zero (an accumulated dot product cannot preserve it).
    static void unpack_fp8_e4m3(const uint8_t* in, float* dst, size_t dim) {
        for (size_t i = 0; i < dim; ++i)
            dst[i] = fp8_e4m3_to_float(in[i]);
    }

    // ---------------------------------------------------------------
    // Main API: pack/unpack
    // ---------------------------------------------------------------
//    void pack(const float *src) {
//       quantize(type, src, data, dim);
//    }

//    void unpack(float *dst) const {
//      unpack(type, src, data. dim);
//    };

    // convenience overloads
//    void pack(const std::vector<float> &v) { pack(v.data()); }
//    void unpack(std::vector<float> &v) const { v.resize(dim); unpack(v.data()); }

//---------------------------------------------------------------------
// External quantize interface (passthrough pack)
//---------------------------------------------------------------------
// Quantize (stateless passthrough bit-packing)
// Same behavior as the per-instance version, but you don’t need an object.

template<typename T>
static void quantize(StorageType type, const T* emb, uint8_t* out, size_t dim) {
    switch (type) {
        case StorageType::BIN1:
            pack_bin1_to(emb, out, dim);
            break;
        case StorageType::INT2:
            pack_int2_to(emb, out, dim);
            break;
        case StorageType::INT3:
            pack_int3_to(emb, out, dim);
            break;
        case StorageType::INT4:
            // Both SIMD paths must match the scalar signed-nibble ABI.
            // Non-float inputs use the scalar implementation.
            if constexpr (std::is_same_v<T, float>) {
#if defined(HAS_NEON)
                pack_int4_neon(emb, out, dim);
#elif defined(__AVX2__)
                pack_int4_avx2(emb, out, dim);
#else
                pack_int4_to(emb, out, dim);
#endif
            } else {
                pack_int4_to(emb, out, dim);
            }
            break;
	case StorageType::FP4:
	    pack_fp4_to(emb, out, dim);
	    break;
        case StorageType::INT5:
            pack_int5_to(emb, out, dim);
            break;
        case StorageType::INT6:
            pack_int6_to(emb, out, dim);
            break;
        case StorageType::INT8:
            pack_int8_to(emb, out, dim);
            break;
        case StorageType::FP8_E4M3:
            pack_fp8_e4m3_to(emb, out, dim);
            break;
        case StorageType::INT16:
            pack_int16_to(emb, out, dim);
            break;
        case StorageType::FP16:
            // Store the half bit-pattern, never a numerical conversion from
            // float16_t to uint16_t (which corrupts NEON FP16 encodings).
            pack_fp16_to(emb, out, dim);
            break;

       case StorageType::BF16:
#if defined(__AVX512BF16__)
	pack_bf16_avx512bf16(emb, out, dim);
#else
	pack_bf16_to(emb, out, dim);
#endif
	break;

        case StorageType::FLOAT32:
#if 1
          if constexpr (std::is_same_v<T, float>) {
             std::memcpy(out, emb, dim * sizeof(float));
          } else {
             float* out_f32 = reinterpret_cast<float*>(out);
             for (size_t i = 0; i < dim; ++i) out_f32[i] = static_cast<float>(emb[i]);
         }
#else
            std::memcpy(out, emb, dim * sizeof(float));
#endif
            break;


        case StorageType::INT32:
        case StorageType::INT64:
        case StorageType::FLOAT64:
            std::cerr << "Unsupported Storage Type: " << bits_per_element(type) <<  "-bit\n";
            break;

    }
}


    // Restore floating-point approximations of signed PASS components.
    // Unlike the signed dot-product decoder, this also removes the fixed-point
    // scale. Other storage formats use their own decoding paths.
    static void unpack(StorageType type, const uint8_t* in, float* dst, size_t dim) {
        switch (type) {
            case StorageType::INT2: unpack_signed_from<2>(in, dst, dim); break;
            case StorageType::INT3: unpack_signed_from<3>(in, dst, dim); break;
            case StorageType::INT4: unpack_signed_from<4>(in, dst, dim); break;
            case StorageType::INT5: unpack_signed_from<5>(in, dst, dim); break;
            case StorageType::INT6: unpack_signed_from<6>(in, dst, dim); break;
            case StorageType::INT8:
                for (size_t i = 0; i < dim; ++i)
                    dst[i] = float(static_cast<int8_t>(in[i])) / INT8_SCALE;
                break;
            case StorageType::FLOAT32:
                std::memcpy(dst, in, dim * sizeof(float));
                break;
            default:
                throw std::invalid_argument("Unsupported PASS unpack storage format");
        }
    }

// =====================================================================
// Static helpers for one-shot packing/unpacking without object instance
// =====================================================================


#if 0
    // Generic pack (float→bytes)
    inline static void pack(StorageType type, const float* src, uint8_t* out, size_t dim) {
        IntStorage tmp(type, dim);
        tmp.pack(src);
        std::memcpy(out, tmp.data.data(), tmp.data.size());
    }

    // Generic unpack (bytes→float)
    inline static void unpack(StorageType type, const uint8_t* in, float* dst, size_t dim) {
        IntStorage tmp(type, dim);
        std::memcpy(tmp.data.data(), in, tmp.data.size());
        tmp.unpack(dst);
    }
#endif

    // Quantize (stateless passthrough bit-packing)
    template<typename T> void quantize(const T* emb, uint8_t* out) const {
      quantize(type, emb, out, dim);
    }

    // ---------------------------------------------------------------
    // Save / Load
    // ---------------------------------------------------------------
    void save(const std::string &filename) const {
        std::ofstream out(filename, std::ios::binary);
        if (!out) throw std::runtime_error("Cannot open file for writing");
        save(out);
    }

    void load(const std::string &filename) {
        std::ifstream in(filename, std::ios::binary);
        if (!in) throw std::runtime_error("Cannot open file for reading");
        load(in);
    }

    void save(std::ostream &os) const {
        const uint32_t magic = 0x4F545349; // "ISTO"
        const uint32_t version = 1;
        uint64_t dim64 = dim;
        uint32_t type32 = static_cast<uint32_t>(type);

        os.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        os.write(reinterpret_cast<const char*>(&version), sizeof(version));
        os.write(reinterpret_cast<const char*>(&type32), sizeof(type32));
        os.write(reinterpret_cast<const char*>(&dim64), sizeof(dim64));
        os.write(reinterpret_cast<const char*>(data.data()), data.size());
    }

    void load(std::istream &is) {
        uint32_t magic = 0, version = 0, type32 = 0;
        uint64_t dim64 = 0;

        is.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        if (magic != 0x4F545349)
            throw std::runtime_error("Bad magic in IntStorage file");
        is.read(reinterpret_cast<char*>(&version), sizeof(version));
        is.read(reinterpret_cast<char*>(&type32), sizeof(type32));
        is.read(reinterpret_cast<char*>(&dim64), sizeof(dim64));

        type = static_cast<StorageType>(type32);
        dim = static_cast<size_t>(dim64);
        resize_bytes();
        is.read(reinterpret_cast<char*>(data.data()), data.size());
    }

private:
    // ---------------------------------------------------------------
    // helpers
    // ---------------------------------------------------------------

    static inline uint16_t float_to_bf16(float f) {
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof(bits));
        return uint16_t(bits >> 16);
    }

    static inline float bf16_to_float(uint16_t b) {
        uint32_t bits = uint32_t(b) << 16;
        float out;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    }

    // OCP FP8 E4M3FN (GGML_TYPE_F8_E4M3). Unlike signed INT8 PASS,
    // the byte is a floating exponent/mantissa encoding. Match ggml's
    // saturating, round-to-nearest-even conversion (max finite = 448).
    static inline int fp8_round_nearest_even(float x) noexcept {
        const int base = static_cast<int>(std::floor(x));
        const float fraction = x - base;
        return fraction > 0.5f || (fraction == 0.5f && (base & 1)) ? base + 1 : base;
    }

    static inline uint8_t float_to_fp8_e4m3(float value) noexcept {
        const uint8_t sign = std::signbit(value) ? 0x80 : 0;
        const float x = std::fabs(value);
        if (std::isnan(x)) return 0x7F;    // canonical E4M3 NaN
        if (x == 0.0f) return sign;         // preserve signed zero
        if (std::isinf(x) || x >= 448.0f) return sign | 0x7E;
        if (x < 0.015625f) {               // subnormal step: 2^-9
            return sign | static_cast<uint8_t>(fp8_round_nearest_even(x * 512.0f));
        }

        int exp = 0;
        const float mantissa = std::frexp(x, &exp) * 2.0f;
        int encoded_exp = exp + 6;         // E4M3 exponent bias = 7
        int encoded_man = fp8_round_nearest_even((mantissa - 1.0f) * 8.0f);
        if (encoded_man == 8) {
            encoded_man = 0;
            ++encoded_exp;
        }
        // Exponent 15 / mantissa 7 is reserved for NaN.
        if (encoded_exp > 15 || (encoded_exp == 15 && encoded_man > 6))
            return sign | 0x7E;
        return sign | static_cast<uint8_t>(encoded_exp << 3) |
                      static_cast<uint8_t>(encoded_man);
    }

    static inline float fp8_e4m3_to_float(uint8_t code) noexcept {
        const uint8_t magnitude = code & 0x7F;
        if (magnitude == 0x7F) return std::numeric_limits<float>::quiet_NaN();
        const uint32_t exp = magnitude >> 3;
        const uint32_t man = magnitude & 7;
        if (exp == 0) {
            const float value = float(man) * (1.0f / 512.0f);
            return (code & 0x80) ? -value : value;
        }
        // All normal E4M3 values have an exact FP32 encoding.
        const uint32_t bits = ((exp + 120) << 23) | (man << 20) |
                              (uint32_t(code & 0x80) << 24);
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    static inline uint16_t float_to_half_bits(float f) {
        uint32_t x;
        std::memcpy(&x, &f, sizeof(x));
        uint16_t sign = (x >> 31) & 0x1;
        int32_t exp = ((x >> 23) & 0xFF) - 127 + 15;
        uint32_t mant = x & 0x7FFFFF;
        if (exp <= 0) return sign << 15;
        if (exp >= 31) return (sign << 15) | 0x7C00;
        return (sign << 15) | (exp << 10) | (mant >> 13);
    }

    static inline float half_bits_to_float(uint16_t h) {
        uint32_t sign = (h >> 15) & 0x1;
        uint32_t exp = (h >> 10) & 0x1F;
        uint32_t mant = h & 0x3FF;
        uint32_t f;
        if (exp == 0) {
            // Half subnormals are mantissa * 2^-24, not float subnormals.
            const float value = std::ldexp(float(mant), -24);
            return sign ? -value : value;
        }
        else if (exp == 31)
            f = 0x7F800000 | (mant << 13);
        else
            f = ((exp - 15 + 127) << 23) | (mant << 13);
        f |= sign << 31;
        float result;
        std::memcpy(&result, &f, sizeof(result));
        return result;
    }

    template<StorageType Format>
    static float read_floating(const uint8_t* data, size_t i) {
        // HNSW's packed records need not align the vector to float/uint16_t.
        if constexpr (Format == StorageType::FP8_E4M3) {
            return fp8_e4m3_to_float(data[i]);
        } else if constexpr (Format == StorageType::FLOAT32) {
            float value;
            std::memcpy(&value, data + i * sizeof(value), sizeof(value));
            return value;
        } else {
            uint16_t bits;
            std::memcpy(&bits, data + i * sizeof(bits), sizeof(bits));
            if constexpr (Format == StorageType::FP16) return half_bits_to_float(bits);
            else return bf16_to_float(bits);
        }
    }

    template<StorageType Format, bool SquaredL2>
    static double accumulate_floating_values(const uint8_t* a, const uint8_t* b, size_t dim) {
        double sum = 0;
        for (size_t i = 0; i < dim; ++i) {
            const double x = read_floating<Format>(a, i), y = read_floating<Format>(b, i);
            if constexpr (SquaredL2) sum += (x - y) * (x - y);
            else sum += x * y;
        }
        return sum;
    }

    template<bool SquaredL2>
    static double accumulate_floating(StorageType type, const uint8_t* a,
                                      const uint8_t* b, size_t dim) {
        switch (type) {
            case StorageType::FP8_E4M3:
                return accumulate_floating_values<StorageType::FP8_E4M3, SquaredL2>(a, b, dim);
            case StorageType::FP16:
                return accumulate_floating_values<StorageType::FP16, SquaredL2>(a, b, dim);
            case StorageType::BF16:
                return accumulate_floating_values<StorageType::BF16, SquaredL2>(a, b, dim);
            case StorageType::FLOAT32:
                return accumulate_floating_values<StorageType::FLOAT32, SquaredL2>(a, b, dim);
            default:
                throw std::invalid_argument("Unsupported floating PASS storage format");
        }
    }

// -------------------------------------------------------------
// Stateless packers that write into external buffer
// -------------------------------------------------------------
// Shared signed low-bit codec. Bits are packed low-first in a byte stream;
// negative values use two's complement, as expected by the IP and L2 kernels.
template<int Bits, typename T>
static void pack_signed_to(const T* src, uint8_t* out, size_t dim) {
    static_assert(Bits == 2 || Bits == 3 || Bits == 5 || Bits == 6);
    constexpr uint32_t mask = (1u << Bits) - 1;
    constexpr int max_code = (1 << (Bits - 1)) - 1;
    const double scale = signed_scale(Bits, dim);
    std::memset(out, 0, (dim * Bits + 7) / 8);
    for (size_t i = 0; i < dim; ++i) {
        const double scaled = std::clamp(static_cast<double>(src[i]) * scale,
                                         -double(max_code), double(max_code));
        const int q = static_cast<int>(std::round(scaled));
        const uint32_t code = static_cast<uint32_t>(q) & mask;
        const size_t bit = i * Bits, byte = bit >> 3;
        const unsigned offset = static_cast<unsigned>(bit & 7);
        out[byte] |= static_cast<uint8_t>(code << offset);
        if (offset + Bits > 8)
            out[byte + 1] |= static_cast<uint8_t>(code >> (8 - offset));
    }
}

template<int Bits>
static void unpack_signed_from(const uint8_t* in, float* dst, size_t dim) {
    static_assert(Bits == 2 || Bits == 3 || Bits == 4 || Bits == 5 || Bits == 6);
    constexpr uint32_t mask = (1u << Bits) - 1;
    constexpr uint32_t sign = 1u << (Bits - 1);
    const double scale = signed_scale(Bits, dim);
    for (size_t i = 0; i < dim; ++i) {
        const size_t bit = i * Bits, byte = bit >> 3;
        const unsigned offset = static_cast<unsigned>(bit & 7);
        uint32_t code = uint32_t(in[byte]) >> offset;
        if (offset + Bits > 8)
            code |= uint32_t(in[byte + 1]) << (8 - offset);
        code &= mask;
        const int signed_code = (code & sign) ?
            static_cast<int>(code) - (1 << Bits) : static_cast<int>(code);
        dst[i] = static_cast<float>(double(signed_code) / scale);
    }
}

template<typename T>
static void pack_bin1_to(const T* src, uint8_t* out, size_t dim) {
    std::fill(out, out + (dim + 7) / 8, 0);
    for (size_t i = 0; i < dim; ++i)
        if (src[i] > 0) out[i >> 3] |= uint8_t(1u << (i & 7));
}

inline void unpack_bin1_from(const uint8_t* in, float* dst, size_t dim) const {
    for (size_t i = 0; i < dim; ++i) {
        uint8_t byte = in[i >> 3];
        uint8_t bit  = (byte >> (i & 7)) & 1;
        dst[i] = float(bit);      // 0 or 1
    }
}

template<typename T>
static void pack_int2_to(const T* src, uint8_t* out, size_t dim) {
    pack_signed_to<2>(src, out, dim);
}

inline void unpack_int2_from(const uint8_t* in, float* dst, size_t dim) const {
    unpack_signed_from<2>(in, dst, dim);
}

template<typename T>
static void pack_int3_to(const T* src, uint8_t* out, size_t dim) {
    pack_signed_to<3>(src, out, dim);
}

inline void unpack_int3_from(const uint8_t* in, float* dst, size_t dim) const {
    unpack_signed_from<3>(in, dst, dim);
}

template<typename T>
static void pack_int4_to(const T* src, uint8_t* out, size_t dim) {
    const float SCALE = 64.0f; 

    for (size_t i = 0; i < dim; i += 2) {
        auto q = [&](float val) {
            // SBERT elements are small; let's use the full signed range
            // Clamp before converting to an integer. Prevent overflow/wrap
            // for out-of-range embeddings and preserve ties away from zero.
            const float scaled = std::clamp(val * SCALE, -8.0f, 7.0f);
            return static_cast<int>(std::round(scaled));
        };
        int q0 = q(src[i]);
        int q1 = (i + 1 < dim) ? q(src[i + 1]) : 0;
        
        // Store as two 4-bit signed nibbles in one byte
        out[i / 2] = (uint8_t)((q1 & 0x0F) << 4) | (uint8_t)(q0 & 0x0F);
    }
}

inline void unpack_int4_from(const uint8_t* in, float* dst, size_t dim) const {
    unpack_signed_from<4>(in, dst, dim);
}

template<typename T>
static void pack_int5_to(const T* src, uint8_t* out, size_t dim) {
    pack_signed_to<5>(src, out, dim);
}

inline void unpack_int5_from(const uint8_t* in, float* dst, size_t dim) const {
    unpack_signed_from<5>(in, dst, dim);
}

template<typename T>
static void pack_int6_to(const T* src, uint8_t* out, size_t dim) {
    pack_signed_to<6>(src, out, dim);
}

inline void unpack_int6_from(const uint8_t* in, float* dst, size_t dim) const {
    unpack_signed_from<6>(in, dst, dim);
}

template<typename T>
static void pack_fp8_e4m3_to(const T* src, uint8_t* out, size_t dim) {
    for (size_t i = 0; i < dim; ++i)
        out[i] = float_to_fp8_e4m3(static_cast<float>(src[i]));
}

template<typename T>
static void pack_int8_to(const T* src, uint8_t* out, size_t dim) {
    for (size_t i = 0; i < dim; ++i) {
        const double scaled = std::round(static_cast<double>(src[i]) * INT8_SCALE);
        const int8_t v = static_cast<int8_t>(std::clamp(scaled, -127.0, 127.0));
        out[i] = static_cast<uint8_t>(v);
    }
}



inline void unpack_int8_from(const uint8_t* in, float* dst, size_t dim) const {
    for (size_t i = 0; i < dim; ++i)
        dst[i] = float(static_cast<int8_t>(in[i])) / INT8_SCALE;
}


template<typename T>
static void pack_int16_to(const T* src, uint8_t* out, size_t dim) {
    uint16_t* p = reinterpret_cast<uint16_t*>(out);
    for (size_t i = 0; i < dim; ++i) {
        int v = int(std::round(src[i]));
        v = std::clamp(v, 0, 65535);
        p[i] = uint16_t(v);
    }
}


inline void unpack_int16_from(const uint8_t* in, float* dst, size_t dim) const {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(in);
    for (size_t i = 0; i < dim; ++i)
        dst[i] = float(p[i]);
}


inline void unpack_fp16_from(const uint8_t* in, float* dst, size_t dim) const {
    const uint16_t *in16 = reinterpret_cast<const uint16_t*>(in);
    #if defined(HAS_AVX512FP16)
        for (size_t i = 0; i < dim; ++i) 
            dst[i] = _cvtsh_ss(in16[i]);
    #elif defined(HAS_NEON_FP16)
        for (size_t i = 0; i < dim; ++i)
            dst[i] = vcvt_f32_f16(vdup_n_f16(in16[i]))[0];
    #else
        for (size_t i = 0; i < dim; ++i)
            dst[i] = half_bits_to_float(in16[i]);
    #endif
}   

template<typename T>
static  void pack_bf16_to(const T* src, uint8_t* out, size_t dim) {
    uint16_t* out16 = reinterpret_cast<uint16_t*>(out);
    for (size_t i = 0; i < dim; ++i)
        out16[i] = float_to_bf16(float(src[i]));
}

inline void unpack_bf16_from(const uint8_t* in, float* dst, size_t dim) const {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(in);
    for (size_t i = 0; i < dim; ++i)
        dst[i] = bf16_to_float(p[i]);
}


// SIMD is only availabel on x86. ARM has not yet implemented BF16.
#if defined(__AVX512BF16__)

template<typename T>
static inline void pack_bf16_avx512bf16(const T* src, uint8_t* out, size_t dim) {
    uint16_t* out16 = reinterpret_cast<uint16_t*>(out);
    size_t i = 0;
    if constexpr (std::is_same_v<T, float>) {
        for (; i + 16 <= dim; i += 16) {
            __m512 vf = _mm512_loadu_ps(src + i);
            __m256i bf = (__m256i)_mm512_cvtneps_pbh(vf); // 16 fp32 → 16 bf16.
            _mm256_storeu_si256((__m256i*)(out16 + i), bf);
        }
    }
    for (; i < dim; ++i)
        out16[i] = float_to_bf16(float(src[i]));
}
#endif

template<typename T>
static void pack_f32_to(const T* src, uint8_t* out, size_t dim) {
    std::memcpy(out, src, dim * sizeof(float));
}


inline void unpack_f32_from(const uint8_t* in, float* dst, size_t dim) const {
    std::memcpy(dst, in, dim * sizeof(float));
}


#if USE_SIMD 

// AVX2: float -> unsigned int8 (0..255) pack
template<typename T>
inline void pack_int8_to_avx2(const T* src, uint8_t* out, size_t dim) {
#if defined(__AVX2__)
    size_t i = 0;
    const size_t step = 8; // 8 floats -> 8 bytes after packing
    for (; i + 8 <= dim; i += 8) {
        // load 8 floats into two 256-bit lanes is tricky; use two 256 loads of 8? use 8->8 via 256
        __m256 vf = _mm256_loadu_ps((const float*)(src + i));           // 8 floats
        // convert to int32
        __m256i vi32 = _mm256_cvtps_epi32(vf);                          // 8 x int32
        // pack 32->16: pack signed 32 to signed 16
        __m128i lo_i16 = _mm_packs_epi32(_mm256_castsi256_si128(vi32),
                                         _mm256_extracti128_si256(vi32, 1));
        // pack 16->8 unsigned saturated
        __m128i i8 = _mm_packus_epi16(lo_i16, _mm_setzero_si128());
        // store lower 8 bytes
        _mm_storel_epi64((__m128i*)(out + i), i8);
    }
    // tail
    for (; i < dim; ++i) {
        int v = int(std::round(float(src[i])));
        v = std::clamp(v, 0, 255);
        out[i] = uint8_t(v);
    }
#else
    // fallback
    for (size_t i = 0; i < dim; ++i) {
        int v = int(std::round(float(src[i])));
        v = std::clamp(v, 0, 255);
        out[i] = uint8_t(v);
    }
#endif
}

// AVX2: float -> uint16_t pack (little-endian, 2 bytes per value)
template<typename T>
inline void pack_int16_to_avx2(const T* src, uint8_t* out, size_t dim) {
#if defined(__AVX2__)
    size_t i = 0;
    uint16_t* out16 = reinterpret_cast<uint16_t*>(out);
    const size_t step = 8; // process 8 floats -> 8 x int16 in a loop
    for (; i + step <= dim; i += step) {
        __m256 vf = _mm256_loadu_ps((const float*)(src + i));     // 8 floats
        __m256i vi32 = _mm256_cvtps_epi32(vf);                    // 8 x int32
        // pack to 16-bit signed (saturating)
        __m128i packed16 = _mm_packs_epi32(_mm256_castsi256_si128(vi32),
                                           _mm256_extracti128_si256(vi32, 1)); // 8 x int16
        // store 8 int16
        _mm_storeu_si128((__m128i*)(out16 + i), packed16);
    }
    for (; i < dim; ++i) {
        int v = int(std::round(float(src[i])));
        v = std::clamp(v, 0, 65535);
        out16[i] = uint16_t(v);
    }
#else
    uint16_t* out16 = reinterpret_cast<uint16_t*>(out);
    for (size_t i = 0; i < dim; ++i) {
        int v = int(std::round(float(src[i])));
        v = std::clamp(v, 0, 65535);
        out16[i] = uint16_t(v);
    }
#endif
}

// Signed INT4 packs two values per byte (low nibble first).
// Match pack_int4_to: multiply by 64, clamp [-8,7], round ties AWAY from zero.
#if defined(HAS_NEON)
template<typename T>
static void pack_int4_neon(const T* src, uint8_t* out, size_t dim) {
    static_assert(std::is_same_v<T, float>, "NEON INT4 requires float input");
    const float32x4_t scale = vdupq_n_f32(64.0f);
    const float32x4_t minimum = vdupq_n_f32(-8.0f);
    const float32x4_t maximum = vdupq_n_f32(7.0f);
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        float32x4_t a = vmulq_f32(vld1q_f32(src + i), scale);
        float32x4_t b = vmulq_f32(vld1q_f32(src + i + 4), scale);
        a = vmaxq_f32(minimum, vminq_f32(maximum, a));
        b = vmaxq_f32(minimum, vminq_f32(maximum, b));
        const int32x4_t qa = vcvtaq_s32_f32(a); // nearest, ties away
        const int32x4_t qb = vcvtaq_s32_f32(b);
        alignas(16) int32_t lanes[8];
        vst1q_s32(lanes, qa);
        vst1q_s32(lanes + 4, qb);
        for (size_t j = 0; j < 8; j += 2)
            out[(i + j) / 2] = uint8_t((lanes[j] & 15) | ((lanes[j + 1] & 15) << 4));
    }
    if (i < dim)
        pack_int4_to(src + i, out + i / 2, dim - i);
}
#endif

#if defined(__AVX2__)
template<typename T>
static void pack_int4_avx2(const T* src, uint8_t* out, size_t dim) {
    static_assert(std::is_same_v<T, float>, "AVX2 INT4 requires float input");
    const __m256 scale = _mm256_set1_ps(64.0f);
    const __m256 minimum = _mm256_set1_ps(-8.0f);
    const __m256 maximum = _mm256_set1_ps(7.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 zero = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 scaled = _mm256_mul_ps(_mm256_loadu_ps(src + i), scale);
        scaled = _mm256_max_ps(minimum, _mm256_min_ps(maximum, scaled));
        // CVTT rounds toward zero; +/-0.5 implements std::round ties-away.
        const __m256 negative = _mm256_cmp_ps(scaled, zero, _CMP_LT_OQ);
        const __m256 bias = _mm256_blendv_ps(half, _mm256_sub_ps(zero, half), negative);
        const __m256i q = _mm256_cvttps_epi32(_mm256_add_ps(scaled, bias));
        alignas(32) int32_t lanes[8];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), q);
        for (size_t j = 0; j < 8; j += 2)
            out[(i + j) / 2] = uint8_t((lanes[j] & 15) | ((lanes[j + 1] & 15) << 4));
    }
    if (i < dim)
        pack_int4_to(src + i, out + i / 2, dim - i);
}
#endif

template<typename T>
inline void pack_int8_to_neon(const T* src, uint8_t* out, size_t dim) {
#if HAS_NEON
    size_t i = 0;
    // Processing 8 at a time is more efficient for Neon registers
    for (; i + 8 <= dim; i += 8) {
        float32x4_t vf0 = vld1q_f32((const float*)(src + i));
        float32x4_t vf1 = vld1q_f32((const float*)(src + i + 4));

        // Round to nearest (vcvtn) or round toward zero (vcvt)
        // Note: your scalar code uses std::round, so vcvtnq_s32_f32 is the match
        int32x4_t vi0 = vcvtnq_s32_f32(vf0);
        int32x4_t vi1 = vcvtnq_s32_f32(vf1);

        // Narrow to 16-bit (Saturating is safer for int8)
        int16x4_t v16_0 = vqmovn_s32(vi0);
        int16x4_t v16_1 = vqmovn_s32(vi1);

        // Combine and narrow to 8-bit unsigned
        // vqmovun_s16 will saturate signed 16-bit to unsigned 8-bit (0-255)
        uint8x8_t v8 = vqmovun_s16(vcombine_s16(v16_0, v16_1));

        // Store 8 bytes
        vst1_u8(out + i, v8);
    }
    // Scalar tail
    for (; i < dim; ++i) {
        int v = int(std::round(float(src[i])));
        out[i] = (uint8_t)std::max(0, std::min(255, v));
    }
#else
    // ... scalar fallback ...
#endif
}


template<typename T>
inline void pack_int16_to_neon(const T* src, uint8_t* out, size_t dim) {
#if HAS_NEON
    uint16_t* out16 = reinterpret_cast<uint16_t*>(out);
    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        float32x4_t vf = vld1q_f32((const float*)(src + i));
        int32x4_t vi = vcvtq_s32_f32(vf);
        int16x4_t v16 = vmovn_s32(vi); // saturating narrow
        vst1_s16(reinterpret_cast<int16_t*>(out16 + i), v16);
    }
    for (; i < dim; ++i) {
        int v = int(std::round(float(src[i])));
        v = std::clamp(v, 0, 65535);
        out16[i] = uint16_t(v);
    }
#else
    uint16_t* out16 = reinterpret_cast<uint16_t*>(out);
    for (size_t i = 0; i < dim; ++i) {
        int v = int(std::round(float(src[i])));
        v = std::clamp(v, 0, 65535);
        out16[i] = uint16_t(v);
    }
#endif
}

// scalar fallback already exists float_to_half_bits()
// NEON vector FP16 (aarch64 with FP16)
template<typename T>
static inline void pack_fp16_neon(const T* src, uint8_t* out, size_t dim) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC__)
    uint16_t* out16 = reinterpret_cast<uint16_t*>(out);
    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        float32x4_t vf = vld1q_f32((const float*)(src + i));
        float16x4_t vh = vcvt_f16_f32(vf);
        vst1_f16(reinterpret_cast<float16_t*>(out16 + i), vh);
    }
    for (; i < dim; ++i) out16[i] = float_to_half_bits(float(src[i]));
#else
    for (size_t i = 0; i < dim; ++i) out[i*2] = out[i*2]; // use scalar fallback below
#endif
}

#if defined(__AVX512FP16__)
// AVX-512-FP16 path (if your toolchain and CPU support it)
template<typename T>
static inline void pack_fp16_avx512(const T* src, uint8_t* out, size_t dim) {
    uint16_t* out16 = reinterpret_cast<uint16_t*>(out);
    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m512 vf = _mm512_loadu_ps((const float*)(src + i)); // 16 floats
        __m256i ph = _mm512_cvtps_ph(vf, 0);                  // convert to 16 half (packed in 256 bits)
        _mm256_storeu_si256((__m256i*)(out16 + i), ph);
    }
    for (; i < dim; ++i) out16[i] = float_to_half_bits(float(src[i]));
}
#endif

#endif /* USE_SIMD */

// Generic static pack_fp16_to dispatcher (callable)
template<typename T>
static inline void pack_fp16_to(const T* src, uint8_t* out, size_t dim) {
#if defined(__AVX512FP16__)
    pack_fp16_avx512(src, out, dim);
#elif defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC__)
    pack_fp16_neon(src, out, dim);
#else
    // scalar fallback: call float_to_half_bits
    uint16_t* out16 = reinterpret_cast<uint16_t*>(out);
    for (size_t i = 0; i < dim; ++i) out16[i] = float_to_half_bits(float(src[i]));
#endif
}

// Helper to convert a single float32 to E2M1 FP4

template<typename T>
static inline uint8_t float_to_fp4_e2m1(T f) {
    if (f == 0) return 0;

    // We use float internally for the bit math
    float val = (float)f;
    uint32_t i;
    memcpy(&i, &val, sizeof(float));

    uint8_t sign = (i >> 31) & 0x01;
    int exp = ((i >> 23) & 0xFF) - 127; // Extract raw exponent and unbias
    uint32_t mantissa = (i >> 22) & 0x01; // Get the most significant mantissa bit

    // E2M1 Bias is typically 1 (Range: 0.0625 to 6.0)
    int biased_exp = exp + 1;

    uint8_t e_bits;
    uint8_t m_bit;

    if (biased_exp < 0) {
        // Subnormal range
        e_bits = 0;
        m_bit = (biased_exp == -1) ? 1 : 0; 
    } else if (biased_exp >= 3) {
        // Saturate to max value (6.0)
        e_bits = 3;
        m_bit = 1;
    } else {
        // Normal range
        e_bits = (uint8_t)biased_exp;
        m_bit = (uint8_t)mantissa;
    }

    // Pack into [S|E1|E0|M] (4 bits)
    return (sign << 3) | (e_bits << 1) | m_bit;
}

        

template<typename T>
static void pack_fp4_to(const T * src, uint8_t * dst, size_t n) {
    for (size_t i = 0; i < n; i += 2) {
        uint8_t v1 = float_to_fp4_e2m1(src[i]);
        
        // Handle odd dimensions by padding with 0
        uint8_t v2 = (i + 1 < n) ? float_to_fp4_e2m1(src[i+1]) : 0;
        
        // Pack into 1 byte: 
        // src[i]   goes to low nibble (0x0F)
        // src[i+1] goes to high nibble (0xF0)
        dst[i/2] = (v1 & 0x0F) | ((v2 & 0x0F) << 4);
    }
}


}; // Class end

} // namespace hnswlib


/*

#include "hnswlib/int_storage.h"
#include <iostream>
using namespace hnswlib;

int main() {
    std::vector<float> vals = {1, 2, 3, 4, 5, 6, 7, 8};
    IntStorage s(StorageType::INT4, vals.size());
    s.pack(vals);
    s.save("vec.int4");

    IntStorage t;
    t.load("vec.int4");
    std::vector<float> out;
    t.unpack(out);

    for (auto v : out) std::cout << v << " ";
    std::cout << "\n";
}


*/
