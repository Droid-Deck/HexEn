const uint WIDTH = 576, HEIGHT = 512, PIXELS = WIDTH*HEIGHT;
const uint WINDOWS_X = 73, WINDOWS_Y = 65, TOKENS = WINDOWS_X*WINDOWS_Y*64;
const uint EXP_TABLE = 65536, NORM_TABLE = 131072, RECIP_TABLE = 196608;

uint half_code(float value) {
    uint bits = floatBitsToUint(value);
    uint sign = (bits >> 16) & 32768u;
    uint magnitude = bits & 0x7fffffffu;
    uint exponent = magnitude >> 23;
    if (exponent < 102u) return sign;
    if (exponent < 113u) {
        uint shift = 126u-exponent;
        uint significand = (magnitude & 0x7fffffu) | 0x800000u;
        uint midpoint = 1u << (shift-1u);
        return sign | ((significand+midpoint-1u+((significand >> shift)&1u)) >> shift);
    }
    if (exponent > 142u) return sign | (magnitude > 0x7f800000u ? 0x7e00u : 0x7c00u);
    uint rebased = magnitude-0x38000000u;
    return sign | ((rebased+4095u+((rebased >> 13)&1u)) >> 13);
}

float half_value(uint code) {
    return unpackHalf2x16(code).x;
}

float h(float value) {
    return half_value(half_code(value));
}
