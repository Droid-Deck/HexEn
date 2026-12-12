// Window exponential outputs are positive normal half values in [2^-14, 9.75].
// The 64-input tree stays in [2^-13, 1024], even with rounding at each node.
// In this range the binary16 rounding grid is the FP32 grid with 13 fewer bits.
float round_positive_half_sum(float sum) {
    uint bits = floatBitsToUint(sum);
    uint tie_to_even = (bits >> 13) & 1u;
    return uintBitsToFloat((bits+4095u+tie_to_even) & 0xffffe000u);
}
