// Round (2*a+b)/3 once to binary32. Integer alignment preserves the low bits
// across cancellation and avoids the extra roundings of FP32 multiply/add.
float blend_thirds(float a, float b) {
    uint a_bits = floatBitsToUint(a), b_bits = floatBitsToUint(b);
    int a_exp = int((a_bits >> 23) & 255u), b_exp = int((b_bits >> 23) & 255u);
    uint a_mant = (a_bits & 0x7fffffu) | (a_exp == 0 ? 0u : 0x800000u);
    uint b_mant = (b_bits & 0x7fffffu) | (b_exp == 0 ? 0u : 0x800000u);
    a_exp = max(a_exp,1)+1; // The first operand has weight two.
    b_exp = max(b_exp,1);
    // Past this gap the smaller term cannot reach the nearest midpoint.
    if (a_mant==0 || b_exp-a_exp>32) { a_mant = 0; a_exp = b_exp; }
    if (b_mant==0 || a_exp-b_exp>32) { b_mant = 0; b_exp = a_exp; }
    int base = min(a_exp,b_exp);
    int64_t left = int64_t(uint64_t(a_mant) << uint(a_exp-base));
    int64_t right = int64_t(uint64_t(b_mant) << uint(b_exp-base));
    if ((a_bits & 0x80000000u)!=0) left = -left;
    if ((b_bits & 0x80000000u)!=0) right = -right;
    int64_t total = left+right;
    if (total==int64_t(0)) return 0.0;
    bool negative = total < int64_t(0);
    uint64_t magnitude = uint64_t(negative ? -total : total);
    uint high = uint(magnitude >> 32u);
    int top = high==0 ? findMSB(uint(magnitude)) : 32+findMSB(high);
    int quotient_top = top>=1 && magnitude >= (uint64_t(3) << uint(max(top-1,0))) ? top-1 : top-2;
    int shift = max(quotient_top-23,1-base);
    uint prefix = shift < 0 ? uint(magnitude << uint(-shift)) : uint(magnitude >> uint(shift));
    uint mantissa = prefix/3u, remainder = prefix-mantissa*3u;
    bool round_up = remainder==2u;
    if (remainder==1u && shift>0) {
        uint64_t lower = magnitude - (uint64_t(prefix) << uint(shift));
        uint64_t halfway = uint64_t(1) << uint(shift-1);
        round_up = lower>halfway || (lower==halfway && (mantissa & 1u)!=0);
    }
    mantissa += uint(round_up);
    int exponent = base+shift;
    if (mantissa>=0x1000000u) { mantissa >>= 1; ++exponent; }
    uint encoded = mantissa<0x800000u ? mantissa : (uint(exponent) << 23) | (mantissa & 0x7fffffu);
    return uintBitsToFloat(encoded | (negative ? 0x80000000u : 0u));
}

float upsample_axis(uint output_coord, uint output_size, uint base, uint stride) {
    if (output_coord==0u) return input_values[base];
    if (output_coord+1u==output_size) return input_values[base+(output_size/3u-1u)*stride];
    uint index = (output_coord-1u)/3u;
    uint phase = (output_coord-1u)%3u;
    float first = input_values[base+index*stride];
    if (phase==0u) return first;
    float second = input_values[base+(index+1u)*stride];
    return phase==1u ? blend_thirds(first,second) : blend_thirds(second,first);
}
