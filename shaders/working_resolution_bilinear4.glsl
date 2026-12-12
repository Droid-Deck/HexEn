// One binary32 round of (a*wa+b*wb)/8, with 1 <= wa, wb <= 7.
float blend_eighths(float a, float b, uint wa, uint wb) {
    uint a_bits = floatBitsToUint(a), b_bits = floatBitsToUint(b);
    int a_exp = int((a_bits>>23)&255u), b_exp = int((b_bits>>23)&255u);
    uint a_mant = ((a_bits&0x7fffffu)|(a_exp==0 ? 0u : 0x800000u))*wa;
    uint b_mant = ((b_bits&0x7fffffu)|(b_exp==0 ? 0u : 0x800000u))*wb;
    a_exp = max(a_exp,1);
    b_exp = max(b_exp,1);
    bool a_negative = (a_bits&0x80000000u)!=0;
    bool b_negative = (b_bits&0x80000000u)!=0;
    int sticky = 0;
    if (a_mant==0) a_exp = b_exp;
    if (b_mant==0) b_exp = a_exp;
    // The aligned products fit in 59 bits. Beyond this gap, the smaller
    // operand can affect rounding only at an exact halfway point.
    if (b_exp-a_exp>32) {
        sticky = a_negative ? -1 : 1;
        a_mant = 0;
        a_exp = b_exp;
    } else if (a_exp-b_exp>32) {
        sticky = b_negative ? -1 : 1;
        b_mant = 0;
        b_exp = a_exp;
    }
    int base = min(a_exp,b_exp);
    int64_t left = int64_t(uint64_t(a_mant)<<uint(a_exp-base));
    int64_t right = int64_t(uint64_t(b_mant)<<uint(b_exp-base));
    int64_t total = (a_negative ? -left : left)+(b_negative ? -right : right);
    if (total==int64_t(0)) return 0.0;
    bool negative = total<int64_t(0);
    uint64_t magnitude = uint64_t(negative ? -total : total);
    uint high = uint(magnitude>>32u);
    int top = high==0u ? findMSB(uint(magnitude)) : 32+findMSB(high);
    base -= 3; // Division by eight after alignment.
    int shift = max(top-23,1-base);
    uint mantissa = shift<=0 ? uint(magnitude<<uint(-shift)) : uint(magnitude>>uint(shift));
    if (shift>0) {
        uint64_t remainder = magnitude-(uint64_t(mantissa)<<uint(shift));
        uint64_t half_way = uint64_t(1)<<uint(shift-1);
        bool toward_larger = sticky==0 ? (mantissa&1u)!=0 : ((sticky<0)==negative);
        mantissa += uint(remainder>half_way || (remainder==half_way && toward_larger));
    }
    int exponent = base+shift;
    if (mantissa>=0x1000000u) { mantissa >>= 1; ++exponent; }
    uint encoded = mantissa<0x800000u ? mantissa : (uint(exponent)<<23)|(mantissa&0x7fffffu);
    return uintBitsToFloat(encoded|(negative ? 0x80000000u : 0u));
}

float upsample_axis(uint output_coord, uint output_size, uint base, uint stride) {
    if (output_coord<2u) return input_values[base];
    if (output_coord+2u>=output_size) return input_values[base+(output_size/4u-1u)*stride];
    uint coordinate = output_coord-2u;
    uint index = coordinate/4u;
    uint second = 2u*(coordinate%4u)+1u;
    return blend_eighths(input_values[base+index*stride],input_values[base+(index+1u)*stride],8u-second,second);
}
