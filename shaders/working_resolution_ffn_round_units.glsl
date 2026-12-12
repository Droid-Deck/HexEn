// The group total represents a signed integer times 2^(largest - 34).
// Its magnitude is at most 16*225*128 + 2047*8, so the old binary32
// multiplication introduced no rounding before conversion to binary16.
uint round_group_units(int total, uint largest) {
    uint magnitude = uint(abs(total));
    int top = findMSB(magnitude);
    int exponent_base = top + int(largest) - 20;
    int shift = max(top - 10, 10 - int(largest));

    uint right = uint(max(shift, 1));
    uint midpoint = 1u << (right - 1u);
    uint rounded = (magnitude + midpoint - 1u + ((magnitude >> right) & 1u)) >> right;
    uint exact = magnitude << uint(max(-shift, 0));
    // The leading one supplies the exponent carry for normal values.
    // Rounding also carries naturally from the largest subnormal to normal.
    uint encoded = (uint(max(exponent_base, 0)) << 10) + (shift > 0 ? rounded : exact);
    uint sign = total < 0 ? 32768u : 0u;
    return magnitude == 0 ? 0u : sign | min(encoded, 31744u);
}
