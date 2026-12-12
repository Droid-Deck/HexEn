const uint MERGE_WIDTH = 576, MERGE_HEIGHT = 512, MERGE_CHANNELS = 32;
const uint MERGE_ELEMENTS = MERGE_WIDTH*MERGE_HEIGHT*MERGE_CHANNELS;
const uint LOW_GAIN = 65568, ADAPTER_GAIN = LOW_GAIN+32, MERGE_TABLE = ADAPTER_GAIN+32;

layout(set=0,binding=0,std430) readonly buffer LowState { float low_state[]; };
layout(set=0,binding=1,std430) readonly buffer RawAdapter { float adapter[]; };
layout(set=0,binding=6,std430) readonly buffer Tables { uint dequant_and_scale[]; };

uint low_base(uint pixel) {
    uint y = pixel/MERGE_WIDTH, x = pixel%MERGE_WIDTH;
    return ((y/2)*(MERGE_WIDTH/2)+x/2)*MERGE_CHANNELS;
}

uint merged_half(uint index, uint low, uint channel) {
    uint adapter_code = dequant_and_scale[MERGE_TABLE+half_code(adapter[index])] & 65535u;
    float adapter_value = unpackHalf2x16(adapter_code).x;
    float low_gain = uintBitsToFloat(dequant_and_scale[LOW_GAIN+channel]);
    float adapter_gain = uintBitsToFloat(dequant_and_scale[ADAPTER_GAIN+channel]);
    precise float up = low_state[low+channel]*low_gain;
    float up_half = unpackHalf2x16(half_code(up)).x;
    precise float raw = fma(adapter_value, adapter_gain, up_half);
    return half_code(raw);
}

uint affine_code(uint raw_code) {
    return dequant_and_scale[MERGE_TABLE+raw_code] >> 16;
}
