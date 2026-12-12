const uint DISPLAY_WIDTH = 512;

layout(set=0,binding=5,std430) readonly buffer HeadWeights { vec4 head_weights[32]; };
layout(set=0,binding=6,std430) readonly buffer Proxy { float proxy[]; };
#ifdef STORE_UNCLIPPED
layout(set=0,binding=4,std430) writeonly buffer Image { float rgb[]; };
#else
layout(set=0,binding=4,std430) writeonly buffer Image { uint16_t rgb[]; };
#endif

void display_pixel(uint index, float raw_block[32]) {
    precise vec3 head = vec3(0.0);
    for (uint c = 0; c < 32; ++c)
        head = fma(vec3(raw_block[c]), head_weights[c].xyz, head);
    for (uint c = 0; c < 3; ++c) {
        uint address = index*3+c;
        precise float center = fma(proxy[address], 0.125, -0.0625);
        precise float inner = fma(h(head[c]), 0.03125, center);
        precise float value = inner*8.0+0.5;
#ifdef STORE_UNCLIPPED
        rgb[address] = value;
#else
        float clipped = clamp(value, 0.0, 1.0);
        uint rounded = half_code(clipped);
        rgb[address] = uint16_t(rounded-uint(half_value(rounded) > clipped));
#endif
    }
}
