// Windowed D3D11 capture fixture. No game, desktop screenshot or shared device.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d11.h>
#include <wrl/client.h>
#include <cstdio>
#include <cwchar>
#include <vector>
using Microsoft::WRL::ComPtr;

int wmain(int argc, wchar_t** argv) {
    if (argc != 2) return 2;
    const bool pacing = std::wcscmp(argv[1], L"pacing") == 0;
    const bool scroll = std::wcscmp(argv[1], L"scroll") == 0;
    const bool flip = scroll || pacing || std::wcscmp(argv[1], L"flip") == 0;
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    const int w=scroll ? 2880 : 960, h=scroll ? 1800 : 540;
    RECT rect{0, 0, w, h};
    const DWORD style = flip ? WS_POPUP : WS_OVERLAPPEDWINDOW;
    AdjustWindowRectEx(&rect, style, FALSE, WS_EX_NOACTIVATE);
    HWND target = CreateWindowExW(WS_EX_NOACTIVATE, L"STATIC", L"HexEn DX11 capture test", style,
        scroll ? 0 : 80, scroll ? 0 : 70, rect.right-rect.left, rect.bottom-rect.top, nullptr, nullptr, GetModuleHandleW(nullptr), nullptr);
    if (!target) return 3;
    DXGI_SWAP_CHAIN_DESC desc{};
    desc.BufferDesc.Width = w;
    desc.BufferDesc.Height = h;
    desc.BufferDesc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    desc.BufferCount = 2;
    desc.SampleDesc.Count = 1;
    desc.Windowed = TRUE;
    desc.OutputWindow = target;
    desc.SwapEffect = flip ? DXGI_SWAP_EFFECT_FLIP_DISCARD : DXGI_SWAP_EFFECT_DISCARD;
    ComPtr<IDXGISwapChain> chain;
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> ctx;
    if (FAILED(D3D11CreateDeviceAndSwapChain(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr,
        D3D11_CREATE_DEVICE_BGRA_SUPPORT, nullptr, 0, D3D11_SDK_VERSION, &desc, &chain, &device, nullptr, &ctx)))
        return 4;
    ComPtr<ID3D11Texture2D> buffer;
    ComPtr<ID3D11RenderTargetView> view;
    if (FAILED(chain->GetBuffer(0, IID_PPV_ARGS(&buffer))) ||
        FAILED(device->CreateRenderTargetView(buffer.Get(), nullptr, &view))) return 5;
    // A dim, seamless scrolling test card. Upload it once, then copy a
    // moving crop on the GPU so CPU pixel generation cannot skew timing.
    ComPtr<ID3D11Texture2D> card;
    if (scroll) {
        D3D11_TEXTURE2D_DESC tex{};
        tex.Width=w+1024; tex.Height=h; tex.Format=desc.BufferDesc.Format;
        tex.MipLevels=tex.ArraySize=tex.SampleDesc.Count=1;
        std::vector<unsigned> pixels(size_t(tex.Width)*h);
        for (int y=0;y<h;++y) for (int x=0;x<int(tex.Width);++x) {
            const unsigned u=(x+y/4)&1023;
            const unsigned v=((u/71)*13+(y/57)*7)%32;
            const unsigned line=(u%71<3 || y%57<3) ? 28 : 0;
            pixels[size_t(y)*tex.Width+x]=0xff000000u | ((9+v+line)<<16) |
                ((22+v+line)<<8) | (40+v+line);
        }
        D3D11_SUBRESOURCE_DATA data{pixels.data(),tex.Width*4,0};
        if (FAILED(device->CreateTexture2D(&tex,&data,&card))) return 7;
    }
    ShowWindow(target, SW_SHOWNOACTIVATE);
    std::printf("%llu\n", (unsigned long long)(uintptr_t)target);
    std::fflush(stdout);
    const auto start = GetTickCount64();
    unsigned frame = 0;
    MSG msg{};
    while (IsWindow(target) && GetTickCount64()-start < 30000) {
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) DispatchMessageW(&msg);
        if (!IsWindow(target)) break;
        // A slow triangle wave gives the idle detector real, low-contrast changes.
        int phase = int((GetTickCount64()-start)/32%100);
        if (phase>50) phase=100-phase;
        // Alternate full-rate and ~30 Hz animation. The first interval allows
        // for model startup before measuring the downshift and recovery.
        const auto elapsed = GetTickCount64()-start;
        const bool slow = pacing && elapsed>=5500 && elapsed<8500;
        if (pacing) {
            phase=int(frame++%100);
            if (phase>50) phase=100-phase;
            phase=(phase*4)%50;
        }
        const float color[4]{.12f, .16f + phase*.006f, .29f + phase*.005f, 1.f};
        if (scroll) {
            const UINT x=(frame++*6)%1024;
            const D3D11_BOX box{x,0,0,x+UINT(w),UINT(h),1};
            ctx->CopySubresourceRegion(buffer.Get(),0,0,0,0,card.Get(),0,&box);
        } else ctx->ClearRenderTargetView(view.Get(), color);
        if (FAILED(chain->Present(slow ? 4 : 1,0))) return 6;
    }
    if (IsWindow(target)) DestroyWindow(target);
    return 0;
}
