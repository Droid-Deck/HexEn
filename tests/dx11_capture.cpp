// Windowed D3D11 capture fixture. No game, desktop screenshot or shared device.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d11.h>
#include <wrl/client.h>
#include <cstdio>
#include <cwchar>
using Microsoft::WRL::ComPtr;

int wmain(int argc, wchar_t** argv) {
    if (argc != 2) return 2;
    const bool flip = std::wcscmp(argv[1], L"flip") == 0;
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    RECT rect{0, 0, 960, 540};
    const DWORD style = flip ? WS_POPUP : WS_OVERLAPPEDWINDOW;
    AdjustWindowRectEx(&rect, style, FALSE, WS_EX_NOACTIVATE);
    HWND target = CreateWindowExW(WS_EX_NOACTIVATE, L"STATIC", L"HexEn DX11 capture test", style,
        80, 70, rect.right-rect.left, rect.bottom-rect.top, nullptr, nullptr, GetModuleHandleW(nullptr), nullptr);
    if (!target) return 3;
    DXGI_SWAP_CHAIN_DESC desc{};
    desc.BufferDesc.Width = 960;
    desc.BufferDesc.Height = 540;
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
    ShowWindow(target, SW_SHOWNOACTIVATE);
    std::printf("%llu\n", (unsigned long long)(uintptr_t)target);
    std::fflush(stdout);
    const auto start = GetTickCount64();
    MSG msg{};
    while (IsWindow(target) && GetTickCount64()-start < 30000) {
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) DispatchMessageW(&msg);
        if (!IsWindow(target)) break;
        // A slow triangle wave gives the idle detector real, low-contrast changes.
        int phase = int((GetTickCount64()-start)/32%100);
        if (phase>50) phase=100-phase;
        const float color[4]{.12f, .16f + phase*.006f, .29f + phase*.005f, 1.f};
        ctx->ClearRenderTargetView(view.Get(), color);
        if (FAILED(chain->Present(1,0))) return 6;
    }
    if (IsWindow(target)) DestroyWindow(target);
    return 0;
}
