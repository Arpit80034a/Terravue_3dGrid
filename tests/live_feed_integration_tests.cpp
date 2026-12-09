#include "calibration/perspective.h"
#include "geometry/depth.h"
#include "utils/live_feed.h"

#include <winsock2.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

namespace
{
void appendU32(std::vector<char>& buf, std::uint32_t v)
{
    for (int i = 0; i < 4; ++i)
        buf.push_back(static_cast<char>((v >> (8 * i)) & 0xFF));
}

void appendU64(std::vector<char>& buf, std::uint64_t v)
{
    for (int i = 0; i < 8; ++i)
        buf.push_back(static_cast<char>((v >> (8 * i)) & 0xFF));
}

template <typename T>
void appendPod(std::vector<char>& buf, T val)
{
    const char* p = reinterpret_cast<const char*>(&val);
    buf.insert(buf.end(), p, p + sizeof(T));
}

std::vector<char> buildTvf2Packet(std::uint32_t w, std::uint32_t h,
                                  std::uint64_t inferenceId,
                                  const float* rawDepth,
                                  bool metricDepth = false)
{
    std::vector<char> pkt;
    pkt.insert(pkt.end(), {'T', 'V', 'F', '2'});
    appendU32(pkt, w);
    appendU32(pkt, h);
    appendU64(pkt, inferenceId);
    appendPod<double>(pkt, 100.0 + static_cast<double>(inferenceId) * 50.0);
    appendPod<double>(pkt, 120.0 + static_cast<double>(inferenceId) * 50.0);
    appendPod<float>(pkt, 20.0f);
    appendPod<float>(pkt, 5.0f);
    appendPod<float>(pkt, 0.2f);
    appendPod<float>(pkt, 2.0f);
    appendU32(pkt, metricDepth ? LiveFeedMetricDepthFlag : 0u);
    const std::size_t n = static_cast<std::size_t>(w) * h;
    pkt.resize(pkt.size() + n * 3, 40);
    pkt.resize(pkt.size() + n, 128);
    const char* rawBytes = reinterpret_cast<const char*>(rawDepth);
    pkt.insert(pkt.end(), rawBytes, rawBytes + n * sizeof(float));
    return pkt;
}
} // namespace

int main()
{
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0)
    {
        std::cerr << "WSAStartup failed\n";
        return 1;
    }

    SOCKET listenSock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    u_long nonBlocking = 1;
    ioctlsocket(listenSock, FIONBIO, &nonBlocking);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = inet_addr("127.0.0.1");
    addr.sin_port = 0; // ephemeral port
    if (bind(listenSock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0)
    {
        std::cerr << "bind failed\n";
        return 1;
    }
    int addrLen = sizeof(addr);
    getsockname(listenSock, reinterpret_cast<sockaddr*>(&addr), &addrLen);
    const unsigned short port = ntohs(addr.sin_port);
    listen(listenSock, 1);

    constexpr int W = 16;
    constexpr int H = 16;
    std::vector<float> raw1(W * H, 0.5f);
    raw1[0] = 2.0f;

    LiveFeed feed;
    if (!feed.start("127.0.0.1", port))
    {
        std::cerr << "LiveFeed::start failed\n";
        return 1;
    }

    SOCKET client = INVALID_SOCKET;
    int sentPackets = 0;
    int receivedCount = 0;
    int newInferenceCount = 0;
    LiveFrame last;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (receivedCount < 3 && std::chrono::steady_clock::now() < deadline)
    {
        feed.update();
        if (client == INVALID_SOCKET)
        {
            client = accept(listenSock, nullptr, nullptr);
        }
        else if (sentPackets == 0)
        {
            auto p1 = buildTvf2Packet(W, H, 1, raw1.data(), true);
            send(client, p1.data(), static_cast<int>(p1.size()), 0);
            ++sentPackets;
        }
        else if (sentPackets == 1 && receivedCount >= 1)
        {
            auto p2 = buildTvf2Packet(W, H, 1, raw1.data(), true); // repeated inferenceId=1
            send(client, p2.data(), static_cast<int>(p2.size()), 0);
            ++sentPackets;
        }
        else if (sentPackets == 2 && receivedCount >= 2)
        {
            auto p3 = buildTvf2Packet(W, H, 2, raw1.data(), true); // new inferenceId=2
            send(client, p3.data(), static_cast<int>(p3.size()), 0);
            ++sentPackets;
        }

        LiveFrame f;
        if (feed.takeLatest(f))
        {
            ++receivedCount;
            if (f.isNewInference)
                ++newInferenceCount;
            last = std::move(f);
        }
        Sleep(10);
    }

    feed.stop();
    if (client != INVALID_SOCKET)
        closesocket(client);
    closesocket(listenSock);
    WSACleanup();

    if (receivedCount != 3 || newInferenceCount != 2)
    {
        std::cerr << "Expected 3 frames and 2 unique inferences, got "
                  << receivedCount << " / " << newInferenceCount << '\n';
        return 1;
    }
    if (!last.hasRawDepth || std::abs(last.rawDepth[0] - 2.0f) > 1e-5f)
    {
        std::cerr << "TVF2 raw float32 depth payload mismatch\n";
        return 1;
    }
    if (!last.rawIsMetricDepth || last.normMode != 0)
    {
        std::cerr << "TVF2 metric-depth metadata mismatch\n";
        return 1;
    }

    const glm::vec2 center(7.0f, 8.0f);
    const glm::vec3 x(0.8f, 0.0f, 0.6f);
    const glm::vec3 y(0.36f, 0.8f, -0.48f);
    const glm::vec3 z = glm::normalize(glm::cross(x, y));
    const auto project = [&](const glm::vec3& direction)
    {
        return glm::vec3(100.0f * direction.x + center.x * direction.z,
                         100.0f * direction.y + center.y * direction.z,
                         direction.z);
    };
    const std::array<glm::vec3, 3> vanishingPoints{{
        project(x), project(y), project(z)}};
    const Calibration cal = calibrate(vanishingPoints, W, H);
    std::string compatibilityReason;
    if (!cal.valid ||
        !canApplyCalibrationToCamera(cal, "webcam:0", W, H,
                                     compatibilityReason))
    {
        std::cerr << "VP-derived calibration was not compatible: "
                  << compatibilityReason << '\n';
        return 1;
    }
    std::vector<SparseReference> refs{
        {0, 0, 2.0f, 2.0f, 1.0f, false},
        {1, 0, 0.5f, 5.0f, 1.0f, false}
    };
    const DepthCalibrationFit fit = fitInverseDepth(refs);
    if (!fit.valid)
    {
        std::cerr << "fitInverseDepth failed in integration test\n";
        return 1;
    }
    const auto cloud = backProjectCalibratedDepth(
        W, H, last.bgr.data(), last.rawDepth.data(),
        last.proximity.data(), cal, fit, {}, 1);
    if (std::abs(cloud[0] + 0.14f) > 1e-4f ||
        std::abs(cloud[1] - 0.16f) > 1e-4f ||
        std::abs(cloud[2] + 2.0f) > 1e-4f)
    {
        std::cerr << "Calibrated replay back-projection mismatch\n";
        return 1;
    }
    if (std::abs(cal.K.fx - 100.0f) > 1e-3f ||
        std::abs(cal.K.fy - 100.0f) > 1e-3f ||
        std::abs(cal.K.cx - center.x) > 1e-3f ||
        std::abs(cal.K.cy - center.y) > 1e-3f)
    {
        std::cerr << "Reconstruction did not use the recovered VP intrinsics\n";
        return 1;
    }

    DepthCalibrationFit directMetric;
    directMetric.model = MetricCalibrationModel::Affine;
    directMetric.polarity = DepthPolarity::DirectDepth;
    directMetric.scale = 1.0;
    directMetric.valid = true;
    directMetric.units = "m";
    const auto directCloud = backProjectCalibratedDepth(
        W, H, last.bgr.data(), last.rawDepth.data(),
        last.proximity.data(), cal, directMetric, {}, 1);
    if (std::abs(directCloud[0] + 0.14f) > 1e-4f ||
        std::abs(directCloud[1] - 0.16f) > 1e-4f ||
        std::abs(directCloud[2] + 2.0f) > 1e-4f)
    {
        std::cerr << "Direct metric TVF2 reconstruction mismatch\n";
        return 1;
    }
    std::cout << "All TerraVue LiveFeed TVF2 integration tests passed.\n";
    return 0;
}
