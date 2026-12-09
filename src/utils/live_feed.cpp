#include "live_feed.h"

#include <winsock2.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <limits>
#include <utility>

namespace
{
constexpr std::uintptr_t invalidSocket =
    static_cast<std::uintptr_t>(-1);

long long nowMilliseconds()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::uint32_t readU32(const char* bytes)
{
    const auto* value = reinterpret_cast<const unsigned char*>(bytes);
    return static_cast<std::uint32_t>(value[0]) |
           (static_cast<std::uint32_t>(value[1]) << 8) |
           (static_cast<std::uint32_t>(value[2]) << 16) |
           (static_cast<std::uint32_t>(value[3]) << 24);
}

std::uint64_t readU64(const char* bytes)
{
    const auto* value = reinterpret_cast<const unsigned char*>(bytes);
    std::uint64_t result = 0;
    for (int i = 0; i < 8; ++i)
        result |= static_cast<std::uint64_t>(value[i]) << (8 * i);
    return result;
}

float readFloat(const char* bytes)
{
    float value = 0.0f;
    std::memcpy(&value, bytes, sizeof(value));
    return value;
}

double readDouble(const char* bytes)
{
    double value = 0.0;
    std::memcpy(&value, bytes, sizeof(value));
    return value;
}
} // namespace

LiveFeed::~LiveFeed()
{
    stop();
}

bool LiveFeed::start(const std::string& host, unsigned short port)
{
    if (winsockStarted_)
        return true;
    WSADATA data{};
    const int result = WSAStartup(MAKEWORD(2, 2), &data);
    if (result != 0)
    {
        status_ = "Winsock startup failed: " + std::to_string(result);
        return false;
    }
    winsockStarted_ = true;
    host_ = host;
    port_ = port;
    status_ = "Waiting for run_terravue.ps1 depth worker...";
    return true;
}

void LiveFeed::update()
{
    if (!winsockStarted_)
        return;
    if (socket_ == invalidSocket)
    {
        if (nowMilliseconds() >= retryAtMilliseconds_)
            connectToWorker();
        return;
    }

    if (connecting_)
    {
        fd_set writable;
        fd_set exceptional;
        FD_ZERO(&writable);
        FD_ZERO(&exceptional);
        const SOCKET handle = static_cast<SOCKET>(socket_);
        FD_SET(handle, &writable);
        FD_SET(handle, &exceptional);
        timeval timeout{};
        const int ready = select(0, nullptr, &writable, &exceptional, &timeout);
        if (ready == SOCKET_ERROR)
        {
            disconnect("Socket connection check failed.");
            return;
        }
        if (ready == 0)
            return;

        int error = 0;
        int length = sizeof(error);
        if (getsockopt(handle, SOL_SOCKET, SO_ERROR,
                       reinterpret_cast<char*>(&error), &length) == SOCKET_ERROR ||
            error != 0)
        {
            disconnect("Depth worker connection failed; retrying...");
            return;
        }
        connecting_ = false;
        connected_ = true;
        const BOOL noDelay = TRUE;
        setsockopt(handle, IPPROTO_TCP, TCP_NODELAY,
                   reinterpret_cast<const char*>(&noDelay), sizeof(noDelay));
        status_ = "Worker connected; waiting for the first depth frame...";
    }

    if (connected_)
        receiveAvailable();
}

void LiveFeed::connectToWorker()
{
    SOCKET handle = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (handle == INVALID_SOCKET)
    {
        status_ = "Cannot create local stream socket.";
        retryAtMilliseconds_ = nowMilliseconds() + 1000;
        return;
    }

    u_long nonBlocking = 1;
    if (ioctlsocket(handle, FIONBIO, &nonBlocking) == SOCKET_ERROR)
    {
        closesocket(handle);
        status_ = "Cannot enable non-blocking local stream.";
        retryAtMilliseconds_ = nowMilliseconds() + 1000;
        return;
    }

    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(port_);
    address.sin_addr.s_addr = inet_addr(host_.c_str());
    if (address.sin_addr.s_addr == INADDR_NONE)
    {
        closesocket(handle);
        status_ = "Invalid local depth-worker address.";
        retryAtMilliseconds_ = nowMilliseconds() + 1000;
        return;
    }

    const int result = connect(handle, reinterpret_cast<sockaddr*>(&address),
                               sizeof(address));
    if (result == 0)
    {
        socket_ = static_cast<std::uintptr_t>(handle);
        connected_ = true;
        const BOOL noDelay = TRUE;
        setsockopt(handle, IPPROTO_TCP, TCP_NODELAY,
                   reinterpret_cast<const char*>(&noDelay), sizeof(noDelay));
        status_ = "Worker connected; waiting for the first depth frame...";
    }
    else
    {
        const int error = WSAGetLastError();
        if (error == WSAEWOULDBLOCK || error == WSAEINPROGRESS)
        {
            socket_ = static_cast<std::uintptr_t>(handle);
            connecting_ = true;
        }
        else
        {
            closesocket(handle);
            status_ = "Waiting for run_terravue.ps1 depth worker...";
            retryAtMilliseconds_ = nowMilliseconds() + 500;
        }
    }
}

void LiveFeed::disconnect(const std::string& reason)
{
    if (socket_ != invalidSocket)
    {
        const SOCKET handle = static_cast<SOCKET>(socket_);
        shutdown(handle, SD_BOTH);
        closesocket(handle);
    }
    socket_ = invalidSocket;
    connecting_ = false;
    connected_ = false;
    receiveBuffer_.clear();
    hasReceivedFrame_ = false;
    lastInferenceId_ = 0;
    status_ = reason;
    retryAtMilliseconds_ = nowMilliseconds() + 500;
}

void LiveFeed::receiveAvailable()
{
    std::array<char, 65536> bytes{};
    const SOCKET handle = static_cast<SOCKET>(socket_);
    while (true)
    {
        const int received = recv(handle, bytes.data(),
                                 static_cast<int>(bytes.size()), 0);
        if (received > 0)
        {
            receiveBuffer_.insert(receiveBuffer_.end(), bytes.begin(),
                                  bytes.begin() + received);
            if (!hasReceivedFrame_)
                status_ = "Receiving camera and relative-depth frames...";
            parseFrames();
            if (!connected_)
                return;
            continue;
        }
        if (received == 0)
        {
            disconnect("Depth worker disconnected; reconnecting...");
            return;
        }

        const int error = WSAGetLastError();
        if (error == WSAEWOULDBLOCK)
            return;
        disconnect("Depth stream read failed; reconnecting...");
        return;
    }
}

void LiveFeed::parseFrames()
{
    constexpr std::size_t v1HeaderSize = 20;
    constexpr std::size_t v2HeaderSize = 56;
    while (receiveBuffer_.size() >= v1HeaderSize)
    {
        const char* header = receiveBuffer_.data();
        const bool isV1 = std::memcmp(header, "TVF1", 4) == 0;
        const bool isV2 = std::memcmp(header, "TVF2", 4) == 0;
        if (!isV1 && !isV2)
        {
            disconnect("Depth worker sent an invalid frame header.");
            return;
        }
        const std::size_t headerSize = isV2 ? v2HeaderSize : v1HeaderSize;
        if (receiveBuffer_.size() < headerSize)
            return;

        const std::uint32_t width = readU32(header + 4);
        const std::uint32_t height = readU32(header + 8);
        const std::uint64_t pixelCount =
            static_cast<std::uint64_t>(width) * height;
        if (width < 16 || height < 16 || width > 1920 || height > 1080 ||
            pixelCount > 1920ull * 1080ull)
        {
            disconnect("Depth worker frame dimensions are invalid.");
            return;
        }

        const std::size_t rgbBytes = static_cast<std::size_t>(pixelCount) * 3;
        const std::size_t proxBytes = static_cast<std::size_t>(pixelCount);
        const std::size_t rawBytes = isV2
            ? static_cast<std::size_t>(pixelCount) * sizeof(float) : 0;
        const std::size_t packetSize = headerSize + rgbBytes + proxBytes + rawBytes;
        if (receiveBuffer_.size() < packetSize)
            return;

        LiveFrame frame;
        frame.width = static_cast<int>(width);
        frame.height = static_cast<int>(height);
        if (isV2)
        {
            frame.inferenceId = readU64(header + 12);
            frame.captureTimestampMs = readDouble(header + 20);
            frame.inferenceTimestampMs = readDouble(header + 28);
            frame.inferenceMilliseconds = readFloat(header + 36);
            frame.framesPerSecond = readFloat(header + 40);
            frame.rawMin = readFloat(header + 44);
            frame.rawMax = readFloat(header + 48);
            const std::uint32_t encodedMode = readU32(header + 52);
            frame.rawIsMetricDepth =
                (encodedMode & LiveFeedMetricDepthFlag) != 0;
            frame.normMode = encodedMode & ~LiveFeedMetricDepthFlag;
            frame.hasRawDepth = true;
            frame.isNewInference =
                (frame.inferenceId > 0 && frame.inferenceId != lastInferenceId_);
            if (frame.isNewInference)
                lastInferenceId_ = frame.inferenceId;
        }
        else
        {
            frame.inferenceMilliseconds = readFloat(header + 12);
            frame.framesPerSecond = readFloat(header + 16);
            frame.hasRawDepth = false;
            frame.isNewInference = true;
        }

        frame.bgr.assign(receiveBuffer_.begin() + headerSize,
                         receiveBuffer_.begin() + headerSize + rgbBytes);
        frame.proximity.assign(
            receiveBuffer_.begin() + headerSize + rgbBytes,
            receiveBuffer_.begin() + headerSize + rgbBytes + proxBytes);
        if (isV2)
        {
            frame.rawDepth.resize(static_cast<std::size_t>(pixelCount));
            std::memcpy(frame.rawDepth.data(),
                        receiveBuffer_.data() + headerSize + rgbBytes + proxBytes,
                        rawBytes);
        }

        latestFrame_ = std::move(frame);
        hasNewFrame_ = true;
        hasReceivedFrame_ = true;
        status_ = "Streaming";
        receiveBuffer_.erase(receiveBuffer_.begin(),
                             receiveBuffer_.begin() + packetSize);
    }
}

bool LiveFeed::takeLatest(LiveFrame& frame)
{
    if (!hasNewFrame_)
        return false;
    frame = std::move(latestFrame_);
    hasNewFrame_ = false;
    return true;
}

void LiveFeed::stop()
{
    if (socket_ != invalidSocket)
    {
        const SOCKET handle = static_cast<SOCKET>(socket_);
        shutdown(handle, SD_BOTH);
        closesocket(handle);
        socket_ = invalidSocket;
    }
    connecting_ = false;
    connected_ = false;
    if (winsockStarted_)
    {
        WSACleanup();
        winsockStarted_ = false;
    }
}
