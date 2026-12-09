#pragma once

#include <cstdint>
#include <string>
#include <vector>

constexpr std::uint32_t LiveFeedMetricDepthFlag = 0x80000000u;

struct LiveFrame
{
    int width = 0;
    int height = 0;
    std::uint64_t inferenceId = 0;
    double captureTimestampMs = 0.0;
    double inferenceTimestampMs = 0.0;
    float inferenceMilliseconds = 0.0f;
    float framesPerSecond = 0.0f;
    float rawMin = 0.0f;
    float rawMax = 0.0f;
    std::uint32_t normMode = 0;
    bool rawIsMetricDepth = false;
    bool isNewInference = true;
    bool hasRawDepth = false;
    std::vector<std::uint8_t> bgr;
    std::vector<std::uint8_t> proximity;
    std::vector<float> rawDepth;
};

class LiveFeed
{
public:
    LiveFeed() = default;
    ~LiveFeed();
    LiveFeed(const LiveFeed&) = delete;
    LiveFeed& operator=(const LiveFeed&) = delete;

    bool start(const std::string& host = "127.0.0.1",
               unsigned short port = 55372);
    void update();
    void stop();
    bool takeLatest(LiveFrame& frame);
    const std::string& status() const { return status_; }

private:
    void connectToWorker();
    void disconnect(const std::string& reason);
    void receiveAvailable();
    void parseFrames();

    std::uintptr_t socket_ = static_cast<std::uintptr_t>(-1);
    std::string host_ = "127.0.0.1";
    unsigned short port_ = 55372;
    std::string status_ = "Depth worker not connected";
    std::vector<char> receiveBuffer_;
    LiveFrame latestFrame_;
    std::uint64_t lastInferenceId_ = 0;
    bool hasNewFrame_ = false;
    bool hasReceivedFrame_ = false;
    bool connecting_ = false;
    bool connected_ = false;
    bool winsockStarted_ = false;
    long long retryAtMilliseconds_ = 0;
};
