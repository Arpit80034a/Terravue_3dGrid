#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct LiveFrame
{
    int width = 0;
    int height = 0;
    float inferenceMilliseconds = 0.0f;
    float framesPerSecond = 0.0f;
    std::vector<std::uint8_t> bgr;
    std::vector<std::uint8_t> proximity;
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
    bool hasNewFrame_ = false;
    bool hasReceivedFrame_ = false;
    bool connecting_ = false;
    bool connected_ = false;
    bool winsockStarted_ = false;
    long long retryAtMilliseconds_ = 0;
};
