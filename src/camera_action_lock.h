#pragma once

#include <cerrno>
#include <filesystem>
#include <stdexcept>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

class CameraActionLock {
public:
    explicit CameraActionLock(const std::filesystem::path& data)
    {
        fd_ = open((data / ".collector/camera-actions.lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
        if (fd_ < 0) throw std::runtime_error("Cannot open camera-actions.lock");
        int status;
        do {
            status = flock(fd_, LOCK_EX);
        } while (status < 0 && errno == EINTR);
        if (status < 0) {
            close(fd_);
            throw std::runtime_error("Cannot acquire camera-actions.lock");
        }
    }
    ~CameraActionLock() { close(fd_); }
    CameraActionLock(const CameraActionLock&) = delete;
    CameraActionLock& operator=(const CameraActionLock&) = delete;
private:
    int fd_;
};
