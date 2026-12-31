#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/sendfile.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

struct TcpPackReq { int32_t layer; int32_t flags; uint64_t offset; uint64_t length; };

static bool recv_all(int fd, void* buf, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::recv(fd, p + got, n - got, 0);
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

static bool send_all(int fd, const void* buf, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (w <= 0) return false;
        sent += static_cast<size_t>(w);
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "Usage: %s <pack_dir> <port>\n", argv[0]); return 1; }
    std::string dir = argv[1];
    int port = std::atoi(argv[2]);
    std::vector<int> fds(40, -1);
    uint64_t layer0_sz = 0;
    for (int il = 0; il < 40; ++il) {
        char p[512];
        std::snprintf(p, sizeof(p), "%s/hot-%02d.bin", dir.c_str(), il);
        fds[il] = ::open(p, O_RDONLY);
        if (fds[il] < 0) { std::perror(p); return 1; }
        if (il == 0) { struct stat st{}; ::fstat(fds[0], &st); layer0_sz = static_cast<uint64_t>(st.st_size); }
    }
    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_port = htons(port); addr.sin_addr.s_addr = INADDR_ANY;
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) { std::perror("bind"); return 1; }
    if (::listen(srv, 64) != 0) { std::perror("listen"); return 1; }
    std::printf("[tcp_pack_srv_sf] Zero-Copy sendfile Listening on 0.0.0.0:%d dir=%s layer0=%llu B\n", port, dir.c_str(), (unsigned long long)layer0_sz);
    std::fflush(stdout);
    while (true) {
        int cfd = ::accept(srv, nullptr, nullptr);
        if (cfd < 0) continue;
        constexpr int kSendBufBytes = 32 * 1024 * 1024;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        ::setsockopt(cfd, SOL_SOCKET, SO_SNDBUF, &kSendBufBytes, sizeof(kSendBufBytes));
        std::thread([cfd, &fds, layer0_sz]() {
            TcpPackReq req{};
            while (recv_all(cfd, &req, sizeof(req))) {
                if (req.layer == -1) {
                    if (!send_all(cfd, &layer0_sz, sizeof(layer0_sz))) break;
                    continue;
                }
                if (req.layer < 0 || req.layer >= 40) break;
                off_t off = static_cast<off_t>(req.offset);
                size_t rem = static_cast<size_t>(req.length);
                bool ok = true;
                while (rem > 0) {
                    ssize_t w = ::sendfile(cfd, fds[req.layer], &off, rem);
                    if (w <= 0) { ok = false; break; }
                    rem -= static_cast<size_t>(w);
                }
                if (!ok) break;
            }
            ::close(cfd);
        }).detach();
    }
    return 0;
}
