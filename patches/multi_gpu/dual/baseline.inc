// DeepSeekの実ルーターが決めたtop-kを2群に分け、次群の重みを他方の3090に先読みする。
// 1モデル・1要求のベンチ専用。prefillと比較用CPUモードは元のggmlで計算する。
#define q397_strata_host_mmid_r117 legacy_adapter
#include "adapter.cu"
#undef q397_strata_host_mmid_r117
#include <future>
#include <sys/mman.h>

namespace {
const volatile unsigned char *mode_address() {
    const int fd=open("schedule.byte",O_RDONLY);
    if(fd<0) throw std::runtime_error("missing schedule");
    void *p=mmap(nullptr,1,PROT_READ,MAP_SHARED,fd,0);
    close(fd);
    if(p==MAP_FAILED) throw std::runtime_error("schedule mmap failed");
    return static_cast<const volatile unsigned char*>(p);
}

struct Routed {
    Adapter a{0}, b{1};
    size_t calls[5]{};
    ~Routed() { fprintf(stderr,"ROUTED serial=%zu overlap=%zu\n",calls[1],calls[2]); }

    void run(ggml_tensor* dst,int mode) {
        transfer_mode=mode;
        validate(dst);
        const auto *w=dst->src[0];
        const auto *ids=dst->src[2];
        const auto layout=deepseek_dram_r103::make_entry_layout(1,ids->ne[0],dst->src[1]->ne[1]);
        std::array<int32_t,kMaxEntries> selected{};
        std::array<std::vector<size_t>,2> entries;
        for(size_t row=0;row<layout.output_rows;++row) {
            memcpy(&selected[row],static_cast<const char*>(ids->data)+row*ids->nb[0],sizeof(int32_t));
            if(selected[row]<0 || selected[row]>=w->ne[2]) throw std::runtime_error("invalid expert");
            // 同じExpertは同じカード。ヒット済みの重みの二重保持を避ける。
            entries[(selected[row]%4)==0 ? 0 : 1].push_back(row);
        }
        Adapter *cards[]={&a,&b};
        const int first=calls[mode]++%2;
        const int second=1-first;
        auto receive=[&] {
            Adapter &card=*cards[second];
            check(cudaSetDevice(card.device));
            for(auto row:entries[second]) {
                const char *weight=static_cast<const char*>(w->data)+selected[row]*w->nb[2];
                card.resident(weight,card.copy);
            }
        };
        auto execute=[&](int owner) {
            if(entries[owner].empty()) return;
            Adapter &card=*cards[owner];
            card.execute_entries(dst,layout,selected,entries[owner]);
            for(auto row:entries[owner]) {
                const size_t width=dst->ne[0];
                memcpy(static_cast<float*>(dst->data)+row*width,card.host_output+row*width,width*sizeof(float));
            }
        };
        // 2群が独立している間だけ先読み。次群を実行する前にslot情報の公開を待つ。
        if( !entries[first].empty() && !entries[second].empty()) {
            auto next=std::async(std::launch::async,receive);
            execute(first);
            next.get();
        } else {
            execute(first);
            receive();
        }
        execute(second);
        // 区間ごとにホストコピーとDMAの回数を分ける。記録はノードあたり1回だけ。
        static size_t nodes=0;
        if(++nodes%21==0) {
            fprintf(stderr,"DMA_COUNTS %zu %llu %llu %llu %llu\n",nodes,
                counts.misses.load(),counts.direct.load(),counts.promotions.load(),counts.staging.load());
        }
    }
};
}
