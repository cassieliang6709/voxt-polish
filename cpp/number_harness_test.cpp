#include "number_harness.hpp"

#include <cstdio>
#include <string>

int main() {
    struct Case { const char *in, *want; };
    const Case norm[] = {
        {"明天上午十一点要开组会", "明天上午11点要开组会"},
        {"明天上午十点不对是十一点要跟面试官聊", "明天上午10点不对是11点要跟面试官聊"},
        {"试用版定价是两百呃不是两百九一个月", "试用版定价是200呃不是290一个月"},
        {"预算是两千说错了两千五", "预算是2000说错了2500"},
        {"一万二的预算", "12000的预算"},
        {"一百零五个人", "105个人"},
        {"一千零五十块", "1050块"},
        {"第十一页", "第11页"},
        {"先下单四十五个", "先下单45个"},
        {"二零二六年", "2026年"},
        {"十分好", "十分好"},
        {"十分钟后", "10分钟后"},
        {"十一假期", "十一假期"},
        {"千万别忘了", "千万别忘了"},
        {"百分之二十", "百分之二十"},
        {"我有两点建议", "我有两点建议"},
        {"我有一点累", "我有一点累"},
        {"等一下", "等一下"},
        {"三点开会", "三点开会"},
        {"端口八零八零", "端口八零八零"},
        {"十点五个百分点", "十点五个百分点"},
        {"十几个人", "十几个人"},
        {"三十多个", "三十多个"},
        {"最多写一两个项目", "最多写一两个项目"},
        {"三四天以后", "三四天以后"},
        {"二五二六的Spring", "二五二六的Spring"},
    };
    int fail = 0;
    for (const auto &c : norm) {
        const std::string got = voxt::normalize_cn_numbers(c.in);
        if (got != c.want) {
            std::printf("FAIL normalize %s -> %s (want %s)\n", c.in, got.c_str(), c.want);
            ++fail;
        }
    }
    struct Check { const char *in, *out; bool want; };
    const Check checks[] = {
        {"明天上午11点要开组会", "明天上午 10 点要开组会。", false},
        {"明天上午11点要开组会", "明天上午 11 点要开组会。", true},
        {"这场面试改到周四下午两点不对三点开始", "这场面试改到 3 月 14 日下午 3 点开始", false},
        {"这场面试改到周四下午两点不对三点开始", "这场面试改到周四下午 3 点开始", true},
        {"九点半开会", "9:30 开会", true},
        {"版本号是一点二呃不是一点三", "版本号是 1.3。", true},
        {"报价两千五", "报价 2,500", true},
        {"跑了一下 4090 的 FlashAttention-2", "跑了 4090 的 FlashAttention-2。", true},
        {"端口八零八零不对八零八一", "端口 8081", true},
        {"百分之二十", "20%", true},
        {"提前十分钟进房间", "提前 10 分钟进房间", true},
        {"吞吐快了很多", "吞吐快了 20%。", false},
        {"第一件事是提交文件然后是测试", "今天有几件事：\n\n1. 提交文件\n2. 测试", true},
        {"先提交然后测试", "1、提交\n2、测试", true},
        {"先提交然后测试", "提交 1.5 倍", false},
        {"先提交然后测试", "共 3. 个", false},
        {"dinner reservation for Friday at 7:30 pm for four people", "dinner reservation for Friday at 7:30 pm for 4 people.", true},
        {"held the last batch for three days", "held the last batch for 3 days.", true},
        {"twenty-five dollars and two hundred and fifty items", "$25 and 250 items.", true},
        {"meet at seven thirty or half past eight", "meet at 7:30 or 8:30.", true},
        {"in the third quarter", "in Q3.", true},
        {"check before Friday", "check 4 Friday.", false},
        {"someone called", "1 person called.", false},
        {"reservation for four people", "reservation for 5 people.", false},
        {"twenty-five dollars", "5 dollars.", false},
        {"早上七点五十准时集合", "早上 7 点半准时集合。", false},
        {"早上七点五十准时集合", "早上七点半准时集合。", false},
        {"上午十点二十开会", "上午十点半开会。", false},
        {"早上七点半准时集合", "早上 7 点半准时集合。", true},
        {"早上 7:30 准时集合", "早上 7 点半准时集合。", true},
        {"早上七点三十准时集合", "早上 7 点半准时集合。", true},
        {"你几点半到", "你几点半到？", true},
        {"采购预算从二十万调到了二十四万", "采购预算从 20 万调到了 24 万。", true},
        {"采购预算从二十万调到了二十四万", "采购预算从 25 万调到了 24 万。", false},
        {"折后十万零两千块", "折后 10.2 万元。", true},
        {"超过千分之十的部分赔付", "超过 1% 的部分赔付。", true},
        {"转化率只有千分之四点五", "转化率只有 0.45%。", true},
        {"费率只要千分之一点五", "费率只要 0.15%。", true},
        {"可以申请降到千分之二点五", "可以申请降到 0.25%。", true},
    };
    for (const auto &c : checks) {
        std::string bad;
        const bool got = voxt::output_numbers_supported(c.in, c.out, &bad);
        if (got != c.want) {
            std::printf("FAIL check in=%s out=%s got=%d bad=%s\n", c.in, c.out, got, bad.c_str());
            ++fail;
        }
    }
    std::printf("%s: %d failures\n", fail ? "FAILED" : "OK", fail);
    return fail ? 1 : 0;
}
