#include "number_harness.hpp"

#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace voxt {

namespace {

std::u32string decode(const std::string &s) {
    std::u32string out;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char b0 = static_cast<unsigned char>(s[i]);
        uint32_t cp = b0;
        size_t len = 1;
        if ((b0 & 0xE0) == 0xC0) {
            cp = b0 & 0x1F;
            len = 2;
        } else if ((b0 & 0xF0) == 0xE0) {
            cp = b0 & 0x0F;
            len = 3;
        } else if ((b0 & 0xF8) == 0xF0) {
            cp = b0 & 0x07;
            len = 4;
        }
        if (i + len > s.size()) len = 1, cp = b0;
        for (size_t k = 1; k < len; ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
        out.push_back(cp);
        i += len;
    }
    return out;
}

void append_utf8(std::string &out, char32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

int digit_value(char32_t c) {
    switch (c) {
        case U'零': case U'〇': return 0;
        case U'一': return 1;
        case U'二': case U'两': return 2;
        case U'三': return 3;
        case U'四': return 4;
        case U'五': return 5;
        case U'六': return 6;
        case U'七': return 7;
        case U'八': return 8;
        case U'九': return 9;
        default: return -1;
    }
}

long long unit_value(char32_t c) {
    switch (c) {
        case U'十': return 10;
        case U'百': return 100;
        case U'千': return 1000;
        case U'万': return 10000;
        default: return 0;
    }
}

bool is_numeral(char32_t c) { return digit_value(c) >= 0 || unit_value(c) > 0; }

bool is_ascii_digit(char32_t c) { return c >= U'0' && c <= U'9'; }

bool is_ascii_letter(char32_t c) { return (c >= U'A' && c <= U'Z') || (c >= U'a' && c <= U'z'); }

struct Parsed {
    size_t end = 0;           // one past the last consumed codepoint
    long long value = 0;
    bool has_ten = false;     // used 十
    bool has_big = false;     // used 百 / 千 / 万
    bool digit_string = false;  // e.g. 二零二六: digits read one by one
};

// Parses the longest well-formed Chinese numeral starting at `pos`.
// Returns false when s[pos] does not start one.
bool parse_numeral(const std::u32string &s, size_t pos, Parsed &p) {
    if (pos >= s.size() || !is_numeral(s[pos])) return false;
    size_t run_end = pos;
    bool run_has_unit = false;
    while (run_end < s.size() && is_numeral(s[run_end])) {
        if (unit_value(s[run_end]) > 0) run_has_unit = true;
        ++run_end;
    }
    if (!run_has_unit) {
        p.end = run_end;
        p.value = 0;
        for (size_t i = pos; i < run_end && i - pos < 15; ++i) p.value = p.value * 10 + digit_value(s[i]);
        p.digit_string = run_end - pos >= 2;
        return true;
    }
    long long total = 0, section = 0, last_unit = 0;
    int pending = -1;
    bool zero_seen = false;
    size_t i = pos;
    for (; i < run_end; ++i) {
        const char32_t c = s[i];
        const int d = digit_value(c);
        const long long u = unit_value(c);
        if (d >= 0) {
            if (d == 0) {
                zero_seen = true;
                if (pending > 0) break;
                pending = 0;
                continue;
            }
            if (pending > 0) break;  // two digits in a row: 两百九|一个
            pending = d;
            continue;
        }
        if (u == 10) {
            if (pending < 0) {
                if (last_unit == 10) break;
                pending = 1;  // 十一 = 1 x 10 + 1
            }
            section += pending * 10;
            pending = -1;
            last_unit = 10;
            p.has_ten = true;
        } else if (u == 100 || u == 1000) {
            if (pending <= 0) break;  // 百分之 / 千万别: no leading digit
            if (last_unit != 0 && last_unit != 10000 && last_unit <= u) break;
            section += pending * u;
            pending = -1;
            last_unit = u;
            p.has_big = true;
        } else {  // 万
            if (pending > 0) section += pending;
            pending = -1;
            if (section == 0) break;
            total += section * 10000;
            section = 0;
            last_unit = 10000;
            p.has_big = true;
        }
    }
    if (pending > 0) {
        if (!zero_seen && (last_unit == 100 || last_unit == 1000)) {
            section += pending * (last_unit / 10);  // 两百九 = 290, 两千五 = 2500
        } else if (!zero_seen && last_unit == 10000) {
            section += pending * 1000;  // 一万二 = 12000
        } else {
            section += pending;
        }
    }
    if (i == pos) return false;
    p.end = i;
    p.value = total + section;
    return true;
}

// A unit right after a 10-99 number makes the reading unambiguous.
bool unit_follows(const std::u32string &s, size_t pos) {
    while (pos < s.size() && s[pos] == U' ') ++pos;
    if (pos >= s.size()) return false;
    const char32_t c = s[pos];
    if (c == U'点') return pos + 1 >= s.size() || !is_numeral(s[pos + 1]);  // 十点五 is a decimal
    if (c == U'分') return pos + 1 < s.size() && s[pos + 1] == U'钟';
    static const std::u32string units =
        U"个页号日月年块元美岁秒天周人次条行位层楼倍张台毫度斤米小届期章节集";
    return units.find(c) != std::u32string::npos || is_ascii_letter(c) || c == U'%';
}

}  // namespace

std::string normalize_cn_numbers(const std::string &text) {
    const std::u32string s = decode(text);
    std::string out;
    out.reserve(text.size());
    size_t i = 0;
    while (i < s.size()) {
        Parsed p;
        const bool starts_ok = digit_value(s[i]) > 0 || s[i] == U'十' ||
                               (digit_value(s[i]) == 0 && i + 1 < s.size() && digit_value(s[i + 1]) >= 0);
        if (starts_ok && parse_numeral(s, i, p)) {
            bool convert = false;
            if (p.has_big) {
                convert = true;
            } else if (p.has_ten) {
                convert = p.value >= 10 && unit_follows(s, p.end);
            } else if (p.digit_string) {
                // 二零二六年 yes; 一两个 / 三四天 are rough counts, not digits.
                convert = p.end - i >= 3 && unit_follows(s, p.end);
                for (size_t k = i; k < p.end && convert; ++k) convert = s[k] != U'两';
            }
            if (convert) {
                out += std::to_string(p.value);
                i = p.end;
                continue;
            }
            for (size_t k = i; k < p.end; ++k) append_utf8(out, s[k]);
            i = p.end;
            continue;
        }
        append_utf8(out, s[i]);
        ++i;
    }
    return out;
}

bool output_numbers_supported(const std::string &input, const std::string &output, std::string *offending) {
    std::set<long long> allowed = {0};
    const std::u32string in = decode(input);
    for (size_t i = 0; i < in.size();) {
        if (is_ascii_digit(in[i])) {
            long long v = 0;
            size_t j = i;
            for (; j < in.size() && is_ascii_digit(in[j]); ++j)
                if (j - i < 15) v = v * 10 + (in[j] - U'0');
            allowed.insert(v);
            i = j;
            continue;
        }
        Parsed p;
        if (parse_numeral(in, i, p)) {
            allowed.insert(p.value);
            for (size_t k = i; k < p.end; ++k)
                if (digit_value(in[k]) >= 0) allowed.insert(digit_value(in[k]));
            i = p.end;
            continue;
        }
        if (in[i] == U'半') allowed.insert(30);
        ++i;
    }
    const std::u32string out = decode(output);
    for (size_t i = 0; i < out.size();) {
        if (!is_ascii_digit(out[i])) {
            ++i;
            continue;
        }
        long long v = 0;
        size_t j = i;
        std::string text;
        for (; j < out.size(); ++j) {
            if (is_ascii_digit(out[j])) {
                if (text.size() < 15) v = v * 10 + (out[j] - U'0');
                text.push_back(static_cast<char>(out[j]));
            } else if (out[j] == U',' && j + 1 < out.size() && is_ascii_digit(out[j + 1]) && !text.empty()) {
                continue;  // 2,500
            } else {
                break;
            }
        }
        if (!allowed.count(v)) {
            if (offending) *offending = text;
            return false;
        }
        i = j;
    }
    return true;
}

}  // namespace voxt
