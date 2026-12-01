#pragma once

// Deterministic number handling around the polish model.
//
// The 0.6B model sometimes rewrites Chinese numerals wrongly (上午十一点 ->
// 10 点) or invents numbers (a date that was never spoken). The harness
// converts unambiguous Chinese numerals to Arabic digits before the model
// sees the text, and rejects outputs that contain numbers the input never
// mentioned.

#include <string>

namespace voxt {

// Rewrites Chinese numerals that are unambiguous to Arabic digits:
// - numbers with 百/千/万 (两百九 -> 290, 一万二 -> 12000);
// - 10-99 written with 十 when a unit follows (十一点 -> 11点, 四十五个 -> 45个);
// - digit strings followed by a unit (二零二六年 -> 2026年).
// Values below 10 and idioms (十分好, 千万别, 百分之) are left alone.
std::string normalize_cn_numbers(const std::string &text);

// True when every number written in `output` also appears in `input`, either
// as digits or as a Chinese numeral. On false, `offending` (if non-null)
// receives the first unsupported number.
bool output_numbers_supported(const std::string &input, const std::string &output,
                              std::string *offending = nullptr);

}  // namespace voxt
