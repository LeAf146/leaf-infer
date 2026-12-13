#include "json.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>

using namespace leaf::json;

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        std::ifstream input(argv[i], std::ios::binary);
        if (!input) { std::cerr << "Cannot open " << argv[i] << '\n'; return 1; }
        const std::string text((std::istreambuf_iterator<char>(input)), {});
        try {
            if (!std::holds_alternative<Value::Object>(parse(text).data)) return 1;
        } catch (const ParseError& error) {
            std::cerr << argv[i] << ": " << error.what() << '\n';
            return 1;
        }
    }
    const auto parsed = parse(R"({"a":[null,true,false,-9223372036854775808,18446744073709551615,1.25e2,"\uD83D\uDE00","\u0000","汉"],"empty":{}})");
    const auto& obj = std::get<Value::Object>(parsed.data);
    const auto& a = std::get<Value::Array>(obj.at("a").data);
    if (a.size() != 9 || !std::holds_alternative<std::nullptr_t>(a[0].data) ||
        !std::get<bool>(a[1].data) || std::get<bool>(a[2].data) ||
        std::get<std::int64_t>(a[3].data) != std::numeric_limits<std::int64_t>::min() ||
        std::get<std::uint64_t>(a[4].data) != std::numeric_limits<std::uint64_t>::max() ||
        std::get<double>(a[5].data) != 125.0 ||
        std::get<std::string>(a[6].data) != "\xf0\x9f\x98\x80" ||
        std::get<std::string>(a[7].data) != std::string(1, '\0') ||
        std::get<std::string>(a[8].data) != "汉" ||
        !std::get<Value::Object>(obj.at("empty").data).empty()) return 1;
    const auto rejects = [](std::string_view text, Limits limits = {}) {
        try { (void)parse(text, limits); }
        catch (const ParseError& error) { return error.offset() <= text.size(); }
        std::cerr << "Unexpectedly accepted JSON: " << text << '\n';
        return false;
    };
    for (const std::string_view input : {"", "[1,]", "{\"x\":1,}", "{\"x\":", "tru",
            "true false", "[01]", "1.", "-", "1e+", "1e309", "18446744073709551616",
            "-9223372036854775809", R"({"x":1,"\u0078":2})", "\"a\n\"", R"("\q")",
            R"("\uDC00")", R"("\uD800\u1234")", R"("\u0G00")", "\"\xe0\x80\x80\"",
            "\"\xf4\x90\x80\x80\"", "\"\xed\xa0\x80\"", "\"\xe2\x82", "\"\xe2x\""}) {
        if (!rejects(input)) return 1;
    }
    if (!rejects(std::string_view("null\0", 5)) ||
        !rejects("null", {.max_bytes = 3}) || !rejects("[0]", {.max_nodes = 1}) ||
        !rejects("[[]]", {.max_depth = 1}) ||
        !rejects(std::string(129, '['), {.max_depth = 1000})) return 1;
    (void)parse("[0]", {.max_bytes = 3, .max_nodes = 2, .max_depth = 1});
}
