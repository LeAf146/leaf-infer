#include "json.h"

#include <charconv>
#include <utility>

namespace leaf::json {

ParseError::ParseError(std::size_t offset, const char* reason)
    : std::runtime_error("JSON byte " + std::to_string(offset) + ": " + reason), offset_(offset) {}

namespace {
class Parser {
public:
    Parser(std::string_view input, Limits limits) : input_(input), limits_(limits) {}

    Value run() {
        if (input_.size() > limits_.max_bytes) fail("input too large");
        auto result = value(0);
        space();
        if (pos_ != input_.size()) fail("trailing data");
        return result;
    }

private:
    [[noreturn]] void fail(const char* message) const { throw ParseError(pos_, message); }
    char peek() const { return pos_ == input_.size() ? '\0' : input_[pos_]; }
    bool take(char c) {
        if (pos_ == input_.size() || input_[pos_] != c) return false;
        ++pos_;
        return true;
    }
    void expect(char c) { if (!take(c)) fail("unexpected character"); }
    unsigned char byte() {
        if (pos_ == input_.size()) fail("unexpected end of input");
        return static_cast<unsigned char>(input_[pos_++]);
    }
    void space() {
        while (peek() == ' ' || peek() == '\t' || peek() == '\r' || peek() == '\n') ++pos_;
    }
    void literal(std::string_view text) { for (char c : text) expect(c); }
    static bool digit(char c) { return c >= '0' && c <= '9'; }
    void digits() {
        if (!digit(peek())) fail("expected digit");
        do { ++pos_; } while (digit(peek()));
    }
    template<class T>
    T convert(std::string_view text) {
        T n{};
        const auto end = text.data() + text.size();
        const auto [ptr, error] = std::from_chars(text.data(), end, n);
        if (error != std::errc{} || ptr != end) fail("number out of range");
        return n;
    }
    Value number() {
        const auto start = pos_;
        const bool negative = take('-');
        if (!take('0')) digits();
        bool real = take('.');
        if (real) digits();
        if (take('e') || take('E')) {
            real = true;
            if (!take('+')) take('-');
            digits();
        }
        const auto text = input_.substr(start, pos_ - start);
        if (real) return {convert<double>(text)};
        if (negative) return {convert<std::int64_t>(text)};
        return {convert<std::uint64_t>(text)};
    }

    std::uint32_t hex4() {
        std::uint32_t result = 0;
        for (int i = 0; i < 4; ++i) {
            const auto c = byte();
            result *= 16;
            if (c >= '0' && c <= '9') result += c - '0';
            else if (c >= 'a' && c <= 'f') result += c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') result += c - 'A' + 10;
            else fail("invalid hexadecimal escape");
        }
        return result;
    }
    static void append_utf8(std::string& out, std::uint32_t cp) {
        const auto append = [&](std::uint32_t b) { out.push_back(static_cast<char>(b)); };
        if (cp <= 0x7f) { append(cp); return; }
        if (cp <= 0x7ff) append(0xc0 | (cp >> 6));
        else if (cp <= 0xffff) append(0xe0 | (cp >> 12));
        else {
            append(0xf0 | (cp >> 18));
            append(0x80 | ((cp >> 12) & 0x3f));
        }
        if (cp > 0x7ff) append(0x80 | ((cp >> 6) & 0x3f));
        append(0x80 | (cp & 0x3f));
    }
    void unicode_escape(std::string& out) {
        auto cp = hex4();
        if (cp >= 0xd800 && cp <= 0xdbff) {
            expect('\\'); expect('u');
            const auto low = hex4();
            if (low < 0xdc00 || low > 0xdfff) fail("invalid surrogate pair");
            cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
        } else if (cp >= 0xdc00 && cp <= 0xdfff) fail("unpaired surrogate");
        append_utf8(out, cp);
    }
    void raw_utf8(std::string& out, unsigned char first) {
        const auto start = pos_ - 1;
        std::uint32_t cp;
        std::uint32_t minimum;
        int remaining;
        if (first >= 0xc2 && first <= 0xdf) { cp = first & 0x1f; minimum = 0x80; remaining = 1; }
        else if (first >= 0xe0 && first <= 0xef) { cp = first & 0xf; minimum = 0x800; remaining = 2; }
        else if (first >= 0xf0 && first <= 0xf4) { cp = first & 7; minimum = 0x10000; remaining = 3; }
        else fail("invalid UTF-8 lead byte");
        while (remaining-- > 0) {
            auto next = byte();
            if ((next & 0xc0) != 0x80) fail("invalid UTF-8 continuation byte");
            cp = (cp << 6) | (next & 0x3f);
        }
        if (cp < minimum || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) fail("invalid UTF-8 scalar");
        out.append(input_.substr(start, pos_ - start));
    }
    std::string string() {
        expect('"');
        std::string out;
        while (!take('"')) {
            const auto c = byte();
            if (c < 0x20) fail("unescaped control character");
            if (c >= 0x80) { raw_utf8(out, c); continue; }
            if (c != '\\') { out.push_back(static_cast<char>(c)); continue; }
            switch (const auto escaped = byte()) {
            case '"': case '\\': case '/': out.push_back(static_cast<char>(escaped)); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': unicode_escape(out); break;
            default: fail("invalid string escape");
            }
        }
        return out;
    }
    Value value(std::size_t depth) {
        space();
        if (nodes_ >= limits_.max_nodes) fail("too many values");
        ++nodes_;
        switch (peek()) {
        case 'n': literal("null"); return {};
        case 't': literal("true"); return {true};
        case 'f': literal("false"); return {false};
        case '"': return {string()};
        case '[': case '{':
            if (depth >= limits_.max_depth || depth >= 128) fail("nesting too deep");
            if (take('[')) return array(depth + 1);
            expect('{');
            return object(depth + 1);
        default:
            if (peek() == '-' || digit(peek())) return number();
            fail("expected value");
        }
    }
    Value array(std::size_t depth) {
        Value::Array out;
        space();
        if (take(']')) return {std::move(out)};
        do { out.push_back(value(depth)); space(); } while (take(','));
        expect(']');
        return {std::move(out)};
    }
    Value object(std::size_t depth) {
        Value::Object out;
        space();
        if (take('}')) return {std::move(out)};
        do {
            space();
            auto key = string();
            if (out.contains(key)) fail("duplicate object key");
            space();
            expect(':');
            out.emplace(std::move(key), value(depth));
            space();
        } while (take(','));
        expect('}');
        return {std::move(out)};
    }

    std::string_view input_;
    Limits limits_;
    std::size_t pos_ = 0;
    std::size_t nodes_ = 0;
};
} // namespace

Value parse(std::string_view input, Limits limits) { return Parser(input, limits).run(); }

} // namespace leaf::json
