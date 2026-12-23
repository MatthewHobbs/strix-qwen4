#include "server/http_server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strix {

// In-flight generations, reported by GET /slots (Bearer-authenticated) to
// read-only stall watchers: one entry per active chat completion, n_decoded
// advanced per token. An idle server reports an empty array.
class GenRegistry {
public:
    void begin(uint64_t seq) {
        std::lock_guard<std::mutex> lk(mtx_);
        entries_.push_back({seq, 0});
    }

    void progress(uint64_t seq) {
        std::lock_guard<std::mutex> lk(mtx_);
        for (auto& e : entries_) {
            if (e.seq == seq) { ++e.n_decoded; return; }
        }
    }

    void end(uint64_t seq) {
        std::lock_guard<std::mutex> lk(mtx_);
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].seq == seq) { entries_.erase(entries_.begin() + i); return; }
        }
    }

    std::string slots_json() const {
        std::lock_guard<std::mutex> lk(mtx_);
        std::string out = "[";
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (i) out += ",";
            out += "{\"id\":" + std::to_string(entries_[i].seq)
                 + ",\"id_task\":\"chat\",\"is_processing\":true"
                 + ",\"n_decoded\":" + std::to_string(entries_[i].n_decoded) + "}";
        }
        return out + "]";
    }

private:
    struct Entry { uint64_t seq; uint64_t n_decoded; };
    mutable std::mutex mtx_;
    std::vector<Entry> entries_;
};

// Removes a registry entry on scope exit, including early returns.
struct GenGuard {
    GenRegistry& reg;
    uint64_t seq;
    GenGuard(GenRegistry& r, uint64_t s) : reg(r), seq(s) {}
    ~GenGuard() { reg.end(seq); }
};

namespace {

static std::atomic<bool> g_server_stop{false};

static void handle_sigint(int) {
    g_server_stop.store(true);
}

// ============================================================================
// Minimal RFC 8259 JSON Value, Parser & Serializer (zero external deps!)
// ============================================================================
struct JsonValue {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ };
    Type type = J_NULL;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<JsonValue> arr;
    std::vector<std::string> obj_keys;
    std::vector<JsonValue> obj_vals;

    void obj_clear() { obj_keys.clear(); obj_vals.clear(); }
    void obj_add(std::string k, JsonValue v) {
        obj_keys.push_back(std::move(k));
        obj_vals.push_back(std::move(v));
    }

    bool is_null() const { return type == J_NULL; }
    bool is_bool() const { return type == J_BOOL; }
    bool is_num()  const { return type == J_NUM; }
    bool is_str()  const { return type == J_STR; }
    bool is_arr()  const { return type == J_ARR; }
    bool is_obj()  const { return type == J_OBJ; }

    const JsonValue* get(std::string_view key) const {
        if (type != J_OBJ) return nullptr;
        for (size_t i = 0; i < obj_keys.size(); ++i) {
            if (obj_keys[i] == key) return &obj_vals[i];
        }
        return nullptr;
    }

    static void append_escaped(std::string& out, std::string_view s) {
        out.push_back('"');
        for (size_t i = 0; i < s.size(); ++i) {
            unsigned char c = (unsigned char)s[i];
            switch (c) {
                case '"':  out.append("\\\"", 2); break;
                case '\\': out.append("\\\\", 2); break;
                case '\b': out.append("\\b", 2);  break;
                case '\f': out.append("\\f", 2);  break;
                case '\n': out.append("\\n", 2);  break;
                case '\r': out.append("\\r", 2);  break;
                case '\t': out.append("\\t", 2);  break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        snprintf(buf, sizeof(buf), "\\u%04x", (unsigned int)c);
                        out.append(buf, 6);
                    } else {
                        out.push_back((char)c);
                    }
                    break;
            }
        }
        out.push_back('"');
    }

    static std::string escape_str(std::string_view s) {
        std::string out;
        out.reserve(s.size() + 8);
        append_escaped(out, s);
        return out;
    }

    std::string dump() const {
        switch (type) {
            case J_NULL: return "null";
            case J_BOOL: return bval ? "true" : "false";
            case J_NUM: {
                if (!std::isfinite(nval)) return "null";
                if (std::floor(nval) == nval && std::fabs(nval) < 1e15) {
                    return std::to_string((long long)nval);
                }
                char buf[64];
                snprintf(buf, sizeof(buf), "%.10g", nval);
                return std::string(buf);
            }
            case J_STR: return escape_str(sval);
            case J_ARR: {
                std::string out = "[";
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (i) out.push_back(',');
                    out += arr[i].dump();
                }
                out.push_back(']');
                return out;
            }
            case J_OBJ: {
                std::string out = "{";
                for (size_t i = 0; i < obj_keys.size(); ++i) {
                    if (i) out.push_back(',');
                    out += escape_str(obj_keys[i]);
                    out.push_back(':');
                    out += obj_vals[i].dump();
                }
                out.push_back('}');
                return out;
            }
        }
        return "null";
    }
};

static void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}

    bool parse(JsonValue& out) {
        skip_ws();
        if (!parse_value(out)) return false;
        skip_ws();
        return pos_ == s_.size();
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            pos_++;
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > s_.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(10 + c - 'A');
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        pos_++;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                char e = s_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        // Handle UTF-16 surrogate pair
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 6 <= s_.size()
                            && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            size_t save = pos_;
                            pos_ += 2;
                            uint32_t lo = 0;
                            if (parse_hex4(lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            } else {
                                pos_ = save;
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_value(JsonValue& out) {
        skip_ws();
        if (pos_ >= s_.size()) return false;
        char c = s_[pos_];
        if (c == '"') {
            out.type = JsonValue::J_STR;
            return parse_string(out.sval);
        }
        if (c == '{') {
            out.type = JsonValue::J_OBJ;
            out.obj_clear();
            pos_++;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == '}') { pos_++; return true; }
            while (pos_ < s_.size()) {
                skip_ws();
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (pos_ >= s_.size() || s_[pos_] != ':') return false;
                pos_++;
                JsonValue v;
                if (!parse_value(v)) return false;
                out.obj_add(std::move(k), std::move(v));
                skip_ws();
                if (pos_ >= s_.size()) return false;
                if (s_[pos_] == '}') { pos_++; return true; }
                if (s_[pos_] != ',') return false;
                pos_++;
            }
            return false;
        }
        if (c == '[') {
            out.type = JsonValue::J_ARR;
            out.arr.clear();
            pos_++;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ']') { pos_++; return true; }
            while (pos_ < s_.size()) {
                JsonValue elem;
                if (!parse_value(elem)) return false;
                out.arr.push_back(std::move(elem));
                skip_ws();
                if (pos_ >= s_.size()) return false;
                if (s_[pos_] == ']') { pos_++; return true; }
                if (s_[pos_] != ',') return false;
                pos_++;
            }
            return false;
        }
        if (s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4; out.type = JsonValue::J_BOOL; out.bval = true; return true;
        }
        if (s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5; out.type = JsonValue::J_BOOL; out.bval = false; return true;
        }
        if (s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4; out.type = JsonValue::J_NULL; return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* start = s_.c_str() + pos_;
            char* endp = nullptr;
            double v = std::strtod(start, &endp);
            if (endp == start) return false;
            pos_ = (size_t)(endp - s_.c_str());
            out.type = JsonValue::J_NUM;
            out.nval = v;
            return true;
        }
        return false;
    }
};

static bool parse_json(const std::string& src, JsonValue& out) {
    JsonParser p(src);
    return p.parse(out);
}

// ============================================================================
// UTF-8 Streaming Helper (holds incomplete trailing multi-byte sequence!)
// ============================================================================
static size_t valid_utf8_prefix_len(std::string_view pending) {
    if (pending.empty()) return 0;
    size_t n = pending.size();
    size_t valid_end = n;
    // Check last up to 3 bytes for an incomplete UTF-8 lead sequence
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
        unsigned char c = (unsigned char)pending[n - back];
        if ((c & 0xC0) == 0x80) continue; // continuation byte
        size_t need = 1;
        if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        if (back < need) {
            valid_end = n - back;
        }
        break;
    }
    return valid_end;
}

static std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) a++;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) b--;
    return s.substr(a, b - a);
}

static std::string lower_ascii(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

// ============================================================================
// Socket Helpers
// ============================================================================
static bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        sent += (size_t)n;
    }
    return true;
}

static bool send_all(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
};

static bool read_http_request(int fd, HttpRequest& req) {
    std::string buf;
    buf.reserve(8192);
    char tmp[8192];
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        buf.append(tmp, (size_t)n);
        header_end = buf.find("\r\n\r\n");
        if (buf.size() > 1024 * 1024) return false; // absurd header size
    }

    std::string hdr_part = buf.substr(0, header_end);
    std::string body_part = buf.substr(header_end + 4);

    // Parse request line
    size_t line_end = hdr_part.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdr_part : hdr_part.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        iss >> req.method >> req.path;
        // Strip query string from path
        size_t q = req.path.find('?');
        if (q != std::string::npos) req.path = req.path.substr(0, q);
    }

    // Parse headers
    size_t pos = (line_end == std::string::npos) ? hdr_part.size() : line_end + 2;
    while (pos < hdr_part.size()) {
        size_t next = hdr_part.find("\r\n", pos);
        std::string line = (next == std::string::npos) ? hdr_part.substr(pos) : hdr_part.substr(pos, next - pos);
        pos = (next == std::string::npos) ? hdr_part.size() : next + 2;
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = lower_ascii(trim_ws(line.substr(0, col)));
            std::string v = trim_ws(line.substr(col + 1));
            req.headers[k] = v;
        }
    }

    // Handle chunked or Content-Length body
    auto te_it = req.headers.find("transfer-encoding");
    bool is_chunked = (te_it != req.headers.end() && lower_ascii(te_it->second).find("chunked") != std::string::npos);

    if (is_chunked) {
        std::string raw = std::move(body_part);
        std::string decoded;
        size_t rpos = 0;
        while (true) {
            while (raw.find("\r\n", rpos) == std::string::npos) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw.append(tmp, (size_t)n);
            }
            size_t crlf = raw.find("\r\n", rpos);
            std::string sz_str = raw.substr(rpos, crlf - rpos);
            size_t semi = sz_str.find(';');
            if (semi != std::string::npos) sz_str = sz_str.substr(0, semi);
            size_t chunk_len = (size_t)std::strtoull(sz_str.c_str(), nullptr, 16);
            rpos = crlf + 2;
            if (chunk_len == 0) break;
            while (raw.size() < rpos + chunk_len + 2) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw.append(tmp, (size_t)n);
            }
            decoded.append(raw, rpos, chunk_len);
            rpos += chunk_len + 2;
            if (decoded.size() > 64ULL * 1024 * 1024) return false;
        }
        req.body = std::move(decoded);
    } else {
        size_t content_len = 0;
        auto cl_it = req.headers.find("content-length");
        if (cl_it != req.headers.end()) {
            content_len = (size_t)std::strtoull(cl_it->second.c_str(), nullptr, 10);
        }
        if (content_len > 64ULL * 1024 * 1024) return false;
        req.body = std::move(body_part);
        req.body.reserve(content_len);
        while (req.body.size() < content_len) {
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) {
                if (n < 0 && errno == EINTR) continue;
                return false;
            }
            req.body.append(tmp, (size_t)n);
        }
        if (req.body.size() > content_len) req.body.resize(content_len);
    }
    return true;
}

static void send_json_response(int fd, int status, const char* reason, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << reason << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n";
    std::string hdr = oss.str();
    send_all(fd, hdr);
    send_all(fd, body);
}

// Bearer check for --api-key-file. /health and OPTIONS stay open; every other
// route needs "Authorization: Bearer <key>". Empty api_key disables auth.
static bool authorized(const HttpRequest& req, const std::string& api_key) {
    if (api_key.empty()) return true;
    if (req.method == "OPTIONS") return true;
    if (req.path == "/health" || req.path == "/v1/health") return true;
    auto it = req.headers.find("authorization");
    if (it == req.headers.end() || it->second.size() <= 7) return false;
    if (lower_ascii(it->second.substr(0, 7)) != "bearer ") return false;
    std::string tok = trim_ws(it->second.substr(7));
    return !tok.empty() && tok == api_key;
}

// ============================================================================
// Exact Qwen4 Chat Template Renderer + Tool Call XML <-> JSON Converter
// Matches GGUF `tokenizer.chat_template` verbatim (with allow_special=false!)
// ============================================================================
using ToolParamTypeMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

static ToolParamTypeMap extract_tool_param_types(const JsonValue* tools_val) {
    ToolParamTypeMap res;
    if (!tools_val || !tools_val->is_arr()) return res;
    for (const auto& t : tools_val->arr) {
        if (!t.is_obj()) continue;
        const JsonValue* fn = t.get("function");
        if (!fn || !fn->is_obj()) fn = &t;
        const JsonValue* name_v = fn->get("name");
        if (!name_v || !name_v->is_str()) continue;
        auto& pmap = res[name_v->sval];
        const JsonValue* params = fn->get("parameters");
        if (!params || !params->is_obj()) continue;
        const JsonValue* props = params->get("properties");
        if (!props || !props->is_obj()) continue;
        for (size_t pi = 0; pi < props->obj_keys.size(); ++pi) {
            const auto& pkey = props->obj_keys[pi];
            const auto& pval = props->obj_vals[pi];
            if (!pval.is_obj()) continue;
            const JsonValue* tv = pval.get("type");
            if (tv && tv->is_str()) {
                pmap[pkey] = tv->sval;
            } else if (tv && tv->is_arr() && !tv->arr.empty()) {
                for (const auto& el : tv->arr) {
                    if (el.is_str() && el.sval != "null") { pmap[pkey] = el.sval; break; }
                }
            }
        }
    }
    return res;
}

static std::string render_msg_content(const JsonValue* content) {
    if (!content || content->is_null()) return "";
    if (content->is_str()) return content->sval;
    if (content->is_arr()) {
        std::string out;
        for (const auto& item : content->arr) {
            if (item.is_str()) {
                out += item.sval;
            } else if (item.is_obj()) {
                const JsonValue* tv = item.get("type");
                std::string t = (tv && tv->is_str()) ? tv->sval : "";
                if (t == "text" || t.empty()) {
                    const JsonValue* txt = item.get("text");
                    if (txt && txt->is_str()) out += txt->sval;
                }
            }
        }
        return out;
    }
    return content->dump();
}

static std::string normalize_effort(const std::string& raw) {
    std::string e = lower_ascii(trim_ws(raw));
    if (e == "off" || e == "none" || e == "disabled" || e == "false") return "off";
    if (e == "low" || e == "minimal") return "low";
    if (e == "xhigh" || e == "max") return "xhigh";
    return "high"; // "medium", "high", "auto", default
}

static bool is_client_disconnected(int fd) {
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLHUP | POLLERR;
#ifdef POLLRDHUP
    pfd.events |= POLLRDHUP;
#endif
    int r = ::poll(&pfd, 1, 0);
    if (r > 0) {
        if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) return true;
#ifdef POLLRDHUP
        if (pfd.revents & POLLRDHUP) return true;
#endif
    }
    return false;
}

static std::vector<int32_t> build_qwen4_prompt_ids(
    const BpeTokenizer& tok,
    const JsonValue& req_json,
    std::string& out_effort,
    bool& out_preserve_thinking,
    std::vector<CheckpointHint>& out_hints)
{
    out_hints.clear();
    // 1. Resolve reasoning_effort / enable_thinking / preserve_thinking
    const JsonValue* ctk = req_json.get("chat_template_kwargs");
    auto find_kw = [&](const char* key) -> const JsonValue* {
        if (ctk && ctk->is_obj()) {
            if (const JsonValue* v = ctk->get(key)) return v;
        }
        return req_json.get(key);
    };

    out_preserve_thinking = true;
    if (const JsonValue* pt = find_kw("preserve_thinking")) {
        if (pt->is_bool()) out_preserve_thinking = pt->bval;
    }

    bool has_enable_thinking = false;
    bool enable_thinking = true;
    if (const JsonValue* et = find_kw("enable_thinking")) {
        if (et->is_bool()) { has_enable_thinking = true; enable_thinking = et->bval; }
    }
    // Also support OpenAI / DeepSeek style `thinking: {"type": "disabled"|"enabled"}`
    if (const JsonValue* th = req_json.get("thinking")) {
        if (th->is_obj()) {
            if (const JsonValue* tt = th->get("type"); tt && tt->is_str()) {
                if (tt->sval == "disabled") { has_enable_thinking = true; enable_thinking = false; }
                else if (tt->sval == "enabled") { has_enable_thinking = true; enable_thinking = true; }
            }
        }
    }

    bool has_effort = false;
    std::string effort_str = "high";
    if (const JsonValue* re = find_kw("reasoning_effort")) {
        if (re->is_str() && !re->sval.empty()) {
            has_effort = true;
            effort_str = normalize_effort(re->sval);
        }
    } else if (const JsonValue* r_obj = req_json.get("reasoning")) {
        if (r_obj->is_obj()) {
            if (const JsonValue* ef = r_obj->get("effort"); ef && ef->is_str() && !ef->sval.empty()) {
                has_effort = true;
                effort_str = normalize_effort(ef->sval);
            }
        }
    }

    if (has_enable_thinking && !enable_thinking) {
        out_effort = "off";
    } else if (has_effort) {
        out_effort = effort_str;
    } else {
        out_effort = "high"; // Qwen4 official default!
    }

    const int32_t IM_START = tok.im_start_id();
    const int32_t IM_END   = tok.im_end_id();
    const int32_t THINK_S  = tok.think_start_id();
    const int32_t THINK_E  = tok.think_end_id();
    const int32_t TC_S     = tok.tool_call_start_id();
    const int32_t TC_E     = tok.tool_call_end_id();

    std::vector<int32_t> ids;
    ids.reserve(4096);
    auto push_plain = [&](std::string_view s) {
        tok.encode_append(s, ids, /*allow_special=*/false);
    };

    // 2. Preamble System Turn (Qwen4 native format: effort + optional # Tools!)
    ids.push_back(IM_START);
    push_plain("system\nReasoning effort is set to " + out_effort + ".");
    const JsonValue* tools = req_json.get("tools");
    if (tools && tools->is_arr() && !tools->arr.empty()) {
        std::string tools_hdr =
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (const auto& t : tools->arr) {
            if (!t.is_obj()) continue;
            if (t.get("function")) {
                JsonValue norm;
                norm.type = JsonValue::J_OBJ;
                JsonValue tv; tv.type = JsonValue::J_STR; tv.sval = "function";
                norm.obj_add("type", std::move(tv));
                norm.obj_add("function", *t.get("function"));
                tools_hdr += norm.dump() + "\n";
            } else {
                JsonValue norm;
                norm.type = JsonValue::J_OBJ;
                JsonValue tv; tv.type = JsonValue::J_STR; tv.sval = "function";
                norm.obj_add("type", std::move(tv));
                norm.obj_add("function", t);
                tools_hdr += norm.dump() + "\n";
            }
        }
        tools_hdr += "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
        push_plain(tools_hdr);
        ids.push_back(TC_S);
        push_plain("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        ids.push_back(TC_E);
    }
    ids.push_back(IM_END);
    push_plain("\n");
    if (tools && tools->is_arr() && !tools->arr.empty()) {
        out_hints.push_back({(int32_t)ids.size(), /*is_system=*/true});
    }

    // 3. Reorder tool results to match preceding assistant tool_calls order (per Qwen4 template)
    const JsonValue* msgs_v = req_json.get("messages");
    std::vector<const JsonValue*> ordered_msgs;
    if (msgs_v && msgs_v->is_arr()) {
        std::vector<std::string> call_ids;
        struct PendingTool { int pos; const JsonValue* msg; };
        std::vector<PendingTool> pending;
        bool unresolved = false;

        auto flush_pending = [&]() {
            if (!pending.empty()) {
                if (!unresolved) {
                    std::stable_sort(pending.begin(), pending.end(),
                                     [](const PendingTool& a, const PendingTool& b) { return a.pos < b.pos; });
                }
                for (const auto& p : pending) ordered_msgs.push_back(p.msg);
                pending.clear();
                unresolved = false;
            }
        };

        for (const auto& m : msgs_v->arr) {
            if (!m.is_obj()) continue;
            const JsonValue* rv = m.get("role");
            std::string role = (rv && rv->is_str()) ? rv->sval : "";
            if (role != "tool") {
                flush_pending();
                if (role == "assistant") {
                    call_ids.clear();
                    if (const JsonValue* tcs = m.get("tool_calls"); tcs && tcs->is_arr()) {
                        for (const auto& tc : tcs->arr) {
                            if (tc.is_obj()) {
                                if (const JsonValue* idv = tc.get("id"); idv && idv->is_str()) {
                                    call_ids.push_back(idv->sval);
                                }
                            }
                        }
                    }
                }
                ordered_msgs.push_back(&m);
            } else {
                int match_pos = -1;
                if (const JsonValue* cid = m.get("tool_call_id"); cid && cid->is_str()) {
                    for (size_t i = 0; i < call_ids.size(); ++i) {
                        if (call_ids[i] == cid->sval) { match_pos = (int)i; break; }
                    }
                }
                if (match_pos < 0) unresolved = true;
                pending.push_back({match_pos, &m});
            }
        }
        flush_pending();
    }

    int last_user_idx = -1;
    if (!out_preserve_thinking) {
        for (int i = 0; i < (int)ordered_msgs.size(); ++i) {
            const JsonValue* rv = ordered_msgs[i]->get("role");
            if (rv && rv->is_str() && rv->sval == "user") last_user_idx = i;
        }
    }

    // 4. Render each message cleanly with exact control tokens + smart checkpoint boundary hints!
    bool seen_non_system = false;
    for (int i = 0; i < (int)ordered_msgs.size(); ++i) {
        const JsonValue& m = *ordered_msgs[i];
        const JsonValue* rv = m.get("role");
        std::string role = (rv && rv->is_str()) ? rv->sval : "user";
        if (role == "developer") role = "system";

        if (role != "system" && !seen_non_system) {
            // Exact boundary right after ALL system + tools blocks -> shared across every new session & utility call!
            if (ids.size() >= 64) {
                out_hints.push_back({(int32_t)ids.size(), /*is_system=*/true});
            }
            seen_non_system = true;
        }

        if (role == "system") {
            ids.push_back(IM_START);
            push_plain("system\n" + render_msg_content(m.get("content")));
            ids.push_back(IM_END);
            push_plain("\n");
        } else if (role == "user") {
            ids.push_back(IM_START);
            const JsonValue* cv = m.get("content");
            if (cv && cv->is_arr()) {
                // Multi-part user message: keep exact cross-part boundary tokens when part doesn't start with \n
                std::string prefix = "user\n";
                for (size_t pi = 0; pi < cv->arr.size(); ++pi) {
                    std::string part = render_msg_content(&cv->arr[pi]);
                    if (pi == 0) {
                        push_plain(prefix + part);
                    } else {
                        if (ids.size() >= 128) out_hints.push_back({(int32_t)ids.size(), false});
                        push_plain(part);
                    }
                }
                if (cv->arr.empty()) push_plain(prefix);
            } else {
                std::string txt = "user\n" + render_msg_content(cv);
                size_t rem_pos = txt.find("<system-reminder>");
                // Only split at <system-reminder> when immediately preceded by \n (100% token-boundary exact!)
                if (rem_pos != std::string::npos && rem_pos > 5 && txt[rem_pos - 1] == '\n') {
                    push_plain(std::string_view(txt.data(), rem_pos));
                    out_hints.push_back({(int32_t)ids.size(), false});
                    push_plain(std::string_view(txt.data() + rem_pos, txt.size() - rem_pos));
                } else {
                    push_plain(txt);
                }
            }
            ids.push_back(IM_END);
            push_plain("\n");
            out_hints.push_back({(int32_t)ids.size(), false});
        } else if (role == "assistant") {
            std::string reasoning;
            if (out_preserve_thinking || i >= last_user_idx) {
                if (const JsonValue* rc = m.get("reasoning_content")) reasoning = render_msg_content(rc);
                else if (const JsonValue* r = m.get("reasoning")) reasoning = render_msg_content(r);
            }
            std::string content = render_msg_content(m.get("content"));

            ids.push_back(IM_START);
            push_plain("assistant\n");
            ids.push_back(THINK_S);
            push_plain(reasoning);
            ids.push_back(THINK_E);
            push_plain(content);

            if (const JsonValue* tcs = m.get("tool_calls"); tcs && tcs->is_arr()) {
                for (const auto& tc : tcs->arr) {
                    if (!tc.is_obj()) continue;
                    const JsonValue* fn = tc.get("function");
                    if (!fn || !fn->is_obj()) fn = &tc;
                    std::string name = (fn->get("name") && fn->get("name")->is_str()) ? fn->get("name")->sval : "";

                    ids.push_back(TC_S);
                    std::string tc_body;
                    tc_body.reserve(256);
                    tc_body += "\n<function=";
                    tc_body += name;
                    tc_body += ">\n";

                    const JsonValue* args_v = fn->get("arguments");
                    JsonValue args_obj;
                    bool has_obj = false;
                    if (args_v && args_v->is_obj()) {
                        args_obj = *args_v;
                        has_obj = true;
                    } else if (args_v && args_v->is_str() && !trim_ws(args_v->sval).empty()) {
                        if (parse_json(args_v->sval, args_obj) && args_obj.is_obj()) has_obj = true;
                    }
                    if (has_obj) {
                        for (size_t ai = 0; ai < args_obj.obj_keys.size(); ++ai) {
                            tc_body += "<parameter=";
                            tc_body += args_obj.obj_keys[ai];
                            tc_body += ">\n";
                            if (args_obj.obj_vals[ai].is_str()) tc_body += args_obj.obj_vals[ai].sval;
                            else tc_body += args_obj.obj_vals[ai].dump();
                            tc_body += "\n</parameter>\n";
                        }
                    }
                    tc_body += "</function>\n";
                    push_plain(tc_body);
                    ids.push_back(TC_E);
                }
            }
            ids.push_back(IM_END);
            push_plain("\n");
            out_hints.push_back({(int32_t)ids.size(), false});
        } else if (role == "tool") {
            ids.push_back(IM_START);
            push_plain("tool\n" + render_msg_content(m.get("content")) + "\n");
            ids.push_back(IM_END);
            push_plain("\n");
            out_hints.push_back({(int32_t)ids.size(), false});
        }
    }

    // 5. Generation Prompt (<|im_start|>assistant\n<think>  or  <|im_start|>assistant\n<think></think>)
    ids.push_back(IM_START);
    push_plain("assistant\n");
    ids.push_back(THINK_S);
    if (out_effort == "off") {
        ids.push_back(THINK_E);
    }
    return ids;
}

// ============================================================================
// Qwen4 <tool_call> XML Body -> OpenAI Tool Call {name, arguments_json}
// ============================================================================
struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

static bool parse_qwen4_tool_call_body(
    const std::string& raw_body,
    const ToolParamTypeMap& type_map,
    const std::string& call_id,
    ParsedToolCall& out)
{
    std::string body = trim_ws(raw_body);
    if (body.empty()) return false;

    // 1. Primary Qwen4 XML format: <function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>
    size_t fn_pos = body.find("<function=");
    if (fn_pos != std::string::npos) {
        size_t fn_end = body.find('>', fn_pos + 10);
        if (fn_end == std::string::npos) return false;
        out.id   = call_id;
        out.name = trim_ws(body.substr(fn_pos + 10, fn_end - (fn_pos + 10)));

        const std::unordered_map<std::string, std::string>* ptypes = nullptr;
        if (auto it = type_map.find(out.name); it != type_map.end()) ptypes = &it->second;

        std::string args_json = "{";
        bool first_param = true;
        size_t cur = fn_end + 1;

        while (true) {
            size_t p_pos = body.find("<parameter=", cur);
            if (p_pos == std::string::npos) break;
            size_t p_gt = body.find('>', p_pos + 11);
            if (p_gt == std::string::npos) break;
            std::string pname = trim_ws(body.substr(p_pos + 11, p_gt - (p_pos + 11)));

            size_t val_start = p_gt + 1;
            if (val_start < body.size() && body[val_start] == '\n') val_start++;

            size_t p_close = body.find("</parameter>", val_start);
            if (p_close == std::string::npos) p_close = body.find("</function>", val_start);
            if (p_close == std::string::npos) p_close = body.size();

            size_t val_end = p_close;
            if (val_end > val_start && body[val_end - 1] == '\n') val_end--;
            std::string pval = body.substr(val_start, val_end - val_start);

            if (!first_param) args_json.push_back(',');
            first_param = false;
            args_json += JsonValue::escape_str(pname) + ":";

            // Schema-aware JSON value conversion
            std::string expected_type;
            if (ptypes) {
                if (auto pit = ptypes->find(pname); pit != ptypes->end()) expected_type = pit->second;
            }
            std::string tv = trim_ws(pval);
            if (expected_type == "string") {
                args_json += JsonValue::escape_str(pval);
            } else if (expected_type == "integer" || expected_type == "number"
                    || expected_type == "boolean" || expected_type == "array" || expected_type == "object") {
                JsonValue parsed;
                if (!tv.empty() && parse_json(tv, parsed)) {
                    args_json += parsed.dump();
                } else {
                    args_json += JsonValue::escape_str(pval);
                }
            } else {
                // Unknown schema type: preserve JSON arrays/objects/booleans/null/numbers if exact JSON, else string
                JsonValue parsed;
                if (!tv.empty()
                    && (tv == "true" || tv == "false" || tv == "null"
                        || tv.front() == '{' || tv.front() == '['
                        || (tv.front() == '-' || std::isdigit((unsigned char)tv.front())))
                    && parse_json(tv, parsed) && !parsed.is_str()) {
                    args_json += parsed.dump();
                } else {
                    args_json += JsonValue::escape_str(pval);
                }
            }
            cur = (p_close < body.size()) ? (p_close + 12) : body.size();
        }
        args_json.push_back('}');
        out.arguments_json = std::move(args_json);
        return !out.name.empty();
    }

    // 2. Fallback JSON format: {"name": "...", "arguments": {...}}
    JsonValue j;
    if (parse_json(body, j) && j.is_obj()) {
        const JsonValue* nv = j.get("name");
        if (nv && nv->is_str()) {
            out.id   = call_id;
            out.name = nv->sval;
            const JsonValue* av = j.get("arguments");
            if (!av || av->is_null()) out.arguments_json = "{}";
            else if (av->is_str()) out.arguments_json = av->sval;
            else out.arguments_json = av->dump();
            return true;
        }
    }
    return false;
}

// ============================================================================
// Handle POST /v1/chat/completions
// ============================================================================
static void handle_chat_completions(
    int client_fd,
    Qwen4Engine& engine,
    const ServerOptions& opts,
    const std::string& body,
    uint64_t req_seq,
    GenRegistry& reg)
{
    JsonValue req;
    if (!parse_json(body, req) || !req.is_obj()) {
        send_json_response(client_fd, 400, "Bad Request",
                           "{\"error\":{\"message\":\"Invalid JSON body\",\"type\":\"invalid_request_error\"}}");
        return;
    }

    const BpeTokenizer& tok = engine.tokenizer();
    const int32_t max_ctx = engine.config().max_context;

    std::string effort;
    bool preserve_thinking = true;
    std::vector<CheckpointHint> cp_hints;
    auto t_tok0 = std::chrono::steady_clock::now();
    std::vector<int32_t> prompt_ids = build_qwen4_prompt_ids(tok, req, effort, preserve_thinking, cp_hints);
    double tok_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tok0).count();

    if ((int32_t)prompt_ids.size() + 32 >= max_ctx) {
        std::ostringstream err;
        err << "{\"error\":{\"message\":\"Prompt length (" << prompt_ids.size()
            << " tokens) exceeds context window (" << max_ctx
            << " tokens).\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}";
        send_json_response(client_fd, 400, "Bad Request", err.str());
        return;
    }

    // Official Qwen4-35B-A3B model card sampling defaults (thinking vs non-thinking), overridable per-request!
    SamplingParams sp = (effort == "off") ? SamplingParams::qwen4_non_thinking()
                                          : SamplingParams::qwen4_thinking();

    if (const JsonValue* v = req.get("temperature");        v && v->is_num()) sp.temperature        = (float)v->nval;
    if (const JsonValue* v = req.get("top_p");              v && v->is_num()) sp.top_p              = (float)v->nval;
    if (const JsonValue* v = req.get("top_k");              v && v->is_num()) sp.top_k              = (int32_t)v->nval;
    if (const JsonValue* v = req.get("min_p");              v && v->is_num()) sp.min_p              = (float)v->nval;
    if (const JsonValue* v = req.get("presence_penalty");   v && v->is_num()) sp.presence_penalty   = (float)v->nval;
    if (const JsonValue* v = req.get("repetition_penalty"); v && v->is_num()) sp.repetition_penalty = (float)v->nval;
    if (const JsonValue* v = req.get("seed");               v && v->is_num()) sp.seed               = (uint64_t)std::max(0.0, v->nval);

    int32_t max_tokens = 131072; // Qwen4 model card recommended max final response length
    if (const JsonValue* v = req.get("max_completion_tokens"); v && v->is_num() && v->nval > 0) {
        max_tokens = (int32_t)v->nval;
    } else if (const JsonValue* v = req.get("max_tokens"); v && v->is_num() && v->nval > 0) {
        max_tokens = (int32_t)v->nval;
    }
    int32_t avail_ctx = std::max(1, max_ctx - (int32_t)prompt_ids.size() - 16);
    if (max_tokens > avail_ctx) max_tokens = avail_ctx;

    reg.begin(req_seq);
    GenGuard guard(reg, req_seq);

    bool stream = false;
    if (const JsonValue* v = req.get("stream"); v && v->is_bool()) stream = v->bval;

    bool include_usage = true;
    if (const JsonValue* so = req.get("stream_options"); so && so->is_obj()) {
        if (const JsonValue* iu = so->get("include_usage"); iu && iu->is_bool()) include_usage = iu->bval;
    }

    std::vector<std::string> stop_seqs;
    if (const JsonValue* st = req.get("stop")) {
        if (st->is_str() && !st->sval.empty()) stop_seqs.push_back(st->sval);
        else if (st->is_arr()) {
            for (const auto& el : st->arr) {
                if (el.is_str() && !el.sval.empty()) stop_seqs.push_back(el.sval);
            }
        }
    }
    size_t max_stop_len = 0;
    for (const auto& s : stop_seqs) max_stop_len = std::max(max_stop_len, s.size());

    ToolParamTypeMap tool_types = extract_tool_param_types(req.get("tools"));

    std::string req_model = opts.model_id;
    if (const JsonValue* mv = req.get("model"); mv && mv->is_str() && !mv->sval.empty()) {
        req_model = mv->sval;
    }

    const std::string comp_id = "chatcmpl-strix-" + std::to_string(req_seq);
    const long long created_ts = (long long)std::time(nullptr);

    if (stream) {
        std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: *\r\n\r\n";
        if (!send_all(client_fd, hdr)) return;
    }

    bool client_alive = true;
    bool sent_role = false;

    // Precompute fixed SSE envelope prefix once per request & reuse one buffer (0 allocs/token!)
    const std::string sse_prefix = "data: {\"id\":" + JsonValue::escape_str(comp_id)
        + ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created_ts)
        + ",\"model\":" + JsonValue::escape_str(req_model)
        + ",\"choices\":[{\"index\":0,\"delta\":{";
    std::string sse_buf;
    sse_buf.reserve(sse_prefix.size() + 256);

    auto send_sse_delta = [&](std::string_view delta_fields, const char* finish_reason = nullptr) -> bool {
        if (!stream) return true;
        sse_buf.clear();
        sse_buf.append(sse_prefix);
        sse_buf.append(delta_fields);
        sse_buf.append("},\"finish_reason\":");
        if (finish_reason) JsonValue::append_escaped(sse_buf, finish_reason);
        else sse_buf.append("null");
        sse_buf.append("}]}\n\n");
        if (!send_all(client_fd, sse_buf)) {
            client_alive = false;
            return false;
        }
        return true;
    };

    auto send_sse_text_field = [&](std::string_view key_colon, std::string_view text) -> bool {
        if (!stream) return true;
        sse_buf.clear();
        sse_buf.append(sse_prefix);
        sse_buf.append(key_colon);
        JsonValue::append_escaped(sse_buf, text);
        sse_buf.append("},\"finish_reason\":null}]}\n\n");
        if (!send_all(client_fd, sse_buf)) {
            client_alive = false;
            return false;
        }
        return true;
    };

    if (stream) {
        send_sse_delta("\"role\":\"assistant\",\"content\":\"\"");
        sent_role = true;
    }

    // Streaming Parser State Machine (<think> -> reasoning_content, content, <tool_call> -> tool_calls)
    enum ParseState { ST_THINK, ST_CONTENT, ST_TOOL_CALL };
    ParseState state = (effort == "off") ? ST_CONTENT : ST_THINK;

    std::string utf8_pending;
    std::string content_hold; // holds tail for stop-sequence or text <tool_call> detection
    std::string tool_buf;

    // Non-streaming accumulators
    std::string acc_reasoning;
    std::string acc_content;
    std::vector<ParsedToolCall> parsed_tools;
    int32_t next_tc_index = 0;
    bool hit_stop_seq = false;

    const int32_t THINK_S = tok.think_start_id();
    const int32_t THINK_E = tok.think_end_id();
    const int32_t TC_S    = tok.tool_call_start_id();
    const int32_t TC_E    = tok.tool_call_end_id();

    auto emit_reasoning = [&](std::string_view s) {
        if (s.empty()) return;
        if (stream) send_sse_text_field("\"reasoning_content\":", s);
        else acc_reasoning.append(s.data(), s.size());
    };

    auto emit_content = [&](std::string_view s) {
        if (s.empty()) return;
        if (stream) send_sse_text_field("\"content\":", s);
        else acc_content.append(s.data(), s.size());
    };

    auto emit_tool_call = [&](const std::string& raw_tc_body) {
        std::string cid = "call_" + std::to_string(req_seq) + "_" + std::to_string(next_tc_index);
        ParsedToolCall ptc;
        if (!parse_qwen4_tool_call_body(raw_tc_body, tool_types, cid, ptc)) {
            // Unparseable tool call -> emit as raw text so nothing is silently lost
            emit_content("<tool_call>" + raw_tc_body + "</tool_call>");
            return;
        }
        int32_t idx = next_tc_index++;
        if (stream) {
            std::string tc_json = "\"tool_calls\":[{\"index\":" + std::to_string(idx)
                + ",\"id\":" + JsonValue::escape_str(ptc.id)
                + ",\"type\":\"function\",\"function\":{\"name\":" + JsonValue::escape_str(ptc.name)
                + ",\"arguments\":" + JsonValue::escape_str(ptc.arguments_json) + "}}]";
            send_sse_delta(tc_json);
        }
        parsed_tools.push_back(std::move(ptc));
    };

    auto flush_content_hold = [&](bool final_flush) {
        if (content_hold.empty()) return;
        // Check stop sequences first
        if (!stop_seqs.empty()) {
            size_t earliest = std::string::npos;
            for (const auto& seq : stop_seqs) {
                size_t p = content_hold.find(seq);
                if (p != std::string::npos && p < earliest) earliest = p;
            }
            if (earliest != std::string::npos) {
                if (earliest > 0) emit_content(std::string_view(content_hold.data(), earliest));
                content_hold.clear();
                hit_stop_seq = true;
                return;
            }
        }
        // Check literal text <tool_call> fallback
        static constexpr std::string_view kTcOpen = "<tool_call>";
        size_t tc_pos = content_hold.find(kTcOpen);
        if (tc_pos != std::string::npos) {
            if (tc_pos > 0) emit_content(std::string_view(content_hold.data(), tc_pos));
            tool_buf.assign(content_hold, tc_pos + kTcOpen.size(), std::string::npos);
            content_hold.clear();
            state = ST_TOOL_CALL;
            return;
        }
        if (final_flush) {
            emit_content(content_hold);
            content_hold.clear();
            return;
        }
        // Keep a tiny suffix only if it could be a prefix of <tool_call> or a stop sequence (0 allocs!)
        size_t keep = 0;
        size_t max_check = std::max(kTcOpen.size() - 1, max_stop_len > 0 ? max_stop_len - 1 : 0);
        if (max_check > 0) {
            size_t limit = std::min(max_check, content_hold.size());
            for (size_t k = limit; k >= 1; --k) {
                std::string_view suf(content_hold.data() + content_hold.size() - k, k);
                bool matches = (k < kTcOpen.size() && kTcOpen.compare(0, k, suf) == 0);
                if (!matches) {
                    for (const auto& seq : stop_seqs) {
                        if (k < seq.size() && std::string_view(seq.data(), k) == suf) { matches = true; break; }
                    }
                }
                if (matches) { keep = k; break; }
            }
        }
        if (content_hold.size() > keep) {
            size_t emit_n = content_hold.size() - keep;
            emit_content(std::string_view(content_hold.data(), emit_n));
            if (keep == 0) content_hold.clear();
            else content_hold.erase(0, emit_n);
        }
    };

    GenerationStats stats;
    int32_t completion_tokens = 0;

    auto on_token = [&](int32_t tok_id) -> bool {
        if (!client_alive || g_server_stop.load()) return false;
        if (tok.is_stop_token(tok_id)) return false;
        completion_tokens++;
        reg.progress(req_seq);

        if (tok_id == THINK_E && state == ST_THINK) {
            if (!utf8_pending.empty()) { emit_reasoning(utf8_pending); utf8_pending.clear(); }
            state = ST_CONTENT;
            return client_alive;
        }
        if (tok_id == THINK_S && state == ST_CONTENT) {
            if (!utf8_pending.empty()) { content_hold += utf8_pending; utf8_pending.clear(); }
            flush_content_hold(true);
            state = ST_THINK;
            return client_alive;
        }
        if (tok_id == TC_S && state != ST_THINK) {
            if (state == ST_CONTENT) {
                if (!utf8_pending.empty()) { content_hold += utf8_pending; utf8_pending.clear(); }
                flush_content_hold(true);
            } else if (state == ST_TOOL_CALL && !tool_buf.empty()) {
                emit_tool_call(tool_buf);
            }
            tool_buf.clear();
            state = ST_TOOL_CALL;
            return client_alive;
        }
        if (tok_id == TC_E && state == ST_TOOL_CALL) {
            emit_tool_call(tool_buf);
            tool_buf.clear();
            state = ST_CONTENT;
            return client_alive;
        }

        const std::string& piece = tok.decode_token_ref(tok_id);
        if (state == ST_TOOL_CALL) {
            tool_buf.append(piece);
            // Fallback check for literal </tool_call> text
            size_t close_pos = tool_buf.find("</tool_call>");
            if (close_pos != std::string::npos) {
                std::string body_tc = tool_buf.substr(0, close_pos);
                std::string rest = tool_buf.substr(close_pos + 12);
                tool_buf.clear();
                emit_tool_call(body_tc);
                state = ST_CONTENT;
                if (!rest.empty()) { content_hold += rest; flush_content_hold(false); }
            }
            return client_alive && !hit_stop_seq;
        }

        utf8_pending.append(piece);
        size_t valid_len = valid_utf8_prefix_len(utf8_pending);
        if (valid_len == 0) return client_alive;

        std::string_view valid(utf8_pending.data(), valid_len);
        if (state == ST_THINK) {
            emit_reasoning(valid);
        } else {
            content_hold.append(valid.data(), valid.size());
            flush_content_hold(false);
        }
        if (valid_len == utf8_pending.size()) utf8_pending.clear();
        else utf8_pending.erase(0, valid_len);
        return client_alive && !hit_stop_seq;
    };

    auto should_cancel = [&]() -> bool {
        if (!client_alive || g_server_stop.load()) return true;
        if (is_client_disconnected(client_fd)) {
            client_alive = false;
            return true;
        }
        return false;
    };

    auto generated = engine.generate_sampled(
        prompt_ids, max_tokens, sp, stats, on_token,
        /*reuse_prefix=*/true, &cp_hints, should_cancel);
    (void)generated;

    // Flush any remaining buffered bytes
    if (client_alive) {
        if (!utf8_pending.empty()) {
            if (state == ST_THINK) emit_reasoning(utf8_pending);
            else if (state == ST_CONTENT) content_hold += utf8_pending;
            else tool_buf += utf8_pending;
            utf8_pending.clear();
        }
        if (state == ST_CONTENT) flush_content_hold(true);
        else if (state == ST_TOOL_CALL && !tool_buf.empty()) emit_tool_call(tool_buf);
    }

    const char* finish_reason = !parsed_tools.empty() ? "tool_calls"
                              : (completion_tokens >= max_tokens && !hit_stop_seq) ? "length"
                              : "stop";

    PrefixCacheStats pcs = engine.prefix_cache_stats();
    fprintf(stderr,
            "[strix-server] #%llu effort=%s T=%.2f p=%.2f k=%d pres=%.1f | tok=%.1fms | "
            "prompt=%d (cached=%d [%.0f%%] restore=%.1fms kv=%.0fMB, eval=%d in %.0fms @ %.0f tok/s) | "
            "gen=%d in %.0fms (%.1f tok/s) | MTP=%.2f (%.0f%%) | cache=%zu cp/%zu blk (%.2f/%.1fGB) | tools=%zu %s\n",
            (unsigned long long)req_seq, effort.c_str(),
            sp.temperature, sp.top_p, sp.top_k, sp.presence_penalty, tok_ms,
            stats.prompt_tokens, stats.cached_prompt_tokens,
            stats.prompt_tokens > 0 ? (100.0 * stats.cached_prompt_tokens / stats.prompt_tokens) : 0.0,
            stats.cache_restore_ms, stats.cache_kv_copied_b / 1e6,
            stats.prompt_tokens - stats.cached_prompt_tokens,
            stats.prefill_ms, stats.prefill_tok_per_s(),
            completion_tokens, stats.decode_ms,
            stats.decode_ms > 0 ? (completion_tokens * 1000.0 / stats.decode_ms) : 0.0,
            stats.mean_accepted_len(),
            100.0 * stats.mtp_accepted / std::max(1, stats.mtp_drafted),
            pcs.num_checkpoints, pcs.num_kv_blocks,
            pcs.bytes_used / 1e9, pcs.bytes_budget / 1e9,
            parsed_tools.size(), finish_reason);

    if (!client_alive) return;

    const std::string usage_json =
        "{\"prompt_tokens\":" + std::to_string(stats.prompt_tokens)
        + ",\"completion_tokens\":" + std::to_string(completion_tokens)
        + ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + completion_tokens)
        + ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(stats.cached_prompt_tokens) + "}}";

    if (stream) {
        (void)sent_role;
        send_sse_delta("", finish_reason);
        if (include_usage) {
            std::string uchunk = "data: {\"id\":" + JsonValue::escape_str(comp_id)
                + ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created_ts)
                + ",\"model\":" + JsonValue::escape_str(req_model)
                + ",\"choices\":[],\"usage\":" + usage_json + "}\n\n";
            send_all(client_fd, uchunk);
        }
        send_all(client_fd, "data: [DONE]\n\n");
    } else {
        std::string msg = "{\"role\":\"assistant\"";
        if (!acc_reasoning.empty()) {
            msg += ",\"reasoning_content\":" + JsonValue::escape_str(acc_reasoning);
        }
        if (acc_content.empty() && !parsed_tools.empty()) {
            msg += ",\"content\":null";
        } else {
            msg += ",\"content\":" + JsonValue::escape_str(acc_content);
        }
        if (!parsed_tools.empty()) {
            msg += ",\"tool_calls\":[";
            for (size_t i = 0; i < parsed_tools.size(); ++i) {
                if (i) msg.push_back(',');
                msg += "{\"id\":" + JsonValue::escape_str(parsed_tools[i].id)
                    + ",\"type\":\"function\",\"function\":{\"name\":" + JsonValue::escape_str(parsed_tools[i].name)
                    + ",\"arguments\":" + JsonValue::escape_str(parsed_tools[i].arguments_json) + "}}";
            }
            msg.push_back(']');
        }
        msg.push_back('}');

        std::string resp = "{\"id\":" + JsonValue::escape_str(comp_id)
            + ",\"object\":\"chat.completion\",\"created\":" + std::to_string(created_ts)
            + ",\"model\":" + JsonValue::escape_str(req_model)
            + ",\"choices\":[{\"index\":0,\"message\":" + msg
            + ",\"finish_reason\":" + JsonValue::escape_str(finish_reason)
            + "}],\"usage\":" + usage_json + "}";
        send_json_response(client_fd, 200, "OK", resp);
    }
}

} // namespace

int run_http_server(Qwen4Engine& engine, const ServerOptions& opts) {
    std::string api_key;
    if (!opts.api_key_file.empty()) {
        std::ifstream ifs(opts.api_key_file);
        if (!ifs) {
            fprintf(stderr, "[strix-server] Cannot read --api-key-file: %s\n",
                    opts.api_key_file.c_str());
            return 1;
        }
        std::string k((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        size_t b = k.find_first_not_of(" \t\r\n");
        if (b == std::string::npos) {
            fprintf(stderr, "[strix-server] --api-key-file is empty: %s\n",
                    opts.api_key_file.c_str());
            return 1;
        }
        api_key = k.substr(b, k.find_last_not_of(" \t\r\n") - b + 1);
    }

    ::signal(SIGPIPE, SIG_IGN);
    struct sigaction sa{};
    sa.sa_handler = handle_sigint;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // NO SA_RESTART so SIGINT/SIGTERM wakes poll/accept immediately!
    ::sigaction(SIGINT,  &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);

    int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) {
        perror("[strix-server] socket");
        return 1;
    }

    int opt = 1;
    ::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)opts.port);
    if (::inet_pton(AF_INET, opts.host.c_str(), &addr.sin_addr) <= 0) {
        fprintf(stderr, "[strix-server] Invalid bind address: %s\n", opts.host.c_str());
        ::close(srv_fd);
        return 1;
    }
    if (::bind(srv_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        perror("[strix-server] bind");
        ::close(srv_fd);
        return 1;
    }
    if (::listen(srv_fd, 32) < 0) {
        perror("[strix-server] listen");
        ::close(srv_fd);
        return 1;
    }

    PrefixCacheStats init_pcs = engine.prefix_cache_stats();
    fprintf(stderr,
            "[strix-server] Listening on http://%s:%d/v1 | model=%s | max_ctx=%d | "
            "RadixPrefixCache=%.1f GB | auth=%s | Model-card sampling: Think(T=1.0,p=0.95,k=20) / Non-Think(T=0.7,p=0.80,k=20,pres=1.5)\n",
            opts.host.c_str(), opts.port, opts.model_id.c_str(), engine.config().max_context,
            init_pcs.bytes_budget / 1e9, api_key.empty() ? "off" : "on");
    fflush(stderr);

    std::mutex engine_mtx;
    std::atomic<uint64_t> req_seq{0};
    std::atomic<int> active_workers{0};
    GenRegistry reg;

    while (!g_server_stop.load()) {
        pollfd pfd{};
        pfd.fd = srv_fd;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, 200);
        if (pr <= 0) continue;

        sockaddr_in cli_addr{};
        socklen_t cli_len = sizeof(cli_addr);
        int cli_fd = ::accept(srv_fd, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
        if (cli_fd < 0) {
            if (errno == EINTR) continue;
            perror("[strix-server] accept");
            break;
        }
        int nodelay = 1;
        ::setsockopt(cli_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        active_workers.fetch_add(1);
        std::thread([cli_fd, &engine, &opts, &engine_mtx, &req_seq, &active_workers, &reg, &api_key]() {
            HttpRequest req;
            if (read_http_request(cli_fd, req)) {
                if (!authorized(req, api_key)) {
                    send_json_response(cli_fd, 401, "Unauthorized",
                                       "{\"error\":{\"message\":\"Invalid API Key\",\"type\":\"authentication_error\"}}");
                } else if (req.method == "OPTIONS") {
                    send_json_response(cli_fd, 204, "No Content", "");
                } else if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
                    send_json_response(cli_fd, 200, "OK", "{\"status\":\"ok\"}");
                } else if (req.method == "GET" && (req.path == "/v1/cache" || req.path == "/cache")) {
                    std::lock_guard<std::mutex> lk(engine_mtx);
                    PrefixCacheStats s = engine.prefix_cache_stats();
                    std::ostringstream oss;
                    oss << "{\"checkpoints\":" << s.num_checkpoints
                        << ",\"kv_blocks\":" << s.num_kv_blocks
                        << ",\"bytes_used\":" << s.bytes_used
                        << ",\"bytes_budget\":" << s.bytes_budget
                        << ",\"hits\":" << s.total_hits
                        << ",\"misses\":" << s.total_misses
                        << ",\"evictions\":" << s.total_evictions << "}";
                    send_json_response(cli_fd, 200, "OK", oss.str());
                } else if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
                    std::string mjson = "{\"object\":\"list\",\"data\":[{\"id\":"
                        + JsonValue::escape_str(opts.model_id)
                        + ",\"object\":\"model\",\"created\":1760000000,\"owned_by\":\"strix-qwen4\","
                        + "\"max_model_len\":" + std::to_string(engine.config().max_context)
                        + ",\"context_length\":" + std::to_string(engine.config().max_context)
                        + "}]}";
                    send_json_response(cli_fd, 200, "OK", mjson);
                } else if (req.method == "GET" && req.path == "/slots") {
                    send_json_response(cli_fd, 200, "OK", reg.slots_json());
                } else if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/chat/completions")) {
                    std::lock_guard<std::mutex> lk(engine_mtx);
                    if (!g_server_stop.load() && !is_client_disconnected(cli_fd)) {
                        handle_chat_completions(cli_fd, engine, opts, req.body, ++req_seq, reg);
                    }
                } else {
                    send_json_response(cli_fd, 404, "Not Found",
                                       "{\"error\":{\"message\":\"Not found\",\"type\":\"invalid_request_error\"}}");
                }
            }
            ::close(cli_fd);
            active_workers.fetch_sub(1);
        }).detach();
    }

    ::close(srv_fd);
    // Wait briefly for any active inference worker to finish cleanly before destroying GPU state
    for (int i = 0; i < 100 && active_workers.load() > 0; ++i) {
        ::usleep(50000);
    }
    fprintf(stderr, "[strix-server] Shutdown cleanly.\n");
    return 0;
}

} // namespace strix
