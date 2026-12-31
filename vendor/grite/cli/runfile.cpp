#include "runfile.hpp"
#include <grite/version.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <initializer_list>
#include <locale>
#include <stdexcept>
#include <string_view>

namespace grite_run {
namespace {
[[noreturn]] void bad(const std::string& message) {
    throw std::invalid_argument("run file: " + message);
}

// FIPS 180-4 SHA-256; no dependency or subprocess required.
class Sha256 {
public:
    void add(const char* p, std::size_t size) {
        total_ += size;
        while (size) {
            const auto n = std::min(size, block_.size() - used_);
            for (std::size_t i=0;i<n;++i) block_[used_+i]=static_cast<unsigned char>(p[i]);
            used_+=n; p+=n; size-=n;
            if (used_==block_.size()) { compress(); used_=0; }
        }
    }
    std::string finish() {
        const auto bits=total_*8;
        char pad[128]{}; pad[0]=static_cast<char>(0x80);
        const auto padding=used_<56 ? 56-used_ : 120-used_;
        add(pad,padding);
        char length[8];
        for (unsigned i=0;i<8;++i) length[i]=static_cast<char>((bits>>(56-8*i))&255);
        add(length,8);
        constexpr char hex[]="0123456789abcdef";
        std::string result;
        for (auto value:h_) for(int i=28;i>=0;i-=4) result+=hex[(value>>i)&15];
        return result;
    }
private:
    void compress() {
        constexpr std::array<std::uint32_t,64> k={
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
            0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
            0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
            0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
            0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
            0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
            0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
        std::array<std::uint32_t,64> w{};
        for (unsigned i=0;i<16;++i) for(unsigned j=0;j<4;++j)
            w[i]=(w[i]<<8)|block_[4*i+j];
        for (unsigned i=16;i<64;++i) {
            const auto a=w[i-15],b=w[i-2];
            w[i]=w[i-16]+(std::rotr(a,7)^std::rotr(a,18)^(a>>3))+w[i-7]+(std::rotr(b,17)^std::rotr(b,19)^(b>>10));
        }
        auto [a,b,c,d,e,f,g,h]=h_;
        for (unsigned i=0;i<64;++i) {
            const auto t1=h+(std::rotr(e,6)^std::rotr(e,11)^std::rotr(e,25))+((e&f)^(~e&g))+k[i]+w[i];
            const auto t2=(std::rotr(a,2)^std::rotr(a,13)^std::rotr(a,22))+((a&b)^(a&c)^(b&c));
            h=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
        }
        const std::array<std::uint32_t,8> tmp={a,b,c,d,e,f,g,h};
        for(unsigned i=0;i<8;++i) h_[i]+=tmp[i];
    }
    std::array<std::uint32_t,8> h_={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    std::array<unsigned char,64> block_{};
    std::size_t used_=0;
    std::uint64_t total_=0;
};

// Only the data types used by the v1 contract are admitted. Bounded,
// recursive-descent JSON parser; no permissive coercion, duplicate keys,
// arrays, non-ASCII paths, control codes, or non-JSON number syntax.
struct Value {
    enum Kind { object, string, number, nil } kind;
    std::map<std::string,Value> fields;
    std::string text;
};
class Parser {
public:
    explicit Parser(std::string_view input):s_(input){}
    Value parse() {
        auto value=read(0); space();
        if(i_!=s_.size()) bad("trailing JSON");
        return value;
    }
private:
    char peek() const { return i_<s_.size()?s_[i_]:'\0'; }
    char take() { if(i_==s_.size()) bad("truncated JSON"); return s_[i_++]; }
    void space(){ while(peek()==' '||peek()=='\r'||peek()=='\n'||peek()=='\t') ++i_; }
    bool digit() const { return peek()>='0'&&peek()<='9'; }
    void expect(char c){space(); if(take()!=c)bad("expected JSON delimiter");}
    std::string string(){
        expect('"'); std::string out;
        for(;;) {
            const unsigned char c=take();
            if(c=='"')return out;
            if(c<32 || c>126)bad("expected printable ASCII string");
            if(c=='\\') {
                const char a=take();
                if(a=='"'||a=='\\'||a=='/') out+=a;
                else if(a=='u') {
                    unsigned v=0;
                    for(int j=0;j<4;++j) {
                        const char h=take();
                        const int d=h>='0'&&h<='9'?h-'0':h>='a'&&h<='f'?h-'a'+10:h>='A'&&h<='F'?h-'A'+10:-1;
                        if(d<0)bad("invalid JSON unicode escape");
                        v=v*16+static_cast<unsigned>(d);
                    }
                    if(v<32||v>126)bad("expected printable ASCII string");
                    out+=static_cast<char>(v);
                } else bad("unsupported string escape");
            } else out+=static_cast<char>(c);
        }
    }
    Value read(unsigned depth) {
        if(depth>6)bad("JSON nesting exceeds limit");
        space();
        if(peek()=='{') {
            ++i_; space(); Value v{Value::object,{},{}};
            if(peek()=='}'){++i_;return v;}
            for(;;){
                const auto key=string(); expect(':');
                if(!v.fields.emplace(key,read(depth+1)).second)bad("duplicate key: "+key);
                space(); char delim=take(); if(delim=='}')return v;
                if(delim!=',')bad("expected object comma");
            }
        }
        if(peek()=='"')return {Value::string,{},string()};
        if(s_.substr(i_,4)=="null"){i_+=4;return {Value::nil,{},{}};}
        const auto start=i_;
        if(peek()=='-')++i_;
        if(peek()=='0')++i_;
        else {if(!digit())bad("expected JSON value"); while(digit())++i_;}
        if(peek()=='.'){++i_;if(!digit())bad("invalid fractional number");while(digit())++i_;}
        if(peek()=='e'||peek()=='E'){++i_;if(peek()=='+'||peek()=='-')++i_;if(!digit())bad("invalid exponent");while(digit())++i_;}
        return {Value::number,{},std::string(s_.substr(start,i_-start))};
    }
    std::string_view s_;
    std::size_t i_=0;
};
const Value& field(const Value& v,const std::string& key) {
    if(v.kind!=Value::object || !v.fields.contains(key))bad("missing "+key);
    return v.fields.at(key);
}
void keys(const Value& v,std::initializer_list<std::string_view> expected) {
    if(v.kind!=Value::object)bad("expected JSON object");
    for(const auto& [key,value]:v.fields) {
        (void)value;
        if(std::find(expected.begin(),expected.end(),key)==expected.end())bad("unknown key: "+key);
    }
    for(auto key:expected) field(v,std::string(key));
}
std::string str(const Value& v) {
    if(v.kind!=Value::string)bad("expected JSON string"); return v.text;
}
bool hex(const std::string& s,std::size_t size) {
    return s.size()==size&&std::all_of(s.begin(),s.end(),[](char c){return (c>='0'&&c<='9')||(c>='a'&&c<='f');});
}
void parameters(RunFile& run,const Value& v,std::initializer_list<std::string_view> expected) {
    keys(v,expected);
    for(auto key:expected) {
        const auto& item=field(v,std::string(key));
        const bool is_text=key=="b-geometry"||key=="b-norm"||key=="observer";
        if(item.kind!=(is_text?Value::string:Value::number))bad("wrong parameter type: "+std::string(key));
        run.arguments.emplace("--"+std::string(key),item.text);
    }
    // Gold previously had no CLI allocation cap; limit external run files
    // without altering the direct CLI's semantics for valid requests.
    for(auto [key,limit]: {std::pair{"--size",2048},std::pair{"--workers",256}}) {
        if(!run.arguments.contains(key))continue;
        const auto& text=run.arguments.at(key);
        int n=0;
        for(char c:text) {
            if(c<'0'||c>'9'||n>limit)bad("invalid bounded integer: "+std::string(key));
            n=10*n+(c-'0');
        }
        if(n<1||n>limit)bad("invalid bounded integer: "+std::string(key));
    }
}
bool portable_component(const std::string& c) {
    if(c.empty()||c=="."||c==".."||c.front()==' '||c.back()==' '||c.back()=='.')return false;
    for(char x:c)if(!((x>='A'&&x<='Z')||(x>='a'&&x<='z')||(x>='0'&&x<='9')||x==' '||x=='.'||x=='_'||x=='-'))return false;
    std::string stem=c.substr(0,c.find('.'));
    while(!stem.empty()&&stem.back()==' ')stem.pop_back();
    for(char& x:stem)if(x>='a'&&x<='z')x=static_cast<char>(x-'a'+'A');
    if(stem=="CON"||stem=="NUL"||stem=="AUX"||stem=="PRN")return false;
    if(stem.size()==4&&(stem.starts_with("COM")||stem.starts_with("LPT"))&&stem[3]>='0'&&stem[3]<='9')return false;
    return true;
}
Asset asset(const Value& value,const std::filesystem::path& base) {
    keys(value,{"path","sha256"});
    Asset a{str(field(value,"path")),str(field(value,"sha256")),base};
    if(!hex(a.sha256,64))bad("asset SHA-256 must be lowercase hex");
    if(a.path.size()>1024)bad("asset path too long");
    std::size_t pos=0;
    for(;;) {
        auto slash=a.path.find('/',pos);
        auto part=a.path.substr(pos,slash==std::string::npos?slash:slash-pos);
        if(!portable_component(part))bad("nonportable asset path: "+a.path);
        a.resolved/=part;
        std::error_code ec;
        const auto status=std::filesystem::symlink_status(a.resolved,ec);
        if(ec||std::filesystem::is_symlink(status))bad("missing or symlink asset path: "+a.path);
        if(slash==std::string::npos){
            if(!std::filesystem::is_regular_file(status))bad("asset must be a regular file");
            break;
        }
        if(!std::filesystem::is_directory(status))bad("asset parent not a directory");
        pos=slash+1;
    }
    // Canonical containment check also catches Windows directory reparse
    // points which are not reported as symlinks by all implementations.
    std::error_code ec;
    const auto canonical=std::filesystem::canonical(a.resolved,ec);
    if(ec)bad("cannot resolve asset");
    auto it=canonical.begin();
    for(auto root=base.begin();root!=base.end();++root,++it)
        if(it==canonical.end()||*it!=*root)bad("asset escapes bundle");
    a.resolved=canonical;
    return a;
}
} // namespace

RunFile load(const std::filesystem::path& path) {
    std::error_code ec;
    if(!std::filesystem::is_regular_file(path,ec))bad("expected regular run file");
    std::ifstream file(path,std::ios::binary);
    std::array<char,65537> buffer{};
    file.read(buffer.data(),static_cast<std::streamsize>(buffer.size()));
    const auto size=static_cast<std::size_t>(file.gcount());
    if(file.bad()||!file.eof()||size>65536)bad("run file unreadable or exceeds 65536 bytes");
    std::string bytes(buffer.data(),size);
    Sha256 hash; hash.add(bytes.data(),bytes.size());
    auto root=Parser(bytes).parse();
    keys(root,{"schema_version","engine","engine_version","engine_revision","command","parameters","assets"});
    const auto& schema=field(root,"schema_version");
    if(schema.kind!=Value::number||schema.text!="1")bad("unsupported schema version");
    if(str(field(root,"engine"))!="GRITE"||str(field(root,"engine_version"))!=grite::version)bad("incompatible engine or version");
    const auto& rev=field(root,"engine_revision");
    if(rev.kind!=Value::nil) {
        const auto revision=str(rev);
        if(!hex(revision,40)||revision!=grite::revision)bad("incompatible engine revision");
    }
    RunFile run{str(field(root,"command")),{}, {},hash.finish()};
    const auto& p=field(root,"parameters");
    const auto& assets=field(root,"assets");
    if(run.command=="gold") {
        parameters(run,p,{"test","size","camera-radius-m","fov-m","workers","tau-cut","rtol","atol","n-sub"});
        keys(assets,{});
    } else if(run.command=="riaf") {
        parameters(run,p,{"a","r-g-cm","size","workers","camera-radius-m","fov-m","theta-deg","phi-deg","nu-hz","lam-max","rtol","atol","tau-cut","n-sub","r-max","r-ref","n-e0","n-index","theta-e0","theta-index","scale-height","kappa-k","kappa-ff","b-geometry","b-norm","b0","b-index","plasma-beta","ion-temperature-ratio","helical-pitch","horizon-gap"});
        keys(assets,{});
    } else if(run.command=="grmhd") {
        parameters(run,p,{"size","workers","camera-radius-m","fov-m","theta-deg","phi-deg","nu-hz","lam-max","rtol","atol","tau-cut","n-sub","r-high","r-low","sigma-cut","gamma-electron","gamma-proton","horizon-gap"});
        keys(assets,{"snapshot"});
    } else if(run.command=="trace-batch") {
        parameters(run,p,{"mass","a","charge","r","theta-deg","phi-deg","observer","workers","rtol","atol","lam-max","nfev-max"});
        keys(assets,{"directions"});
    } else bad("unsupported command");
    if(!assets.fields.empty()) {
        const auto base=std::filesystem::canonical(std::filesystem::absolute(path).parent_path(),ec);
        if(ec)bad("cannot resolve run file parent");
        for(const auto& [key,value]:assets.fields) {
            auto a=asset(value,base);
            run.arguments.emplace("--"+key,a.path);
            run.assets.emplace(key,std::move(a));
        }
    }
    return run;
}

void write_provenance(std::ostream& out,const RunFile& run) {
    // All strings below were restricted to hex digits or safe path components.
    out<<",\"run_file\":{\"schema_version\":1,\"sha256\":\""<<run.sha256<<"\",\"assets\":{";
    bool first=true;
    for(const auto& [key,a]:run.assets) {
        if(!first)out<<',';
        first=false;
        out<<'"'<<key<<"\":{\"path\":\""<<a.path<<"\",\"sha256\":\""<<a.sha256<<"\"}";
    }
    out<<"}}";
}

struct VerifiedAsset::Impl : std::streambuf {
    explicit Impl(const Asset& asset):file(asset.resolved,std::ios::binary),expected(asset.sha256),input(this) {
        if(!file)bad("cannot open asset");
        input.imbue(std::locale::classic());
    }
    int_type underflow() override {
        if(gptr()&&gptr()<egptr())return traits_type::to_int_type(*gptr());
        file.read(buffer.data(),static_cast<std::streamsize>(buffer.size()));
        const auto count=file.gcount();
        if(file.bad())bad("asset read failed");
        if(count==0){ended=true;return traits_type::eof();}
        bytes+=static_cast<std::uint64_t>(count);
        if(bytes>2147483648ULL)bad("asset exceeds 2 GiB byte limit");
        hash.add(buffer.data(),static_cast<std::size_t>(count));
        setg(buffer.data(),buffer.data(),buffer.data()+count);
        return traits_type::to_int_type(*gptr());
    }
    std::ifstream file;
    std::string expected;
    std::istream input;
    Sha256 hash;
    std::array<char,65536> buffer{};
    std::uint64_t bytes=0;
    bool ended=false,verified=false;
};
VerifiedAsset::VerifiedAsset(const Asset& a):impl_(std::make_unique<Impl>(a)){}
VerifiedAsset::~VerifiedAsset()=default;
std::istream& VerifiedAsset::stream(){return impl_->input;}
void VerifiedAsset::verify() {
    if(impl_->verified)return;
    if(!impl_->ended||impl_->input.bad()||impl_->hash.finish()!=impl_->expected)bad("asset SHA-256 mismatch or incomplete read");
    impl_->verified=true;
}
} // namespace grite_run

