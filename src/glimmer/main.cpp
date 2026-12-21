#include "model.hpp"
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <thread>

using namespace std;
namespace glimmer {
using Clock = chrono::steady_clock;
static double elapsed(Clock::time_point t) {
    return chrono::duration<double, milli>(Clock::now() - t).count();
}
struct Request {
    Tokens ids;
    string media;
    int limit = 0, top_k = 64;
    float temp = 1.f, top_p = .95f, min_p = 0;
    mt19937 gen{random_device{}()};
    explicit Request(const string &line) {
        istringstream in(line);
        string s;
        if (!(in >> s >> limit) || (s != "GEN" && s != "GENI") || limit < 0)
            throw runtime_error("expected GEN length [options] token_ids");
        bool path = s == "GENI";
        while (in >> s) {
            if (path && s.find('=') == string::npos) {
                media = s;
                path = false;
                continue;
            }
            auto p = s.find('=');
            if (p == string::npos) {
                ids = parse_numbers(s);
                continue;
            }
            string k = s.substr(0, p), v = s.substr(p + 1);
            if (k == "temperature")
                temp = stof(v);
            else if (k == "seed")
                gen.seed(stoul(v));
            else if (k == "top_p")
                top_p = stof(v);
            else if (k == "top_k")
                top_k = stoi(v);
            else if (k == "min_p")
                min_p = stof(v);
        }
        if (ids.empty() || !(temp >= 0 && isfinite(temp) && top_k >= 0 && top_p > 0 && top_p <= 1 &&
                             min_p >= 0 && min_p <= 1))
            throw runtime_error("invalid prompt or sampling parameters");
    }
    int sample(span<const float> x) {
        if (temp == 0 || top_k == 1)
            return max_element(x.begin(), x.end()) - x.begin();
        Tokens order(V);
        iota(order.begin(), order.end(), 0);
        int k = top_k ? min(V, top_k) : V;
        partial_sort(order.begin(), order.begin() + k, order.end(),
                     [&](int a, int b) { return x[a] > x[b]; });
        vector<double> prob;
        double sum = 0;
        for (int i = 0; i < k; ++i) {
            double p = exp(double(x[order[i]] - x[order[0]]) / temp);
            if (p < min_p)
                break;
            prob.push_back(p);
            sum += p;
        }
        double left = top_p * sum;
        for (size_t i = 0; i < prob.size(); ++i)
            if ((left -= prob[i]) <= 0) {
                prob.resize(i + 1);
                break;
            }
        return order[discrete_distribution<int>(prob.begin(), prob.end())(gen)];
    }
};

// One record per still image or sampled pair. Decode lazily, so long videos
// only need a single pair of embeddings in host memory.
struct Media {
    ifstream file;
    int start = INT_MAX, width = 0, height = 0, frames = 0, count = 0, remaining = 0;
    explicit Media(const string &path, const Tokens &ids) {
        if (path.empty())
            return;
        file.open(path, ios::binary);
        uint32_t magic = 0;
        file.read(reinterpret_cast<char *>(&magic), 4);
        file.read(reinterpret_cast<char *>(&remaining), 4);
        if (!file || magic != 0x31495647 || remaining < 1 || remaining > int(ids.size()))
            throw runtime_error("invalid Glimmer media header");
        next(0, ids);
    }
    void next(int at, const Tokens &ids) {
        if (!remaining) {
            start = INT_MAX;
            return;
        }
        --remaining;
        int32_t a[4]{};
        file.read(reinterpret_cast<char *>(a), sizeof(a));
        start = a[0];
        width = a[1];
        height = a[2];
        frames = a[3];
        int patch = frames == 1 ? 28 : 56;
        if (!file || start < at || (frames != 1 && frames != 2) || width <= 0 || height <= 0 ||
            width % patch || height % patch || int64_t(width) * height > 4096 * 28 * 28)
            throw runtime_error("invalid Glimmer media geometry");
        count = width / patch * (height / patch);
        if (size_t(start) + count > ids.size() ||
            !all_of(ids.begin() + start, ids.begin() + start + count, [](int t) { return t == 200092; }))
            throw runtime_error("media does not match placeholder span");
    }
    vector<float> encode(Engine &engine) {
        vector<uint8_t> rgb(width * height * frames * 3);
        if (!file.read(reinterpret_cast<char *>(rgb.data()), rgb.size()))
            throw runtime_error("truncated Glimmer RGB stream");
        return engine.encode(width, height, frames, rgb);
    }
};

struct Session {
    Engine &engine;
    const Options &opt;
    Tokens history;
    ofstream trace, vision_trace;
    int high_water = 0, prompt_size = 0;
    vector<float> prompt_logits;
    void generate(Request r, atomic<bool> &cancel) {
        int n = r.ids.size();
        if (n >= opt.ctx)
            throw runtime_error("prompt exceeds context");
        Media media(r.media, r.ids);
        if (!r.media.empty())
            history.clear();
        int reuse = 0;
        while (reuse < n && reuse < prompt_size && reuse < int(history.size()) &&
               history[reuse] == r.ids[reuse])
            ++reuse;
        // A shorter GEMM for a changed tail can alter quantized logits. Resume
        // only at a prefill boundary. For an exact repeat reuse the logits too.
        if (reuse != n || n != prompt_size || prompt_logits.empty())
            reuse = min(reuse, n - 1) / opt.chunk * opt.chunk;
        if ((!opt.full || !opt.draft.empty()) && high_water - max(0, reuse - W + 1) > opt.ring())
            reuse = 0;
        if (!reuse)
            high_water = 0;
        history.resize(reuse);
        auto t = Clock::now();
        vector<float> x;
        if (reuse == n) {
            x = prompt_logits;
            cout << "PP " << n << " " << n << " 0 0 " << n << endl;
        }
        prompt_logits.clear();
        prompt_size = 0;
        vector<float> embeddings;
        for (int i = reuse; i < n && !cancel;) {
            if (i == media.start) {
                embeddings = media.encode(engine);
                if (vision_trace.is_open()) {
                    vision_trace.write(reinterpret_cast<const char *>(embeddings.data()),
                                       embeddings.size() * sizeof(float));
                    vision_trace.flush();
                }
            }
            if (cancel)
                break;
            bool visual = !embeddings.empty();
            int end = visual ? media.start + media.count : min(n, media.start);
            int count = min(end - i, opt.chunk);
            auto input = span(r.ids).subspan(i, count);
            auto data = span<const float>(embeddings);
            if (visual)
                data = data.subspan(size_t(i - media.start) * E, count * E);
            x = engine.run(input, i, i + count == n, false, data);
            if (visual && i + count == end) {
                embeddings.clear();
                media.next(end, r.ids);
            }
            history.insert(history.end(), input.begin(), input.end());
            i += count;
            double m = elapsed(t);
            cout << "PP " << i << " " << n << " " << m << " " << 1000 * (i - reuse) / max(m, .001) << " "
                 << reuse << endl;
        }
        double pp = elapsed(t);
        if (!cancel && r.media.empty()) {
            prompt_size = n;
            prompt_logits = x;
        }
        if (trace.is_open() && !x.empty()) {
            trace.write(reinterpret_cast<char *>(x.data()), x.size() * sizeof(float));
            trace.flush();
        }
        t = Clock::now();
        int produced = 0;
        string why = "length";
        int max_new = min(r.limit ? r.limit : opt.ctx - n, opt.ctx - n);
        int kept = 0, offered = 0;
        auto emit = [&](int token) {
            cout << "T " << token << endl;
            ++produced;
            if (token == 200001 || token == 200008)
                why = "stop";
            return why == "length" && produced < max_new && !cancel;
        };
        int token = cancel ? 0 : r.sample(x);
        while (!cancel && emit(token)) {
            int start = history.size();
            int count = min(opt.nmax, max_new - produced);
            if (opt.draft.empty()) {
                x = engine.run(span(&token, 1), start);
                history.push_back(token);
                token = r.sample(x);
                continue;
            }
            // Even a low-confidence draft writes its entire noise block.
            high_water = max(high_water, start + count + 1);
            auto guesses = engine.predict(token, start, count);
            if (cancel)
                break;
            offered += guesses.size();
            Tokens block{token};
            block.insert(block.end(), guesses.begin(), guesses.end());
            auto batch = engine.run(block, start, true, true);
            int confirmed = 1;
            // Each token is sampled exactly once from the target distribution.
            // A mismatch becomes the next anchor, without consuming another draw.
            bool done = false;
            for (int i = 0; i < int(block.size()); ++i) {
                if (cancel) {
                    done = true;
                    break;
                }
                token = r.sample(span(batch).subspan(i * V, V));
                if (i + 1 == int(block.size()) || token != block[i + 1])
                    break;
                ++kept;
                if (!emit(token)) {
                    done = true;
                    break;
                }
                ++confirmed;
            }
            engine.commit(start, confirmed);
            history.insert(history.end(), block.begin(), block.begin() + confirmed);
            if (done)
                break;
        }
        high_water = max(high_water, int(history.size()));
        if (!r.media.empty())
            history.clear();
        cout << "DONE " << produced << " " << n << " " << pp << " " << elapsed(t) << " "
             << (cancel ? "cancel" : why) << " " << kept << " " << offered << " " << reuse << " 0 0" << endl;
    }
};
static void serve(Session &session) {
    mutex lock;
    condition_variable cv;
    using Stop = shared_ptr<atomic<bool>>;
    deque<pair<string, Stop>> requests;
    bool eof = false;
    thread reader([&] {
        Stop last;
        for (string line; getline(cin, line);) {
            if (line == "STOP") {
                if (last)
                    *last = true;
                continue;
            }
            if (line == "QUIT")
                break;
            last = make_shared<atomic<bool>>(false);
            {
                lock_guard g(lock);
                requests.emplace_back(move(line), last);
            }
            cv.notify_one();
        }
        {
            lock_guard g(lock);
            eof = true;
        }
        cv.notify_one();
    });
    cout << "INFO engine_kind=glimmer kv=f16 dflash=" << (!session.opt.draft.empty())
         << " spec=" << (session.opt.draft.empty() ? 0 : session.opt.nmax)
         << (session.opt.vision.empty() ? "" : " vision=glimmer") << " layers=52 swa=2048\nREADY "
         << session.opt.ctx << " stop" << endl;
    for (;;) {
        unique_lock guard(lock);
        cv.wait(guard, [&] { return eof || !requests.empty(); });
        if (requests.empty())
            break;
        auto [cmd, stop] = move(requests.front());
        requests.pop_front();
        guard.unlock();
        if (cmd == "RESET") {
            session.history.clear();
            session.prompt_logits.clear();
            session.prompt_size = 0;
            cout << "OK" << endl;
            continue;
        }
        try {
            session.generate(Request(cmd), *stop);
        } catch (const exception &e) {
            session.history.clear();
            session.prompt_logits.clear();
            session.prompt_size = 0;
            cout << "ERR " << e.what() << "\nDONE 0 0 0 0 error 0 0 0 0 0" << endl;
        }
    }
    reader.join();
}
} // namespace glimmer
int main(int argc, char **argv) {
    using namespace glimmer;
    try {
        Options opt;
        string mode, trace, vision_trace, ids;
        int max_new = 32;
        for (int i = 1; i < argc; ++i) {
            string k = argv[i];
            auto value = [&]() {
                if (++i >= argc)
                    throw runtime_error("missing value for " + k);
                return string(argv[i]);
            };
            if (k == "--help") {
                cout << "maya-glimmer --model FILE --check|--info|--plan|--serve|--ids CSV [--max-new N] "
                        "[--gpus 0,1] [--layer-split "
                        "auto|COUNTS] [--max-context N] [--chunk N] [--kv f16] [--reserve-mib N] "
                        "[--swa-full] [--dflash FILE --spec-draft-n-max 4 --spec-draft-p-min 0] [--mmproj "
                        "FILE] [--dump-logits FILE] [--dump-vision FILE]\n";
                return 0;
            }
            if (k == "--model")
                opt.path = value();
            else if (k == "--dflash")
                opt.draft = value();
            else if (k == "--mmproj")
                opt.vision = value();
            else if (k == "--spec-draft-n-max")
                opt.nmax = stoi(value());
            else if (k == "--spec-draft-p-min")
                opt.pmin = stof(value());
            else if (k == "--ids") {
                ids = value();
                mode = k;
            } else if (k == "--max-new")
                max_new = stoi(value());
            else if (k == "--gpus")
                opt.devices = parse_numbers(value());
            else if (k == "--layer-split")
                opt.split = value();
            else if (k == "--max-context")
                opt.ctx = stoi(value());
            else if (k == "--reserve-mib")
                opt.reserve = stoi(value());
            else if (k == "--chunk")
                opt.chunk = stoi(value());
            else if (k == "--swa-full")
                opt.full = true;
            else if (k == "--dump-vision")
                vision_trace = value();
            else if (k == "--dump-logits")
                trace = value();
            else if (k == "--kv") {
                if (value() != "f16")
                    throw runtime_error("expected --kv f16");
            } else if (k == "--serve" || k == "--info" || k == "--check" || k == "--plan")
                mode = k;
            else
                throw runtime_error("unknown flag " + k);
        }
        if (opt.path.empty() || mode.empty())
            throw runtime_error("use --help for usage");
        Model m(opt);
        cerr << "Muse Glimmer: " << m.file.tensors().size() << " tensors, "
             << count(m.local, m.local + N, true) << " SWA, " << opt.ctx << " context\n";
        if (mode == "--check" || mode == "--info")
            return 0;
        auto plan = m.plan();
        if (mode == "--plan") {
            for (auto p : plan)
                cout << "VRAM dev=" << p.gpu << " weights=" << p.weights
                     << " drafter=" << (p.end == N ? m.draft_bytes : 0)
                     << " vision_own=" << (p.first == 0 ? m.vision_bytes : 0) << " kv=" << p.cache
                     << " layers=" << p.first << "-" << p.end - 1 << endl;
            return 0;
        }
        Engine engine(m, plan);
        Session session{engine, opt, {}, {}, {}, 0, 0, {}};
        if (!vision_trace.empty()) {
            session.vision_trace.open(vision_trace, ios::binary);
            if (!session.vision_trace)
                throw runtime_error("cannot open vision dump");
        }
        if (!trace.empty()) {
            session.trace.open(trace, ios::binary);
            if (!session.trace)
                throw runtime_error("cannot open logits file");
        }
        if (mode == "--ids") {
            atomic<bool> cancel{false};
            session.generate(Request("GEN " + to_string(max_new) + " temperature=0 " + ids), cancel);
        } else {
            serve(session);
        }
        return 0;
    } catch (const exception &e) {
        cerr << "maya-glimmer: " << e.what() << endl;
        return 1;
    }
}
