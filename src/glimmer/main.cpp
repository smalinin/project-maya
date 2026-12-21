#include "model.hpp"
#include <atomic>
#include <chrono>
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
    int limit = 0, top_k = 64;
    float temp = 1.f, top_p = .95f, min_p = 0;
    mt19937 gen{random_device{}()};
    explicit Request(const string &line) {
        istringstream in(line);
        string s;
        if (!(in >> s >> limit) || s != "GEN" || limit < 0)
            throw runtime_error("expected GEN length [options] token_ids");
        while (in >> s) {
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
    int sample(const vector<float> &x) {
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

struct Session {
    Engine &engine;
    const Options &opt;
    Tokens history;
    ofstream trace;
    void generate(Request r, atomic<bool> &cancel) {
        int n = r.ids.size();
        if (n >= opt.ctx)
            throw runtime_error("prompt exceeds context");
        int reuse = 0;
        while (reuse < n - 1 && reuse < int(history.size()) && history[reuse] == r.ids[reuse])
            ++reuse;
        history.resize(reuse);
        auto t = Clock::now();
        vector<float> x;
        for (int i = reuse; i < n && !cancel;) {
            int count = min(n - i, opt.chunk);
            auto input = span(r.ids).subspan(i, count);
            x = engine.run(input, i, i + count == n);
            history.insert(history.end(), input.begin(), input.end());
            i += count;
            double m = elapsed(t);
            cout << "PP " << i << " " << n << " " << m << " " << 1000 * (i - reuse) / max(m, .001) << " "
                 << reuse << endl;
        }
        double pp = elapsed(t);
        if (trace.is_open() && !x.empty()) {
            trace.write(reinterpret_cast<char *>(x.data()), x.size() * sizeof(float));
            trace.flush();
        }
        t = Clock::now();
        int produced = 0;
        string why = "length";
        int max_new = min(r.limit ? r.limit : opt.ctx - n, opt.ctx - n);
        while (produced < max_new && !cancel) {
            int token = r.sample(x);
            cout << "T " << token << endl;
            ++produced;
            if (token == 200001 || token == 200008) {
                why = "stop";
                break;
            }
            if (produced == max_new)
                break;
            x = engine.run(span(&token, 1), history.size());
            history.push_back(token);
        }
        cout << "DONE " << produced << " " << n << " " << pp << " " << elapsed(t) << " "
             << (cancel ? "cancel" : why) << " 0 0 " << reuse << " 0 0" << endl;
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
    cout << "INFO engine_kind=glimmer kv=f16 spec=0 layers=52 swa=2048\nREADY " << session.opt.ctx << " stop"
         << endl;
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
            cout << "OK" << endl;
            continue;
        }
        try {
            session.generate(Request(cmd), *stop);
        } catch (const exception &e) {
            session.history.clear();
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
        string mode, trace, ids;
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
                        "[--dump-logits FILE]\n";
                return 0;
            }
            if (k == "--model")
                opt.path = value();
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
                cout << "VRAM dev=" << p.gpu << " weights=" << p.weights << " kv=" << p.cache
                     << " layers=" << p.first << "-" << p.end - 1 << endl;
            return 0;
        }
        Engine engine(m, plan);
        Session session{engine, opt, {}, {}};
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
