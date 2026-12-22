#include "model.hpp"
#include <algorithm>
#include <charconv>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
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
static int64_t number(string_view text, const char *what) {
    int64_t n;
    auto end = text.data() + text.size();
    auto result = from_chars(text.data(), end, n);
    if (result.ec != errc{} || result.ptr != end || n < 0)
        throw runtime_error(string("invalid ") + what);
    return n;
}
static mutex output_lock;
template <class... Args> static void reply(const char *kind, int64_t rid, const Args &...values) {
    lock_guard guard(output_lock);
    cout << kind;
    if (rid >= 0)
        cout << " " << rid;
    ((cout << " " << values), ...);
    cout << endl;
}
// A placeholder token identifies a position, not the pixels at that position.
// Compare the actual GVI records, including geometry, across temporary files.
// Bound retained RGB per slot. Stream the rest of long videos one pair at a time.
struct Picture {
    int start, width, height, frames;
    streamoff offset;
    vector<uint8_t> rgb;
    int count() const {
        int patch = frames == 1 ? 28 : 56;
        return width / patch * (height / patch);
    }
    int bytes() const { return width * height * frames * 3; }
    bool matches(const Picture &other) const {
        return !rgb.empty() && start == other.start && width == other.width && height == other.height &&
               frames == other.frames && rgb == other.rgb;
    }
};
struct Media {
    ifstream file;
    vector<Picture> pictures;
    void open(const string &path, const Tokens &ids) {
        if (path.empty())
            return;
        file.open(path, ios::binary);
        uint32_t magic = 0;
        int32_t records = 0;
        file.read(reinterpret_cast<char *>(&magic), 4);
        file.read(reinterpret_cast<char *>(&records), 4);
        if (!file || magic != 0x31495647 || records < 1 || records > int(ids.size()))
            throw runtime_error("invalid Glimmer media header");
        int at = 0, budget = 64 * 1024 * 1024;
        for (int i = 0; i < records; ++i) {
            int32_t a[4]{};
            file.read(reinterpret_cast<char *>(a), sizeof(a));
            auto [start, width, height, frames] = a;
            int patch = frames == 1 ? 28 : 56;
            if (!file || start < at || (frames != 1 && frames != 2) || width <= 0 || height <= 0 ||
                width % patch || height % patch || int64_t(width) * height > 4096 * 28 * 28)
                throw runtime_error("invalid Glimmer media geometry");
            Picture pic{start, width, height, frames, file.tellg(), {}};
            if (size_t(start) + pic.count() > ids.size() ||
                !all_of(ids.begin() + start, ids.begin() + start + pic.count(), [](int t) { return t == 200092; }))
                throw runtime_error("media does not match placeholder span");
            at = start + pic.count();
            if (pic.bytes() <= budget) {
                budget -= pic.bytes();
                pic.rgb = read(pic);
            } else {
                budget = 0;
                file.seekg(pic.bytes(), ios::cur);
            }
            pictures.push_back(move(pic));
        }
    }
    vector<uint8_t> read(const Picture &pic) {
        vector<uint8_t> rgb(pic.bytes());
        if (!file.read(reinterpret_cast<char *>(rgb.data()), rgb.size()))
            throw runtime_error("truncated Glimmer RGB stream");
        return rgb;
    }
    vector<float> encode(Engine &engine, const Picture &pic) {
        if (!pic.rgb.empty())
            return engine.encode(pic.width, pic.height, pic.frames, pic.rgb);
        file.seekg(pic.offset);
        return engine.encode(pic.width, pic.height, pic.frames, read(pic));
    }
};

struct Request {
    int slot = -1;
    string turn;
    Tokens ids;
    Media media;
    int limit = 0, top_k = 64;
    float temp = 1.f, top_p = .95f, min_p = 0;
    mt19937 gen{random_device{}()};
    explicit Request(const string &line) {
        istringstream in(line);
        string s;
        if (!(in >> s >> limit) || (s != "GEN" && s != "GENI") || limit < 0)
            throw runtime_error("expected GEN length [options] token_ids");
        string media_path;
        bool path = s == "GENI";
        while (in >> s) {
            if (path && s.find('=') == string::npos) {
                media_path = s;
                path = false;
                continue;
            }
            auto p = s.find('=');
            if (p == string::npos) {
                ids = parse_numbers(s);
                continue;
            }
            string k = s.substr(0, p), v = s.substr(p + 1);
            if (k == "slot") {
                auto index = number(v, "slot");
                if (index >= 8)
                    throw runtime_error("slot out of range");
                slot = int(index);
            } else if (k == "turn")
                turn = v;
            else if (k == "temperature")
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
        if (path || ids.empty() ||
            !(temp >= 0 && isfinite(temp) && top_k >= 0 && top_p > 0 && top_p <= 1 && min_p >= 0 &&
              min_p <= 1))
            throw runtime_error("invalid prompt or sampling parameters");
        media.open(media_path, ids);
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

struct Completion {
    int produced, prompt;
    double pp_ms, tg_ms;
    string reason;
    int kept, offered, reused;
    void send(int64_t rid) const {
        reply("DONE", rid, produced, prompt, pp_ms, tg_ms, reason, kept, offered, reused, 0, 0);
    }
};
// Only ready decoders rendezvous here. No barrier with prefill, a cancelled
// request or an idle slot. Disjoint groups may pipeline across GPUs.
class DecodeQueue {
    struct Work {
        Decode *step;
        bool done = false;
        exception_ptr error;
    };
    mutex lock;
    condition_variable cv;
    deque<Work *> waiting;
    int running = 0;
    size_t active = 0;
    array<uint64_t, 9> histogram{};

  public:
    // One snapshot for all currently decoding requests. DONE still carries
    // individual totals. Never mix finished requests with the next batch.
    struct DraftCounts {
        int kept, offered, rounds;
    };
    void report(const void *slot, DraftCounts counts) {
        lock_guard guard(stats_lock);
        bool changed = counts.rounds <= 0;
        if (counts.rounds < 0)
            active_drafts.erase(slot);
        else
            active_drafts[slot] = counts;
        if (active_drafts.empty() || (!changed && counts.rounds != 1 && elapsed(last_report) < 250))
            return;
        last_report = Clock::now();
        DraftCounts sum{};
        for (auto &[key, c] : active_drafts) {
            sum.kept += c.kept;
            sum.offered += c.offered;
            sum.rounds += c.rounds;
        }
        lock_guard output(output_lock);
        cout << "STAT draft_acc=" << sum.kept << " draft_off=" << sum.offered
             << " draft_rounds=" << sum.rounds << " draft_active=" << active_drafts.size() << endl;
    }

    struct Participant {
        DecodeQueue *queue;
        explicit Participant(DecodeQueue *q) : queue(q) {
            if (queue) {
                lock_guard guard(queue->lock);
                ++queue->active;
            }
        }
        Participant(const Participant &) = delete;
        Participant &operator=(const Participant &) = delete;
        ~Participant() {
            if (queue) {
                lock_guard guard(queue->lock);
                --queue->active;
                queue->cv.notify_all();
            }
        }
    };
    void submit(Decode &step, const Options &opt) {
        Work work{&step, false, {}};
        unique_lock guard(lock);
        const size_t limit = opt.batch_decode;
        waiting.push_back(&work);
        cv.notify_all();
        cv.wait(guard, [&] {
            return work.done || (!waiting.empty() && waiting.front() == &work &&
                                 running < (opt.parallel + opt.batch_decode - 1) / opt.batch_decode);
        });
        if (!work.done) {
            // Start the coalescing window when a group can run. Starting it on arrival
            // can permanently separate latecomers from the previous group.
            cv.wait_for(guard, chrono::milliseconds(4), [&] { return waiting.size() >= min(limit, active); });
            const auto n = min(limit, waiting.size());
            array<Work *, 8> members;
            array<Decode *, 8> steps;
            for (size_t i = 0; i < n; ++i) {
                members[i] = waiting.front();
                steps[i] = members[i]->step;
                waiting.pop_front();
            }
            ++running;
            ++histogram[n];
            guard.unlock();
            cv.notify_all();
            exception_ptr error;
            try {
                Engine::decode(span(steps).first(n));
            } catch (...) {
                error = current_exception();
            }
            guard.lock();
            --running;
            for (size_t i = 0; i < n; ++i) {
                members[i]->error = error;
                members[i]->done = true;
            }
            cv.notify_all();
        }
        if (work.error)
            rethrow_exception(work.error);
    }
  private:
    mutex stats_lock;
    map<const void *, DraftCounts> active_drafts;
    Clock::time_point last_report{};

  public:
    ~DecodeQueue() {
        for (size_t n = 1; n < histogram.size(); ++n)
            if (histogram[n])
                cerr << "Glimmer decode: batch=" << n << " rounds=" << histogram[n] << "\n";
    }
};
struct Session {
    Engine &engine;
    const Options &opt;
    Tokens history;
    vector<Picture> pictures;
    vector<uint8_t> backup;
    int backup_high = 0;
    ofstream trace, vision_trace;
    int high_water = 0, prompt_size = 0;
    string turn;
    vector<float> prompt_logits;
    void reset() {
        history.clear();
        pictures.clear();
        backup.clear();
        turn.clear();
        prompt_logits.clear();
        prompt_size = high_water = 0;
    }
    bool window_valid(int high, int reuse) const {
        return (opt.full && opt.draft.empty()) || high - max(0, reuse - W + 1) <= opt.ring();
    }
    void protect_prompt(int next_high) {
        // Snapshot once, just before a decode or continuation would evict
        // the rows needed to replay the final partial prompt chunk.
        if (prompt_size && backup.empty() && !window_valid(next_high, max(0, prompt_size - opt.chunk))) {
            engine.transfer_window(backup, false);
            backup_high = high_water;
        }
    }
    int reusable(const Request &r) const {
        const auto &next = r.media.pictures;
        int n = r.ids.size();
        bool continuing = !turn.empty() && turn == r.turn && r.ids.size() > history.size();
        int limit = min({n, int(history.size()), continuing ? int(history.size()) : prompt_size});
        int common = 0;
        while (common < limit && history[common] == r.ids[common])
            ++common;
        // A visual span is indivisible. A new picture, a changed pixel or an
        // omitted record ends the shared prefix, even with identical patch IDs.
        int base = 0, end = min(prompt_size, n - 1);
        for (size_t j = 0; j < pictures.size() || j < next.size(); ++j) {
            int start = min(j < pictures.size() ? pictures[j].start : INT_MAX,
                            j < next.size() ? next[j].start : INT_MAX);
            if (start >= common)
                break;
            if (j >= pictures.size() || j >= next.size() || !pictures[j].matches(next[j]) ||
                start + next[j].count() > common) {
                common = start;
                break;
            }
            // Text chunking starts over after each visual span.
            if (start + next[j].count() <= end)
                base = start + next[j].count();
            else
                end = min(end, start);
        }
        int reuse = common;
        if (!(continuing && common == int(history.size())) &&
            (common != n || n != prompt_size || prompt_logits.empty())) {
            // Only reuse canonical prefill rows across independent turns.
            reuse = base + (min(common, end) - base) / opt.chunk * opt.chunk;
        }
        if (!window_valid(high_water, reuse) &&
            (reuse > prompt_size || backup.empty() || !window_valid(backup_high, reuse)))
            return 0;
        return reuse;
    }
    Completion generate(Request r, atomic<bool> &cancel, int64_t rid = -1, DecodeQueue *queue = nullptr) {
        int n = r.ids.size();
        if (n >= opt.ctx)
            throw runtime_error("prompt exceeds context");
        auto &media = r.media;
        auto t = Clock::now();
        int reuse = reusable(r);
        bool resumed = reuse > 0 && reuse == int(history.size()) && reuse < n && !turn.empty() && turn == r.turn;
        turn.clear();
        if (!reuse)
            high_water = 0;
        else if (!window_valid(high_water, reuse)) {
            engine.transfer_window(backup, true);
            high_water = backup_high;
        }
        if (resumed)
            protect_prompt(n);
        else
            backup.clear();
        pictures = move(media.pictures);
        size_t frame = 0;
        while (frame < pictures.size() && pictures[frame].start < reuse)
            ++frame;
        history.resize(reuse);
        vector<float> x;
        if (reuse == n) {
            x = prompt_logits;
            reply("PP", rid, n, n, elapsed(t), 0, n);
        }
        if (!resumed) {
            prompt_logits.clear();
            prompt_size = 0;
        }
        vector<float> embeddings;
        for (int i = reuse; i < n && !cancel;) {
            int start = frame < pictures.size() ? pictures[frame].start : INT_MAX;
            if (i == start) {
                embeddings = media.encode(engine, pictures[frame]);
                if (vision_trace.is_open()) {
                    vision_trace.write(reinterpret_cast<const char *>(embeddings.data()),
                                       embeddings.size() * sizeof(float));
                    vision_trace.flush();
                }
            }
            if (cancel)
                break;
            bool visual = !embeddings.empty();
            int end = visual ? start + pictures[frame].count() : min(n, start);
            int count = min(end - i, opt.chunk);
            auto input = span(r.ids).subspan(i, count);
            auto data = span<const float>(embeddings);
            if (visual)
                data = data.subspan(size_t(i - start) * E, count * E);
            x = engine.run(input, i, i + count == n, false, data);
            if (visual && i + count == end) {
                embeddings.clear();
                ++frame;
            }
            history.insert(history.end(), input.begin(), input.end());
            i += count;
            double m = elapsed(t);
            reply("PP", rid, i, n, m, 1000 * (i - reuse) / max(m, .001), reuse);
        }
        double pp = elapsed(t);
        // A continuation includes decode rows. Do not expose them as a
        // canonical batched prefill to independent requests.
        if (!cancel && !resumed) {
            prompt_size = n;
            prompt_logits = x;
        }
        if (trace.is_open() && !x.empty()) {
            trace.write(reinterpret_cast<char *>(x.data()), x.size() * sizeof(float));
            trace.flush();
        }
        high_water = max(high_water, int(history.size()));
        t = Clock::now();
        int produced = 0;
        string why = "length";
        int max_new = min(r.limit ? r.limit : opt.ctx - n, opt.ctx - n);
        int kept = 0, offered = 0, rounds = 0;
        const bool report = queue && !opt.draft.empty();
        if (report)
            queue->report(this, {});
        auto emit = [&](int token) {
            reply("T", rid, token);
            ++produced;
            if (token == 200001 || token == 200008)
                why = "stop";
            return why == "length" && produced < max_new && !cancel;
        };
        int token = cancel ? 0 : r.sample(x);
        DecodeQueue::Participant participant(opt.batch_decode > 1 ? queue : nullptr);
        vector<float> pending;
        while (!cancel && emit(token)) {
            int start = history.size();
            int count = opt.draft.empty() ? 0 : min(opt.nmax, max_new - produced);
            // Even a low-confidence draft writes its entire noise block.
            int next_high = max(high_water, start + count + 1);
            protect_prompt(next_high);
            high_water = next_high;
            Decode step{&engine, start, count, {token}, {}, move(pending)};
            pending.clear();
            if (queue && opt.batch_decode > 1)
                queue->submit(step, opt);
            else {
                auto ptr = &step;
                Engine::decode(span(&ptr, 1));
            }
            if (cancel)
                break;
            auto &block = step.block;
            offered += block.size() - 1;
            int confirmed = 1;
            // Each token is sampled exactly once from the target distribution.
            // A mismatch becomes the next anchor, without consuming another draw.
            bool done = false;
            for (int i = 0; i < int(block.size()); ++i) {
                if (cancel) {
                    done = true;
                    break;
                }
                token = r.sample(span(step.logits).subspan(i * V, V));
                if (i + 1 == int(block.size()) || token != block[i + 1])
                    break;
                ++kept;
                if (!emit(token)) {
                    done = true;
                    break;
                }
                ++confirmed;
            }
            if (report)
                queue->report(this, {kept, offered, ++rounds});
            if (step.features.empty())
                engine.commit(start, confirmed);
            else {
                // Commit confirmed taps together at the next draft pass.
                step.features.resize(size_t(confirmed) * 5 * E);
                pending = move(step.features);
            }
            history.insert(history.end(), block.begin(), block.begin() + confirmed);
            if (done)
                break;
        }
        if (!pending.empty()) {
            int n = pending.size() / (5 * E);
            engine.commit(int(history.size()) - n, n, pending);
        }
        high_water = max(high_water, int(history.size()));
        if (!cancel)
            turn = move(r.turn);
        return {produced, n, pp, elapsed(t), cancel ? "cancel" : why, kept, offered, reuse};
    }
};
// The stdin reader assigns work to idle contexts independently of decoding.
struct Job {
    Request request;
    int64_t rid;
    atomic<bool> cancel{false};
    Job(string const &cmd, int64_t id) : request(cmd), rid(id) {}
};
struct Slot {
    Session session;
    shared_ptr<Job> job;
    uint64_t last = 0;
    Slot(Engine &engine, const Options &opt) : session{engine, opt} {}
};
struct Pool {
    DecodeQueue decode_queue;
    mutex lock;
    condition_variable cv;
    vector<Slot> slots;
    deque<shared_ptr<Job>> pending;
    bool closed = false;
    uint64_t clock = 0;

    // Called with lock held. Histories are examined only while a slot is idle.
    void assign() {
        for (auto it = pending.begin(); it != pending.end();) {
            auto &req = (*it)->request;
            Slot *best = nullptr;
            int score = -1;
            for (int i = 0; i < int(slots.size()); ++i) {
                auto &slot = slots[i];
                if (slot.job || (req.slot >= 0 && req.slot != i))
                    continue;
                int reuse = slot.session.reusable(req);
                if (!best || reuse > score || (reuse == score && slot.last < best->last)) {
                    score = reuse;
                    best = &slot;
                }
            }
            if (!best) {
                ++it;
                continue;
            }
            best->job = *it;
            best->last = ++clock;
            it = pending.erase(it);
        }
        cv.notify_all();
    }
    void worker(Slot &slot) {
        unique_lock guard(lock);
        for (;;) {
            cv.wait(guard, [&] { return closed || slot.job; });
            if (!slot.job)
                return;
            auto job = slot.job;
            guard.unlock();
            try {
                auto done = slot.session.generate(move(job->request), job->cancel, job->rid, &decode_queue);
                // Admission after DONE must see this slot's updated prefix.
                guard.lock();
                done.send(job->rid);
            } catch (const exception &e) {
                if (!guard.owns_lock())
                    guard.lock();
                slot.session.reset();
                reply("ERR", job->rid, e.what());
                reply("DONE", job->rid, "0 0 0 0 error 0 0 0 0 0");
            }
            if (!slot.session.opt.draft.empty())
                decode_queue.report(&slot.session, {0, 0, -1});
            slot.job.reset();
            assign();
        }
    }
    void stop(int64_t id) {
        for (auto &slot : slots)
            if (slot.job && (id < 0 || slot.job->rid == id))
                slot.job->cancel = true;
        for (auto it = pending.begin(); it != pending.end();) {
            if (id >= 0 && (*it)->rid != id) {
                ++it;
                continue;
            }
            reply("DONE", (*it)->rid, 0, (*it)->request.ids.size(), "0 0 cancel 0 0 0 0 0");
            it = pending.erase(it);
        }
    }
    void read(bool multi) {
        for (string line; getline(cin, line);) {
            if (line == "QUIT")
                break;
            if (line == "RESET") {
                unique_lock guard(lock);
                cv.wait(guard, [&] {
                    return pending.empty() &&
                           none_of(slots.begin(), slots.end(), [](auto &s) { return s.job != nullptr; });
                });
                for (auto &s : slots)
                    s.session.reset();
                cout << "OK" << endl;
                continue;
            }
            int64_t id = -1;
            try {
                if (line == "STOP" || line.starts_with("STOP ")) {
                    if (multi && line != "STOP")
                        id = number(line.substr(5), "STOP request ID");
                    lock_guard guard(lock);
                    stop(id);
                    continue;
                }
                if (multi) {
                    auto pos = line.find(" rid=");
                    if (pos == string::npos)
                        throw runtime_error("parallel GEN needs rid=<id>");
                    pos += 5;
                    id = number(line.substr(pos, line.find(' ', pos) - pos), "request ID");
                }
                auto job = make_shared<Job>(line, id);
                if (job->request.slot >= int(slots.size()))
                    throw runtime_error("slot out of range");
                lock_guard guard(lock);
                pending.push_back(move(job));
                assign();
            } catch (const exception &e) {
                reply("ERR", id, e.what());
                if (id >= 0 || !multi)
                    reply("DONE", id, "0 0 0 0 error 0 0 0 0 0");
            }
        }
    }
    void serve(const Model &model, const vector<Part> &plan) {
        const auto &opt = model.opt;
        int swa_stages = count_if(plan.begin(), plan.end(), [&](const Part &p) {
            return any_of(model.local + p.first, model.local + p.end, [](bool sw) { return sw; });
        });
        cin.tie(nullptr);
        vector<jthread> workers;
        auto shutdown = [&] {
            lock_guard guard(lock);
            closed = true;
            cv.notify_all();
        };
        try {
            for (auto &slot : slots)
                workers.emplace_back([this, &slot] { worker(slot); });
            bool multi = slots.size() > 1;
            cout << "INFO engine_kind=glimmer kv=f16 dflash=" << (!opt.draft.empty())
                 << " spec=" << (opt.draft.empty() ? 0 : opt.nmax)
                 << (opt.vision.empty() ? "" : " vision=glimmer")
                 << " layers=" << N << " swa=" << W << " chunk=" << opt.chunk
                 << " swa_layers=" << count(model.local, model.local + N, true)
                 << " swa_scratch=" << (opt.full ? 0 : opt.scratch_width())
                 << " swa_stages=" << swa_stages << " swa_ring=" << (opt.full ? 0 : opt.ring())
                 << " kv_row_bytes=" << D * KV * 4 << " slot=1 parallel=" << slots.size()
                 << " batch_decode=" << opt.batch_decode << "\nREADY " << opt.ctx << " stop";
            if (multi)
                cout << " multi=" << slots.size();
            cout << endl;
            read(multi);
        } catch (...) {
            shutdown();
            throw;
        }
        shutdown();
    }
};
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
                        "auto|COUNTS] [--max-context N] [--parallel 1..8] [--batch-decode 1..8] [--chunk N] "
                        "[--kv f16] "
                        "[--reserve-mib N] "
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
            else if (k == "--parallel") {
                auto count = number(value(), "parallel count");
                if (count < 1 || count > 8)
                    throw runtime_error("expected --parallel 1..8");
                opt.parallel = int(count);
            } else if (k == "--batch-decode") {
                auto count = number(value(), "decode batch size");
                if (count < 1 || count > 8)
                    throw runtime_error("expected --batch-decode 1..8");
                opt.batch_decode = int(count);
            } else if (k == "--max-context")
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
        if (opt.parallel > 1 && (mode == "--ids" || !trace.empty() || !vision_trace.empty()))
            throw runtime_error("--ids and binary dumps require --parallel 1");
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
                     << " prompt=" << p.scratch << " workspace_est=" << p.workspace
                     << " layers=" << p.first << "-" << p.end - 1 << endl;
            return 0;
        }
        Engine engine(m, plan);
        vector<unique_ptr<Engine>> extra;
        Pool pool;
        pool.slots.emplace_back(engine, opt);
        for (int i = 1; i < opt.parallel; ++i) {
            extra.push_back(make_unique<Engine>(m, plan, &engine));
            pool.slots.emplace_back(*extra.back(), opt);
        }
        engine.report();
        auto &session = pool.slots.front().session;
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
            session.generate(Request("GEN " + to_string(max_new) + " temperature=0 " + ids), cancel).send(-1);
        } else {
            pool.serve(m, plan);
        }
        return 0;
    } catch (const exception &e) {
        cerr << "maya-glimmer: " << e.what() << endl;
        return 1;
    }
}
