/*
  Contextfish: a Stockfish-derived context engine.
  Adapted portions Copyright (C) 2004-2026 The Stockfish developers.
  Stockfish is derived from Glaurung 2.1. Distributed under GPL-3.0-or-later.
  See ../COPYING, upstream/AUTHORS and REUSE_LEDGER.md for attribution and the
  exact source-level adaptations. Context maximization and neural inference
  below are new implementations; no chess evaluation or negamax is retained.
*/
#include "../vendor/json.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using json = nlohmann::json;
using Mask = std::uint32_t;
using Clock = std::chrono::steady_clock;
constexpr int MaxPly = 8;
constexpr const char* Revision = "31275420c720e98fa5061c4e2a0bb4e716a85561";

struct Move {
    enum Kind { Add, Remove, Swap, Finish } kind = Finish;
    int from = -1, to = -1;
};

// Adapted from Stockfish search.h:PVMoves (pinned upstream lines 68-112).
struct PVMoves {
    std::array<Move, MaxPly + 1> moves{};
    std::size_t length = 0;
    void update(Move move, const PVMoves* childPv) {
        length = childPv ? childPv->length : 0;
        if (length >= moves.size()) throw std::runtime_error("PV capacity exceeded");
        if (childPv) std::copy_n(childPv->moves.begin(), length, moves.begin() + 1);
        moves[0] = move;
        ++length;
    }
};

struct Result { double score = -std::numeric_limits<double>::infinity(); Mask mask = 0; PVMoves pv; };

// Adapted from Stockfish search.h:RootMove; float utility replaces chess Value.
struct RootMove {
    Move move;
    Result result;
    double previousScore = -std::numeric_limits<double>::infinity();
    bool operator<(const RootMove& m) const {
        return m.result.score != result.score ? m.result.score < result.score : m.previousScore < previousScore;
    }
};

struct TTEntry {
    Mask key = 0;
    bool occupied = false;
    std::array<float, 6> evaluation{};
    double score = 0;
    int searchedDepth = -1;
    Result result;
    std::uint64_t generation = 0;
};

// Adapted from Stockfish tt.cpp:probe/first_entry. Full-key comparisons and
// single-threaded writes replace Stockfish's collision/race-tolerant short keys.
class TranspositionTable {
    static constexpr std::size_t ClusterSize = 3, ClusterCount = 16384;
    std::vector<std::array<TTEntry, ClusterSize>> table{ClusterCount};
    std::uint64_t generation = 1;
public:
    std::tuple<bool, TTEntry*> probe(Mask key) {
        const auto bucket = (std::uint64_t(key) * 11400714819323198485ull) >> 50;
        auto& tte = table[bucket];
        for (auto& entry : tte)
            if (entry.occupied && entry.key == key) return {true, &entry};
        TTEntry* replace = &tte[0];
        for (std::size_t i = 1; i < ClusterSize; ++i) {
            if (!tte[i].occupied) { replace = &tte[i]; break; }
            if (std::tie(tte[i].generation, tte[i].searchedDepth)
                < std::tie(replace->generation, replace->searchedDepth)) replace = &tte[i];
        }
        return {false, replace};
    }
    void save(Mask key, const std::array<float, 6>& eval, double score) {
        auto [found, entry] = probe(key);
        if (!found) *entry = TTEntry{};
        entry->key = key; entry->occupied = true; entry->evaluation = eval;
        entry->score = score; entry->generation = generation;
    }
    void save_search(Mask key, int depth, const Result& result) {
        auto [found, entry] = probe(key);
        if (found) { entry->searchedDepth = depth; entry->result = result; }
    }
};

struct Layer { std::vector<std::vector<float>> weight; std::vector<float> bias; };
struct NeuralHead {
    std::vector<Layer> layers;
    explicit NeuralHead(const json& encoded) {
        const int dimensions[] = {322, 192, 64, 6};
        if (encoded.size() != 3) throw std::runtime_error("Expected three FP32 head layers");
        for (int k = 0; k < 3; ++k) {
            Layer layer{encoded[k].at("weight").get<std::vector<std::vector<float>>>(),
                        encoded[k].at("bias").get<std::vector<float>>()};
            if (layer.weight.size() != std::size_t(dimensions[k+1]) || layer.bias.size() != layer.weight.size())
                throw std::runtime_error("Head output dimension mismatch");
            for (const auto& row : layer.weight) {
                if (row.size() != std::size_t(dimensions[k])) throw std::runtime_error("Head input dimension mismatch");
                for (float v : row) if (!std::isfinite(v)) throw std::runtime_error("Nonfinite head weight");
            }
            for (float v : layer.bias) if (!std::isfinite(v)) throw std::runtime_error("Nonfinite head bias");
            layers.push_back(std::move(layer));
        }
    }
    std::array<float, 6> evaluate(std::vector<float> x) const {
        for (std::size_t k = 0; k < layers.size(); ++k) {
            const auto& layer = layers[k];
            std::vector<float> y(layer.bias);
            for (std::size_t i = 0; i < y.size(); ++i) {
                for (std::size_t j = 0; j < x.size(); ++j) y[i] += layer.weight[i][j] * x[j];
                if (k + 1 < layers.size()) y[i] = y[i] / (1.f + std::exp(-y[i]));
            }
            x = std::move(y);
        }
        std::array<float, 6> result{};
        result[0] = 1.f / (1.f + std::exp(-x[0]));
        for (int i = 1; i < 6; ++i) result[i] = std::max(x[i], 0.f) + std::log1p(std::exp(-std::abs(x[i])));
        return result;
    }
};

struct ContextPosition {
    Mask mask = 0;
    std::array<float, 128> sources{};
    std::array<float, 64> pairs{};
};

struct Engine {
    json request;
    NeuralHead head;
    int n, budget, maxDepth;
    Mask required;
    std::uint64_t maxNodes, nodes = 0, neuralEvals = 0, ttHits = 0, searchHits = 0;
    int completedDepth = 0;
    double deadlineMs;
    bool stopped = false;
    Clock::time_point started = Clock::now();
    std::vector<float> state;
    std::vector<std::vector<float>> source;
    std::vector<std::vector<std::vector<float>>> pair;
    std::unordered_map<Mask, int> costs;
    TranspositionTable tt;
    Result incumbent, greedyIncumbent;
    json trace = json::array();
    std::size_t traceLimit;
    double lambda;
    std::array<double, 5> prices{};

    explicit Engine(json input) : request(std::move(input)), head(request.at("layers")) {
        if (request.at("schema") != "contextfish.select.v2" || request.at("model").at("kind") != "contextfish.neural-bundle.v1")
            throw std::runtime_error("Model kind or selection schema mismatch");
        int parameters = request.at("model").at("parameters");
        if (parameters < 4000000 || parameters > 6000000) throw std::runtime_error("Model outside 4-6M requirement");
        if (request.at("model").at("architecture") != "source-conv-pairs-128-v1" || parameters != 4640070 ||
            request.at("feature_version") != "contextfish.observable-features.v2.1" ||
            request.at("model").at("feature_version") != request.at("feature_version"))
            throw std::runtime_error("Architecture/count/feature mismatch");
        for (auto field : {"model_sha256", "encoder_version", "head_version", "tokenizer_sha256"})
            if (request.at("model").at(field).get<std::string>().empty()) throw std::runtime_error("Missing model version");
        n = int(request.at("candidates").size());
        if (n > 32) throw std::runtime_error("At most 32 candidates");
        budget = request.at("budget"); required = request.at("required_mask");
        if (budget < 1 || budget > 1500) throw std::runtime_error("Invalid rendered budget");
        state = request.at("projections").at("state").get<std::vector<float>>();
        source = request.at("projections").at("sources").get<std::vector<std::vector<float>>>();
        pair = request.at("projections").at("pairs").get<std::vector<std::vector<std::vector<float>>>>();
        if (state.size() != 128 || source.size() != std::size_t(n) || pair.size() != std::size_t(n))
            throw std::runtime_error("Projection count mismatch");
        Mask declaredRequired = 0;
        std::unordered_set<std::string> ids;
        for (int i = 0; i < n; ++i) {
            if (!ids.insert(request["candidates"][i].at("id").get<std::string>()).second)
                throw std::runtime_error("Duplicate candidate ID");
            if (request["candidates"][i].value("mandatory",false)) declaredRequired |= Mask(1)<<i;
            if (source[i].size() != 128 || pair[i].size() != std::size_t(n)) throw std::runtime_error("Source/pair shape mismatch");
            for (int j=0;j<n;++j)
                if (pair[i][j].size() != 64) throw std::runtime_error("Pair width mismatch");
        }
        if (required != declaredRequired) throw std::runtime_error("Mandatory mask mismatch");
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                if (pair[i][j].size() != 64) throw std::runtime_error("Pair width mismatch");
                for (int k = 0; k < 64; ++k)
                    if (!std::isfinite(pair[i][j][k]) || std::abs(pair[i][j][k] - pair[j][i][k]) > 1e-6)
                        throw std::runtime_error("Nonfinite or asymmetric pair projection");
            }
        }
        for (float x : state) if (!std::isfinite(x)) throw std::runtime_error("Nonfinite state");
        for (const auto& row : source) for (float x : row) if (!std::isfinite(x)) throw std::runtime_error("Nonfinite source");
        for (auto it = request.at("bundle_costs").begin(); it != request.at("bundle_costs").end(); ++it) {
            const auto wide = std::stoull(it.key());
            if (wide > std::numeric_limits<Mask>::max()) throw std::runtime_error("Invalid bundle mask");
            Mask mask = Mask(wide);
            int cost = it.value();
            if (!valid_sources(mask) || cost < 0 || cost > budget) throw std::runtime_error("Invalid feasible cost table");
            costs[mask] = cost;
        }
        if (!costs.count(required)) throw std::runtime_error("Mandatory seed infeasible");
        lambda = request.at("objective").at("correctness_value");
        prices = request.at("objective").at("resource_weights").get<std::array<double,5>>();
        if (!std::isfinite(lambda) || lambda < 0) throw std::runtime_error("Invalid objective");
        for (double p : prices) if (!std::isfinite(p) || p < 0) throw std::runtime_error("Invalid price");
        auto limits = request.at("limits");
        const auto requestedNodes=limits.at("max_nodes").get<std::int64_t>();
        if (requestedNodes<0) throw std::runtime_error("Negative node limit");
        maxNodes = std::uint64_t(requestedNodes); maxDepth = limits.at("max_depth"); deadlineMs = limits.at("deadline_ms");
        if (maxDepth < 0 || maxDepth > MaxPly || deadlineMs < 0 || !std::isfinite(deadlineMs))
            throw std::runtime_error("Invalid search limits");
        traceLimit = request.value("trace_limit", std::size_t(128));
    }

    bool valid_sources(Mask mask) const {
        if ((n < 32 && (mask >> n)) || __builtin_popcount(mask) > 4 || (mask & required) != required) return false;
        for (int i = 0; i < n; ++i) if (mask & (Mask(1) << i)) {
            const auto& a = request["candidates"][i];
            for (int j = i + 1; j < n; ++j) if (mask & (Mask(1) << j)) {
                const auto& b = request["candidates"][j];
                if (a["path"] == b["path"] &&
                    (a["source_sha256"] != b["source_sha256"] ||
                     std::max(a["start_line"].get<int>(), b["start_line"].get<int>()) <=
                     std::min(a["end_line"].get<int>(), b["end_line"].get<int>()))) return false;
            }
        }
        return true;
    }

    ContextPosition position(Mask mask) const {
        if (!costs.count(mask)) throw std::runtime_error("Infeasible position");
        ContextPosition pos; pos.mask = mask;
        for (int i = 0; i < n; ++i) if (mask & (Mask(1) << i)) {
            for (int k = 0; k < 128; ++k) pos.sources[k] += source[i][k];
            for (int j = 0; j < i; ++j) if (mask & (Mask(1) << j))
                for (int k = 0; k < 64; ++k) pos.pairs[k] += pair[i][j][k];
        }
        return pos;
    }

    void remove(ContextPosition& pos, int i) const {
        pos.mask &= ~(Mask(1) << i);
        for (int k = 0; k < 128; ++k) pos.sources[k] -= source[i][k];
        for (int j = 0; j < n; ++j) if (pos.mask & (Mask(1) << j))
            for (int k = 0; k < 64; ++k) pos.pairs[k] -= pair[i][j][k];
    }
    void add(ContextPosition& pos, int i) const {
        for (int j = 0; j < n; ++j) if (pos.mask & (Mask(1) << j))
            for (int k = 0; k < 64; ++k) pos.pairs[k] += pair[i][j][k];
        for (int k = 0; k < 128; ++k) pos.sources[k] += source[i][k];
        pos.mask |= Mask(1) << i;
    }
    bool apply(ContextPosition& pos, Move move) const {
        Mask mask = pos.mask;
        if (move.kind == Move::Finish) return true;
        if (move.kind == Move::Remove || move.kind == Move::Swap) {
            if (move.from < 0 || move.from >= n || !(mask & (Mask(1) << move.from)) || (required & (Mask(1) << move.from))) return false;
            mask &= ~(Mask(1) << move.from);
        }
        if (move.kind == Move::Add || move.kind == Move::Swap) {
            if (move.to < 0 || move.to >= n || (mask & (Mask(1) << move.to))) return false;
            mask |= Mask(1) << move.to;
        }
        if (!costs.count(mask)) return false;
        if (move.kind == Move::Remove || move.kind == Move::Swap) remove(pos, move.from);
        if (move.kind == Move::Add || move.kind == Move::Swap) add(pos, move.to);
        return true;
    }

    std::pair<double, std::array<float,6>> evaluate(const ContextPosition& pos) {
        auto [found, entry] = tt.probe(pos.mask);
        if (found) { ++ttHits; return {entry->score, entry->evaluation}; }
        std::vector<float> x(state);
        x.insert(x.end(), pos.sources.begin(), pos.sources.end());
        x.insert(x.end(), pos.pairs.begin(), pos.pairs.end());
        x.push_back(float(costs.at(pos.mask))/1500.f);
        x.push_back(float(__builtin_popcount(pos.mask))/4.f);
        auto values = head.evaluate(x);
        double score = lambda * values[0];
        for (int i = 0; i < 5; ++i) score -= prices[i] * values[i+1];
        tt.save(pos.mask, values, score);
        ++neuralEvals;
        if (trace.size() < traceLimit)
            trace.push_back({{"mask",pos.mask},{"prediction",values},{"absolute_objective",score}});
        return {score, values};
    }

    std::vector<Move> moves(const ContextPosition& pos) const {
        std::vector<Move> out;
        for (int i = 0; i < n; ++i) {
            if (!(pos.mask & (Mask(1) << i))) out.push_back({Move::Add,-1,i});
            else if (!(required & (Mask(1) << i))) {
                out.push_back({Move::Remove,i,-1});
                for (int j = 0; j < n; ++j) if (!(pos.mask & (Mask(1) << j))) out.push_back({Move::Swap,i,j});
            }
        }
        return out;
    }
    double elapsed_ms() const { return std::chrono::duration<double,std::milli>(Clock::now()-started).count(); }
    bool limit() { stopped = stopped || nodes >= maxNodes || elapsed_ms() >= deadlineMs; return stopped; }

    Result greedy() {
        ContextPosition pos = position(required);
        Result result{evaluate(pos).first, pos.mask, {}};
        while (__builtin_popcount(pos.mask) < 4) {
            Result best = result;
            Move chosen;
            for (int i = 0; i < n; ++i) if (!(pos.mask & (Mask(1) << i))) {
                auto candidate = pos;
                Move move{Move::Add,-1,i};
                if (!apply(candidate, move)) continue;
                double score = evaluate(candidate).first;
                if (score > best.score) { best.score=score; best.mask=candidate.mask; chosen=move; }
            }
            if (best.mask == result.mask) break;
            result.pv.moves[result.pv.length++] = chosen;
            apply(pos, chosen); result.mask = best.mask; result.score = best.score;
        }
        return result;
    }

    Result search(ContextPosition& pos, int depth, std::unordered_set<Mask>& path) {
        Result best{evaluate(pos).first, pos.mask, {}};
        if (depth == 0 || limit()) return best;
        auto [found, cached] = tt.probe(pos.mask);
        // Horizon-specific results: a deeper result is not silently a shallower optimum.
        if (found && cached->searchedDepth == depth) { ++searchHits; return cached->result; }
        path.insert(pos.mask);
        for (Move move : moves(pos)) {
            if (limit()) break;
            ++nodes;
            ContextPosition undo = pos; // Bit-exact undo, including FP32 sums.
            if (!apply(pos, move) || path.count(pos.mask)) { pos = undo; continue; }
            Result child = search(pos, depth-1, path);
            if (child.score > best.score) {
                best.score=child.score; best.mask=child.mask; best.pv.update(move,&child.pv);
            }
            pos = undo;
        }
        path.erase(pos.mask);
        if (!stopped) tt.save_search(pos.mask, depth, best);
        return best;
    }

    // Source-level adaptation of Search::Worker::iterative_deepening:
    // preserve iteration/root records, previous scores, PV propagation and stop
    // handling; replace chess alpha-beta and aspiration machinery with bounded
    // single-player maximization. No score-based successor pruning is used.
    Result iterative_deepening() {
        auto root = position(required);
        incumbent = greedyIncumbent = greedy();
        std::vector<RootMove> rootMoves;
        for (Move move : moves(root)) {
            auto pos = root;
            if (apply(pos,move)) rootMoves.push_back({move, {evaluate(pos).first,pos.mask,{}}});
        }
        std::stable_sort(rootMoves.begin(),rootMoves.end());
        for (int rootDepth = 1; rootDepth <= maxDepth && !limit(); ++rootDepth) {
            for (auto& rootMove : rootMoves) rootMove.previousScore = rootMove.result.score;
            for (auto& rootMove : rootMoves) {
                if (limit()) break;
                ++nodes;
                auto pos = root;
                apply(pos,rootMove.move);
                std::unordered_set<Mask> path{required};
                Result child = search(pos,rootDepth-1,path);
                rootMove.result = child;
                rootMove.result.pv.update(rootMove.move,&child.pv);
                if (rootMove.result.score > incumbent.score) incumbent = rootMove.result;
            }
            std::stable_sort(rootMoves.begin(),rootMoves.end());
            if (!stopped) completedDepth = rootDepth;
        }
        return incumbent;
    }

    json move_json(Move move) const {
        json out{{"kind",move.kind==Move::Add ? "add" : move.kind==Move::Remove ? "remove" : move.kind==Move::Swap ? "swap" : "finish"}};
        if (move.from >= 0) out["remove"] = request["candidates"][move.from]["id"];
        if (move.to >= 0) out["include"] = request["candidates"][move.to]["id"];
        return out;
    }
    json output() {
        if (request.value("operation",std::string("search")) == "evaluate") {
            json rows=json::array();
            for (auto encoded : request.at("masks")) {
                if (!encoded.is_number_integer() || encoded.get<std::int64_t>() < 0 ||
                    encoded.get<std::uint64_t>() > std::numeric_limits<Mask>::max())
                    throw std::runtime_error("Invalid requested bundle mask");
                Mask mask=encoded.get<Mask>();
                auto result=evaluate(position(mask));
                rows.push_back({{"mask",mask},{"prediction",result.second},{"absolute_objective",result.first}});
            }
            return {{"schema","contextfish.select.v2"},{"evaluations",rows},
                    {"model",request["model"]},{"position_sha256",request["position_sha256"]},
                    {"upstream_revision",Revision}};
        }
        Result result = iterative_deepening();
        auto baseline = evaluate(position(required));
        auto final = evaluate(position(result.mask));
        json selected=json::array(), pv=json::array();
        for (int i=0;i<n;++i) if (result.mask & (Mask(1)<<i)) selected.push_back(request["candidates"][i]["id"]);
        auto pos=position(required);
        for (std::size_t k=0;k<result.pv.length;++k) {
            if (!apply(pos,result.pv.moves[k])) throw std::runtime_error("Invalid decoded PV");
            auto step=move_json(result.pv.moves[k]);
            step["mask"]=pos.mask; step["prediction"]=evaluate(pos).second; pv.push_back(step);
        }
        if (pos.mask != result.mask) throw std::runtime_error("PV/final bundle mismatch");
        pv.push_back(move_json(Move{}));
        return {{"schema","contextfish.select.v2"},{"engine","Stockfish-derived context engine"},
                {"upstream_revision",Revision},{"model",request["model"]},{"position_sha256",request["position_sha256"]},
                {"selected",selected},{"mask",result.mask},{"tokens",costs.at(result.mask)},
                {"prediction",final.second},{"empty_optional_prediction",baseline.second},
                {"gain_before_local_overhead",result.score-baseline.first},
                {"greedy_mask",greedyIncumbent.mask},{"greedy_objective",greedyIncumbent.score},
                {"principal_variation",pv},{"neural_trace",trace},
                {"stats",{{"search_nodes",nodes},{"neural_leaf_evaluations",neuralEvals},
                          {"transposition_hits",ttHits},{"search_cache_hits",searchHits},
                          {"completed_depth",completedDepth},{"elapsed_ms",elapsed_ms()},
                          {"stopped_at_limit",stopped},{"score_pruning",false},
                          {"greedy_preparation_included_in_elapsed",true}}}};
    }
};

int main() {
    std::string line;
    while (std::getline(std::cin,line)) {
        try {
            Engine engine(json::parse(line));
            std::cout << engine.output().dump() << '\n';
        } catch (const std::exception& error) {
            std::cout << json({{"schema","contextfish.select.v2"},{"error",error.what()}}).dump() << '\n';
        }
        std::cout.flush();
    }
}
