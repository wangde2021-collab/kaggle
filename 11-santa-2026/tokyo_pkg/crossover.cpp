// Santa 2026: Multi-Lineage Value-Set Union + Randomized Knockout Crossover + 48-Reg Allocator
// Input format (per puzzle):
//   P <id> <limit> <regs> <n_starts> <s...> <n_targets> <t...> <n_progs>
//   For each prog: <n_vals> <v_1 ... v_k>
// Output (only when strictly shorter than min input prog length):
//   W <id> <n_ins>
//   <op> <i> <j> <d>  (n_ins lines)
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;
using ll = long long;
using i128 = __int128_t;

struct Edge {
    int a, b, v;
    char op;
};

struct Step {
    int v, a, b;
    char op;
};

static bool allocate_regs(int ns, int R, const vector<Step>& steps, vector<array<int,4>>& out_prog) {
    int n = (int)steps.size();
    // Map node id -> dense index in [0..ns+n-1]
    unordered_map<int, int> node2idx;
    node2idx.reserve((ns + n) * 2);
    for (int i = 0; i < ns; i++) node2idx[i] = i;
    for (int k = 0; k < n; k++) node2idx[steps[k].v] = ns + k;

    vector<int> last_use(ns + n, -1);
    vector<int> ai_arr(n), bi_arr(n);
    for (int k = 0; k < n; k++) {
        int ai = node2idx[steps[k].a];
        int bi = node2idx[steps[k].b];
        ai_arr[k] = ai;
        bi_arr[k] = bi;
        last_use[ai] = k;
        last_use[bi] = k;
    }

    vector<int> node_reg(ns + n, -1);
    vector<int> reg_owner(R, -1);
    for (int i = 0; i < ns; i++) {
        node_reg[i] = i;
        reg_owner[i] = i;
    }
    out_prog.clear();
    out_prog.reserve(n);
    for (int k = 0; k < n; k++) {
        int ai = ai_arr[k], bi = bi_arr[k];
        int ra = node_reg[ai], rb = node_reg[bi];
        if (ra < 0 || rb < 0) return false;
        int dest = -1;
        for (int r = 0; r < R; r++) {
            int own = reg_owner[r];
            if (own == -1 || last_use[own] < k) { dest = r; break; }
        }
        if (dest == -1) {
            for (int r = 0; r < R; r++) {
                int own = reg_owner[r];
                if (last_use[own] == k) { dest = r; break; }
            }
        }
        if (dest == -1) return false;
        out_prog.push_back({(int)steps[k].op, ra, rb, dest});
        if (last_use[ai] == k && reg_owner[ra] == ai) { reg_owner[ra] = -1; node_reg[ai] = -1; }
        if (last_use[bi] == k && reg_owner[rb] == bi) { reg_owner[rb] = -1; node_reg[bi] = -1; }
        reg_owner[dest] = ns + k;
        node_reg[ns + k] = dest;
    }
    return true;
}

// Greedy register-pressure-aware topological scheduler for a DAG
static bool schedule_and_allocate(int ns, int R, const vector<Step>& raw_steps, vector<array<int,4>>& out_prog, mt19937_64& rng) {
    if (allocate_regs(ns, R, raw_steps, out_prog)) return true;
    int n = (int)raw_steps.size();
    // Build dependency graph among raw_steps
    unordered_map<int, int> node2step;
    node2step.reserve(n * 2);
    for (int i = 0; i < n; i++) node2step[raw_steps[i].v] = i;

    vector<vector<int>> consumers(n);
    vector<int> indeg(n, 0);
    vector<int> dep_a(n, -1), dep_b(n, -1);
    for (int i = 0; i < n; i++) {
        auto ita = node2step.find(raw_steps[i].a);
        if (ita != node2step.end()) {
            dep_a[i] = ita->second;
            consumers[ita->second].push_back(i);
            indeg[i]++;
        }
        auto itb = node2step.find(raw_steps[i].b);
        if (itb != node2step.end() && itb->second != dep_a[i]) {
            dep_b[i] = itb->second;
            consumers[itb->second].push_back(i);
            indeg[i]++;
        }
    }

    // Try 20 randomized greedy-free schedules
    for (int trial = 0; trial < 20; trial++) {
        vector<int> cur_indeg = indeg;
        vector<int> rem_use(n, 0);
        for (int i = 0; i < n; i++) rem_use[i] = (int)consumers[i].size();
        vector<int> ready;
        for (int i = 0; i < n; i++) if (cur_indeg[i] == 0) ready.push_back(i);

        vector<Step> ordered;
        ordered.reserve(n);
        while (!ready.empty()) {
            int best_pos = 0;
            int best_score = -1000000;
            for (int p = 0; p < (int)ready.size(); p++) {
                int u = ready[p];
                int freed = 0;
                if (dep_a[u] >= 0 && rem_use[dep_a[u]] == 1) freed++;
                if (dep_b[u] >= 0 && rem_use[dep_b[u]] == 1) freed++;
                int sc = freed * 100 - (int)consumers[u].size() * 5 + (trial > 0 ? (int)(rng() % 25) : 0);
                if (sc > best_score) { best_score = sc; best_pos = p; }
            }
            int u = ready[best_pos];
            ready[best_pos] = ready.back();
            ready.pop_back();
            ordered.push_back(raw_steps[u]);
            if (dep_a[u] >= 0) rem_use[dep_a[u]]--;
            if (dep_b[u] >= 0) rem_use[dep_b[u]]--;
            for (int c : consumers[u]) {
                if (--cur_indeg[c] == 0) ready.push_back(c);
            }
        }
        if ((int)ordered.size() == n && allocate_regs(ns, R, ordered, out_prog)) return true;
    }
    return false;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    mt19937_64 rng(2026112801ULL);

    string tag;
    while (cin >> tag) {
        if (tag != "P") break;
        string pid;
        ll limit;
        int R, ns, nt, nprogs;
        cin >> pid >> limit >> R >> ns;
        vector<ll> starts(ns);
        for (int i = 0; i < ns; i++) cin >> starts[i];
        cin >> nt;
        vector<ll> targets(nt);
        for (int i = 0; i < nt; i++) cin >> targets[i];
        cin >> nprogs;

        vector<vector<ll>> progs(nprogs);
        int best_len = 1e9;
        for (int p = 0; p < nprogs; p++) {
            int k; cin >> k;
            progs[p].resize(k);
            for (int i = 0; i < k; i++) cin >> progs[p][i];
            if (k < best_len) best_len = k;
        }
        if (nprogs < 2) continue;

        // Build pairs to crossover: best prog paired with each other prog + all union if small
        vector<vector<ll>> pools;
        int best_idx = 0;
        for (int p = 1; p < nprogs; p++) if ((int)progs[p].size() < (int)progs[best_idx].size()) best_idx = p;
        for (int p = 0; p < nprogs; p++) {
            if (p == best_idx) continue;
            vector<ll> u = progs[best_idx];
            u.insert(u.end(), progs[p].begin(), progs[p].end());
            pools.push_back(move(u));
        }
        if (nprogs >= 3) {
            vector<ll> u;
            for (auto& pr : progs) u.insert(u.end(), pr.begin(), pr.end());
            pools.push_back(move(u));
        }

        vector<array<int,4>> best_out;
        int orig_best = best_len;

        for (auto& raw_u : pools) {
            // Unique values: indices 0..ns-1 are starts, ns..N-1 are non-start values
            vector<ll> vals = starts;
            unordered_map<ll, int> val2id;
            val2id.reserve(raw_u.size() * 2 + ns * 2);
            for (int i = 0; i < ns; i++) val2id[starts[i]] = i;
            for (ll x : raw_u) {
                if (x >= 1 && x <= limit && val2id.find(x) == val2id.end()) {
                    val2id[x] = (int)vals.size();
                    vals.push_back(x);
                }
            }
            int N = (int)vals.size();
            if (N > 700) continue;

            vector<uint8_t> is_target(N, 0);
            vector<int> req_targets;
            bool ok_t = true;
            for (ll t : targets) {
                auto it = val2id.find(t);
                if (it == val2id.end()) { ok_t = false; break; }
                if (it->second >= ns && !is_target[it->second]) {
                    is_target[it->second] = 1;
                    req_targets.push_back(it->second);
                }
            }
            if (!ok_t) continue;

            // Precompute all valid derivations inside vals
            vector<vector<Edge>> producers(N);
            vector<vector<Edge>> by_op(N); // edges where node is operand a or b
            for (int i = 0; i < N; i++) {
                ll a = vals[i];
                for (int j = i; j < N; j++) {
                    ll b = vals[j];
                    // a + b
                    if (a + b <= limit) {
                        auto it = val2id.find(a + b);
                        if (it != val2id.end() && it->second >= ns) {
                            Edge e{i, j, it->second, '+'};
                            producers[e.v].push_back(e);
                            by_op[i].push_back(e);
                            if (j != i) by_op[j].push_back(e);
                        }
                    }
                    // |a - b|
                    if (a != b) {
                        ll d = a > b ? a - b : b - a;
                        int hi = a > b ? i : j, lo = a > b ? j : i;
                        auto it = val2id.find(d);
                        if (it != val2id.end() && it->second >= ns) {
                            Edge e{hi, lo, it->second, '-'};
                            producers[e.v].push_back(e);
                            by_op[hi].push_back(e);
                            by_op[lo].push_back(e);
                        }
                    }
                    // a * b
                    i128 prod = (i128)a * (i128)b;
                    if (prod <= (i128)limit) {
                        auto it = val2id.find((ll)prod);
                        if (it != val2id.end() && it->second >= ns) {
                            Edge e{i, j, it->second, '*'};
                            producers[e.v].push_back(e);
                            by_op[i].push_back(e);
                            if (j != i) by_op[j].push_back(e);
                        }
                    }
                    // a / b or b / a
                    if (a >= b && a % b == 0) {
                        auto it = val2id.find(a / b);
                        if (it != val2id.end() && it->second >= ns) {
                            Edge e{i, j, it->second, '/'};
                            producers[e.v].push_back(e);
                            by_op[i].push_back(e);
                            if (j != i) by_op[j].push_back(e);
                        }
                    } else if (b > a && b % a == 0) {
                        auto it = val2id.find(b / a);
                        if (it != val2id.end() && it->second >= ns) {
                            Edge e{j, i, it->second, '/'};
                            producers[e.v].push_back(e);
                            by_op[j].push_back(e);
                            by_op[i].push_back(e);
                        }
                    }
                }
            }

            // Randomized knockout trials
            vector<int> non_targets;
            for (int i = ns; i < N; i++) if (!is_target[i]) non_targets.push_back(i);

            vector<uint8_t> allowed(N, 1), reached(N, 0), needed(N, 0);
            vector<Step> parent_step(N);
            vector<int> q; q.reserve(N);

            auto check_and_prune = [&](vector<Step>& out_steps) -> bool {
                fill(reached.begin(), reached.end(), 0);
                q.clear();
                for (int i = 0; i < ns; i++) { reached[i] = 1; q.push_back(i); }
                int head = 0;
                while (head < (int)q.size()) {
                    int u = q[head++];
                    for (const auto& e : by_op[u]) {
                        if (!allowed[e.v] || reached[e.v]) continue;
                        if (reached[e.a] && reached[e.b]) {
                            reached[e.v] = 1;
                            parent_step[e.v] = {e.v, e.a, e.b, e.op};
                            q.push_back(e.v);
                        }
                    }
                }
                for (int t : req_targets) if (!reached[t]) return false;
                // Backward prune to only nodes needed by targets
                fill(needed.begin(), needed.end(), 0);
                vector<int> stk = req_targets;
                for (int t : req_targets) needed[t] = 1;
                while (!stk.empty()) {
                    int u = stk.back(); stk.pop_back();
                    if (u < ns) continue;
                    const auto& st = parent_step[u];
                    if (st.a >= ns && !needed[st.a]) { needed[st.a] = 1; stk.push_back(st.a); }
                    if (st.b >= ns && !needed[st.b]) { needed[st.b] = 1; stk.push_back(st.b); }
                }
                out_steps.clear();
                for (int u : q) if (u >= ns && needed[u]) out_steps.push_back(parent_step[u]);
                return true;
            };

            int trials = 120;
            for (int tr = 0; tr < trials; tr++) {
                fill(allowed.begin(), allowed.end(), 1);
                shuffle(non_targets.begin(), non_targets.end(), rng);
                vector<Step> cur_steps;
                if (!check_and_prune(cur_steps)) break;
                // Restrict allowed to pruned set first
                fill(allowed.begin() + ns, allowed.end(), 0);
                for (const auto& st : cur_steps) allowed[st.v] = 1;

                for (int cand : non_targets) {
                    if (!allowed[cand]) continue;
                    allowed[cand] = 0;
                    vector<Step> next_steps;
                    if (check_and_prune(next_steps)) {
                        cur_steps.swap(next_steps);
                        fill(allowed.begin() + ns, allowed.end(), 0);
                        for (const auto& st : cur_steps) allowed[st.v] = 1;
                    } else {
                        allowed[cand] = 1;
                    }
                }
                if ((int)cur_steps.size() < best_len) {
                    vector<array<int,4>> prog;
                    if (schedule_and_allocate(ns, R, cur_steps, prog, rng)) {
                        best_len = (int)prog.size();
                        best_out = move(prog);
                    }
                }
            }
        }

        if (best_len < orig_best) {
            printf("W %s %d\n", pid.c_str(), best_len);
            for (const auto& ins : best_out) {
                printf("%c %d %d %d\n", (char)ins[0], ins[1], ins[2], ins[3]);
            }
            fflush(stdout);
        }
    }
    return 0;
}