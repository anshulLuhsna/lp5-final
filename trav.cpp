#include <chrono>
#include <iostream>
#include <queue>
#include <vector>
using namespace std;
using namespace chrono;

void dfs(const vector<vector<int> >& g, vector<int>& vis, int node)
{
    vis[node] = 1;
    cout << node << " ";

    for(int next : g[node])
        if(!vis[next])
            dfs(g, vis, next);
}

void dfs_parallel(const vector<vector<int>>& graph, vector<int>& visited, int start)
{
    visited[start] = 1;

    #pragma omp critical
    cout << start << " ";

    #pragma omp parallel for
    for(int i = 0; i < graph[start].size(); i++)
    {
        int neighbour = graph[start][i];

        bool should_visit = false;

        #pragma omp critical
        {
            if(!visited[neighbour])
            {
                visited[neighbour] = 1;
                should_visit = true;
            }
        }

        if(should_visit)
        {
            dfs_parallel(graph, visited, neighbour);
        }
    }
}

void bfs(const vector<vector<int> >& g, vector<int>& vis, int start)
{
    queue<int> q;
    q.push(start);
    vis[start] = 1;

    while(!q.empty())
    {
        int node = q.front();
        q.pop();
        cout << node << " ";

        for(int next : g[node])
            if(!vis[next])
            {
                vis[next] = 1;
                q.push(next);
            }
    }
}

void parallel_bfs(const vector<vector<int> >& g, vector<int>& vis, int start)
{
    vector<int> current, next;
    current.push_back(start);
    vis[start] = 1;

    while(!current.empty())
    {
        next.clear();

        #pragma omp parallel for
        for(int i = 0; i < static_cast<int>(current.size()); i++)
        {
            int node = current[i];

            #pragma omp critical
            cout << node << " ";

            for(int child : g[node])
            {
                bool add = false;

                #pragma omp critical
                if(!vis[child])
                {
                    vis[child] = 1;
                    add = true;
                }

                if(add)
                {
                    #pragma omp critical
                    next.push_back(child);
                }
            }
        }

        current = next;
    }
}

void run(string name, const vector<vector<int> >& g, int mode)
{
    vector<int> vis(g.size(), 0);
    auto start = high_resolution_clock::now();

    cout << name << ": ";
    if(mode == 1) dfs(g, vis, 0);
    if(mode == 2) bfs(g, vis, 0);
    if(mode == 3)
    {
        #pragma omp parallel
        {
            #pragma omp single
            parallel_dfs(g, vis, 0);
        }
    }
    if(mode == 4) parallel_bfs(g, vis, 0);

    auto end = high_resolution_clock::now();
    cout << "\nTime: " << duration<double>(end - start).count() << " seconds\n\n";
}

int main()
{
    int n, e;
    cout << "Enter number of vertices: ";
    cin >> n;
    cout << "Enter number of edges: ";
    cin >> e;

    vector<vector<int> > g(n);
    cout << "Enter edges:\n";
    for(int i = 0; i < e; i++)
    {
        int u, v;
        cin >> u >> v;
        g[u].push_back(v);
        g[v].push_back(u);
    }

    run("Sequential DFS", g, 1);
    run("Sequential BFS", g, 2);
    run("Parallel DFS", g, 3);
    run("Parallel BFS", g, 4);
}
