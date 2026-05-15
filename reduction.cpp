#include <chrono>
#include <climits>
#include <cstdlib>
#include <iostream>
#include <vector>
using namespace std;
using namespace chrono;

void print_result(string name, int sum, int mn, int mx, int n, double time)
{
    cout << name << "\n";
    cout << "Sum: " << sum << "\n";
    cout << "Min: " << mn << "\n";
    cout << "Max: " << mx << "\n";
    cout << "Avg: " << static_cast<double>(sum) / n << "\n";
    cout << "Time: " << time << " seconds\n\n";
}

void sequential(const vector<int>& a)
{
    int sum = 0, mn = INT_MAX, mx = INT_MIN;
    auto start = high_resolution_clock::now();

    for(int x : a)
    {
        sum += x;
        mn = min(mn, x);
        mx = max(mx, x);
    }

    auto end = high_resolution_clock::now();
    print_result("Sequential Reduction", sum, mn, mx, a.size(),
                 duration<double>(end - start).count());
}

void parallel(const vector<int>& a)
{
    int sum = 0, mn = INT_MAX, mx = INT_MIN;
    auto start = high_resolution_clock::now();

    #pragma omp parallel for reduction(+ : sum) reduction(min : mn) reduction(max : mx)
    for(int i = 0; i < static_cast<int>(a.size()); i++)
    {
        sum += a[i];
        mn = min(mn, a[i]);
        mx = max(mx, a[i]);
    }

    auto end = high_resolution_clock::now();
    print_result("Parallel Reduction", sum, mn, mx, a.size(),
                 duration<double>(end - start).count());
}

int main()
{
    int n = 10000;
    vector<int> a(n);

    for(int i = 0; i < n; i++)
    {
        a[i] = rand() % 10000;
    }

    sequential(a);
    parallel(a);
}
