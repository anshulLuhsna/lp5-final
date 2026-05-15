#include <algorithm>
#include <chrono>
#include <iostream>
#include <vector>
using namespace std;
using namespace chrono;

void print(const vector<int>& a)
{
    for(int x : a) cout << x << " ";
    cout << "\n";
}

void bubble_sort(vector<int>& a)
{
    for(int i = 0; i < static_cast<int>(a.size()) - 1; i++)
        for(int j = 0; j < static_cast<int>(a.size()) - i - 1; j++)
            if(a[j] > a[j + 1])
                swap(a[j], a[j + 1]);
}

void parallel_bubble_sort(vector<int>& a)
{
    int n = a.size();
    for(int i = 0; i < n; i++)
    {
        #pragma omp parallel for
        for(int j = i % 2; j < n - 1; j += 2)
            if(a[j] > a[j + 1])
                swap(a[j], a[j + 1]);
    }
}

void merge_sort(vector<int>& a, int l, int r)
{
    if(l >= r) return;
    int m = (l + r) / 2;
    merge_sort(a, l, m);
    merge_sort(a, m + 1, r);
    inplace_merge(a.begin() + l, a.begin() + m + 1, a.begin() + r + 1);
}

void parallel_merge_sort(vector<int>& a, int l, int r)
{
    if(l >= r) return;
    int m = (l + r) / 2;

    #pragma omp parallel sections
    {
        #pragma omp section
        merge_sort(a, l, m);

        #pragma omp section
        merge_sort(a, m + 1, r);
    }

    inplace_merge(a.begin() + l, a.begin() + m + 1, a.begin() + r + 1);
}

void run(string name, vector<int> a, bool parallel, bool merge)
{
    auto start = high_resolution_clock::now();

    if(merge && parallel) parallel_merge_sort(a, 0, a.size() - 1);
    else if(merge) merge_sort(a, 0, a.size() - 1);
    else if(parallel) parallel_bubble_sort(a);
    else bubble_sort(a);

    auto end = high_resolution_clock::now();
    cout << name << ": " << duration<double>(end - start).count() << " seconds\n";
    print(a);
}

int main()
{
    int n;
    cout << "Enter number of elements: ";
    cin >> n;

    vector<int> a(n);
    cout << "Enter elements: ";
    for(int& x : a) cin >> x;

    run("Sequential Bubble Sort", a, false, false);
    run("Parallel Bubble Sort", a, true, false);
    run("Sequential Merge Sort", a, false, true);
    run("Parallel Merge Sort", a, true, true);
}
