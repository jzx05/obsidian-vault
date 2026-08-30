1. unordered_set<string> visited; 数组
2. visited.find(current) == visited.end()  ///   visited.count(current)
3.             int square = value * value;
            string next = to_string(square);  // 转成字符串

## 进制转换 a -> b 进制 (Important)

#include <bits/stdc++.h>

using namespace std;

  

int val(char c){

    if (c>='0' && c<='9') return c - '0';

    return c - 'A' + 10;

}

  
  

char digitChar(int x) {

    if (x<10) return '0' + x;

    return 'A' + (x-10);

 }

  

int main() {

    int a, b;

    string s;

    cin >> a >> b >> s;

  

    vector<int> num;  // q -> 商； rem -> 余数

    for (char c : s) num.push_back(val(c));

  

    vector<int> ans;

    while(!num.empty()){

        vector<int> nextNum;

        int rem = 0;

        for (int x:num)

        {

            int cur = rem * a + x;

            int q = cur / b;  // 商

            rem = cur % b;   // 余数

            if (!nextNum.empty() || q != 0) {

                nextNum.push_back(q);

            }

        }

        ans.push_back(rem);

        num = nextNum;

    }

    reverse(ans.begin(), ans.end());

    for (int x: ans) cout << digitChar(x);

    return 0;

}