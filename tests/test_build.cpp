#include <span>

int main() {
    static constexpr int values[] = {1, 2};
    constexpr std::span<const int> view{values};
    return view.size() == 2 && view[1] == 2 ? 0 : 1;
}
