#include "step5_adaptive.hpp"
#include <iostream>

int main() {
    step5::AdaptiveDraft draft(3);
    for (int i = 0; i < 10; ++i) draft.observe(2, 0); // truncated, ignored
    if (draft.width != 3 || draft.changes != 0) return 1;
    for (int i = 0; i < 4; ++i) draft.observe(3, 0);
    if (draft.width != 2 || draft.changes != 1) return 2;
    draft.observe(2, 0); // history for this position was already collected
    if (draft.width != 1 || draft.changes != 2) return 3;
    for (int i = 0; i < 3; ++i) draft.observe(1, 1);
    if (draft.width != 1) return 4;
    draft.observe(1, 1);
    for (int i = 0; i < 4; ++i) draft.observe(2, 2);
    if (draft.width != 3 || draft.changes != 4) return 5;
    step5::AdaptiveDraft off(0);
    off.observe(0, 0);
    if (off.width != 0) return 6;
    std::cout << "Step-5 adaptive draft width: shortened, backoff, recovery and off passed\n";
}
