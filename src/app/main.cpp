#include "app/application.hpp"
#if defined(__ANDROID__)
#include <SDL.h>
#endif

#include <cstdio>

int main(int /*argc*/, char* /*argv*/[]) {
    rl::Application app;
    if (!app.Initialize(1280, 720)) {
        std::fprintf(stderr, "Failed to initialize vroomGL.\n");
        return 1;
    }
    return app.Run();
}
