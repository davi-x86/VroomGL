package org.vroomgl.app;

import org.libsdl.app.SDLActivity;

public class VroomGLActivity extends SDLActivity {
    @Override
    protected String[] getLibraries() {
        return new String[] {
            "SDL2",
            "main"
        };
    }
}
