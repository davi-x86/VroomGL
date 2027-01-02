ifeq ($(strip $(DEVKITPPC)),)
$(error "Please set DEVKITPPC in your environment.")
endif

include $(DEVKITPPC)/wii_rules

TARGET   := vroomgx
BUILD    := build

CPP_SRCS := \
	../src/physics/arena.cpp \
	../src/physics/ball_physics.cpp \
	../src/physics/boost_pads.cpp \
	../src/physics/car_physics.cpp \
	../src/physics/collision.cpp \
	../src/physics/physics_world.cpp \
	../src/physics/replay_buffer.cpp \
	../src/ai/ball_predictor.cpp \
	../src/ai/pid_controllers.cpp \
	../src/ai/mechanics.cpp \
	../src/ai/tactics.cpp \
	../src/ai/bot_controller.cpp \
	../src/game/kickoffs.cpp \
	../src/game/match_stats.cpp \
	../src/game/soccar_mode.cpp \
	../src/game/heatseeker_mode.cpp \
	../src/game/rumble_mode.cpp \
	../src/game/training_packs.cpp \
	../src/game/match_manager.cpp \
	../src/render/camera.cpp \
	../src/render/obj_loader.cpp \
	../src/render/mesh_gen.cpp \
	../src/audio/synth_audio.cpp \
	../src/wii/wii_audio.cpp \
	../src/wii/gx_renderer.cpp \
	../src/wii/wii_main.cpp

OBJS := $(patsubst ../src/%.cpp,$(BUILD)/%.o,$(CPP_SRCS))

INCLUDES := -I../src -I$(LIBOGC_INC)
CXXFLAGS := $(MACHDEP) -O2 -g -Wall -Wextra -std=gnu++20 -DVROOM_NO_TELEMETRY -DVROOM_NO_NEURAL -ffunction-sections -fdata-sections $(INCLUDES)
LDFLAGS  := $(MACHDEP) -Wl,-Map,$(BUILD)/$(TARGET).map -Wl,--gc-sections
LIBPATHS := -L$(LIBOGC_LIB)
LIBS     := -laesnd -lwiiuse -lbte -lfat -logc -lm

.PHONY: all sd clean

all: $(TARGET).dol

sd: $(TARGET).dol
	@mkdir -p sd_root/apps/vroomgx/assets/models
	cp -f $(TARGET).dol sd_root/apps/vroomgx/boot.dol
	cp -f ../assets/models/*.obj ../assets/models/*.mtl sd_root/apps/vroomgx/assets/models/
	@echo "SD Card layout ready at wii/sd_root/apps/vroomgx/"

$(TARGET).dol: $(TARGET).elf
	elf2dol $< $@

$(TARGET).elf: $(OBJS)
	$(CXX) $^ $(LDFLAGS) $(LIBPATHS) $(LIBS) -o $@

$(BUILD)/%.o: ../src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -rf $(BUILD) $(TARGET).elf $(TARGET).dol sd_root
