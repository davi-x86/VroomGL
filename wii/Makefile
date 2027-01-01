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
	../src/game/kickoffs.cpp \
	../src/render/camera.cpp \
	../src/render/mesh_gen.cpp \
	../src/wii/gx_renderer.cpp \
	../src/wii/wii_main.cpp

OBJS := $(patsubst ../src/%.cpp,$(BUILD)/%.o,$(CPP_SRCS))

INCLUDES := -I../src -I$(LIBOGC_INC)
CXXFLAGS := $(MACHDEP) -O2 -Wall -Wextra -std=gnu++20 -ffunction-sections -fdata-sections $(INCLUDES)
LDFLAGS  := $(MACHDEP) -Wl,-Map,$(BUILD)/$(TARGET).map -Wl,--gc-sections
LIBPATHS := -L$(LIBOGC_LIB)
LIBS     := -lwiiuse -lbte -logc -lm

.PHONY: all clean

all: $(TARGET).dol

$(TARGET).dol: $(TARGET).elf
	elf2dol $< $@

$(TARGET).elf: $(OBJS)
	$(CXX) $^ $(LDFLAGS) $(LIBPATHS) $(LIBS) -o $@

$(BUILD)/%.o: ../src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -rf $(BUILD) $(TARGET).elf $(TARGET).dol
