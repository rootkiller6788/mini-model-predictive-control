# Makefile for mini-tube-based-robust-mpc
# Tube-Based Robust Model Predictive Control Module
CC = gcc
CFLAGS = -Wall -Wextra -O0 -g -fno-strict-aliasing -std=c11 -Iinclude
LDFLAGS = -lm
AR = ar
ARFLAGS = rcs
EXEEXT = .exe

SRCDIR  = src
INCDIR  = include
TESTDIR = tests
EXDIR   = examples
BUILDIR = build

SRCS = $(SRCDIR)/tube_defs.c \
       $(SRCDIR)/tube_mpc_sets.c \
       $(SRCDIR)/tube_mpc_controller.c \
       $(SRCDIR)/tube_mpc_optimization.c

OBJS = $(patsubst $(SRCDIR)/%.c,$(BUILDIR)/%.o,$(SRCS))

TEST_SRCS = $(TESTDIR)/test_tube_mpc.c
TEST_BINS = $(patsubst $(TESTDIR)/%.c,$(BUILDIR)/%$(EXEEXT),$(TEST_SRCS))

EX_SRCS  = $(EXDIR)/example_double_integrator.c \
           $(EXDIR)/example_dc_motor_robust.c \
           $(EXDIR)/example_quadrotor_wind.c
EX_BINS  = $(patsubst $(EXDIR)/%.c,$(BUILDIR)/%$(EXEEXT),$(EX_SRCS))

.PHONY: all test examples clean build_dir

all: build_dir $(OBJS) $(EX_BINS) $(TEST_BINS)

build_dir:
	@mkdir -p $(BUILDIR)

$(BUILDIR)/libtube_mpc.a: $(OBJS)
	$(AR) $(ARFLAGS) $@ $^

$(BUILDIR)/%.o: $(SRCDIR)/%.c
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILDIR)/test_tube_mpc$(EXEEXT): $(TESTDIR)/test_tube_mpc.c $(OBJS)
	$(CC) $(CFLAGS) $< $(OBJS) $(LDFLAGS) -o $@

test: build_dir $(OBJS) $(TEST_BINS)
	@echo === Running Tube MPC Tests ===
	$(BUILDIR)/test_tube_mpc$(EXEEXT)
	@echo === All Tests Complete ===

$(BUILDIR)/example_double_integrator$(EXEEXT): $(EXDIR)/example_double_integrator.c $(OBJS)
	$(CC) $(CFLAGS) $< $(OBJS) $(LDFLAGS) -o $@

$(BUILDIR)/example_dc_motor_robust$(EXEEXT): $(EXDIR)/example_dc_motor_robust.c $(OBJS)
	$(CC) $(CFLAGS) $< $(OBJS) $(LDFLAGS) -o $@

$(BUILDIR)/example_quadrotor_wind$(EXEEXT): $(EXDIR)/example_quadrotor_wind.c $(OBJS)
	$(CC) $(CFLAGS) $< $(OBJS) $(LDFLAGS) -o $@

examples: build_dir $(OBJS) $(EX_BINS)
	@echo === Examples built (run manually) ===

clean:
	rm -rf $(BUILDIR)
