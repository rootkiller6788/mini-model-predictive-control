CC      = gcc
CFLAGS  = -std=c11 -Wall -Wextra -O2 -g -Iinclude -Wno-unused-variable -Wno-unused-parameter
LDFLAGS = -lm
AR      = ar
ARFLAGS = rcs

SRC_DIR   = src
INC_DIR   = include
TST_DIR   = tests
EXA_DIR   = examples
BLD_DIR   = build

SRCS = $(SRC_DIR)/mpc_linalg.c \
       $(SRC_DIR)/mpc_model.c \
       $(SRC_DIR)/mpc_qp.c \
       $(SRC_DIR)/mpc_constraints.c \
       $(SRC_DIR)/mpc_controller.c \
       $(SRC_DIR)/mpc_terminal.c \
       $(SRC_DIR)/mpc_applications.c

OBJS = $(SRCS:$(SRC_DIR)/%.c=$(BLD_DIR)/%.o)
LIB  = $(BLD_DIR)/libmpc.a

.PHONY: all clean test examples

all: $(LIB)

$(BLD_DIR):
	mkdir -p $(BLD_DIR)

$(BLD_DIR)/%.o: $(SRC_DIR)/%.c | $(BLD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(LIB): $(OBJS)
	$(AR) $(ARFLAGS) $@ $^

test: $(LIB)
	$(CC) $(CFLAGS) $(TST_DIR)/test_mpc.c -L$(BLD_DIR) -lmpc $(LDFLAGS) -o $(BLD_DIR)/test_mpc
	./$(BLD_DIR)/test_mpc

examples: $(LIB)
	$(CC) $(CFLAGS) $(EXA_DIR)/example_double_integrator.c -L$(BLD_DIR) -lmpc $(LDFLAGS) -o $(BLD_DIR)/ex_double_int
	$(CC) $(CFLAGS) $(EXA_DIR)/example_dc_motor.c -L$(BLD_DIR) -lmpc $(LDFLAGS) -o $(BLD_DIR)/ex_dc_motor
	$(CC) $(CFLAGS) $(EXA_DIR)/example_quadrotor.c -L$(BLD_DIR) -lmpc $(LDFLAGS) -o $(BLD_DIR)/ex_quadrotor

clean:
	rm -rf $(BLD_DIR)
