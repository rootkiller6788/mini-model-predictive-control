#ifndef NMPC_MODELS_H
#define NMPC_MODELS_H

#include "nmpc_core.h"

/*
 * nmpc_models.h -- Pre-Built Nonlinear System Models for NMPC Benchmarking
 *
 * Models included:
 *   1. Inverted pendulum (2 states, 1 input)
 *   2. Cart-pole system (4 states, 1 input)
 *   3. Quadrotor planar (6 states, 2 inputs)
 *   4. CSTR - Continuous Stirred Tank Reactor (2 states, 1 input)
 *   5. Kinematic bicycle model (3 states, 2 inputs)
 *   6. Van der Pol oscillator (2 states, 1 input)
 *   7. Double integrator with saturation (2 states, 1 input)
 */

/* --- Model Type Enumeration --- */
typedef enum {
    MODEL_INVERTED_PENDULUM = 0,
    MODEL_CART_POLE         = 1,
    MODEL_QUADROTOR_PLANAR  = 2,
    MODEL_CSTR              = 3,
    MODEL_BICYCLE_KINEMATIC = 4,
    MODEL_VAN_DER_POL       = 5,
    MODEL_DOUBLE_INTEGRATOR = 6,
    MODEL_DC_MOTOR          = 7,
    MODEL_DUCTED_FAN        = 8,
    MODEL_BALL_AND_BEAM     = 9,
    MODEL_FLEXIBLE_JOINT    = 10
} NMPCModelType;

/* --- Model Parameters --- */

typedef struct {
    double mass;        /* kg */
    double length;      /* m */
    double damping;     /* N*m*s/rad */
    double gravity;     /* m/s^2 */
} PendulumParams;

typedef struct {
    double mc;          /* cart mass (kg) */
    double mp;          /* pole mass (kg) */
    double l;           /* pole half-length (m) */
    double damping;     /* cart damping */
    double gravity;     /* m/s^2 */
} CartPoleParams;

typedef struct {
    double mass;        /* kg */
    double Ixx;         /* moment of inertia x */
    double Iyy;         /* moment of inertia y */
    double length;      /* arm length (m) */
    double gravity;     /* m/s^2 */
} QuadrotorParams;

typedef struct {
    double V;           /* reactor volume */
    double Ca0;         /* inlet concentration */
    double T0;          /* inlet temperature (K) */
    double k0;          /* pre-exponential factor */
    double EaR;         /* activation energy / R */
    double dH;          /* heat of reaction */
    double rhoCp;       /* density * heat capacity */
    double UA;          /* heat transfer coefficient * area */
    double Tj0;         /* nominal jacket temperature */
} CSTRParams;

typedef struct {
    double L;           /* wheelbase (m) */
    double max_steering; /* max steering angle (rad) */
    double max_velocity; /* max velocity (m/s) */
} BicycleParams;

typedef struct {
    double mu;          /* damping parameter */
    double omega;       /* natural frequency */
} VanDerPolParams;

/* --- Unified Model Descriptor --- */
typedef struct {
    NMPCModelType type;
    int nx, nu;
    union {
        PendulumParams pendulum;
        CartPoleParams cartpole;
        QuadrotorParams quadrotor;
        CSTRParams cstr;
        BicycleParams bicycle;
        VanDerPolParams vdp;
    } params;
} NMPCModel;

/* --- Model Dynamics Functions --- */

/* Inverted Pendulum: x = [theta, theta_dot], u = [torque]
 *   xdot[0] = x[1]
 *   xdot[1] = (u[0] - damping*x[1] - m*g*L*sin(x[0])) / (m*L^2)
 */
void pendulum_dynamics(const double* x, const double* u,
    double* xdot, const NMPCDims* dims);
void pendulum_dynamics_linearized(const double* x, const double* u,
    double* A, double* B, const NMPCDims* dims);
void pendulum_init_params(PendulumParams* p);

/* Cart-Pole: x = [pos, pos_dot, theta, theta_dot], u = [force]
 */
void cartpole_dynamics(const double* x, const double* u,
    double* xdot, const NMPCDims* dims);
void cartpole_init_params(CartPoleParams* p);

/* Quadrotor Planar: x = [y, z, phi, vy, vz, phi_dot], u = [F1, F2]
 */
void quadrotor_dynamics(const double* x, const double* u,
    double* xdot, const NMPCDims* dims);
void quadrotor_init_params(QuadrotorParams* p);

/* CSTR: x = [Ca, T], u = [Tj]
 *   dCa/dt = (Ca0 - Ca)/tau - k0*exp(-EaR/T)*Ca
 *   dT/dt  = (T0 - T)/tau - dH*k0*exp(-EaR/T)*Ca/(rho*Cp)
 *            + UA*(Tj - T)/(rho*Cp*V)
 */
void cstr_dynamics(const double* x, const double* u,
    double* xdot, const NMPCDims* dims);
void cstr_init_params(CSTRParams* p);

/* Kinematic Bicycle: x = [X, Y, psi], u = [v, delta]
 *   X_dot = v * cos(psi)
 *   Y_dot = v * sin(psi)
 *   psi_dot = v * tan(delta) / L
 */
void bicycle_dynamics(const double* x, const double* u,
    double* xdot, const NMPCDims* dims);
void bicycle_init_params(BicycleParams* p);

/* Van der Pol: x = [x1, x2], u = [u1]
 *   x1_dot = x2
 *   x2_dot = mu*(1 - x1^2)*x2 - x1 + u1
 */
void vanderpol_dynamics(const double* x, const double* u,
    double* xdot, const NMPCDims* dims);
void vanderpol_init_params(VanDerPolParams* p);

/* Double Integrator: x = [pos, vel], u = [accel]
 *   x1_dot = x2
 *   x2_dot = sat(u1, -umax, umax)
 */
void double_integrator_dynamics(const double* x, const double* u,
    double* xdot, const NMPCDims* dims);

/* DC Motor: x = [current, angular_velocity], u = [voltage]
 *   L*di/dt = -R*i - Ke*omega + V
 *   J*domega/dt = Kt*i - B*omega
 */
void dc_motor_dynamics(const double* x, const double* u,
    double* xdot, const NMPCDims* dims);

/* --- Model Factory --- */
NMPCModel* nmpc_model_create(NMPCModelType type);
void nmpc_model_free(NMPCModel* model);
nmpc_dynamics_fn nmpc_model_get_dynamics(NMPCModelType type);
const char* nmpc_model_get_name(NMPCModelType type);
int nmpc_model_get_nx(NMPCModelType type);
int nmpc_model_get_nu(NMPCModelType type);

/* --- Standard Stage Cost for Each Model --- */
double pendulum_stage_cost(const double* x, const double* u,
    const double* xref, const double* uref, const NMPCDims* dims);
double cartpole_stage_cost(const double* x, const double* u,
    const double* xref, const double* uref, const NMPCDims* dims);
double cstr_stage_cost(const double* x, const double* u,
    const double* xref, const double* uref, const NMPCDims* dims);

/* --- Standard Constraints for Each Model --- */
int pendulum_constraints(const double* x, const double* u,
    double* g, const NMPCDims* dims);
int cartpole_constraints(const double* x, const double* u,
    double* g, const NMPCDims* dims);

/* --- Model linearization at equilibrium --- */
void nmpc_model_linearize(NMPCModelType type, const double* x_eq,
    const double* u_eq, double* A, double* B, int* nx, int* nu);

void nmpc_model_equilibrium(NMPCModelType type, double* x_eq, double* u_eq);

/* --- Nonlinear observers (for state estimation in output-feedback NMPC) --- */
typedef struct {
    int nx, ny;
    double* x_hat;
    double* K;        /* observer gain [nx*ny] */
    double* A; double* C; /* linearized system matrices */
    nmpc_dynamics_fn f;
    double dt;
} NMPCExtendedKalmanFilter;

NMPCExtendedKalmanFilter* nmpc_ekf_create(int nx, int ny);
void nmpc_ekf_free(NMPCExtendedKalmanFilter* ekf);
void nmpc_ekf_predict(NMPCExtendedKalmanFilter* ekf, const double* u);
void nmpc_ekf_update(NMPCExtendedKalmanFilter* ekf, const double* y);

#endif /* NMPC_MODELS_H */
