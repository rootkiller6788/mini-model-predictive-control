#include "nmpc_models.h"
#include "nmpc_dynamics.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * nmpc_models.c -- Built-in Nonlinear System Models for NMPC
 *
 * Each model implements:
 *   - Continuous-time dynamics (xdot = f(x,u))
 *   - Default parameters
 *   - Standard quadratic stage cost
 *   - Box constraint definitions
 *
 * Models: inverted pendulum, cart-pole, quadrotor, CSTR, bicycle,
 *         Van der Pol, double integrator, DC motor
 */

/* ===================================================================
 * Inverted Pendulum
 * x = [theta (rad), theta_dot (rad/s)]
 * u = [torque (N*m)]
 *
 * Dynamics:
 *   dtheta/dt = theta_dot
 *   dtheta_dot/dt = (u - b*theta_dot - m*g*L*sin(theta)) / (m*L^2)
 *
 * Equilibrium: theta=0, theta_dot=0, u=0 (upright, stabilized)
 * =================================================================== */

void pendulum_init_params(PendulumParams* p) {
    p->mass    = 0.5;    /* kg */
    p->length  = 0.5;    /* m */
    p->damping = 0.1;    /* N*m*s/rad */
    p->gravity = 9.81;   /* m/s^2 */
}

void pendulum_dynamics(const double* x, const double* u,
    double* xdot, const NMPCDims* dims) {
    (void)dims;
    PendulumParams p;
    pendulum_init_params(&p);
    double I = p.mass * p.length * p.length;  /* moment of inertia */

    xdot[0] = x[1];
    xdot[1] = (u[0] - p.damping * x[1] - p.mass * p.gravity
               * p.length * sin(x[0])) / I;
}

void pendulum_dynamics_linearized(const double* x, const double* u,
    double* A, double* B, const NMPCDims* dims) {
    (void)x; (void)u; (void)dims;
    PendulumParams p;
    pendulum_init_params(&p);
    double I = p.mass * p.length * p.length;
    double gL = p.mass * p.gravity * p.length;

    /* A = [0, 1; gL/I, -damping/I]  (linearized at theta=0) */
    A[0] = 0.0;      A[1] = 1.0;
    A[2] = gL / I;   A[3] = -p.damping / I;

    /* B = [0; 1/I] */
    B[0] = 0.0;      B[1] = 1.0 / I;
}

double pendulum_stage_cost(const double* x, const double* u,
    const double* xref, const double* uref, const NMPCDims* dims) {
    (void)dims;
    double dx0 = x[0] - (xref ? xref[0] : 0.0);
    double dx1 = x[1] - (xref ? xref[1] : 0.0);
    double du0 = u[0] - (uref ? uref[0] : 0.0);
    return 10.0 * dx0 * dx0 + 0.1 * dx1 * dx1 + 0.01 * du0 * du0;
}

int pendulum_constraints(const double* x, const double* u,
    double* g, const NMPCDims* dims) {
    /* Torque constraint: |u| <= 5 N*m */
    g[0] = u[0] - 5.0;
    g[1] = -u[0] - 5.0;
    /* Angle constraint: |theta| <= pi/2 */
    g[2] = x[0] - 1.5708;
    g[3] = -x[0] - 1.5708;
    (void)dims;
    return 4;
}

/* ===================================================================
 * Cart-Pole System
 * x = [pos (m), pos_dot (m/s), theta (rad), theta_dot (rad/s)]
 * u = [force (N)]
 * =================================================================== */

void cartpole_init_params(CartPoleParams* p) {
    p->mc      = 1.0;    /* cart mass (kg) */
    p->mp      = 0.1;    /* pole mass (kg) */
    p->l       = 0.5;    /* pole half-length (m) */
    p->damping = 0.1;    /* damping coefficient */
    p->gravity = 9.81;   /* m/s^2 */
}

void cartpole_dynamics(const double* x, const double* u,
    double* xdot, const NMPCDims* dims) {
    (void)dims;
    CartPoleParams p;
    cartpole_init_params(&p);

    double mc = p.mc, mp = p.mp, l = p.l;
    double g = p.gravity, b = p.damping;
    double s = sin(x[2]), c = cos(x[2]);
    double theta_dot = x[3];

    double denom = mc + mp * s * s;
    if (fabs(denom) < 1e-12) denom = 1e-12;

    xdot[0] = x[1];
    xdot[1] = (u[0] + mp * s * (l * theta_dot * theta_dot + g * c)
               - b * x[1]) / denom;
    xdot[2] = theta_dot;
    xdot[3] = (-u[0] * c - mp * l * theta_dot * theta_dot * c * s
               - (mc + mp) * g * s + b * x[1] * c) / (l * denom);
}

double cartpole_stage_cost(const double* x, const double* u,
    const double* xref, const double* uref, const NMPCDims* dims) {
    double cost = 0.0;
    for (int i = 0; i < 4; i++) {
        double dx = x[i] - (xref ? xref[i] : 0.0);
        cost += (i == 0 || i == 2) ? 10.0 * dx * dx : 0.1 * dx * dx;
    }
    double du = u[0] - (uref ? uref[0] : 0.0);
    cost += 0.01 * du * du;
    (void)dims;
    return cost;
}

int cartpole_constraints(const double* x, const double* u,
    double* g, const NMPCDims* dims) {
    g[0] = u[0] - 20.0;    /* max force */
    g[1] = -u[0] - 20.0;   /* min force */
    g[2] = x[0] - 2.4;     /* max position */
    g[3] = -x[0] - 2.4;    /* min position */
    (void)dims;
    return 4;
}

/* ===================================================================
 * Quadrotor Planar (2D)
 * x = [y, z, phi, vy, vz, phi_dot]
 * u = [F1, F2]  (thrust per rotor)
 * =================================================================== */

void quadrotor_init_params(QuadrotorParams* p) {
    p->mass    = 0.5;    /* kg */
    p->Ixx     = 0.0023; /* kg*m^2 */
    p->Iyy     = 0.0023;
    p->length  = 0.175;  /* m (arm length) */
    p->gravity = 9.81;
}

void quadrotor_dynamics(const double* x, const double* u,
    double* xdot, const NMPCDims* dims) {
    (void)dims;
    QuadrotorParams p;
    quadrotor_init_params(&p);
    double m = p.mass, I = p.Ixx, L = p.length, g = p.gravity;
    double phi = x[2];
    double F1 = u[0], F2 = u[1];
    double F_total = F1 + F2;
    double tau = (F2 - F1) * L;

    xdot[0] = x[3];  /* y_dot = vy */
    xdot[1] = x[4];  /* z_dot = vz */
    xdot[2] = x[5];  /* phi_dot */
    xdot[3] = -F_total * sin(phi) / m;  /* vy_dot */
    xdot[4] = F_total * cos(phi) / m - g;  /* vz_dot */
    xdot[5] = tau / I;  /* phi_ddot */
}

/* ===================================================================
 * CSTR — Continuous Stirred Tank Reactor
 * x = [Ca (mol/L), T (K)]
 * u = [Tj (K)]  jacket temperature
 *
 * Exothermic irreversible reaction: A -> B
 * Rate: r = k0 * exp(-Ea/(R*T)) * Ca
 * Heat generation: (-dH) * r
 * Cooling: UA*(T - Tj)
 * =================================================================== */

void cstr_init_params(CSTRParams* p) {
    p->V     = 100.0;    /* L */
    p->Ca0   = 1.0;      /* mol/L */
    p->T0    = 350.0;    /* K */
    p->k0    = 7.2e10;   /* 1/min */
    p->EaR   = 8750.0;   /* K = Ea/R */
    p->dH    = -5.0e4;   /* J/mol */
    p->rhoCp = 239.0;    /* J/(L*K) */
    p->UA    = 5.0e4;    /* J/(min*K) */
    p->Tj0   = 300.0;    /* K */
}

void cstr_dynamics(const double* x, const double* u,
    double* xdot, const NMPCDims* dims) {
    (void)dims;
    CSTRParams p;
    cstr_init_params(&p);

    double Ca = x[0], T = x[1], Tj = u[0];
    double tau = p.V / 100.0;  /* residence time = V/F, assume F=100 L/min */
    double r = p.k0 * exp(-p.EaR / T) * Ca;

    xdot[0] = (p.Ca0 - Ca) / tau - r;
    xdot[1] = (p.T0 - T) / tau - p.dH * r / p.rhoCp
              + p.UA * (Tj - T) / (p.rhoCp * p.V);
}

double cstr_stage_cost(const double* x, const double* u,
    const double* xref, const double* uref, const NMPCDims* dims) {
    /* Track concentration setpoint heavily, temperature moderately */
    double dCa = x[0] - (xref ? xref[0] : 0.1);
    double dT  = x[1] - (xref ? xref[1] : 350.0);
    double dTj = u[0] - (uref ? uref[0] : 300.0);
    (void)dims;
    return 100.0 * dCa * dCa + 0.01 * dT * dT + 0.001 * dTj * dTj;
}

/* ===================================================================
 * Kinematic Bicycle Model
 * x = [X, Y, psi]  (position + heading)
 * u = [v, delta]    (velocity + steering angle)
 *
 * X_dot = v * cos(psi)
 * Y_dot = v * sin(psi)
 * psi_dot = v * tan(delta) / L
 * =================================================================== */

void bicycle_init_params(BicycleParams* p) {
    p->L = 2.5;            /* wheelbase (m) — typical passenger car */
    p->max_steering = 0.6; /* ~35 degrees */
    p->max_velocity = 30.0; /* m/s (~108 km/h) */
}

void bicycle_dynamics(const double* x, const double* u,
    double* xdot, const NMPCDims* dims) {
    (void)dims;
    BicycleParams p;
    bicycle_init_params(&p);

    double v = u[0];
    double delta = u[1];
    /* Clamp steering */
    if (delta > p.max_steering) delta = p.max_steering;
    if (delta < -p.max_steering) delta = -p.max_steering;

    xdot[0] = v * cos(x[2]);
    xdot[1] = v * sin(x[2]);
    xdot[2] = v * tan(delta) / p.L;
}

/* ===================================================================
 * Van der Pol Oscillator
 * x = [x1, x2], u = [u1]
 *
 * x1_dot = x2
 * x2_dot = mu*(1 - x1^2)*x2 - x1 + u1
 *
 * For mu > 0: stable limit cycle (relaxation oscillator)
 * For mu < 0: unstable
 * =================================================================== */

void vanderpol_init_params(VanDerPolParams* p) {
    p->mu    = 1.0;   /* nonlinear damping */
    p->omega = 1.0;   /* natural frequency */
}

void vanderpol_dynamics(const double* x, const double* u,
    double* xdot, const NMPCDims* dims) {
    (void)dims;
    VanDerPolParams p;
    vanderpol_init_params(&p);
    xdot[0] = x[1];
    xdot[1] = p.mu * (1.0 - x[0] * x[0]) * x[1] - p.omega * x[0] + u[0];
}

/* ===================================================================
 * Double Integrator with Saturation
 * x = [pos, vel], u = [acceleration]
 * x1_dot = x2
 * x2_dot = sat(u, -umax, umax)
 * =================================================================== */

static double sat(double val, double min_val, double max_val) {
    if (val > max_val) return max_val;
    if (val < min_val) return min_val;
    return val;
}

void double_integrator_dynamics(const double* x, const double* u,
    double* xdot, const NMPCDims* dims) {
    (void)dims;
    xdot[0] = x[1];
    xdot[1] = sat(u[0], -2.0, 2.0);
}

/* ===================================================================
 * DC Motor
 * x = [i (A), omega (rad/s)], u = [V (volts)]
 *
 * L*di/dt = -R*i - Ke*omega + V
 * J*domega/dt = Kt*i - B*omega
 *
 * Parameters: R=1 Ohm, L=0.5 H, Ke=0.01 V*s/rad, Kt=0.01 N*m/A,
 *             J=0.01 kg*m^2, B=0.1 N*m*s/rad
 * =================================================================== */

void dc_motor_dynamics(const double* x, const double* u,
    double* xdot, const NMPCDims* dims) {
    (void)dims;
    double R = 1.0, L = 0.5, Ke = 0.01, Kt = 0.01;
    double J = 0.01, B = 0.1;

    xdot[0] = (-R * x[0] - Ke * x[1] + u[0]) / L;
    xdot[1] = (Kt * x[0] - B * x[1]) / J;
}

/* ===================================================================
 * Model Factory
 * =================================================================== */

NMPCModel* nmpc_model_create(NMPCModelType type) {
    NMPCModel* model = (NMPCModel*)calloc(1, sizeof(NMPCModel));
    model->type = type;
    switch (type) {
        case MODEL_INVERTED_PENDULUM:
            model->nx = 2; model->nu = 1;
            pendulum_init_params(&model->params.pendulum);
            break;
        case MODEL_CART_POLE:
            model->nx = 4; model->nu = 1;
            cartpole_init_params(&model->params.cartpole);
            break;
        case MODEL_QUADROTOR_PLANAR:
            model->nx = 6; model->nu = 2;
            quadrotor_init_params(&model->params.quadrotor);
            break;
        case MODEL_CSTR:
            model->nx = 2; model->nu = 1;
            cstr_init_params(&model->params.cstr);
            break;
        case MODEL_BICYCLE_KINEMATIC:
            model->nx = 3; model->nu = 2;
            bicycle_init_params(&model->params.bicycle);
            break;
        case MODEL_VAN_DER_POL:
            model->nx = 2; model->nu = 1;
            vanderpol_init_params(&model->params.vdp);
            break;
        case MODEL_DOUBLE_INTEGRATOR:
            model->nx = 2; model->nu = 1;
            break;
        case MODEL_DC_MOTOR:
            model->nx = 2; model->nu = 1;
            break;
        default:
            model->nx = 2; model->nu = 1;
            break;
    }
    return model;
}

void nmpc_model_free(NMPCModel* model) {
    free(model);
}

nmpc_dynamics_fn nmpc_model_get_dynamics(NMPCModelType type) {
    switch (type) {
        case MODEL_INVERTED_PENDULUM:  return pendulum_dynamics;
        case MODEL_CART_POLE:          return cartpole_dynamics;
        case MODEL_QUADROTOR_PLANAR:   return quadrotor_dynamics;
        case MODEL_CSTR:               return cstr_dynamics;
        case MODEL_BICYCLE_KINEMATIC:  return bicycle_dynamics;
        case MODEL_VAN_DER_POL:        return vanderpol_dynamics;
        case MODEL_DOUBLE_INTEGRATOR:  return double_integrator_dynamics;
        case MODEL_DC_MOTOR:           return dc_motor_dynamics;
        default:                       return pendulum_dynamics;
    }
}

const char* nmpc_model_get_name(NMPCModelType type) {
    switch (type) {
        case MODEL_INVERTED_PENDULUM:  return "Inverted Pendulum";
        case MODEL_CART_POLE:          return "Cart-Pole System";
        case MODEL_QUADROTOR_PLANAR:   return "Planar Quadrotor";
        case MODEL_CSTR:               return "CSTR";
        case MODEL_BICYCLE_KINEMATIC:  return "Kinematic Bicycle";
        case MODEL_VAN_DER_POL:        return "Van der Pol Oscillator";
        case MODEL_DOUBLE_INTEGRATOR:  return "Double Integrator";
        case MODEL_DC_MOTOR:           return "DC Motor";
        default:                       return "Unknown";
    }
}

int nmpc_model_get_nx(NMPCModelType type) {
    NMPCModel* m = nmpc_model_create(type);
    int nx = m->nx;
    nmpc_model_free(m);
    return nx;
}

int nmpc_model_get_nu(NMPCModelType type) {
    NMPCModel* m = nmpc_model_create(type);
    int nu = m->nu;
    nmpc_model_free(m);
    return nu;
}

void nmpc_model_linearize(NMPCModelType type, const double* x_eq,
    const double* u_eq, double* A, double* B, int* nx, int* nu) {
    *nx = nmpc_model_get_nx(type);
    *nu = nmpc_model_get_nu(type);
    nmpc_dynamics_fn f = nmpc_model_get_dynamics(type);
    nmpc_compute_jacobian_fd(f, x_eq, u_eq, A, B, *nx, *nu, 1e-6);
}

void nmpc_model_equilibrium(NMPCModelType type, double* x_eq, double* u_eq) {
    switch (type) {
        case MODEL_INVERTED_PENDULUM:
            x_eq[0] = 0.0; x_eq[1] = 0.0; u_eq[0] = 0.0; break;
        case MODEL_CART_POLE:
            x_eq[0] = 0.0; x_eq[1] = 0.0;
            x_eq[2] = 0.0; x_eq[3] = 0.0; u_eq[0] = 0.0; break;
        case MODEL_QUADROTOR_PLANAR:
            for (int i = 0; i < 6; i++) x_eq[i] = 0.0;
            u_eq[0] = 2.4525; u_eq[1] = 2.4525; break;  /* hover */
        case MODEL_CSTR:
            x_eq[0] = 0.1; x_eq[1] = 350.0; u_eq[0] = 300.0; break;
        default:
            memset(x_eq, 0, 4 * sizeof(double));
            memset(u_eq, 0, 2 * sizeof(double));
    }
}

/* ===================================================================
 * Extended Kalman Filter for Output-Feedback NMPC
 * =================================================================== */

NMPCExtendedKalmanFilter* nmpc_ekf_create(int nx, int ny) {
    NMPCExtendedKalmanFilter* ekf = (NMPCExtendedKalmanFilter*)
        calloc(1, sizeof(NMPCExtendedKalmanFilter));
    ekf->nx = nx; ekf->ny = ny;
    ekf->x_hat = (double*)calloc(nx, sizeof(double));
    ekf->K   = (double*)calloc(nx * ny, sizeof(double));
    ekf->A   = (double*)calloc(nx * nx, sizeof(double));
    ekf->C   = (double*)calloc(ny * nx, sizeof(double));
    ekf->dt  = 0.01;
    return ekf;
}

void nmpc_ekf_free(NMPCExtendedKalmanFilter* ekf) {
    if (!ekf) return;
    free(ekf->x_hat); free(ekf->K);
    free(ekf->A); free(ekf->C);
    free(ekf);
}

void nmpc_ekf_predict(NMPCExtendedKalmanFilter* ekf, const double* u) {
    if (!ekf->f) return;
    double* xdot = (double*)malloc(ekf->nx * sizeof(double));
    NMPCDims dims = {ekf->nx, 1, 0, 0, 0};
    ekf->f(ekf->x_hat, u, xdot, &dims);
    for (int i = 0; i < ekf->nx; i++)
        ekf->x_hat[i] += ekf->dt * xdot[i];
    free(xdot);
}

void nmpc_ekf_update(NMPCExtendedKalmanFilter* ekf, const double* y) {
    double* y_pred = (double*)calloc(ekf->ny, sizeof(double));
    for (int i = 0; i < ekf->ny; i++)
        for (int j = 0; j < ekf->nx; j++)
            y_pred[i] += ekf->C[i * ekf->nx + j] * ekf->x_hat[j];

    for (int i = 0; i < ekf->nx; i++)
        for (int j = 0; j < ekf->ny; j++)
            ekf->x_hat[i] += ekf->K[i * ekf->ny + j]
                             * (y[j] - y_pred[j]);
    free(y_pred);
}
