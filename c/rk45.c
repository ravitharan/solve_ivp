#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "constants.h"

#define NUM_STEPS    6
#define ALIGN8_STEPS ((NUM_STEPS + 7) & ~7)

void model(double t, double *y, double *dy);

static const double __attribute__((aligned(32)))
RK_A0[NUM_STEPS] = {1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0};
static const double __attribute__((aligned(32)))
RK_A1[NUM_STEPS] = {3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0};
static const double __attribute__((aligned(32)))
RK_A2[NUM_STEPS] = {44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0};
static const double __attribute__((aligned(32))) RK_A3[NUM_STEPS] =
    {19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0, 0.0};
static const double __attribute__((aligned(32))) RK_A4[NUM_STEPS] =
    {9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0, 0.0};
static const double __attribute__((aligned(32))) RK_A5[NUM_STEPS] =
    {35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0};

static double cur_h              = 1e-4;
static double t_last             = 0;
static double t_final            = 0;
static double y_last[NUM_STATES] = {0};
static double h_max_step         = 1e-6;
static double y_max_diff         = 1e-4;

static void rk45_step(double t, double *y, double h, double *y_new)
{
    int i;
    double __attribute__((aligned(32))) ST[NUM_STATES][ALIGN8_STEPS] = {{0.0}};
    double dy[NUM_STATES];

    model(t, y, dy);
    for (i = 0; i < NUM_STATES; i++) {
        ST[i][0] = dy[i];
        y_new[i] = y[i] + ST[i][0] * RK_A0[0] * h;
    }

    model(t + 1 / 5 * h, y_new, dy);
    for (i = 0; i < NUM_STATES; i++) {
        ST[i][1] = dy[i];
        y_new[i] = y[i] + (ST[i][0] * RK_A1[0] + ST[i][1] * RK_A1[1]) * h;
    }

    model(t + 3 / 10 * h, y_new, dy);
    for (i = 0; i < NUM_STATES; i++) {
        ST[i][2] = dy[i];
        y_new[i] = y[i] + (ST[i][0] * RK_A2[0] + ST[i][1] * RK_A2[1] + ST[i][2] * RK_A2[2]) * h;
    }

    model(t + 4 / 5 * h, y_new, dy);
    for (i = 0; i < NUM_STATES; i++) {
        ST[i][3] = dy[i];
        y_new[i] = y[i] + (ST[i][0] * RK_A3[0] + ST[i][1] * RK_A3[1] + ST[i][2] * RK_A3[2] +
                           ST[i][3] * RK_A3[3]) *
                              h;
    }

    model(t + 8 / 9 * h, y_new, dy);
    for (i = 0; i < NUM_STATES; i++) {
        ST[i][4] = dy[i];
        y_new[i] = y[i] + (ST[i][0] * RK_A4[0] + ST[i][1] * RK_A4[1] + ST[i][2] * RK_A4[2] +
                           ST[i][3] * RK_A4[3] + ST[i][4] * RK_A4[4]) *
                              h;
    }

    model(t + h, y_new, dy);
    for (i = 0; i < NUM_STATES; i++) {
        ST[i][5] = dy[i];
        y_new[i] = y[i] + (ST[i][0] * RK_A5[0] + ST[i][1] * RK_A5[1] + ST[i][2] * RK_A5[2] +
                           ST[i][3] * RK_A5[3] + ST[i][4] * RK_A5[4] + ST[i][5] * RK_A5[5]) *
                              h;
    }
}


void init_solver(double t0,
                double y0[NUM_STATES],
                double max_step,
                double max_diff)
{
    int i;

    t_last  = t0;
    for (i = 0; i < NUM_STATES; i++) {
        y_last[i]     = y0[i];
    }
    y_max_diff = max_diff;
    h_max_step = max_step;
    cur_h = max_step;
}

void set_t_end(double t_end)
{
    t_final = t_end;
}

static double get_max_diff(double *y_new)
{
    int i;
    double diff, max_diff;

    max_diff = abs(y_new[0] - y_last[0]);
    for (i = 1; i < NUM_STATES; i++) {
        diff = abs(y_new[i] - y_last[i]);
        if (diff > max_diff) {
            max_diff = diff;
        }
    }
    return max_diff;
}


#define UP_GAP  4
static int last_down_gap = 0;

int step(double *t_new,
            double *y_new)
{
    int i, found = 0, ret = 0;
    double max_h;
    double diff;

    max_h = t_final - t_last;

    if (max_h > h_max_step)
        max_h = h_max_step;

    if (cur_h > max_h)
        cur_h = max_h;

    while (!found) {

        rk45_step(t_last, y_last, cur_h, y_new);

        diff = get_max_diff(y_new);
        if (diff < y_max_diff) {
            t_last += cur_h;
            *t_new = t_last;
            for (i = 0; i < NUM_STATES; i++) {
                y_last[i] = y_new[i];
            }
            if (diff < y_max_diff / 2) {
                if (last_down_gap == 0) {
                    cur_h *= 2.0;
                } else {
                    last_down_gap--;
                }
            }
            found = 1;
        }

        if (!found) {
            cur_h *= 0.5;
            last_down_gap = UP_GAP;
            if (cur_h < LOWEST_H) {
                printf("Error, h reached lowest value %.3e\n", LOWEST_H);
                ret = 1;
                break;
            }
        }
    }
    return ret;
}


