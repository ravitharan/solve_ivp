#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include "constants.h"

int init_solver(double t0,
                double y0[NUM_STATES],
                double max_step,
                double max_diff);

void set_t_end(double t_end);

int step(double *t_new,
            double *y_new);

void fill_mpy_header(FILE *f_out,
                     char *dt,
                     int signal_count,
                     char **names,
                     int data_count);

#define CR            1.13e-6
#define LR            2.25e-6
#define RESONANT_FREQ (1 / (2 * M_PI * sqrt(LR * CR)))
#define LM            11.93e-6
#define R0            50.0
#define VDC           40.0

#define INX_QR 0
#define INX_I  1
#define INX_IM 2

static double v;

void model(double t,
           double y[NUM_STATES],
           double dy[NUM_STATES])
{
    double vr;

    vr = (y[INX_I] - y[INX_IM]) * R0;

    dy[INX_QR] = y[INX_I];
    dy[INX_I] = (v - y[INX_QR] / CR - vr) / LR;
    dy[INX_IM] = vr / LM;
}

#define DATA_FILE  "data.mpy"

int main(int argc, char *argv[])
{
    double freq = -60000;
    double s_freq = RESONANT_FREQ + freq;
    double s_period = 1 / s_freq;
    double y[NUM_STATES] = {0.0};
    const double max_diff = 1e-3;
    double max_step;
    double t, t_switch, t_final;
    double vr;
    const int signal_count = 4;
    int i, data_count, ret = 0;
    char **names;
    FILE *f_out = NULL;

    freq = -60000;

    if (argc == 2)
        freq = strtod(argv[1], NULL);

    s_freq = RESONANT_FREQ + freq;
    s_period = 1 / s_freq;
    max_step = s_period / 1e4;

    if ((f_out = fopen(DATA_FILE, "wb")) == NULL) {
        fprintf(stderr, "cannot open \"%s\"\n", DATA_FILE);
        return 1;
    }

    printf("Switching freq %.1f,  resonant_freq %.2f\n", s_freq, RESONANT_FREQ);
    init_solver(0.0, y, max_step, max_diff);

    names = malloc(sizeof(char *) * signal_count);
    for (i = 0; i < signal_count; i++) {
        names[i] = malloc(NAME_LEN);
    }
    snprintf(names[0], NAME_LEN - 1, "t");
    snprintf(names[1], NAME_LEN - 1, "v_out");
    snprintf(names[2], NAME_LEN - 1, "current");
    snprintf(names[3], NAME_LEN - 1, "switch voltage");

    fseek(f_out, HEADER_LEN, SEEK_SET);

    t = 0;
    t_switch = 0;
    t_final = 64 * s_period;
    v = -VDC;
    data_count = 0;

    while ((t < t_final) && (ret == 0)) {
        if (v == VDC)
            v = -VDC;
        else
            v = VDC;
        t_switch += s_period / 2;
        set_t_end(t_switch);
        while (t < t_switch) {
            if (step(&t, y) != 0) {
                ret = 1;
                break;
            }
            vr = (y[INX_I] - y[INX_IM]) * R0;
            fwrite(&t, sizeof(t), 1, f_out);
            fwrite(&vr, sizeof(vr), 1, f_out);
            fwrite(&y[INX_I], sizeof(y[INX_I]), 1, f_out);
            fwrite(&v, sizeof(v), 1, f_out);
            data_count++;
        }
    }

    printf("data_count = %d\n", data_count);

    fill_mpy_header(f_out, DT_LE_DOUBLE, signal_count, names, data_count);
    fclose(f_out);

    for (i = 0; i < signal_count; i++) {
        free(names[i]);
    }
    free(names);


    return 0;
}
