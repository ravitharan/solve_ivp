#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include "constants.h"

#define DATA_FILE  "data.mpy"
#define HEADER_MARK                                     \
    {                                                   \
        '\x93', 'N', 'U', 'M', 'P', 'Y', '\x01', '\x00' \
    }

// clang-format off
void fill_mpy_header(FILE *f_out,
                     char *dt,
                     int signal_count,
                     char **names,
                     int data_count)
// clang-format on
{
    int i, pos = 0;
    unsigned char header[] = HEADER_MARK;
    char pad               = ' ';
    char new_line          = '\x0a';
    uint16_t header_len    = HEADER_LEN - sizeof(header) - sizeof(header_len);
    uint16_t pad_len;

    rewind(f_out);
    fwrite(header, sizeof(header), 1, f_out);
    pos += sizeof(header);
    fwrite(&header_len, sizeof(header_len), 1, f_out);
    pos += sizeof(header_len);
    pos += fprintf(f_out,
                   "{\'descr\': \'%s\', \'fortran_order\': False, \'shape\': (%d, %d), }",
                   dt,
                   data_count,
                   signal_count);
    pad_len = HEADER_LEN - pos - sizeof(pad_len) - sizeof(new_line);
    fwrite(&pad_len, sizeof(pad_len), 1, f_out);
    pos += sizeof(pad_len);
    pad_len -= fprintf(f_out, "[");
    for (i = 0; i < signal_count; i++)
        pad_len -= fprintf(f_out, "\'%s\', ", names[i]);
    pad_len -= fprintf(f_out, "]");
    for (i = 0; i < pad_len; i++)
        fwrite(&pad, sizeof(pad), 1, f_out);
    fwrite(&new_line, 1, 1, f_out);
}
