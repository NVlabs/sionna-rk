/*
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
#include "openair1/PHY/TOOLS/tools_defs.h"
#include "openair1/PHY/sse_intrin.h"
#include "nr_demapper_capture.h"
#include "nr_compute_llr.h"
#include <pthread.h>
#include <stdio.h>
#include <time.h>

#ifdef __aarch64__
#define USE_128BIT
#endif

// START marker-capture-full
static char *filename_in = "plugins/data_acquisition/logs/demapper_in.txt";
static char *filename_out = "plugins/data_acquisition/logs/demapper_out.txt";
static FILE *f_in;
static FILE *f_out;
static pthread_mutex_t capture_lock = PTHREAD_MUTEX_INITIALIZER;

// the default implementations (nr_compute_llr.h) are resolved from the softmodem at load time

/* configure which clock source to use, will affect resolution */
#define TIMESTAMP_CLOCK_SOURCE CLOCK_MONOTONIC

/* time processing functions */
void fprint_time( FILE* file, struct timespec *ts )
{
  fprintf( file, "%jd.%09ld\n", ts->tv_sec, ts->tv_nsec );
  return;
}

// START marker-capture-input-format
/*
 * Input file format (f_in):
 * time source resolution (sec.nanosec) - only first line
 * timestamp (sec.nanosec)
 * modulation scheme (string: QPSK, QAM16, QAM64, QAM256)
 * nb_re (int32)
 * real imag (for QPSK: int16 <space> int16)
 * real imag ch_mag.r ch_mag.i (for QAM16)
 * real imag ch_mag.r ch_mag.i ch_magb.r ch_magb.i (for QAM64)
 * real imag ch_mag.r ch_mag.i ch_magb.r ch_magb.i ch_magc.r ch_magc.i (for QAM256)
 * ... (done nb_re times)
 */
// END marker-capture-input-format

// START marker-capture-output-format
/*
 * Output file format (f_out):
 * time source resolution (sec.nanosec) - only first line
 * timestamp (sec.nanosec)
 * modulation scheme (string: QPSK, QAM16, QAM64, QAM256)
 * nb_re (int32)
 * Qm LLR values per row, where Qm is 2, 4, 6, or 8
 * ... (done nb_re times)
 */
// END marker-capture-output-format


static void capture_modulation(c16_t *rxdataF_comp,
                               c16_t *ul_ch_mag,
                               c16_t *ul_ch_magb,
                               c16_t *ul_ch_magc,
                               int16_t *ulsch_llr,
                               uint32_t nb_re,
                               uint8_t mod_order,
                               const char *modulation,
                               struct timespec *ts)
{
    pthread_mutex_lock( &capture_lock );

    c16_t *rxF = rxdataF_comp;
    c16_t *channel_magnitudes[] = {ul_ch_mag, ul_ch_magb, ul_ch_magc};
    const int num_channel_magnitudes = mod_order / 2 - 1;

    fprint_time( f_in, ts );
    fprintf( f_in, "%s\n", modulation );
    fprintf( f_in, "%d\n", nb_re );
    for(int i = 0; i < nb_re; i++ ) {
      fprintf( f_in, "%hd %hd", rxF[i].r, rxF[i].i );
      for(int mag = 0; mag < num_channel_magnitudes; mag++ )
        fprintf( f_in, " %hd %hd", channel_magnitudes[mag][i].r, channel_magnitudes[mag][i].i );
      fputc( '\n', f_in );
    }
    fflush( f_in );

    fprint_time( f_out, ts );
    fprintf( f_out, "%s\n", modulation );
    fprintf( f_out, "%d\n", nb_re );
    for(int i = 0; i < nb_re; i++ ) {
      for(int bit = 0; bit < mod_order; bit++ )
        fprintf( f_out, bit == 0 ? "%hd" : " %hd", ulsch_llr[mod_order*i+bit] );
      fputc( '\n', f_out );
    }
    fflush( f_out );

    pthread_mutex_unlock( &capture_lock );
}

// Plugin Init / Shutdown

// START marker-capture-init
int32_t demapper_init( void )
{
    // initialize capture mutex
    pthread_mutex_init( &capture_lock, NULL );

    // open capture files
    f_in = fopen( filename_in, "w" );
    AssertFatal( f_in != NULL, "Cannot open file %s for writing\n", filename_in );

    f_out = fopen( filename_out, "w");
    AssertFatal( f_out != NULL, "Cannot open file %s for writing\n", filename_out );

    // print clock resolution
    struct timespec ts;
    clock_getres( TIMESTAMP_CLOCK_SOURCE, &ts );
    fprint_time( f_in, &ts );
    fprint_time( f_out, &ts );

    return 0;
}
// END marker-capture-init

// START marker-capture-shutdown
int32_t demapper_shutdown( void )
{
    fclose( f_in );
    fclose( f_out );

    pthread_mutex_destroy( &capture_lock );

    return 0;
}
// END marker-capture-shutdown

// START marker-capture-compute-llr
int demapper_compute_llr(c16_t *rxdataF_comp,
                         c16_t *ul_ch_mag,
                         c16_t *ul_ch_magb,
                         c16_t *ul_ch_magc,
                         int16_t *ulsch_llr,
                         uint32_t nb_re,
                         uint8_t  symbol,
                         uint8_t  mod_order) {
  struct timespec ts;
  clock_gettime( TIMESTAMP_CLOCK_SOURCE, &ts );
  const char *modulation = NULL;

  switch(mod_order){
    case 2:
      nr_qpsk_llr(rxdataF_comp,
                  ulsch_llr,
                  nb_re);
      modulation = "QPSK";
      break;
    case 4:
      nr_16qam_llr(rxdataF_comp,
                   ul_ch_mag,
                   ulsch_llr,
                   nb_re);
      modulation = "QAM16";
      break;

    case 6:
      nr_64qam_llr(rxdataF_comp,
                   ul_ch_mag,
                   ul_ch_magb,
                   ulsch_llr,
                   nb_re);
      modulation = "QAM64";
      break;
    case 8:
      nr_256qam_llr(rxdataF_comp,
                    ul_ch_mag,
                    ul_ch_magb,
                    ul_ch_magc,
                    ulsch_llr,
                    nb_re);
      modulation = "QAM256";
      break;

    default:
      return 0; // not captured, the default OAI demapper computes the LLRs
  }
  capture_modulation(rxdataF_comp,
                     ul_ch_mag,
                     ul_ch_magb,
                     ul_ch_magc,
                     ulsch_llr,
                     nb_re,
                     mod_order,
                     modulation,
                     &ts);
  return 1; // handled
}
// END marker-capture-compute-llr
// END marker-capture-full
