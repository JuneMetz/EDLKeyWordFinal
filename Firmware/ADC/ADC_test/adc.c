/*
 * adc.c - 12-bit differential audio capture on the nRF52805 SAADC
 *
 *
 *
 * Use two buffers, while the SAADC fills one, 
 * code reads the other. Each buffer lasts 20 ms, so processing
 * of one buffer must finish in under 20 ms.
 */

#include <stdbool.h>
#include "nrf.h"      // download appropriate libray nrf.x from github 
#include "adc.h"
#include <stddef.h>


#define TIMER_TICKS_PER_SAMPLE  (16000000UL / ADC_SAMPLE_RATE_HZ)

#define PPI_CH_SAMPLE   0   /* TIMER2 COMPARE[0] -> SAADC SAMPLE */
#define PPI_CH_RESTART  1   /* SAADC END         -> SAADC START  */


//Two buffers in RAM, DMA can only write to RAM 
static int16_t adc_buffers[2][ADC_BUF_LEN];

//Which buffer currently being written 
static volatile uint8_t filling_index;

//next buffer 
static volatile uint8_t next_index;

static int16_t * volatile ready_buffer;

static volatile uint32_t overrun_count;


void adc_config(void)
{
    //Use the crystal 
    NRF_CLOCK->EVENTS_HFCLKSTARTED = 0;
    NRF_CLOCK->TASKS_HFCLKSTART = 1;
    while (NRF_CLOCK->EVENTS_HFCLKSTARTED == 0) {
    }

    NRF_SAADC->ENABLE = SAADC_ENABLE_ENABLE_Disabled;

    //Disconnect channels first, per datasheet, for continuous
    for (int ch = 0; ch < 8; ch++) {
        NRF_SAADC->CH[ch].PSELP = SAADC_CH_PSELP_PSELP_NC;
        NRF_SAADC->CH[ch].PSELN = SAADC_CH_PSELN_PSELN_NC;
    }

    //Define differential input pin 
    NRF_SAADC->CH[0].PSELP = SAADC_CH_PSELP_PSELP_AnalogInput2;
    NRF_SAADC->CH[0].PSELN = SAADC_CH_PSELN_PSELN_AnalogInput3;

    /* -----------------------------------------------------------------
     * Channel 0 settings 
     *
     *  RESP / RESN = Bypass
     *      No internal pull-up/pull-down resistors on the inputs.
     *
     *  GAIN = 1/4 and REFSEL = VDD/4
     *      Input range = +/- (reference / gain) = +/- (VDD/4)/(1/4)
     *                  = +/- VDD  (PS 6.14.7)
     *      Raise GAIN (e.g. 1/2 -> +/- VDD/2) if your mic signal is
     *      small and you want more resolution. Each pin must always
     *      stay between 0 V and VDD.
     *
     *  TACQ = 10 us
     *      Time the ADC spends charging its sample capacitor. 10 us
     *      works for a source resistance up to 100 kOhm. 10 us + ~2 us
     *      conversion = 12 us, well under the 62.5 us between samples.
     *
     *  MODE = Diff
     *      Measures V(P0.04) - V(P0.05). Noise that appears on both
     *      wires equally cancels out.
     *
     *  BURST = Disabled
     *      One conversion per SAMPLE trigger (no averaging).
     * ----------------------------------------------------------------- */
    NRF_SAADC->CH[0].CONFIG =
          (SAADC_CH_CONFIG_RESP_Bypass    << SAADC_CH_CONFIG_RESP_Pos)
        | (SAADC_CH_CONFIG_RESN_Bypass    << SAADC_CH_CONFIG_RESN_Pos)
        | (SAADC_CH_CONFIG_GAIN_Gain1_4   << SAADC_CH_CONFIG_GAIN_Pos)
        | (SAADC_CH_CONFIG_REFSEL_VDD1_4  << SAADC_CH_CONFIG_REFSEL_Pos)
        | (SAADC_CH_CONFIG_TACQ_10us      << SAADC_CH_CONFIG_TACQ_Pos)
        | (SAADC_CH_CONFIG_MODE_Diff      << SAADC_CH_CONFIG_MODE_Pos)
        | (SAADC_CH_CONFIG_BURST_Disabled << SAADC_CH_CONFIG_BURST_Pos);

    //Resolution and oversampling 
    NRF_SAADC->RESOLUTION = SAADC_RESOLUTION_VAL_12bit;
    NRF_SAADC->OVERSAMPLE = SAADC_OVERSAMPLE_OVERSAMPLE_Bypass;

    //Sampling Rate 
    NRF_SAADC->SAMPLERATE =
        (SAADC_SAMPLERATE_MODE_Task << SAADC_SAMPLERATE_MODE_Pos);

    //Calibration
    NRF_SAADC->ENABLE = SAADC_ENABLE_ENABLE_Enabled;

    NRF_SAADC->EVENTS_CALIBRATEDONE = 0;
    NRF_SAADC->TASKS_CALIBRATEOFFSET = 1;
    while (NRF_SAADC->EVENTS_CALIBRATEDONE == 0) {
    }
    NRF_SAADC->EVENTS_CALIBRATEDONE = 0;

    NRF_SAADC->EVENTS_STOPPED = 0;
    NRF_SAADC->TASKS_STOP = 1;
    while (NRF_SAADC->EVENTS_STOPPED == 0) {
        /* wait */
    }
    NRF_SAADC->EVENTS_STOPPED = 0;

    //DMA setup
    NRF_SAADC->RESULT.PTR    = (uint32_t)adc_buffers[0];
    NRF_SAADC->RESULT.MAXCNT = ADC_BUF_LEN;
    next_index    = 0;
    filling_index = 0;
    ready_buffer  = NULL;
    overrun_count = 0;

    // Set up two interrupt 
    //    STARTED - the SAADC has latched RESULT.PTR, can load 
    //              the address of next buffer 
    //    END     - the current buffer is full
    NRF_SAADC->EVENTS_STARTED = 0;
    NRF_SAADC->EVENTS_END     = 0;
    NRF_SAADC->INTENCLR = 0xFFFFFFFF;                    /* all off */
    NRF_SAADC->INTENSET = SAADC_INTENSET_STARTED_Msk     /* then on */
                        | SAADC_INTENSET_END_Msk;

    NVIC_SetPriority(SAADC_IRQn, 1);     
    NVIC_ClearPendingIRQ(SAADC_IRQn);
    NVIC_EnableIRQ(SAADC_IRQn);

    //Set up timer 
    NRF_TIMER2->TASKS_STOP  = 1;
    NRF_TIMER2->TASKS_CLEAR = 1;
    NRF_TIMER2->MODE      = TIMER_MODE_MODE_Timer;
    NRF_TIMER2->BITMODE   = TIMER_BITMODE_BITMODE_16Bit;
    NRF_TIMER2->PRESCALER = 0;
    NRF_TIMER2->CC[0]     = TIMER_TICKS_PER_SAMPLE;
    NRF_TIMER2->SHORTS    = TIMER_SHORTS_COMPARE0_CLEAR_Msk;

    //Connect timer ticks to sampling 

    /* ch0: every TIMER2 tick -> take one ADC sample */
    NRF_PPI->CH[PPI_CH_SAMPLE].EEP = (uint32_t)&NRF_TIMER2->EVENTS_COMPARE[0];
    NRF_PPI->CH[PPI_CH_SAMPLE].TEP = (uint32_t)&NRF_SAADC->TASKS_SAMPLE;

    /* ch1: buffer full -> immediately start filling the next buffer.
     * The SAADC has no built-in shortcut for this, so PPI does it. */
    NRF_PPI->CH[PPI_CH_RESTART].EEP = (uint32_t)&NRF_SAADC->EVENTS_END;
    NRF_PPI->CH[PPI_CH_RESTART].TEP = (uint32_t)&NRF_SAADC->TASKS_START;
}



void adc_start(void)
{
    //Turn on both PPI connections. 
    NRF_PPI->CHENSET = (1UL << PPI_CH_SAMPLE) | (1UL << PPI_CH_RESTART);

    //Start SAADC
    NRF_SAADC->TASKS_START = 1;

    //Start Timer 
    NRF_TIMER2->TASKS_START = 1;
}



void adc_stop(void)
{
    NRF_TIMER2->TASKS_STOP = 1;                      
    NRF_PPI->CHENCLR = (1UL << PPI_CH_SAMPLE)        
                     | (1UL << PPI_CH_RESTART);

    NRF_SAADC->EVENTS_STOPPED = 0;
    NRF_SAADC->TASKS_STOP = 1;
    while (NRF_SAADC->EVENTS_STOPPED == 0) {
        /* wait */
    }
    NRF_SAADC->EVENTS_STOPPED = 0;
}


/* =====================================================================
 * SAADC_IRQHandler()
 * The interrupt that runs when the DMA buffer is full (END) or a new
 * buffer has started (STARTED).
 * maybe switch from bare metal? 
 * ===================================================================== */
void SAADC_IRQHandler(void)
{

    if (NRF_SAADC->EVENTS_END) {
        NRF_SAADC->EVENTS_END = 0;
        (void)NRF_SAADC->EVENTS_END;   
        //check if audio overrun 
        if (ready_buffer != NULL) {
            overrun_count++;
        }

        ready_buffer = adc_buffers[filling_index];

    }

    if (NRF_SAADC->EVENTS_STARTED) {
        NRF_SAADC->EVENTS_STARTED = 0;
        (void)NRF_SAADC->EVENTS_STARTED;

        filling_index = next_index;        
        next_index ^= 1;                    
        NRF_SAADC->RESULT.PTR = (uint32_t)adc_buffers[next_index];
    }
}



/* Returns the full buffer, or NULL if nothing new yet.
 * Samples are signed 12-bit values (-2048 .. +2047) stored in int16_t:
 *     -2048 = P0.04 is VDD below P0.05
 *         0 = both pins at the same voltage
 *     +2047 = P0.04 is VDD above P0.05                                */
int16_t *adc_get_full_buffer(void)
{
    return ready_buffer;
}

/* Call when done reading the buffer, so the next one can be
 * handed over. ~20 ms (one buffer time) to do so. */
void adc_release_buffer(void)
{
    ready_buffer = NULL;
}

uint32_t adc_get_overrun_count(void)
{
    return overrun_count;
}