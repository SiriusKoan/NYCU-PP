#include "PPintrin.h"
#include <string>

// implementation of absSerial(), but it is vectorized using PP intrinsics
void absVector(float *values, float *output, int N)
{
    __pp_vec_float x;
    __pp_vec_float result;
    __pp_vec_float zero = _pp_vset_float(0.f);
    __pp_mask maskAll, maskIsNegative, maskIsNotNegative;

    //  Note: Take a careful look at this loop indexing.  This example
    //  code is not guaranteed to work when (N % VECTOR_WIDTH) != 0.
    //  Why is that the case?
    for (int i = 0; i < N; i += VECTOR_WIDTH)
    {

        // All ones
        maskAll = _pp_init_ones();

        // All zeros
        maskIsNegative = _pp_init_ones(0);

        // Load vector of values from contiguous memory addresses
        _pp_vload_float(x, values + i, maskAll); // x = values[i];

        // Set mask according to predicate
        _pp_vlt_float(maskIsNegative, x, zero, maskAll); // if (x < 0) {

        // Execute instruction using mask ("if" clause)
        _pp_vsub_float(result, zero, x, maskIsNegative); //   output[i] = -x;

        // Inverse maskIsNegative to generate "else" mask
        maskIsNotNegative = _pp_mask_not(maskIsNegative); // } else {

        // Execute instruction ("else" clause)
        _pp_vload_float(result, values + i, maskIsNotNegative); //   output[i] = x; }

    // Write results back to memory
    _pp_vstore_float(output + i, result, maskAll);
    }
}

void clampedExpVector(float *values, int *exponents, float *output, int N)
{
    //
    // PP STUDENTS TODO: Implement your vectorized version of
    // clampedExpSerial() here.
    //
    // Your solution should work for any value of
    // N and VECTOR_WIDTH, not just when VECTOR_WIDTH divides N
    //
    __pp_vec_float x;
    __pp_vec_float result;
    __pp_vec_float float_max = _pp_vset_float(9.999999f);
    __pp_vec_int y;
    __pp_vec_int int_zero = _pp_vset_int(0);
    __pp_vec_int int_1 = _pp_vset_int(1);
    __pp_vec_int count;
    __pp_mask mask_all, mask_y_eq_zero, mask_y_neq_zero, mask_exp, mask_exp_eq_0, mask_too_large;
    for (int i = 0; true; i += VECTOR_WIDTH)
    {
        // handle (N % WIDTH) != 0 case
        if (i + VECTOR_WIDTH >= N) {
            mask_all = _pp_init_ones(N - i);
        }
        else {
            // All 1 mask
            mask_all = _pp_init_ones();
        }
        // load values to x
        _pp_vload_float(x, values + i, mask_all);
        // load values to y
        _pp_vload_int(y, exponents + i, mask_all);

        // if (y == 0)
        _pp_veq_int(mask_y_eq_zero, y, int_zero, mask_all);
        // output[i] = 1.f
        _pp_vset_float(result, 1.f, mask_y_eq_zero);
        _pp_vstore_float(output + i, result, mask_all);

        // else
        mask_y_neq_zero = _pp_mask_not(mask_y_eq_zero);
        // result = x
        _pp_vmove_float(result, x, mask_all);
        // handle exp == 0 by setting it to 1 directly
        _pp_veq_int(mask_exp_eq_0, y, int_zero, mask_all);
        _pp_vset_float(result, 1.f, mask_exp_eq_0);
        // count = y - 1
        _pp_vsub_int(count, y, int_1, mask_all);
        _pp_vgt_int(mask_exp, count, int_zero, mask_all);
        while (_pp_cntbits(mask_exp) != 0) {
            _pp_vmult_float(result, result, x, mask_exp);
            _pp_vsub_int(count, count, int_1, mask_all);
            _pp_vgt_int(mask_exp, count, int_zero, mask_all);
            /*
            for (int i = 0; i < VECTOR_WIDTH; i++) {
                char buf[64];
                snprintf(buf, sizeof(buf), "%d", count.value[i]);
                addUserLog(buf);
            }
            */
        }
        _pp_vgt_float(mask_too_large, result, float_max, mask_all);
        _pp_vset_float(result, 9.999999f, mask_too_large);
        _pp_vstore_float(output + i, result, mask_all);
        /*
        */
        if (i >= N) break;
    }
}

// returns the sum of all elements in values
// You can assume N is a multiple of VECTOR_WIDTH
// You can assume VECTOR_WIDTH is a power of 2
float arraySumVector(float *values, int N)
{

    //
    // PP STUDENTS TODO: Implement your vectorized version of arraySumSerial here
    //

    __pp_vec_float cur = _pp_vset_float(0.f);
    __pp_mask mask_all;
    float sum = 0;
    //__pp_vec_float sum_vec = _pp_vset_float(0.f);
    for (int i = 0; i < N; i += VECTOR_WIDTH)
    {
        // All 1 mask
        mask_all = _pp_init_ones();
        _pp_vload_float(cur, values + i, mask_all);
        for (int j = 1; j < VECTOR_WIDTH; j *= 2) {
            __pp_vec_float tmp = _pp_vset_float(0.f);
            _pp_interleave_float(tmp, cur);
            _pp_hadd_float(cur, tmp);
        }
        sum += cur.value[0];
    }

    return sum;
}
