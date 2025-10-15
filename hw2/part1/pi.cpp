#include<cstdio>
#include<tuple>
#include<unistd.h>
#include<pthread.h>
#include<cstdlib>
#include<climits>
#include<immintrin.h>
#include<chrono>

#define ll long long

using namespace std;

ll INTERVAL = 0;
ll n_in_circle = 0;
int n_of_threads = 0;
//ll n_in_square = 0;

ll x = 347889897, y, z;
//__m128i x, y, z;
int cur_ran = 0;
__m128i t1 = _mm_set_epi32(147833, 2346885, 4253745, 4777783);
__m128i t2 = _mm_set_epi32(1, 2, 3, 4);
__m128i t3 = _mm_set_epi32(500, 600, 700, 800);
__m128i r = _mm_set_epi32(1223, 2564, 3868, 4545);


__m128i fastrand_sse() {
    // calculate 4 random numbers at a time
    //__m128i s = _bswap(_mm_mul_epu32(t, _mm_set1_pd(1597334677)));
    /*
    __m128i mul = _mm_set1_epi32(1597334677);
    __m128i s = _mm_shuffle_epi32(t1, _MM_SHUFFLE(1, 2, 3, 4));
    s = _mm_mul_epu32(s, mul);
    cur_ran++;
    if (cur_ran == 0) {
        t1 = _mm_xor_si128(t1, _mm_slli_epi32(t1, 13));
        t1 = _mm_xor_si128(t1, _mm_srli_epi32(t1, 17));
        t1 = _mm_xor_si128(t1, _mm_slli_epi32(t1, 5));
        return _mm_add_epi32(t1, s);
    } else if (cur_ran == 1) {
        r = _mm_srli_epi32(r, 1);
        __m128i r_and_1 = _mm_and_si128(r, _mm_set1_epi32(1));
        __m128i mask = _mm_set1_epi32(0x80200003);
        __m128i neg_r_and_1 = _mm_and_si128(_mm_sub_epi32(_mm_setzero_si128(), r_and_1), mask);
        r = _mm_xor_si128(r, neg_r_and_1);
        return r;
        //t2 = _mm_xor_si128(t2, _mm_slli_epi32(t2, 13));
        //t2 = _mm_xor_si128(t2, _mm_srli_epi32(t2, 17));
        //t2 = _mm_xor_si128(t2, _mm_slli_epi32(t2, 5));
        //return _mm_add_epi32(t2, s);
    } else if (cur_ran == 2) {
        t2 = _mm_xor_si128(t2, _mm_slli_epi32(t2, 13));
        t2 = _mm_xor_si128(t2, _mm_srli_epi32(t2, 17));
        t2 = _mm_xor_si128(t2, _mm_slli_epi32(t2, 5));
        return _mm_add_epi32(t2, s);
    } else {
        t3 = _mm_xor_si128(t3, _mm_slli_epi32(t3, 13));
        t3 = _mm_xor_si128(t3, _mm_srli_epi32(t3, 17));
        t3 = _mm_xor_si128(t3, _mm_slli_epi32(t3, 5));
        cur_ran = 0;
        return _mm_add_epi32(t3, s);
    }
    */
    r = _mm_xor_si128(r, _mm_slli_epi32(r, 13));
    r = _mm_xor_si128(r, _mm_srli_epi32(r, 17));
    r = _mm_xor_si128(r, _mm_slli_epi32(r, 5));
    return r;
    // t + s
    //return _mm_add_epi32(t, s);
    /*
    // calculate two random numbers at a time
    __m128i t1 = _mm_xor_si128(x_simd, _mm_slli_epi64(x_simd, 16));
    __m128i t2 = _mm_xor_si128(t1, _mm_srli_epi64(t1, 5));
    __m128i t3 = _mm_xor_si128(t2, _mm_slli_epi64(t2, 1));
    x_simd = y_simd;
    y_simd = z_simd;
    z_simd = _mm_xor_si128(t3, _mm_xor_si128(x_simd, y_simd));
    return z_simd;
    */
}

int32_t fastrand() {
    ll t;
    x ^= x << 16;
    x ^= x >> 5;
    x ^= x << 1;
    t = x;
    x = y;
    y = z;
    z = t ^ x ^ y;
    //printf("%lu %lu\n",z , ULONG_MAX);
    return z & 0x7fffffff;
    /*
    if (cur_ran <= 3) return ((unsigned long*)&z_simd)[cur_ran++];
    else {
        fastrand_sse();
        return ((unsigned long*)&z_simd)[cur_ran++];
    }
    */
}

__m128i x_simd, y_simd;
void* run(void* arg) {
    ll n_in_circle_run = 0;
    //ll n_in_square_run = 0;
    //double x, y;
    for (ll toss = 0; toss < INTERVAL; toss++) {
        /*
        x = fastrand() / (double)ULONG_MAX * 2 - 1;
        y = fastrand() / (double)ULONG_MAX * 2 - 1;
        if (x * x + y * y <= 1) {
            n_in_circle_run++;
        }
        */
        x_simd = _mm_set_epi32(fastrand(), fastrand(), fastrand(), fastrand());
        y_simd = _mm_set_epi32(fastrand(), fastrand(), fastrand(), fastrand());
        // convert uint32 to float
        __m128 x_simd_d = _mm_cvtepi32_ps(x_simd);
        __m128 y_simd_d = _mm_cvtepi32_ps(y_simd);
        // divide by int32_t max
        x_simd_d = _mm_div_ps(x_simd_d, _mm_set1_ps(2147483648 / 2));
        y_simd_d = _mm_div_ps(y_simd_d, _mm_set1_ps(2147483648 / 2));
        //y_simd_d = _mm_div_pd(y_simd_d, _mm_set1_pd(2147483648));
        // subtract 1
        x_simd_d = _mm_sub_ps(x_simd_d, _mm_set1_ps(1.0));
        y_simd_d = _mm_sub_ps(y_simd_d, _mm_set1_ps(1.0));
        // square and add
        __m128 sum = _mm_add_ps(_mm_mul_ps(x_simd_d, x_simd_d), _mm_mul_ps(y_simd_d, y_simd_d));
        for (int i = 0; i < 4; i++) {
            //printf("%f ", ((float*)&sum)[i]);
        }
        // compare
        __m128 cmp = _mm_cmple_ps(sum, _mm_set1_ps(1.0));
        // add to n_in_circle_run
        //printf("%d\n", _mm_popcnt_u32(_mm_movemask_ps(cmp)));
        n_in_circle_run += _mm_popcnt_u32(_mm_movemask_ps(cmp));
    }
    //printf("%lld\n", n_in_circle_run);
    int32_t* res = (int32_t*)malloc(sizeof(int32_t));
    *res = n_in_circle_run;
    pthread_exit(res);
}

int main(int argc, char** argv) {
    if (argc != 3) {
        printf("Usage: ./pi.out <n_of_threads> <n_of_tosses>\n");
        return 1;
    }
    //srand(time(NULL));
    n_of_threads = atoi(argv[1]);
    ll n_of_tosses = atoll(argv[2]);
    pthread_t threads[n_of_threads];
    INTERVAL = n_of_tosses / 4 / n_of_threads;
    for (int i = 0; i < n_of_threads; i++) {
        pthread_create(&threads[i], NULL, run, NULL);
    }
    for (int i = 0; i < n_of_threads; i++) {
        void* res;
        pthread_join(threads[i], &res);
        n_in_circle += *(unsigned long*)res;
        free(res);
    }
    double pi = 4 * double(n_in_circle) / n_of_tosses;
    printf("%lf\n", pi);
    return 0;
}

