#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void eval_agent_table(
    const int8_t *r_self,
    const int8_t *r_other,
    const int8_t *bystanders, /* n_bys * 16 */
    int n_bys,
    const uint8_t *reg_of_s,  /* 33: 0=AR, 1=NR, 2=CR */
    const uint8_t *base_reg,  /* n_bys */
    int non_worsening,
    uint16_t *best_chg,       /* 65536 * 65 */
    int32_t *best_uid         /* 65536 * 65 */
) {
    /* Precompute 8-issue half-tables: 6561 * n_bys */
    const int N8 = 6561;
    uint8_t *d_lo = (uint8_t *)malloc((size_t)N8 * (size_t)n_bys);
    uint8_t *d_hi = (uint8_t *)malloc((size_t)N8 * (size_t)n_bys);
    uint16_t mask_lo[6561], mask_hi[6561];
    int8_t ds_lo[6561], ds_hi[6561];

    int vals[3] = {-1, 0, 1};
    for (int id = 0; id < N8; ++id) {
        int tmp = id;
        uint16_t m0 = 0, m1 = 0;
        int s0 = 0, s1 = 0;
        int8_t u0[8], u1[8];
        for (int t = 0; t < 8; ++t) {
            int c = vals[tmp % 3];
            tmp /= 3;
            u0[t] = (int8_t)c;
            if (c != r_self[t]) {
                m0 |= (uint16_t)(1u << t);
                int old_d = abs((int)r_self[t] - (int)r_other[t]);
                int new_d = abs(c - (int)r_other[t]);
                s0 += (new_d - old_d);
            }
        }
        tmp = id;
        for (int t = 0; t < 8; ++t) {
            int c = vals[tmp % 3];
            tmp /= 3;
            u1[t] = (int8_t)c;
            if (c != r_self[8 + t]) {
                m1 |= (uint16_t)(1u << (8 + t));
                int old_d = abs((int)r_self[8 + t] - (int)r_other[8 + t]);
                int new_d = abs(c - (int)r_other[8 + t]);
                s1 += (new_d - old_d);
            }
        }
        mask_lo[id] = m0; ds_lo[id] = (int8_t)s0;
        mask_hi[id] = m1; ds_hi[id] = (int8_t)s1;
        uint8_t *row_lo = d_lo + (size_t)id * (size_t)n_bys;
        uint8_t *row_hi = d_hi + (size_t)id * (size_t)n_bys;
        for (int b = 0; b < n_bys; ++b) {
            const int8_t *rb = bystanders + b * 16;
            int acc0 = 0, acc1 = 0;
            for (int t = 0; t < 8; ++t) {
                acc0 += abs((int)u0[t] - (int)rb[t]);
                acc1 += abs((int)u1[t] - (int)rb[8 + t]);
            }
            row_lo[b] = (uint8_t)acc0;
            row_hi[b] = (uint8_t)acc1;
        }
    }

    for (int i = 0; i < 65536 * 65; ++i) {
        best_chg[i] = 65535u;
        best_uid[i] = -1;
    }

    uint8_t s_ar_max = 0, s_cr_min = 33;
    for (int s = 0; s <= 32; ++s) {
        if (reg_of_s[s] == 0) s_ar_max = (uint8_t)s;
        if (reg_of_s[s] == 2 && s_cr_min == 33) s_cr_min = (uint8_t)s;
    }
    uint8_t lo_thr[512], hi_thr[512];
    for (int b = 0; b < n_bys; ++b) {
        uint8_t br = base_reg[b];
        if (non_worsening) {
            lo_thr[b] = 0;
            hi_thr[b] = (br == 0) ? s_ar_max : ((br == 1) ? (uint8_t)(s_cr_min - 1) : 64);
        } else {
            lo_thr[b] = (br == 0) ? 0 : ((br == 1) ? (uint8_t)(s_ar_max + 1) : s_cr_min);
            hi_thr[b] = (br == 0) ? s_ar_max : ((br == 1) ? (uint8_t)(s_cr_min - 1) : 64);
        }
    }

    for (int hi = 0; hi < N8; ++hi) {
        const uint8_t * restrict r_hi = d_hi + (size_t)hi * (size_t)n_bys;
        uint16_t mh = mask_hi[hi];
        int dsh = (int)ds_hi[hi];
        for (int lo = 0; lo < N8; ++lo) {
            const uint8_t * restrict r_lo = d_lo + (size_t)lo * (size_t)n_bys;
            uint16_t chg = 0;
            for (int b = 0; b < n_bys; ++b) {
                uint8_t s_tot = (uint8_t)(r_lo[b] + r_hi[b]);
                chg += (uint16_t)((s_tot < lo_thr[b]) | (s_tot > hi_thr[b]));
            }
            uint16_t m_tot = (uint16_t)(mh | mask_lo[lo]);
            int ds_idx = dsh + (int)ds_lo[lo] + 32;
            int idx = ((int)m_tot) * 65 + ds_idx;
            if ((uint16_t)chg < best_chg[idx]) {
                best_chg[idx] = (uint16_t)chg;
                best_uid[idx] = hi * N8 + lo;
            }
        }
    }
    free(d_lo);
    free(d_hi);
}


void solve_uci_pair_exact(
    const int8_t *r_a,
    const int8_t *r_b,
    const int8_t *bystanders,
    int n_bys,
    const uint8_t *reg_of_s,
    const uint8_t *base_reg_a,
    const uint8_t *base_reg_b,
    int s0,
    int target_s_lo,
    int target_s_hi,
    int non_worsening,
    int32_t *out_min_chg, /* length 17 */
    int32_t *out_uid,     /* length 17 */
    int32_t *out_vid      /* length 17 */
) {
    const size_t SZ = 65536u * 65u;
    uint16_t *best_chg_a = (uint16_t *)malloc(SZ * sizeof(uint16_t));
    int32_t *best_uid_a = (int32_t *)malloc(SZ * sizeof(int32_t));
    uint16_t *best_chg_b = (uint16_t *)malloc(SZ * sizeof(uint16_t));
    int32_t *best_uid_b = (int32_t *)malloc(SZ * sizeof(int32_t));
    uint16_t *sos_chg = (uint16_t *)malloc(SZ * sizeof(uint16_t));
    int32_t *sos_vid = (int32_t *)malloc(SZ * sizeof(int32_t));

    eval_agent_table(r_a, r_b, bystanders, n_bys, reg_of_s, base_reg_a, non_worsening, best_chg_a, best_uid_a);
    eval_agent_table(r_b, r_a, bystanders, n_bys, reg_of_s, base_reg_b, non_worsening, best_chg_b, best_uid_b);

    for (int k = 0; k <= 16; ++k) {
        out_min_chg[k] = 1000000;
        out_uid[k] = -1;
        out_vid[k] = -1;
    }

    for (int kb = 0; kb <= 16; ++kb) {
        for (int mask = 0; mask < 65536; ++mask) {
            int base = mask * 65;
            if (__builtin_popcount((unsigned)mask) == kb) {
                memcpy(sos_chg + base, best_chg_b + base, 65 * sizeof(uint16_t));
                memcpy(sos_vid + base, best_uid_b + base, 65 * sizeof(int32_t));
            } else {
                for (int d = 0; d < 65; ++d) {
                    sos_chg[base + d] = 65535u;
                    sos_vid[base + d] = -1;
                }
            }
        }
        for (int bit = 0; bit < 16; ++bit) {
            int step = (1 << bit) * 65;
            for (int mask = 0; mask < 65536; ++mask) {
                if (mask & (1 << bit)) {
                    int base = mask * 65, sub = base - step;
                    for (int d = 0; d < 65; ++d) {
                        if (sos_chg[sub + d] < sos_chg[base + d]) {
                            sos_chg[base + d] = sos_chg[sub + d];
                            sos_vid[base + d] = sos_vid[sub + d];
                        }
                    }
                }
            }
        }
        for (int mask_a = 0; mask_a < 65536; ++mask_a) {
            int ka = __builtin_popcount((unsigned)mask_a);
            if (ka + kb > 16) continue;
            int tot_k = ka + kb, base_a = mask_a * 65, comp = (65535 ^ mask_a) * 65;
            for (int dsa = 0; dsa < 65; ++dsa) {
                uint16_t ca = best_chg_a[base_a + dsa];
                if (ca == 65535u) continue;
                int lo = target_s_lo - s0 - (dsa - 32) + 32;
                int hi = target_s_hi - s0 - (dsa - 32) + 32;
                if (lo < 0) lo = 0;
                if (hi > 64) hi = 64;
                for (int dsb = lo; dsb <= hi; ++dsb) {
                    uint16_t cb = sos_chg[comp + dsb];
                    if (cb != 65535u && (int)ca + (int)cb < out_min_chg[tot_k]) {
                        out_min_chg[tot_k] = (int)ca + (int)cb;
                        out_uid[tot_k] = best_uid_a[base_a + dsa];
                        out_vid[tot_k] = sos_vid[comp + dsb];
                    }
                }
            }
        }
    }
    free(best_chg_a); free(best_uid_a); free(best_chg_b); free(best_uid_b);
    free(sos_chg); free(sos_vid);
}
