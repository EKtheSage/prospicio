/* A stand-in for Excel that loads the XLL and drives it through the C API,
 * for a smoke test without Excel (docs/design/xll.md). It exports
 * MdCallBack12 as Excel does, answers xlGetName, xlfRegister and xlFree,
 * then calls worksheet functions with XLOPER12 arguments and prints what
 * comes back.
 *
 *   x86_64-w64-mingw32-gcc -O2 -o fake_excel.exe fake_excel.c
 *   wine fake_excel.exe prospicio.xll
 *
 * Exits non-zero when a registration or a check fails. */
#include <windows.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <wchar.h>

#define xltypeNum 0x0001
#define xltypeStr 0x0002
#define xltypeErr 0x0010
#define xltypeMulti 0x0040
#define xltypeMissing 0x0080
#define xltypeNil 0x0100
#define xltypeInt 0x0800
#define xlbitDLLFree 0x4000
#define xlFree 0x4000
#define xlGetName (9 | 0x4000)
#define xlfRegister 149
#define xltypeBool 0x0004
#define xltypeBigData (xltypeStr | xltypeInt)
#define xlAsyncReturn (16 | 0x4000)

typedef struct xloper12 {
    union {
        double num;
        wchar_t *str;
        int xbool;
        int err;
        int w;
        struct {
            struct xloper12 *lparray;
            int rows;
            int columns;
        } array;
        unsigned char size[24];
    } val;
    unsigned int xltype;
} XLOPER12;

typedef XLOPER12 *(*Fn0)(void);
typedef XLOPER12 *(*Fn19)(XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *,
                          XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *,
                          XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *,
                          XLOPER12 *);
typedef XLOPER12 *(*Fn15)(XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *,
                          XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *,
                          XLOPER12 *, XLOPER12 *, XLOPER12 *);
typedef XLOPER12 *(*Fn14)(XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *,
                           XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *,
                           XLOPER12 *, XLOPER12 *);
typedef XLOPER12 *(*Fn13)(XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *,
                          XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *,
                          XLOPER12 *);
typedef XLOPER12 *(*Fn11)(XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *,
                           XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *);
typedef XLOPER12 *(*Fn10)(XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *,
                          XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *);
typedef XLOPER12 *(*Fn9)(XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *,
                         XLOPER12 *, XLOPER12 *, XLOPER12 *);
typedef XLOPER12 *(*Fn8)(XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *,
                         XLOPER12 *, XLOPER12 *);
typedef XLOPER12 *(*Fn7)(XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *,
                         XLOPER12 *);
typedef XLOPER12 *(*Fn3)(XLOPER12 *, XLOPER12 *, XLOPER12 *);
typedef XLOPER12 *(*Fn4)(XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *);
typedef XLOPER12 *(*Fn5)(XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *);
typedef XLOPER12 *(*Fn6)(XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *);
typedef void (*Free12)(XLOPER12 *);
/* Asynchronous exports (xll.md, decision 48): AFnN takes N worksheet
 * arguments, then Excel's handle, and returns nothing. */
typedef void (*AFn7)(XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *);
typedef void (*AFn8)(XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *);
typedef void (*AFn9)(XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *);
typedef void (*AFn10)(XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *);
typedef void (*AFn12)(XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *);
typedef void (*AFn17)(XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *);
typedef void (*AFn14)(XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *, XLOPER12 *);

static int registered = 0, async_registered = 0, failures = 0;

/* The asynchronous calls outstanding, one a slot: each handle's token, and
 * the copy of the result xlAsyncReturn delivered (from the add-in's own
 * thread). A slot marked dropped is a call Excel gave up on (an interrupted
 * recalculation): its result is refused, as Excel refuses it (#955). */
#define SLOTS 8
#define xlretInvAsynchronousContext 256
static volatile LONG async_token[SLOTS];
static XLOPER12 *volatile async_result[SLOTS];
static volatile LONG async_dropped[SLOTS];
static volatile LONG async_refused = 0;
static volatile LONG async_bad = 0;

/* A deep copy of a value Excel would copy out of xlAsyncReturn: the add-in
 * frees its own as soon as the call returns. */
static XLOPER12 copy_value(const XLOPER12 *x) {
    XLOPER12 c = *x;
    c.xltype = x->xltype & 0x0FFF;
    if (c.xltype == xltypeStr) {
        size_t n = (size_t)x->val.str[0] + 1;
        c.val.str = malloc(n * sizeof(wchar_t));
        memcpy(c.val.str, x->val.str, n * sizeof(wchar_t));
    } else if (c.xltype == xltypeMulti) {
        size_t n = (size_t)x->val.array.rows * (size_t)x->val.array.columns;
        c.val.array.lparray = malloc(n * sizeof(XLOPER12));
        for (size_t i = 0; i < n; i++) c.val.array.lparray[i] = copy_value(&x->val.array.lparray[i]);
    }
    return c;
}

static void free_value(XLOPER12 *x) {
    if (x->xltype == xltypeStr) free(x->val.str);
    if (x->xltype == xltypeMulti) {
        size_t n = (size_t)x->val.array.rows * (size_t)x->val.array.columns;
        for (size_t i = 0; i < n; i++) free_value(&x->val.array.lparray[i]);
        free(x->val.array.lparray);
    }
}

static void free_copy(XLOPER12 *x) {
    free_value(x);
    free(x);
}
static wchar_t dll_name[] = L"\x0F" L"C:\\prospicio.xll";

static void narrow(const wchar_t *s, char *out, size_t cap) {
    size_t n = (size_t)s[0];
    if (n >= cap) n = cap - 1;
    for (size_t i = 0; i < n; i++) out[i] = (char)s[i + 1];
    out[n] = 0;
}

__declspec(dllexport) int __stdcall MdCallBack12(int xlfn, int count, XLOPER12 **args, XLOPER12 *res) {
    if (xlfn == xlGetName) {
        res->xltype = xltypeStr;
        res->val.str = dll_name;
        return 0;
    }
    if (xlfn == xlFree) return 0;
    if (xlfn == xlAsyncReturn) {
        /* The handle back, as Excel gave it, and a result the add-in still
         * owns (not marked xlbitDLLFree). */
        int slot = -1;
        if (count == 2 && args[0]->xltype == xltypeBigData && !(args[1]->xltype & xlbitDLLFree)) {
            LONG token = (LONG)(intptr_t)args[0]->val.array.lparray;
            for (int i = 0; i < SLOTS; i++)
                if (token != 0 && async_token[i] == token) slot = i;
        }
        if (slot < 0) {
            InterlockedIncrement(&async_bad);
            return 0;
        }
        if (async_dropped[slot]) {
            InterlockedIncrement(&async_refused);
            return xlretInvAsynchronousContext;
        }
        XLOPER12 *c = malloc(sizeof(XLOPER12));
        *c = copy_value(args[1]);
        InterlockedExchangePointer((PVOID volatile *)&async_result[slot], c);
        res->xltype = xltypeBool;
        res->val.xbool = 1;
        return 0;
    }
    if (xlfn == xlfRegister) {
        char proc[256], types[256], name[256], argnames[256];
        narrow(args[1]->val.str, proc, sizeof proc);
        narrow(args[2]->val.str, types, sizeof types);
        narrow(args[3]->val.str, name, sizeof name);
        narrow(args[4]->val.str, argnames, sizeof argnames);
        int nargs = (int)strlen(types) - 2; /* result type and '$' */
        int ok = args[0]->xltype == xltypeStr && args[5]->xltype == xltypeInt &&
                 count == 10 + nargs;
        printf("register %-16s %-8s %-28s (%d args) %s\n", name, types, argnames, count,
               ok ? "ok" : "BAD");
        if (!ok) failures++;
        registered++;
        if (types[0] == '>' && types[strlen(types) - 1] == 'X') async_registered++;
        res->xltype = xltypeNum;
        res->val.num = registered;
        return 0;
    }
    return 1;
}

/* A fresh handle for an asynchronous call in `slot`; `dropped` for a call
 * Excel gives up on before its result comes. */
static XLOPER12 *handle_in(int slot, int dropped) {
    static XLOPER12 h[SLOTS];
    static LONG next = 0;
    InterlockedExchangePointer((PVOID volatile *)&async_result[slot], NULL);
    async_dropped[slot] = dropped;
    async_token[slot] = InterlockedIncrement(&next);
    h[slot].xltype = xltypeBigData;
    h[slot].val.array.lparray = (XLOPER12 *)(intptr_t)async_token[slot];
    h[slot].val.array.rows = 0;
    return &h[slot];
}

/* Waits for the xlAsyncReturn of the call in `slot`, as Excel does while
 * the cell shows #GETTING_DATA; NULL after two minutes. */
static XLOPER12 *await_slot(int slot) {
    for (int i = 0; i < 120000 && !async_result[slot]; i++) Sleep(1);
    XLOPER12 *r = async_result[slot];
    async_token[slot] = 0;
    return r;
}

/* One call outstanding at a time: slot 0. */
static XLOPER12 *new_handle(void) { return handle_in(0, 0); }
static XLOPER12 *await_async(void) { return await_slot(0); }

static void print_value(const XLOPER12 *x) {
    char buf[512];
    switch (x->xltype & 0x0FFF) {
    case xltypeNum: printf("%14.4f", x->val.num); break;
    case xltypeStr: narrow(x->val.str, buf, sizeof buf); printf("%14s", buf); break;
    case xltypeErr: printf("%14s", "#ERR"); break;
    default: printf("%14s", "?");
    }
}

static void print_table(const char *label, const XLOPER12 *x) {
    printf("%s:\n", label);
    if ((x->xltype & 0x0FFF) == xltypeMulti) {
        for (int r = 0; r < x->val.array.rows; r++) {
            for (int c = 0; c < x->val.array.columns; c++)
                print_value(&x->val.array.lparray[r * x->val.array.columns + c]);
            printf("\n");
        }
    } else {
        print_value(x);
        printf("\n");
    }
}

static void print_result(const char *label, XLOPER12 *x) {
    print_table(label, x);
    if (!(x->xltype & xlbitDLLFree)) {
        printf("  result not marked xlbitDLLFree\n");
        failures++;
    }
}

static void check(const char *what, int ok) {
    printf("check %-50s %s\n", what, ok ? "ok" : "FAILED");
    if (!ok) failures++;
}

static const double RAA[10][10] = {
    {5012, 8269, 10907, 11805, 13539, 16181, 18009, 18608, 18662, 18834},
    {106, 4285, 5396, 10666, 13782, 15599, 15496, 16169, 16704},
    {3410, 8992, 13873, 16141, 18735, 22214, 22863, 23466},
    {5655, 11555, 15766, 21266, 23425, 26083, 27067},
    {1092, 9565, 15836, 22169, 25955, 26180},
    {1513, 6445, 11702, 12935, 15852},
    {557, 4020, 10946, 12314},
    {1351, 6947, 13112},
    {3133, 5395},
    {2063},
};

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "prospicio.xll";
    HMODULE xll = LoadLibraryA(path);
    if (!xll) {
        printf("cannot load %s (error %lu)\n", path, GetLastError());
        return 2;
    }
    int (*open)(void) = (int (*)(void))GetProcAddress(xll, "xlAutoOpen");
    Free12 free12 = (Free12)GetProcAddress(xll, "xlAutoFree12");
    check("xlAutoOpen returns 1", open && open() == 1);
    check("one hundred and sixty-eight functions registered", registered == 168);
    check("sixteen of them asynchronous (xll.md, decision 48)", async_registered == 16);
    check("no old name is exported (xll.md, decision 47)", GetProcAddress(xll, "pro_mack") == NULL);

    /* RAA as a Q argument: a 10 x 10 multi with Nil below the diagonal. */
    XLOPER12 cells[100], tri, missing, simple, tail;
    for (int r = 0; r < 10; r++)
        for (int c = 0; c < 10; c++) {
            XLOPER12 *x = &cells[r * 10 + c];
            if (c < 10 - r) {
                x->xltype = xltypeNum;
                x->val.num = RAA[r][c];
            } else {
                x->xltype = xltypeNil;
            }
        }
    tri.xltype = xltypeMulti;
    tri.val.array.lparray = cells;
    tri.val.array.rows = 10;
    tri.val.array.columns = 10;
    missing.xltype = xltypeMissing;
    static wchar_t simple_s[] = L"\x06" L"simple";
    simple.xltype = xltypeStr;
    simple.val.str = simple_s;
    tail.xltype = xltypeNum;
    tail.val.num = 1.05;

    XLOPER12 *v = ((Fn0)GetProcAddress(xll, "pro_version"))();
    print_result("PRO.VERSION()", v);
    free12(v);

    XLOPER12 *ldf = ((Fn7)GetProcAddress(xll, "pro_res_cl_ldf"))(&tri, &missing, &tail, &missing, &missing, &missing,
                                                             &missing);
    print_result("PRO.RES.CL.LDF(RAA,,1.05)", ldf);
    check("LDF is 1 x 10", (ldf->xltype & 0xFFF) == xltypeMulti && ldf->val.array.rows == 1 &&
                               ldf->val.array.columns == 10);
    check("last LDF is the tail", ldf->val.array.lparray[9].val.num == 1.05);
    free12(ldf);

    /* Selected factors at their pattern_ages, the last argument (decision 40). */
    XLOPER12 sel_cells[2], age_cells[3], sel, ages;
    sel_cells[0].xltype = sel_cells[1].xltype = xltypeNum;
    sel_cells[0].val.num = 3.0;
    sel_cells[1].val.num = 2.0;
    for (int i = 0; i < 3; i++) {
        age_cells[i].xltype = xltypeNum;
        age_cells[i].val.num = 12.0 * (i + 1);
    }
    sel.xltype = ages.xltype = xltypeMulti;
    sel.val.array.lparray = sel_cells;
    sel.val.array.rows = ages.val.array.rows = 1;
    sel.val.array.columns = 2;
    ages.val.array.lparray = age_cells;
    ages.val.array.columns = 2;
    Fn7 cl_ldf = (Fn7)GetProcAddress(xll, "pro_res_cl_ldf");
    XLOPER12 *sel_ldf = cl_ldf(&tri, &missing, &missing, &sel, &missing, &missing, &ages);
    check("selected 3, 2 at pattern_ages 12, 24", (sel_ldf->xltype & 0xFFF) == xltypeMulti &&
                                                      sel_ldf->val.array.lparray[0].val.num == 3.0 &&
                                                      sel_ldf->val.array.lparray[1].val.num == 2.0);
    free12(sel_ldf);
    ages.val.array.columns = 3;
    XLOPER12 *sx = cl_ldf(&tri, &missing, &missing, &sel, &missing, &missing, &ages);
    check("three pattern_ages for two values is an error", (sx->xltype & 0xFFF) == xltypeStr);
    free12(sx);

    Fn9 mack = (Fn9)GetProcAddress(xll, "pro_res_mack");
    XLOPER12 *m = mack(&tri, &missing, &missing, &missing, &missing, &missing, &missing, &missing, &missing);
    print_result("PRO.RES.MACK(RAA)", m);
    XLOPER12 *total = &m->val.array.lparray[11 * 8];
    check("total reserve 52135.228 (R ChainLadder)", fabs(total[3].val.num - 52135.2282612101) < 1e-6);
    check("total Mack SE 26880.740 (R ChainLadder)", fabs(total[6].val.num - 26880.7403298914) < 1e-6);
    free12(m);

    /* Mack's rule for the last sigma: R's MackChainLadder(est.sigma = "Mack"). */
    static wchar_t mack_s[] = L"\x04" L"mack";
    XLOPER12 rule;
    rule.xltype = xltypeStr;
    rule.val.str = mack_s;
    XLOPER12 *rs = mack(&tri, &missing, &missing, &missing, &missing, &missing, &missing, &rule, &missing);
    check("Mack SE with Mack's sigma rule 26909.011 (R ChainLadder)",
          fabs(rs->val.array.lparray[11 * 8 + 6].val.num - 26909.0111556436) < 1e-6);
    free12(rs);

    XLOPER12 *bad = mack(&tri, &tail, &missing, &missing, &missing, &missing, &missing, &missing, &missing);
    print_result("PRO.RES.MACK(RAA, 1.05)", bad);
    check("a bad argument comes back as text", (bad->xltype & 0xFFF) == xltypeStr);
    free12(bad);

    XLOPER12 *s = ((Fn8)GetProcAddress(xll, "pro_res_cl"))(&tri, &simple, &missing, &missing, &missing, &missing, &missing,
                                                       &missing);
    print_result("PRO.RES.CL(RAA, \"simple\")", s);
    check("simple-average reserve 93643.031 (R ChainLadder)",
          fabs(s->val.array.lparray[11 * 5 + 4].val.num - 93643.0313432212) < 1e-6);
    free12(s);

    /* Many calls, freed each time: a leak or a double free shows here. */
    for (int i = 0; i < 2000; i++) free12(mack(&tri, &missing, &missing, &missing, &missing, &missing, &missing, &missing, &missing));
    check("2000 calls and frees", 1);

    /* Layer pricing: Pareto(t = 500, alpha = 2), a column of attachments
     * against a row of limits, the last "unlimited" (R package Pareto:
     * 4000 xs 1000 is 200; unlimited xs 1000 is 250). */
    static wchar_t pareto_s[] = L"\x06" L"pareto";
    static wchar_t unlimited_s[] = L"\x09" L"unlimited";
    XLOPER12 att_cells[2], lim_cells[2], att, lim, fam, t, alpha;
    att_cells[0].xltype = att_cells[1].xltype = xltypeNum;
    att_cells[0].val.num = 1000;
    att_cells[1].val.num = 5000;
    att.xltype = xltypeMulti;
    att.val.array.lparray = att_cells;
    att.val.array.rows = 2;
    att.val.array.columns = 1;
    lim_cells[0].xltype = xltypeNum;
    lim_cells[0].val.num = 4000;
    lim_cells[1].xltype = xltypeStr;
    lim_cells[1].val.str = unlimited_s;
    lim.xltype = xltypeMulti;
    lim.val.array.lparray = lim_cells;
    lim.val.array.rows = 1;
    lim.val.array.columns = 2;
    fam.xltype = xltypeStr;
    fam.val.str = pareto_s;
    t.xltype = xltypeNum;
    t.val.num = 500;
    alpha.xltype = xltypeNum;
    alpha.val.num = 2;
    XLOPER12 *layer = ((Fn6)GetProcAddress(xll, "pro_prc_layer"))(&lim, &att, &fam, &t, &alpha, &missing);
    print_result("PRO.PRC.LAYER({4000,\"unlimited\"}, {1000;5000}, \"pareto\", 500, 2)", layer);
    check("layer table is 2 x 2", (layer->xltype & 0xFFF) == xltypeMulti && layer->val.array.rows == 2 &&
                                       layer->val.array.columns == 2);
    check("4000 xs 1000 is 200 (R package Pareto)", fabs(layer->val.array.lparray[0].val.num - 200) < 1e-9);
    check("unlimited xs 1000 is 250", fabs(layer->val.array.lparray[1].val.num - 250) < 1e-9);
    free12(layer);
    XLOPER12 basic, lim1m;
    basic.xltype = xltypeNum;
    basic.val.num = 1000;
    lim1m.xltype = xltypeNum;
    lim1m.val.num = 1000;
    XLOPER12 *f = ((Fn6)GetProcAddress(xll, "pro_prc_ilf"))(&lim1m, &basic, &fam, &t, &alpha, &missing);
    print_result("PRO.PRC.ILF(1000, 1000, \"pareto\", 500, 2)", f);
    check("ILF at the basic limit is 1", (f->xltype & 0xFFF) == xltypeNum && f->val.num == 1.0);
    free12(f);

    /* ODP bootstrap: 20000 simulations, seed 1; RAA's total within four
     * standard errors of R ChainLadder's BootChainLadder (100000 sims). */
    XLOPER12 sims, seed;
    sims.xltype = xltypeNum;
    sims.val.num = 20000;
    seed.xltype = xltypeNum;
    seed.val.num = 1;
    DWORD t0 = GetTickCount();
    AFn8 odp = (AFn8)GetProcAddress(xll, "pro_res_odp");
    odp(&tri, &sims, &seed, &missing, &missing, &missing, &missing, &missing, new_handle());
    DWORD returned = GetTickCount() - t0;
    XLOPER12 *o = await_async();
    DWORD ms = GetTickCount() - t0;
    check("PRO.RES.ODP returns before its result (asynchronous)", returned < ms || ms < 2);
    check("PRO.RES.ODP answers through xlAsyncReturn", o != NULL && async_bad == 0);
    if (!o) return 1;
    print_table("PRO.RES.ODP(RAA, 20000, 1)", o);
    printf("  (%lu ms)\n", ms);
    check("ODP table is 12 x 9", (o->xltype & 0xFFF) == xltypeMulti && o->val.array.rows == 12 &&
                                     o->val.array.columns == 9);
    XLOPER12 *ot = &o->val.array.lparray[11 * 9];
    check("ODP total mean 53842 +- 589 (R BootChainLadder)", fabs(ot[2].val.num - 53842.27) < 589.4);
    check("ODP total SD 18965 +- 484 (R BootChainLadder)", fabs(ot[3].val.num - 18965.35) < 483.9);

    /* The completed triangles (xll.md, decision 68): all ten exported, the
     * chain ladder's at once and the ODP bootstrap's through xlAsyncReturn,
     * with two nearby levels under headings of their own. */
    static const char *completed[] = {
        "pro_res_cl_completed", "pro_res_mack_completed", "pro_res_el_completed",
        "pro_res_bf_completed", "pro_res_benktander_completed", "pro_res_capecod_completed",
        "pro_res_odp_completed", "pro_res_mack_boot_completed", "pro_res_bayes_odp_completed",
        "pro_res_bayes_bf_completed"};
    int exported = 1;
    for (int i = 0; i < 10; i++) exported = exported && GetProcAddress(xll, completed[i]) != NULL;
    check("the ten completed-triangle functions are exported", exported);
    XLOPER12 *cl_done = ((Fn9)GetProcAddress(xll, "pro_res_cl_completed"))(
        &tri, &missing, &missing, &missing, &missing, &missing, &missing, &missing, &missing);
    print_result("PRO.RES.CL.COMPLETED(RAA)", cl_done);
    int cl_shape = (cl_done->xltype & 0xFFF) == xltypeMulti && cl_done->val.array.rows == 11 &&
                   cl_done->val.array.columns == 11;
    check("CL completed grid is 11 x 11", cl_shape);
    check("its oldest origin's last age is observed (18834)",
          cl_shape && cl_done->val.array.lparray[1 * 11 + 10].val.num == 18834.0);
    check("its youngest origin is projected to 12 x 10 months",
          cl_shape && cl_done->val.array.lparray[0 * 11 + 10].val.num == 120.0 &&
              cl_done->val.array.lparray[10 * 11 + 10].val.num > 2063.0);
    free12(cl_done);

    XLOPER12 level_cells[2], levels, done_sims, percentile;
    level_cells[0].xltype = level_cells[1].xltype = xltypeNum;
    level_cells[0].val.num = 0.5;
    level_cells[1].val.num = 0.5000001;
    levels.xltype = xltypeMulti;
    levels.val.array.lparray = level_cells;
    levels.val.array.rows = 1;
    levels.val.array.columns = 2;
    done_sims.xltype = xltypeNum;
    done_sims.val.num = 2000;
    static wchar_t percentile_s[] = L"\x0A" L"percentile";
    percentile.xltype = xltypeStr;
    percentile.val.str = percentile_s;
    t0 = GetTickCount();
    ((AFn9)GetProcAddress(xll, "pro_res_odp_completed"))(&tri, &done_sims, &seed, &levels, &missing, &missing,
                                                         &missing, &missing, &percentile, new_handle());
    returned = GetTickCount() - t0;
    XLOPER12 *od = await_async();
    ms = GetTickCount() - t0;
    check("PRO.RES.ODP.COMPLETED returns before its result", returned < ms || ms < 2);
    check("PRO.RES.ODP.COMPLETED answers through xlAsyncReturn", od != NULL && async_bad == 0);
    if (od) {
        print_table("PRO.RES.ODP.COMPLETED(RAA, 2000, 1, {0.5, 0.5000001}, ..., \"percentile\")", od);
        int od_shape = (od->xltype & 0xFFF) == xltypeMulti && od->val.array.rows == 23 &&
                       od->val.array.columns == 11;
        check("two percentile grids of 11 x 11, a blank row between", od_shape);
        char first[64] = "", second[64] = "";
        if (od_shape) {
            narrow(od->val.array.lparray[0].val.str, first, sizeof first);
            narrow(od->val.array.lparray[12 * 11].val.str, second, sizeof second);
        }
        check("the nearby levels are headed P50 and P50.00001",
              strcmp(first, "P50") == 0 && strcmp(second, "P50.00001") == 0);
        free_copy(od);
    }

    /* The same inputs again, as a second cell or the next recalculation:
     * answered from the kept result, the same numbers at once. */
    t0 = GetTickCount();
    odp(&tri, &sims, &seed, &missing, &missing, &missing, &missing, &missing, new_handle());
    XLOPER12 *o2 = await_async();
    DWORD again = GetTickCount() - t0;
    printf("  again: %lu ms\n", again);
    check("the same inputs again give the kept result",
          o2 && (o2->xltype & 0xFFF) == xltypeMulti && o2->val.array.lparray[11 * 9 + 3].val.num == ot[3].val.num);
    check("the kept result comes back within 100 ms", again < 100);
    if (o2) free_copy(o2);

    /* Several calls outstanding at once (#955): two cells on the same new
     * inputs, which join one run, and a third on another seed beside them. */
    XLOPER12 seed2 = seed, seed3 = seed, seed4 = seed;
    seed2.val.num = 2;
    seed3.val.num = 3;
    seed4.val.num = 4;
    odp(&tri, &sims, &seed2, &missing, &missing, &missing, &missing, &missing, handle_in(1, 0));
    odp(&tri, &sims, &seed2, &missing, &missing, &missing, &missing, &missing, handle_in(2, 0));
    odp(&tri, &sims, &seed3, &missing, &missing, &missing, &missing, &missing, handle_in(3, 0));
    XLOPER12 *j1 = await_slot(1), *j2 = await_slot(2), *j3 = await_slot(3);
    int tables = j1 && j2 && j3 && (j1->xltype & 0xFFF) == xltypeMulti && (j2->xltype & 0xFFF) == xltypeMulti &&
                 (j3->xltype & 0xFFF) == xltypeMulti;
    check("three calls outstanding at once each get their table", tables && async_bad == 0);
    if (tables) {
        double sd1 = j1->val.array.lparray[11 * 9 + 3].val.num, sd2 = j2->val.array.lparray[11 * 9 + 3].val.num,
               sd3 = j3->val.array.lparray[11 * 9 + 3].val.num;
        check("two cells on the same inputs get the same numbers", sd1 == sd2);
        check("each seed gets its own numbers", sd1 != sd3 && sd1 != ot[3].val.num && sd3 != ot[3].val.num);
    }
    if (j1) free_copy(j1);
    if (j2) free_copy(j2);
    if (j3) free_copy(j3);

    /* A call Excel dropped (an interrupted recalculation): its result is
     * offered once and refused, nothing breaks, and the run is kept, so the
     * recalculation that follows answers at once. */
    odp(&tri, &sims, &seed4, &missing, &missing, &missing, &missing, &missing, handle_in(4, 1));
    for (int i = 0; i < 120000 && !async_refused; i++) Sleep(1);
    check("a dropped call's result is offered once and refused",
          async_refused == 1 && async_result[4] == NULL && async_bad == 0);
    async_token[4] = 0;
    t0 = GetTickCount();
    odp(&tri, &sims, &seed4, &missing, &missing, &missing, &missing, &missing, handle_in(5, 0));
    XLOPER12 *kept = await_slot(5);
    again = GetTickCount() - t0;
    check("the dropped call's run was kept: the next call answers within 100 ms",
          kept && (kept->xltype & 0xFFF) == xltypeMulti && again < 100);
    if (kept) free_copy(kept);
    free_copy(o);

    /* The draws: 100000 rows of 11 cells and a header, allocated by the
     * XLL and freed by xlAutoFree12. */
    sims.val.num = 100000;
    t0 = GetTickCount();
    ((AFn7)GetProcAddress(xll, "pro_res_odp_sims"))(&tri, &sims, &seed, &missing, &missing, &missing, &missing,
                                                     new_handle());
    XLOPER12 *d = await_async();
    ms = GetTickCount() - t0;
    if (!d) return 1;
    printf("PRO.RES.ODP.SIMS(RAA, 100000, 1): %d x %d (%lu ms)\n", d->val.array.rows, d->val.array.columns, ms);
    check("draws are 100001 x 11", (d->xltype & 0xFFF) == xltypeMulti && d->val.array.rows == 100001 &&
                                       d->val.array.columns == 11);
    char head[16];
    narrow(d->val.array.lparray[10].val.str, head, sizeof head);
    check("last column is the total", strcmp(head, "Total") == 0);
    double sum = 0;
    for (int r = 1; r <= 100000; r++) sum += d->val.array.lparray[r * 11 + 10].val.num;
    check("mean total within R's tolerance of 53842", fabs(sum / 100000 - 53842.27) < 589.4);
    free_copy(d);

    /* Mack's bootstrap: 20000 simulations; the total SD reconciles with
     * Mack's sqrt(process^2 + 0.981 parameter^2) = 26845 (R ChainLadder's
     * risks), within five Monte Carlo standard errors (about 1000). */
    sims.val.num = 20000;
    ((AFn9)GetProcAddress(xll, "pro_res_mack_boot"))(&tri, &sims, &seed, &missing, &missing, &missing, &missing,
                                                       &missing, &missing, new_handle());
    XLOPER12 *mb = await_async();
    if (!mb) return 1;
    print_table("PRO.RES.MACK.BOOT(RAA, 20000, 1)", mb);
    check("Mack bootstrap table is 12 x 9", (mb->xltype & 0xFFF) == xltypeMulti && mb->val.array.rows == 12 &&
                                                mb->val.array.columns == 9);
    XLOPER12 *mt = &mb->val.array.lparray[11 * 9];
    check("Mack bootstrap total SD 26845 +- 1000 (Mack, R ChainLadder)", fabs(mt[3].val.num - 26845) < 1000);
    check("Mack bootstrap total mean 52135 +- 950 (chain ladder)", fabs(mt[2].val.num - 52135.23) < 950);
    free_copy(mb);

    /* Bornhuetter-Ferguson on RAA with a flat exposure of 20000 and a
     * priori 1: the oldest origin's ultimate is its latest, and the total
     * reserve sums the a priori ultimate's unreported shares. */
    XLOPER12 exp_cells[10], expo, apriori;
    for (int i = 0; i < 10; i++) {
        exp_cells[i].xltype = xltypeNum;
        exp_cells[i].val.num = 20000;
    }
    expo.xltype = xltypeMulti;
    expo.val.array.lparray = exp_cells;
    expo.val.array.rows = 10;
    expo.val.array.columns = 1;
    apriori.xltype = xltypeNum;
    apriori.val.num = 1.0;
    Fn10 bf_fn = (Fn10)GetProcAddress(xll, "pro_res_bf");
    XLOPER12 *bf = bf_fn(&tri, &expo, &apriori, &missing, &missing, &missing, &missing, &missing, &missing, &missing);
    print_result("PRO.RES.BF(RAA, 20000 each, 1)", bf);
    check("BF table is 12 x 7", (bf->xltype & 0xFFF) == xltypeMulti && bf->val.array.rows == 12 &&
                                    bf->val.array.columns == 7);
    double expect = 0;
    for (int i = 1; i <= 10; i++) {
        double cdf = bf->val.array.lparray[i * 7 + 3].val.num;
        expect += 20000 * (1 - 1 / cdf);
    }
    check("BF reserve is the unreported share of 20000 each",
          fabs(bf->val.array.lparray[11 * 7 + 6].val.num - expect) < 1e-6);
    free12(bf);

    /* An a priori loss ratio per origin, a column (decision 40). */
    XLOPER12 lr_cells[10], lrs;
    for (int i = 0; i < 10; i++) {
        lr_cells[i].xltype = xltypeNum;
        lr_cells[i].val.num = 0.5 + 0.1 * i;
    }
    lrs.xltype = xltypeMulti;
    lrs.val.array.lparray = lr_cells;
    lrs.val.array.rows = 10;
    lrs.val.array.columns = 1;
    XLOPER12 *bo = bf_fn(&tri, &expo, &lrs, &missing, &missing, &missing, &missing, &missing, &missing, &missing);
    expect = 0;
    for (int i = 1; i <= 10; i++) {
        double cdf = bo->val.array.lparray[i * 7 + 3].val.num;
        expect += (0.5 + 0.1 * (i - 1)) * 20000 * (1 - 1 / cdf);
    }
    check("BF reserve with an a priori per origin",
          fabs(bo->val.array.lparray[11 * 7 + 6].val.num - expect) < 1e-6);
    free12(bo);

    /* Merz-Wuthrich: RAA's total CDR(1) SE 25166.303 (R ChainLadder's CDR). */
    XLOPER12 *cd = ((Fn9)GetProcAddress(xll, "pro_res_mack_cdr"))(&tri, &missing, &missing, &missing, &missing,
                                                              &missing, &missing, &missing, &missing);
    print_result("PRO.RES.MACK.CDR(RAA)", cd);
    check("total CDR(1) SE 25166.303 (R ChainLadder)",
          fabs(cd->val.array.lparray[11 * 4 + 2].val.num - 25166.3025264382) < 1e-6);
    free12(cd);
    sims.val.num = 2000;
    ((AFn8)GetProcAddress(xll, "pro_res_odp_cdr"))(&tri, &sims, &seed, &missing, &missing, &missing, &missing,
                                                    &missing, new_handle());
    XLOPER12 *oc = await_async();
    if (!oc) return 1;
    check("ODP one-year table is 12 x 8", (oc->xltype & 0xFFF) == xltypeMulti && oc->val.array.rows == 12 &&
                                              oc->val.array.columns == 8);
    free_copy(oc);

    /* Clark's LDF method on RAA, log-logistic to infinity: total reserve
     * 111006.63 (R ChainLadder's ClarkLDF run to convergence, 1e-5). */
    XLOPER12 *ck = ((Fn5)GetProcAddress(xll, "pro_res_clark"))(&tri, &missing, &missing, &missing, &missing);
    print_result("PRO.RES.CLARK(RAA)", ck);
    check("Clark LDF total reserve 111006.63 (R ChainLadder)",
          fabs(ck->val.array.lparray[11 * 7 + 3].val.num - 111006.625765179) < 1.2);
    free12(ck);

    /* The ODP GLM on RAA: the chain ladder's total reserve, 52135.23. */
    typedef XLOPER12 *(*Fn2)(XLOPER12 *, XLOPER12 *);
    XLOPER12 *og = ((Fn2)GetProcAddress(xll, "pro_res_odp_glm"))(&tri, &missing);
    check("PRO.RES.ODP.GLM total reserve is the chain ladder's 52135.23",
          (og->xltype & 0xFFF) == xltypeMulti && og->val.array.rows == 12 && og->val.array.columns == 8 &&
              fabs(og->val.array.lparray[11 * 8 + 3].val.num - 52135.2283) < 0.01);
    free12(og);

    /* Friedland's development exhibit and the selection of ultimates
     * (xll.md, decision 51): the selected 12-24 factor is RAA's volume
     * average 2.99936; one method weighted 1 is its own ultimate. */
    XLOPER12 *dx = ((Fn7)GetProcAddress(xll, "pro_res_dev_exhibit"))(&tri, &missing, &missing, &missing, &missing,
                                                                     &missing, &missing);
    check("PRO.RES.DEV.EXHIBIT on RAA is 10 x 11, selected 12-24 2.99936",
          (dx->xltype & 0xFFF) == xltypeMulti && dx->val.array.rows == 10 && dx->val.array.columns == 11 &&
              fabs(dx->val.array.lparray[7 * 11 + 1].val.num - 2.99935865) < 1e-6);
    free12(dx);
    XLOPER12 *cu = ((Fn7)GetProcAddress(xll, "pro_res_cl_ultimate"))(&tri, &missing, &missing, &missing, &missing,
                                                                     &missing, &missing);
    XLOPER12 w_one;
    w_one.xltype = xltypeNum;
    w_one.val.num = 1.0;
    XLOPER12 *se = ((Fn7)GetProcAddress(xll, "pro_res_select"))(cu, &w_one, &missing, &missing, &missing, &missing,
                                                                &missing);
    check("PRO.RES.SELECT of one method is its ultimate",
          (se->xltype & 0xFFF) == xltypeMulti && se->val.array.rows == 12 && se->val.array.columns == 3 &&
              se->val.array.lparray[1 * 3 + 1].val.num == cu->val.array.lparray[0].val.num);
    free12(se);
    free12(cu);

    /* Methods on claim counts (xll.md, decision 52): the exponential trend
     * across RAA's origins at 12 months, 2.739% a year (least squares on
     * the logarithms, Excel's LOGEST). */
    XLOPER12 *tb = ((Fn2)GetProcAddress(xll, "pro_res_trend_by_age"))(&tri, &missing);
    check("PRO.RES.TREND.BY.AGE on RAA is 12 x 4, 2.739% at 12 months",
          (tb->xltype & 0xFFF) == xltypeMulti && tb->val.array.rows == 12 && tb->val.array.columns == 4 &&
              fabs(tb->val.array.lparray[1 * 4 + 1].val.num - 0.027390486681106774) < 1e-12);
    free12(tb);

    /* Mack's calendar-year test on RAA (xll.md, decision 57): Z = 14, as R
     * ChainLadder's cyEffTest. */
    XLOPER12 *cy = ((Fn4)GetProcAddress(xll, "pro_res_cy_test"))(&tri, &missing, &missing, &missing);
    check("PRO.RES.CY.TEST on RAA gives Z = 14",
          (cy->xltype & 0xFFF) == xltypeMulti && cy->val.array.lparray[1].val.num == 14);
    free12(cy);

    /* Pinto and Gogol's shape drift (xll.md, decision 58): the losses
     * excess of 25,000 develop by 2.5 while the Pareto shape moves from
     * 1.75 to 1.25, so those excess of 100,000 develop by 2.5 (4)^0.5 = 5. */
    XLOPER12 pg_cells[2], pg, pg_att, pg_k, pg_q, pg_qu;
    pg_cells[0].xltype = pg_cells[1].xltype = xltypeNum;
    pg_cells[0].val.num = 1.0;
    pg_cells[1].val.num = 2.5;
    pg.xltype = xltypeMulti;
    pg.val.array.lparray = pg_cells;
    pg.val.array.rows = 1;
    pg.val.array.columns = 2;
    XLOPER12 pq_cells[2];
    pq_cells[0].xltype = pq_cells[1].xltype = xltypeNum;
    pq_cells[0].val.num = 1.75;
    pq_cells[1].val.num = 1.25;
    pg_q.xltype = xltypeMulti;
    pg_q.val.array.lparray = pq_cells;
    pg_q.val.array.rows = 1;
    pg_q.val.array.columns = 2;
    pg_att.xltype = pg_k.xltype = pg_qu.xltype = xltypeNum;
    pg_att.val.num = 100000.0;
    pg_k.val.num = 25000.0;
    pg_qu.val.num = 1.25;
    XLOPER12 *pgo = ((Fn10)GetProcAddress(xll, "pro_res_excess_shape"))(&pg, &pg_att, &missing, &pg_k, &pg_q, &pg_qu,
                                                                       &pg_k, &missing, &missing, &missing);
    check("PRO.RES.EXCESS.SHAPE gives Pinto and Gogol's 5.0",
          (pgo->xltype & 0xFFF) == xltypeMulti && pgo->val.array.rows == 4 && pgo->val.array.columns == 5 &&
              fabs(pgo->val.array.lparray[1 * 5 + 2].val.num - 5.0) < 1e-12);
    free12(pgo);

    /* Unpaid ULAE (xll.md, decision 53): the classical technique, 5% on
     * half of a case outstanding of 100 and all of an IBNR of 50 is 5. */
    XLOPER12 u_paid_ulae, u_paid, u_case, u_ibnr, u_ratio;
    u_paid_ulae.xltype = u_paid.xltype = u_case.xltype = u_ibnr.xltype = u_ratio.xltype = xltypeNum;
    u_paid_ulae.val.num = 1.0;
    u_paid.val.num = 20.0;
    u_case.val.num = 100.0;
    u_ibnr.val.num = 50.0;
    u_ratio.val.num = 0.05;
    XLOPER12 *ul = ((Fn13)GetProcAddress(xll, "pro_res_ulae"))(&u_paid_ulae, &u_paid, &u_case, &u_ibnr, &missing,
                                                              &u_ratio, &missing, &missing, &missing, &missing,
                                                              &missing, &missing, &missing);
    check("PRO.RES.ULAE classical: 5% of half the case and all the IBNR is 5",
          (ul->xltype & 0xFFF) == xltypeMulti && ul->val.array.rows == 3 && ul->val.array.columns == 2 &&
              fabs(ul->val.array.lparray[2 * 2 + 1].val.num - 5.0) < 1e-12);
    free12(ul);

    /* Development curves (xll.md, decision 50): the exponential on RAA,
     * R's R-squared 0.8499 and tail 1.00944 (lm on log(f - 1)). */
    XLOPER12 *cs = ((Fn5)GetProcAddress(xll, "pro_res_curve_stats"))(&tri, &missing, &missing, &missing, &missing);
    print_result("PRO.RES.CURVE.STATS(RAA)", cs);
    check("PRO.RES.CURVE.STATS on RAA is 7 x 10, the exponential at R's fit",
          (cs->xltype & 0xFFF) == xltypeMulti && cs->val.array.rows == 7 && cs->val.array.columns == 10 &&
              fabs(cs->val.array.lparray[1 * 10 + 7].val.num - 0.849904565202755) < 1e-9 &&
              fabs(cs->val.array.lparray[1 * 10 + 9].val.num - 1.00943575158123) < 1e-9);
    free12(cs);

    /* Paid and incurred together (xll.md, decision 49) on Quarg and Mack's
     * MCL triangles: the Munich chain ladder with Mack's sigma, R's printed
     * total paid ultimate 32121.497, and the paid-incurred chain's table. */
    static const double MCL_P[7][7] = {{576, 1804, 1970, 2024, 2074, 2102, 2131}, {866, 1948, 2162, 2232, 2284, 2348},
                                       {1412, 3758, 4252, 4416, 4494}, {2286, 5292, 5724, 5850}, {1868, 3778, 4648},
                                       {1442, 4010}, {2044}};
    static const double MCL_I[7][7] = {{978, 2104, 2134, 2144, 2174, 2182, 2174}, {1844, 2552, 2466, 2480, 2508, 2454},
                                       {2904, 4354, 4698, 4600, 4644}, {3502, 5958, 6070, 6142}, {2812, 4882, 4852},
                                       {2642, 4406}, {5022}};
    XLOPER12 mp_cells[49], mi_cells[49], mp, mi;
    for (int r = 0; r < 7; r++)
        for (int c = 0; c < 7; c++) {
            XLOPER12 *p = &mp_cells[r * 7 + c], *q = &mi_cells[r * 7 + c];
            if (c < 7 - r) {
                p->xltype = q->xltype = xltypeNum;
                p->val.num = MCL_P[r][c];
                q->val.num = MCL_I[r][c];
            } else {
                p->xltype = q->xltype = xltypeNil;
            }
        }
    mp.xltype = mi.xltype = xltypeMulti;
    mp.val.array.lparray = mp_cells;
    mi.val.array.lparray = mi_cells;
    mp.val.array.rows = mi.val.array.rows = 7;
    mp.val.array.columns = mi.val.array.columns = 7;
    /* Mack's sigma rule, the string `rule` above. */
    XLOPER12 *mu = ((Fn6)GetProcAddress(xll, "pro_res_munich"))(&mp, &mi, &rule, &missing, &missing, &missing);
    print_result("PRO.RES.MUNICH(MCL paid, MCL incurred, \"mack\")", mu);
    check("PRO.RES.MUNICH total paid ultimate is R's 32121.497",
          (mu->xltype & 0xFFF) == xltypeMulti && mu->val.array.rows == 9 && mu->val.array.columns == 11 &&
              fabs(mu->val.array.lparray[8 * 11 + 4].val.num - 32121.4969949898) < 1e-6);
    free12(mu);
    XLOPER12 *pic = ((Fn11)GetProcAddress(xll, "pro_res_pic"))(&mp, &mi, &missing, &missing, &missing, &missing,
                                                              &missing, &missing, &missing, &missing, &missing);
    check("PRO.RES.PIC on MCL is 9 x 8, the oldest origin with no reserve",
          (pic->xltype & 0xFFF) == xltypeMulti && pic->val.array.rows == 9 && pic->val.array.columns == 8 &&
              pic->val.array.lparray[1 * 8 + 5].val.num == 0.0);
    free12(pic);

    /* Triangle helpers: incremental and back is the triangle again. */
    typedef XLOPER12 *(*Fn1)(XLOPER12 *);
    XLOPER12 *inc = ((Fn1)GetProcAddress(xll, "pro_tri_incremental"))(&tri);
    XLOPER12 *cum = ((Fn1)GetProcAddress(xll, "pro_tri_cumulative"))(inc);
    int same = (cum->xltype & 0xFFF) == xltypeMulti && cum->val.array.rows == 10 && cum->val.array.columns == 10;
    for (int i = 0; same && i < 100; i++) {
        XLOPER12 *a = &cells[i], *b = &cum->val.array.lparray[i];
        same = (a->xltype == xltypeNil) ? (b->xltype & 0xFFF) == xltypeStr : b->val.num == a->val.num;
    }
    check("PRO.TRI.CUMULATIVE(PRO.TRI.INCREMENTAL(RAA)) is RAA", same);
    free12(inc);
    free12(cum);

    /* A gamma severity's cdf at its quantile: the exponential's 1 - e^-1. */
    static wchar_t gamma_s[] = L"\x05" L"gamma";
    XLOPER12 gfam, one, thousand;
    gfam.xltype = xltypeStr;
    gfam.val.str = gamma_s;
    one.xltype = thousand.xltype = xltypeNum;
    one.val.num = 1;
    thousand.val.num = 1000;
    XLOPER12 *gc = ((Fn5)GetProcAddress(xll, "pro_sev_cdf"))(&thousand, &gfam, &one, &thousand, &missing);
    check("PRO.SEV.CDF(1000, \"gamma\", 1, 1000) is 1 - 1/e",
          (gc->xltype & 0xFFF) == xltypeNum && fabs(gc->val.num - (1 - exp(-1.0))) < 1e-15);
    free12(gc);

    /* Pareto alpha between two frequencies: ln(4) / ln(2) = 2. */
    XLOPER12 t1, f1, t2, f2;
    t1.xltype = f1.xltype = t2.xltype = f2.xltype = xltypeNum;
    t1.val.num = 1e6;
    f1.val.num = 4;
    t2.val.num = 2e6;
    f2.val.num = 1;
    XLOPER12 *pa = ((Fn5)GetProcAddress(xll, "pro_prc_pareto_alpha_freqs"))(&t1, &f1, &t2, &f2, &missing);
    check("PRO.PRC.PARETO.ALPHA.FREQS(1e6, 4, 2e6, 1) is 2", (pa->xltype & 0xFFF) == xltypeNum && fabs(pa->val.num - 2) < 1e-14);
    free12(pa);

    /* Pareto(1, 3), unlimited xs 0: E[X^2] - E[X]^2 = 3 - 1.5^2. */
    XLOPER12 unl, zero, three;
    unl.xltype = xltypeStr;
    unl.val.str = unlimited_s;
    zero.xltype = three.xltype = xltypeNum;
    zero.val.num = 0;
    three.val.num = 3;
    XLOPER12 *lv = ((Fn6)GetProcAddress(xll, "pro_prc_layer_var"))(&unl, &zero, &fam, &one, &three, &missing);
    check("PRO.PRC.LAYER.VAR(\"unlimited\", 0, \"pareto\", 1, 3) is 0.75",
          (lv->xltype & 0xFFF) == xltypeNum && fabs(lv->val.num - 0.75) < 1e-12);
    free12(lv);

    /* Swiss Re c = 3: G(1) = 1, and the c recovered from G's mean rate. */
    static wchar_t swiss_s[] = L"\x08" L"swiss_re";
    XLOPER12 sfam;
    sfam.xltype = xltypeStr;
    sfam.val.str = swiss_s;
    XLOPER12 *g1 = ((Fn5)GetProcAddress(xll, "pro_prc_exposure_curve"))(&one, &sfam, &three, &missing, &missing);
    check("PRO.PRC.EXPOSURE.CURVE(1, \"swiss_re\", 3) is 1",
          (g1->xltype & 0xFFF) == xltypeNum && fabs(g1->val.num - 1) < 1e-15);
    free12(g1);

    /* Square root rule: a quarter of the standard gives half credibility. */
    XLOPER12 quarter, full;
    quarter.xltype = full.xltype = xltypeNum;
    quarter.val.num = 250;
    full.val.num = 1000;
    XLOPER12 *cz = ((Fn2)GetProcAddress(xll, "pro_prc_cred_z"))(&quarter, &full);
    check("PRO.PRC.CRED.Z(250, 1000) is 0.5", (cz->xltype & 0xFFF) == xltypeNum && fabs(cz->val.num - 0.5) < 1e-15);
    free12(cz);

    /* An Excel date on the half-month grid: 30 June 2013 is 2013.5. */
    XLOPER12 june30;
    june30.xltype = xltypeNum;
    june30.val.num = 41455;
    XLOPER12 *yf = ((Fn1)GetProcAddress(xll, "pro_yearfraction"))(&june30);
    check("PRO.YEARFRACTION(DATE(2013,6,30)) is 2013.5", (yf->xltype & 0xFFF) == xltypeNum && yf->val.num == 2013.5);
    free12(yf);

    /* Werner and Modlin, ch. 8: LR 65%, V 25%, Q 10%, F 6.5% is +10%. */
    XLOPER12 lr, vv, qq, ff;
    lr.xltype = vv.xltype = qq.xltype = ff.xltype = xltypeNum;
    lr.val.num = 0.65;
    vv.val.num = 0.25;
    qq.val.num = 0.10;
    ff.val.num = 0.065;
    XLOPER12 *ic = ((Fn4)GetProcAddress(xll, "pro_prc_indicated_change"))(&lr, &vv, &qq, &ff);
    check("PRO.PRC.INDICATED.CHANGE(0.65, 0.25, 0.10, 0.065) is +10%",
          (ic->xltype & 0xFFF) == xltypeNum && fabs(ic->val.num - 0.10) < 1e-12);
    free12(ic);

    /* aggregate's oep: Poisson 2 of a lognormal with mean 100 and CV 2,
     * the 100-year occurrence PML is 1171.4979 (aggregate 1.0.1). */
    static wchar_t lncv_s[] = L"\x0c" L"lognormal_cv";
    XLOPER12 lncv, two, hundred;
    lncv.xltype = xltypeStr;
    lncv.val.str = lncv_s;
    two.xltype = hundred.xltype = xltypeNum;
    two.val.num = 2;
    hundred.val.num = 100;
    XLOPER12 *pml = ((Fn9)GetProcAddress(xll, "pro_cap_agg_pml"))(&two, &missing, &lncv, &hundred, &two, &missing,
                                                             &hundred, &missing, &missing);
    check("PRO.CAP.AGG.PML 100-year occurrence PML 1171.4979 (aggregate)",
          (pml->xltype & 0xFFF) == xltypeMulti && pml->val.array.rows == 2 && pml->val.array.columns == 6 &&
              fabs(pml->val.array.lparray[8].val.num / 1171.497873505582 - 1) < 1e-10 &&
              pml->val.array.lparray[9].val.num > pml->val.array.lparray[8].val.num);
    free12(pml);

    /* A stop loss of 500 xs 400 on the same year, net of 500 xs 100 per
     * occurrence: a column of nine rows, the cover's mean below the
     * subject's and its chance of exhausting below that of attaching. */
    XLOPER12 sl_l, sl_r, occ_l, occ_a;
    sl_l.xltype = sl_r.xltype = occ_l.xltype = occ_a.xltype = xltypeNum;
    sl_l.val.num = 500;
    sl_r.val.num = 400;
    occ_l.val.num = 500;
    occ_a.val.num = 100;
    XLOPER12 *sl = ((Fn15)GetProcAddress(xll, "pro_cap_agg_cover"))(&two, &missing, &lncv, &hundred, &two, &missing,
                                                                &sl_l, &sl_r, &missing, &occ_l, &occ_a, &missing,
                                                                &missing, &missing, &missing);
    check("PRO.CAP.AGG.COVER stop loss net of an occurrence layer",
          (sl->xltype & 0xFFF) == xltypeMulti && sl->val.array.rows == 9 && sl->val.array.columns == 2 &&
              sl->val.array.lparray[9].val.num < sl->val.array.lparray[3].val.num &&
              sl->val.array.lparray[7].val.num < sl->val.array.lparray[5].val.num &&
              sl->val.array.lparray[7].val.num > 0);
    free12(sl);

    /* aggregate's book C priced by PH 0.7 on its grid (step 1, 2^14
     * points, the severity limited to 1,000): the gross premium is
     * 297.44319 and 500 xs 100's 139.35875 (aggregate 1.0.1). */
    static wchar_t ph_s[] = L"\x02" L"ph";
    XLOPER12 ph, rho, cap, n14;
    ph.xltype = xltypeStr;
    ph.val.str = ph_s;
    rho.xltype = cap.xltype = n14.xltype = xltypeNum;
    rho.val.num = 0.7;
    cap.val.num = 1000;
    n14.val.num = 16384;
    XLOPER12 *tp = ((Fn19)GetProcAddress(xll, "pro_prc_tower_price"))(
        &two, &missing, &lncv, &hundred, &two, &missing, &cap, &missing, &occ_l, &occ_a, &missing, &missing,
        &missing, &missing, &missing, &ph, &rho, &one, &n14);
    check("PRO.PRC.TOWER.PRICE book C under PH 0.7 (aggregate)",
          (tp->xltype & 0xFFF) == xltypeMulti && tp->val.array.rows == 4 && tp->val.array.columns == 8 &&
              fabs(tp->val.array.lparray[12].val.num / 297.44318995353353 - 1) < 2e-8 &&
              fabs(tp->val.array.lparray[20].val.num / 139.35875318947413 - 1) < 2e-8);
    free12(tp);

    /* The Bayesian ODP chain ladder by NUTS on RAA, its chains on worker
     * threads: the diagnostics' first row is the largest R-hat. */
    static wchar_t diag_s[] = L"\x0b" L"diagnostics";
    XLOPER12 diag;
    diag.xltype = xltypeStr;
    diag.val.str = diag_s;
    ((AFn10)GetProcAddress(xll, "pro_res_bayes_odp"))(&tri, &diag, &missing, &missing, &missing, &missing,
                                                       &missing, &missing, &missing, &missing, new_handle());
    XLOPER12 *bd = await_async();
    if (!bd) return 1;
    int bd_ok = (bd->xltype & 0xFFF) == xltypeMulti && bd->val.array.columns == 2 &&
                (bd->val.array.lparray[1].xltype & 0xFFF) == xltypeNum;
    double rhat = bd_ok ? bd->val.array.lparray[1].val.num : 99;
    printf("PRO.RES.BAYES.ODP(RAA, \"diagnostics\"): max R-hat %.4f\n", rhat);
    check("PRO.RES.BAYES.ODP samples RAA with R-hat under 1.01", bd_ok && rhat < 1.01);
    free_copy(bd);

    /* The Bayesian BF on RAA with a flat premium of 40,000 and an a priori
     * loss ratio of 0.6: the diagnostics again, on worker threads. */
    XLOPER12 bf_prem_cells[10], bf_prem, bf_lr;
    for (int i = 0; i < 10; i++) {
        bf_prem_cells[i].xltype = xltypeNum;
        bf_prem_cells[i].val.num = 40000;
    }
    bf_prem.xltype = xltypeMulti;
    bf_prem.val.array.lparray = bf_prem_cells;
    bf_prem.val.array.rows = 10;
    bf_prem.val.array.columns = 1;
    bf_lr.xltype = xltypeNum;
    bf_lr.val.num = 0.6;
    ((AFn17)GetProcAddress(xll, "pro_res_bayes_bf"))(&tri, &bf_prem, &bf_lr, &missing, &diag, &missing, &missing,
                                                      &missing, &missing, &missing, &missing, &missing, &missing,
                                                      &missing, &missing, &missing, &missing, new_handle());
    XLOPER12 *bb = await_async();
    if (!bb) return 1;
    int bb_ok = (bb->xltype & 0xFFF) == xltypeMulti && bb->val.array.columns == 2 &&
                (bb->val.array.lparray[1].xltype & 0xFFF) == xltypeNum;
    double bf_rhat = bb_ok ? bb->val.array.lparray[1].val.num : 99;
    printf("PRO.RES.BAYES.BF(RAA, premium, 0.6, , \"diagnostics\"): max R-hat %.4f\n", bf_rhat);
    check("PRO.RES.BAYES.BF samples RAA with R-hat under 1.01", bb_ok && bf_rhat < 1.01);
    free_copy(bb);

    /* A lognormal fitted to a column of losses: meanlog is the mean of the
     * logs, in the params table's second row. */
    XLOPER12 sf_cells[4], sf_col, sf_fam;
    double sf_y[4] = {100, 200, 400, 800};
    for (int i = 0; i < 4; i++) {
        sf_cells[i].xltype = xltypeNum;
        sf_cells[i].val.num = sf_y[i];
    }
    sf_col.xltype = xltypeMulti;
    sf_col.val.array.rows = 4;
    sf_col.val.array.columns = 1;
    sf_col.val.array.lparray = sf_cells;
    static wchar_t ln_s[] = L"\x09" L"lognormal";
    sf_fam.xltype = xltypeStr;
    sf_fam.val.str = ln_s;
    XLOPER12 *sf = ((Fn9)GetProcAddress(xll, "pro_sev_fit"))(&sf_col, &sf_fam, &missing, &missing, &missing,
                                                              &missing, &missing, &missing, &missing);
    check("PRO.SEV.FIT lognormal: meanlog is the mean of the logs",
          (sf->xltype & 0xFFF) == xltypeMulti && sf->val.array.columns == 3 &&
              fabs(sf->val.array.lparray[4].val.num - log(100 * pow(2, 1.5))) < 1e-6);
    free12(sf);

    /* Bahnemann's P2.16: a gamma by minimum chi-square on six bands, the
     * top one open (a blank last bound): shape 4.7432. */
    XLOPER12 gb_cells[7], gc_cells[6], gbnd, gcnt, g_fam, g_meth;
    double gb_x[6] = {0, 1000, 1500, 2000, 2500, 3000}, gc_x[6] = {42, 61, 47, 26, 14, 10};
    for (int i = 0; i < 6; i++) {
        gb_cells[i].xltype = xltypeNum;
        gb_cells[i].val.num = gb_x[i];
        gc_cells[i].xltype = xltypeNum;
        gc_cells[i].val.num = gc_x[i];
    }
    gb_cells[6].xltype = xltypeNil;
    gbnd.xltype = gcnt.xltype = xltypeMulti;
    gbnd.val.array.rows = gcnt.val.array.rows = 1;
    gbnd.val.array.columns = 7;
    gcnt.val.array.columns = 6;
    gbnd.val.array.lparray = gb_cells;
    gcnt.val.array.lparray = gc_cells;
    static wchar_t gfam_s[] = L"\x05" L"gamma";
    static wchar_t chisq_s[] = L"\x0a" L"chi_square";
    g_fam.xltype = g_meth.xltype = xltypeStr;
    g_fam.val.str = gfam_s;
    g_meth.val.str = chisq_s;
    XLOPER12 *gf = ((Fn5)GetProcAddress(xll, "pro_sev_fit_grouped"))(&gbnd, &gcnt, &g_fam, &g_meth, &missing);
    check("PRO.SEV.FIT.GROUPED gamma by minimum chi-square: shape 4.7432 (Bahnemann P2.16)",
          (gf->xltype & 0xFFF) == xltypeMulti && gf->val.array.columns == 3 &&
              fabs(gf->val.array.lparray[4].val.num - 4.7432) < 5e-5);
    free12(gf);

    /* Hill's estimate from the 3 largest of 1, 2, 4, 8, 16: the mean log
     * of 16/2, 8/2, 4/2 is 2 ln 2. */
    XLOPER12 hk;
    double hy[5] = {1, 2, 4, 8, 16};
    XLOPER12 h_cells[5];
    for (int i = 0; i < 5; i++) {
        h_cells[i].xltype = xltypeNum;
        h_cells[i].val.num = hy[i];
    }
    sf_col.val.array.rows = 5;
    sf_col.val.array.lparray = h_cells;
    hk.xltype = xltypeNum;
    hk.val.num = 3;
    XLOPER12 *hl = ((Fn2)GetProcAddress(xll, "pro_evt_hill"))(&sf_col, &hk);
    check("PRO.EVT.HILL from the 3 largest of 1, 2, 4, 8, 16 is 2 ln 2",
          (hl->xltype & 0xFFF) == xltypeMulti && hl->val.array.rows == 2 &&
              fabs(hl->val.array.lparray[6].val.num - 2 * log(2.0)) < 1e-12);
    free12(hl);

    /* One payment after a year at 10%: the discount factor is 1 / 1.1. */
    XLOPER12 py_t, py_r;
    py_t.xltype = py_r.xltype = xltypeNum;
    py_t.val.num = 1;
    py_r.val.num = 0.1;
    XLOPER12 *ps = ((Fn5)GetProcAddress(xll, "pro_prc_payout_stats"))(&py_t, &py_t, &py_r, &missing, &missing);
    check("PRO.PRC.PAYOUT.STATS one payment after a year at 10% is 1 / 1.1",
          (ps->xltype & 0xFFF) == xltypeMulti && ps->val.array.rows == 3 &&
              fabs(ps->val.array.lparray[1].val.num - 1 / 1.1) < 1e-15);
    free12(ps);

    /* A risk premium of 87 with 3% expenses and 10% brokerage grosses up
     * to a technical premium of 100. */
    XLOPER12 q_e, q_r, q_x, q_b;
    q_e.xltype = q_r.xltype = q_x.xltype = q_b.xltype = xltypeNum;
    q_e.val.num = 50;
    q_r.val.num = 87;
    q_x.val.num = 0.03;
    q_b.val.num = 0.10;
    XLOPER12 *qt = ((Fn8)GetProcAddress(xll, "pro_prc_quote"))(&q_e, &q_r, &missing, &q_x, &q_b, &missing, &missing,
                                                           &missing);
    check("PRO.PRC.QUOTE grosses a risk premium of 87 up to 100",
          (qt->xltype & 0xFFF) == xltypeMulti && qt->val.array.columns == 2 &&
              fabs(qt->val.array.lparray[3].val.num - 100) < 1e-12);
    free12(qt);

    /* The proportional hazard with rho 0.5 at s = 0.25: g = 0.25^0.5. */
    static wchar_t phd_s[] = L"\x02" L"ph";
    XLOPER12 d_s, d_f, d_p;
    d_s.xltype = d_p.xltype = xltypeNum;
    d_s.val.num = 0.25;
    d_p.val.num = 0.5;
    d_f.xltype = xltypeStr;
    d_f.val.str = phd_s;
    XLOPER12 *dg = ((Fn4)GetProcAddress(xll, "pro_cap_distortion"))(&d_s, &d_f, &d_p, &missing);
    check("PRO.CAP.DISTORTION(0.25, \"ph\", 0.5) is 0.5",
          (dg->xltype & 0xFFF) == xltypeNum && fabs(dg->val.num - 0.5) < 1e-15);
    free12(dg);

    /* A three-year term at 50% of the profit over a threshold of 80 (premium
     * 100, allowance 20%): losses 120, 70, 30 carry a deficit of 40, of
     * which 30 is left after year 2, so year 3 pays 0.5 x (50 - 30) = 10. */
    XLOPER12 tm_cells[3], tm_row, tm_p, tm_s, tm_a;
    double tm_y[3] = {120, 70, 30};
    for (int i = 0; i < 3; i++) {
        tm_cells[i].xltype = xltypeNum;
        tm_cells[i].val.num = tm_y[i];
    }
    tm_row.xltype = xltypeMulti;
    tm_row.val.array.rows = 1;
    tm_row.val.array.columns = 3;
    tm_row.val.array.lparray = tm_cells;
    tm_p.xltype = tm_s.xltype = tm_a.xltype = xltypeNum;
    tm_p.val.num = 100;
    tm_s.val.num = 0.5;
    tm_a.val.num = 0.2;
    XLOPER12 *pct = ((Fn5)GetProcAddress(xll, "pro_prc_profit_commission_term"))(&tm_row, &tm_p, &tm_s, &tm_a, &missing);
    check("PRO.PRC.PROFIT.COMMISSION.TERM carries a deficit into year 3",
          (pct->xltype & 0xFFF) == xltypeMulti && pct->val.array.columns == 3 &&
              fabs(pct->val.array.lparray[2].val.num - 10) < 1e-12);
    free12(pct);

    /* The Gaussian copula at (1/2, 1/2) with rho 1/2: 1/4 + asin(1/2) / (2 pi) = 1/3. */
    static wchar_t gau_s[] = L"\x08" L"gaussian";
    XLOPER12 cu_cells[2], cu_row, cu_f, cu_r;
    for (int i = 0; i < 2; i++) {
        cu_cells[i].xltype = xltypeNum;
        cu_cells[i].val.num = 0.5;
    }
    cu_row.xltype = xltypeMulti;
    cu_row.val.array.rows = 1;
    cu_row.val.array.columns = 2;
    cu_row.val.array.lparray = cu_cells;
    cu_f.xltype = xltypeStr;
    cu_f.val.str = gau_s;
    cu_r.xltype = xltypeNum;
    cu_r.val.num = 0.5;
    XLOPER12 *cc = ((Fn4)GetProcAddress(xll, "pro_cap_copula_cdf"))(&cu_row, &cu_f, &cu_r, &missing);
    check("PRO.CAP.COPULA.CDF Gaussian at (1/2, 1/2), rho 1/2, is 1/3",
          (cc->xltype & 0xFFF) == xltypeNum && fabs(cc->val.num - 1.0 / 3.0) < 1e-15);
    free12(cc);

    /* A profit commission of 25% after a 10% allowance on a premium of
     * 100 at a loss of 50: 0.25 x (90 - 50) = 10. */
    XLOPER12 pc_x, pc_p, pc_s, pc_a;
    pc_x.xltype = pc_p.xltype = pc_s.xltype = pc_a.xltype = xltypeNum;
    pc_x.val.num = 50;
    pc_p.val.num = 100;
    pc_s.val.num = 0.25;
    pc_a.val.num = 0.1;
    XLOPER12 *pcm = ((Fn4)GetProcAddress(xll, "pro_prc_profit_commission"))(&pc_x, &pc_p, &pc_s, &pc_a);
    check("PRO.PRC.PROFIT.COMMISSION(50, 100, 0.25, 0.1) is 10",
          (pcm->xltype & 0xFFF) == xltypeNum && fabs(pcm->val.num - 10) < 1e-12);
    free12(pcm);

    /* A latest diagonal (PRO.RES.DIAG.CL): accident years 2019 to 2024 at 72
     * down to 12 months, factors to ultimate at 12 to 72 months; the 2024
     * ultimate is 150 x 12/7 (validation/tests/reserving_latest_diagonal.rs). */
    static const double dg_latest[6] = {980, 860, 700, 520, 400, 150};
    static const double dg_cdf[6] = {12.0 / 7.0, 1.3, 1.15, 1.07, 1.02, 1};
    XLOPER12 dg_o[6], dg_a[6], dg_l[6], dg_p[6], dg_origins, dg_ages, dg_lat, dg_pat, dg_kind;
    for (int k = 0; k < 6; k++) {
        dg_o[k].xltype = dg_a[k].xltype = dg_l[k].xltype = dg_p[k].xltype = xltypeNum;
        dg_o[k].val.num = 2019 + k;
        dg_a[k].val.num = 72 - 12 * k;
        dg_l[k].val.num = dg_latest[k];
        dg_p[k].val.num = dg_cdf[k];
    }
    XLOPER12 *dg_args[4] = {&dg_origins, &dg_ages, &dg_lat, &dg_pat};
    XLOPER12 *dg_cells[4] = {dg_o, dg_a, dg_l, dg_p};
    for (int k = 0; k < 4; k++) {
        dg_args[k]->xltype = xltypeMulti;
        dg_args[k]->val.array.lparray = dg_cells[k];
        dg_args[k]->val.array.rows = k == 3 ? 1 : 6;
        dg_args[k]->val.array.columns = k == 3 ? 6 : 1;
    }
    static wchar_t cdf_s[] = L"\x03" L"cdf";
    dg_kind.xltype = xltypeStr;
    dg_kind.val.str = cdf_s;
    XLOPER12 *dgl_fit = ((Fn11)GetProcAddress(xll, "pro_res_diag_cl"))(&dg_origins, &dg_ages, &dg_lat, &dg_pat, &missing,
                                                                &dg_kind, &missing, &missing, &missing, &missing,
                                                                &missing);
    print_result("PRO.RES.DIAG.CL(years, ages, latest, cdf pattern,, \"cdf\")", dgl_fit);
    check("PRO.RES.DIAG.CL is 8 x 6", (dgl_fit->xltype & 0xFFF) == xltypeMulti && dgl_fit->val.array.rows == 8 &&
                                      dgl_fit->val.array.columns == 6);
    check("PRO.RES.DIAG.CL 2024 ultimate 150 x 12/7",
          fabs(dgl_fit->val.array.lparray[6 * 6 + 4].val.num - 1800.0 / 7.0) < 1e-9);
    check("PRO.RES.DIAG.CL total ultimate 3981.342857",
          fabs(dgl_fit->val.array.lparray[7 * 6 + 4].val.num - 3981.342857142857) < 1e-9);
    free12(dgl_fit);

    /* A Poisson GLM on a six-row table (PRO.PRC.GLM): claims on age and region.
     * With a log link and an intercept the fitted means add up to the
     * observed claims, 9. */
    static const double gl_age[6] = {20, 30, 40, 50, 60, 70}, gl_claims[6] = {3, 2, 2, 1, 1, 0};
    static wchar_t s_age[] = L"\x03" L"age", s_region[] = L"\x06" L"region", s_claims[] = L"\x06" L"claims";
    static wchar_t s_a[] = L"\x01" L"A", s_b[] = L"\x01" L"B";
    XLOPER12 gl_cells[21], gl_data, gl_resp, gl_terms_cells[2], gl_terms;
    wchar_t *gl_head[3] = {s_age, s_region, s_claims};
    for (int c = 0; c < 3; c++) {
        gl_cells[c].xltype = xltypeStr;
        gl_cells[c].val.str = gl_head[c];
    }
    for (int r = 0; r < 6; r++) {
        XLOPER12 *row = &gl_cells[3 * (r + 1)];
        row[0].xltype = row[2].xltype = xltypeNum;
        row[0].val.num = gl_age[r];
        row[2].val.num = gl_claims[r];
        row[1].xltype = xltypeStr;
        row[1].val.str = r % 2 ? s_b : s_a;
    }
    gl_data.xltype = gl_terms.xltype = xltypeMulti;
    gl_data.val.array.lparray = gl_cells;
    gl_data.val.array.rows = 7;
    gl_data.val.array.columns = 3;
    gl_terms_cells[0] = gl_cells[0];
    gl_terms_cells[1] = gl_cells[1];
    gl_terms.val.array.lparray = gl_terms_cells;
    gl_terms.val.array.rows = 1;
    gl_terms.val.array.columns = 2;
    gl_resp = gl_cells[2];
    XLOPER12 *gl_fit = ((Fn8)GetProcAddress(xll, "pro_prc_glm"))(&gl_data, &gl_resp, &gl_terms, &missing, &missing,
                                                             &missing, &missing, &missing);
    print_result("PRO.PRC.GLM(table, \"claims\", {\"age\",\"region\"})", gl_fit);
    check("PRO.PRC.GLM has seven columns", (gl_fit->xltype & 0xFFF) == xltypeMulti && gl_fit->val.array.columns == 7);
    free12(gl_fit);
    XLOPER12 *gl_pred = ((Fn9)GetProcAddress(xll, "pro_prc_glm_predict"))(&gl_data, &gl_resp, &gl_terms, &gl_data,
                                                                      &missing, &missing, &missing, &missing,
                                                                      &missing);
    double gl_sum = 0;
    if ((gl_pred->xltype & 0xFFF) == xltypeMulti)
        for (int r = 0; r < gl_pred->val.array.rows; r++) gl_sum += gl_pred->val.array.lparray[r].val.num;
    check("PRO.PRC.GLM.PREDICT means add up to the claims", fabs(gl_sum - 9) < 1e-8);
    free12(gl_pred);
    XLOPER12 *gl_rel = ((Fn9)GetProcAddress(xll, "pro_prc_glm_relativities"))(&gl_data, &gl_resp, &gl_terms, &missing,
                                                                          &missing, &missing, &missing, &missing,
                                                                          &missing);
    print_result("PRO.PRC.GLM.RELATIVITIES(table, \"claims\", {\"age\",\"region\"})", gl_rel);
    check("PRO.PRC.GLM.RELATIVITIES base level at 1", (gl_rel->xltype & 0xFFF) == xltypeMulti &&
                                                      gl_rel->val.array.rows == 4 &&
                                                      gl_rel->val.array.lparray[2 * 5 + 2].val.num == 1);
    free12(gl_rel);
    /* The median regression of claims on age (PRO.PRC.QUANTREG): an
     * estimate and an SE per coefficient at tau 0.5. */
    XLOPER12 qr_tau = {.xltype = xltypeNum}, qr_age = gl_cells[0];
    qr_tau.val.num = 0.5;
    XLOPER12 *qr_fit = ((Fn7)GetProcAddress(xll, "pro_prc_quantreg"))(&gl_data, &gl_resp, &qr_age, &qr_tau,
                                                                     &missing, &missing, &missing);
    print_result("PRO.PRC.QUANTREG(table, \"claims\", \"age\", 0.5)", qr_fit);
    check("PRO.PRC.QUANTREG has four columns", (qr_fit->xltype & 0xFFF) == xltypeMulti && qr_fit->val.array.columns == 4);
    free12(qr_fit);

    /* A three-month deal through PRO.CAP.CASHFLOW: premium 100 at once, earned
     * and paid evenly, collateral the reserve, commuting at the
     * outstanding loss; at a loss ratio of 60% the investor's flows are
     * 80, -20, -20 (prospicio_pricing::cashflow's example). */
    static wchar_t s_premium[] = L"\x07" L"premium", s_cm[] = L"\x11" L"commutation_month",
                   s_reserve[] = L"\x07" L"reserve", s_outstanding[] = L"\x0B" L"outstanding",
                   s_flows[] = L"\x05" L"flows";
    XLOPER12 cf_tc[4], cf_terms, cf_pc[9], cf_pat, cf_rc[2], cf_req, cf_cc[2], cf_com, cf_u, cf_out;
    cf_tc[0].xltype = cf_tc[2].xltype = xltypeStr;
    cf_tc[0].val.str = s_premium;
    cf_tc[2].val.str = s_cm;
    cf_tc[1].xltype = cf_tc[3].xltype = xltypeNum;
    cf_tc[1].val.num = 100;
    cf_tc[3].val.num = 3;
    for (int r = 0; r < 3; r++) {
        cf_pc[3 * r].xltype = cf_pc[3 * r + 1].xltype = cf_pc[3 * r + 2].xltype = xltypeNum;
        cf_pc[3 * r].val.num = 1;
        cf_pc[3 * r + 1].val.num = cf_pc[3 * r + 2].val.num = (r + 1) / 3.0;
    }
    cf_rc[0].xltype = cf_cc[0].xltype = xltypeStr;
    cf_rc[0].val.str = s_reserve;
    cf_cc[0].val.str = s_outstanding;
    cf_rc[1].xltype = cf_cc[1].xltype = xltypeNum;
    cf_rc[1].val.num = cf_cc[1].val.num = 1;
    XLOPER12 *cf_blocks[4] = {&cf_terms, &cf_pat, &cf_req, &cf_com};
    XLOPER12 *cf_cellsp[4] = {cf_tc, cf_pc, cf_rc, cf_cc};
    int cf_shape[4][2] = {{2, 2}, {3, 3}, {1, 2}, {1, 2}};
    for (int k = 0; k < 4; k++) {
        cf_blocks[k]->xltype = xltypeMulti;
        cf_blocks[k]->val.array.lparray = cf_cellsp[k];
        cf_blocks[k]->val.array.rows = cf_shape[k][0];
        cf_blocks[k]->val.array.columns = cf_shape[k][1];
    }
    cf_u.xltype = xltypeNum;
    cf_u.val.num = 0.6;
    cf_out.xltype = xltypeStr;
    cf_out.val.str = s_flows;
    XLOPER12 *cf_run = ((Fn8)GetProcAddress(xll, "pro_cap_cashflow"))(&cf_u, &cf_terms, &cf_pat, &cf_req, &missing,
                                                                  &cf_out, &missing, &cf_com);
    print_result("PRO.CAP.CASHFLOW(0.6, terms, patterns, reserve,, \"flows\",, outstanding)", cf_run);
    check("PRO.CAP.CASHFLOW flows 80, -20, -20",
          (cf_run->xltype & 0xFFF) == xltypeMulti && cf_run->val.array.rows == 2 &&
              fabs(cf_run->val.array.lparray[3].val.num - 80) < 1e-9 &&
              fabs(cf_run->val.array.lparray[4].val.num + 20) < 1e-9 &&
              fabs(cf_run->val.array.lparray[5].val.num + 20) < 1e-9);
    free12(cf_run);

    /* The P&L ledger (PRO.CAP.PNL): annual losses 2 to 8, premium 10, a 10%
     * premium expense and an aggregate cover of 3 xs 5 bought for 1 with a
     * 10% commission; the net result's mean is 4.54 (the crate's example). */
    static const double pl_x[6] = {2, 3, 4, 5, 6, 8}, pl_p[6] = {0.25, 0.3, 0.09, 0.2, 0.12, 0.04};
    static wchar_t s_limit[] = L"\x05" L"limit", s_att[] = L"\x0A" L"attachment", s_prem[] = L"\x07" L"premium",
                   s_comm[] = L"\x0A" L"commission", s_consol[] = L"\x0C" L"consolidated", s_card[] = L"\x04" L"card";
    XLOPER12 pl_xc[6], pl_pc[6], pl_ec[2], pl_cc[8], pl_vals, pl_probs, pl_prem, pl_exp, pl_cov, pl_face, pl_out;
    for (int k = 0; k < 6; k++) {
        pl_xc[k].xltype = pl_pc[k].xltype = xltypeNum;
        pl_xc[k].val.num = pl_x[k];
        pl_pc[k].val.num = pl_p[k];
    }
    pl_ec[0].xltype = xltypeNil;
    pl_ec[1].xltype = xltypeNum;
    pl_ec[1].val.num = 0.1;
    wchar_t *pl_head[4] = {s_limit, s_att, s_prem, s_comm};
    static const double pl_row[4] = {3, 5, 1, 0.1};
    for (int c = 0; c < 4; c++) {
        pl_cc[c].xltype = xltypeStr;
        pl_cc[c].val.str = pl_head[c];
        pl_cc[4 + c].xltype = xltypeNum;
        pl_cc[4 + c].val.num = pl_row[c];
    }
    XLOPER12 *pl_blocks[4] = {&pl_vals, &pl_probs, &pl_exp, &pl_cov};
    XLOPER12 *pl_cellsp[4] = {pl_xc, pl_pc, pl_ec, pl_cc};
    int pl_shape[4][2] = {{6, 1}, {6, 1}, {1, 2}, {2, 4}};
    for (int k = 0; k < 4; k++) {
        pl_blocks[k]->xltype = xltypeMulti;
        pl_blocks[k]->val.array.lparray = pl_cellsp[k];
        pl_blocks[k]->val.array.rows = pl_shape[k][0];
        pl_blocks[k]->val.array.columns = pl_shape[k][1];
    }
    pl_prem.xltype = xltypeNum;
    pl_prem.val.num = 10;
    pl_face.xltype = pl_out.xltype = xltypeStr;
    pl_face.val.str = s_consol;
    pl_out.val.str = s_card;
    XLOPER12 *pl_run = ((Fn9)GetProcAddress(xll, "pro_cap_pnl"))(&pl_vals, &pl_probs, &pl_prem, &pl_exp, &pl_cov,
                                                             &pl_face, &pl_out, &missing, &missing);
    print_result("PRO.CAP.PNL(losses, probs, 10, 10% of premium, 3 xs 5, \"consolidated\", \"card\")", pl_run);
    check("PRO.CAP.PNL net result mean 4.54", (pl_run->xltype & 0xFFF) == xltypeMulti && pl_run->val.array.rows == 4 &&
                                              fabs(pl_run->val.array.lparray[3 * 9 + 2].val.num - 4.54) < 1e-12);
    free12(pl_run);

    /* PRO.CAP.YLT.STATS: years 1 and 3 of a 4-year table, 5 then 7 and 2:
     * the average annual loss 14 / 4. */
    static XLOPER12 yl_yc[3], yl_lc[3], yl_years, yl_losses, yl_n, yl_p;
    static const double yl_y[3] = {1, 3, 3}, yl_l[3] = {5, 7, 2};
    for (int k = 0; k < 3; k++) {
        yl_yc[k].xltype = yl_lc[k].xltype = xltypeNum;
        yl_yc[k].val.num = yl_y[k];
        yl_lc[k].val.num = yl_l[k];
    }
    yl_years.xltype = yl_losses.xltype = xltypeMulti;
    yl_years.val.array.lparray = yl_yc;
    yl_losses.val.array.lparray = yl_lc;
    yl_years.val.array.rows = yl_losses.val.array.rows = 3;
    yl_years.val.array.columns = yl_losses.val.array.columns = 1;
    yl_n.xltype = yl_p.xltype = xltypeNum;
    yl_n.val.num = 4;
    yl_p.val.num = 0.5;
    XLOPER12 *yl_run = ((Fn9)GetProcAddress(xll, "pro_cap_ylt_stats"))(&yl_years, &yl_losses, &yl_n, &yl_p, &missing,
                                                                   &missing, &missing, &missing, &missing);
    print_result("PRO.CAP.YLT.STATS({1;3;3}, {5;7;2}, 4, 0.5)", yl_run);
    check("PRO.CAP.YLT.STATS mean 3.5", (yl_run->xltype & 0xFFF) == xltypeMulti && yl_run->val.array.columns == 2 &&
                                        yl_run->val.array.lparray[5 * 2 + 1].val.num == 3.5);
    check("PRO.CAP.YLT.STATS largest occurrence 7",
          (yl_run->xltype & 0xFFF) == xltypeMulti && yl_run->val.array.lparray[11 * 2 + 1].val.num == 7);
    free12(yl_run);

    /* The same table with occurrence ids (decision 70): year 3's 7 and 2
     * share id 9, one occurrence of 9; year 1's loss has a blank id. */
    static XLOPER12 yl_ic[3], yl_ids;
    yl_ic[0].xltype = xltypeNil;
    yl_ic[1].xltype = yl_ic[2].xltype = xltypeNum;
    yl_ic[1].val.num = yl_ic[2].val.num = 9;
    yl_ids.xltype = xltypeMulti;
    yl_ids.val.array.lparray = yl_ic;
    yl_ids.val.array.rows = 3;
    yl_ids.val.array.columns = 1;
    XLOPER12 *yl_occ = ((Fn9)GetProcAddress(xll, "pro_cap_ylt_stats"))(&yl_years, &yl_losses, &yl_n, &yl_p, &missing,
                                                                   &missing, &missing, &missing, &yl_ids);
    print_result("PRO.CAP.YLT.STATS({1;3;3}, {5;7;2}, 4, 0.5, , , , , {;9;9})", yl_occ);
    check("PRO.CAP.YLT.STATS with ids: 2 occurrences, the largest 9, mean 3.5",
          (yl_occ->xltype & 0xFFF) == xltypeMulti && yl_occ->val.array.columns == 2 &&
              yl_occ->val.array.lparray[2 * 2 + 1].val.num == 2 &&
              yl_occ->val.array.lparray[11 * 2 + 1].val.num == 9 &&
              yl_occ->val.array.lparray[5 * 2 + 1].val.num == 3.5);
    free12(yl_occ);

    /* PRO.CAP.ELT.OEP: one event a year in two, losing 100, above 50 with
     * probability 1 - exp(-0.5). */
    static XLOPER12 el_rate, el_mean, el_exp, el_at;
    el_rate.xltype = el_mean.xltype = el_exp.xltype = el_at.xltype = xltypeNum;
    el_rate.val.num = 0.5;
    el_mean.val.num = 100;
    el_exp.val.num = 500;
    el_at.val.num = 50;
    XLOPER12 *el_run = ((Fn7)GetProcAddress(xll, "pro_cap_elt_oep"))(&el_rate, &el_mean, &missing, &missing, &el_exp,
                                                                 &missing, &el_at);
    print_result("PRO.CAP.ELT.OEP(0.5, 100, , , 500, , 50)", el_run);
    check("PRO.CAP.ELT.OEP 1 - exp(-0.5)", (el_run->xltype & 0xFFF) == xltypeMulti && el_run->val.array.rows == 2 &&
                                           fabs(el_run->val.array.lparray[1 * 4 + 2].val.num - 0.3934693402873666) < 1e-15);
    free12(el_run);

    /* PRO.CAP.ELT.AGG: the same table on 8 points of 100, its mean loss on
     * node 1 by the linear rule: an annual mean of 50. */
    static XLOPER12 el_step, el_points;
    el_step.xltype = el_points.xltype = xltypeNum;
    el_step.val.num = 100;
    el_points.val.num = 8;
    XLOPER12 *ea_run = ((Fn11)GetProcAddress(xll, "pro_cap_elt_agg"))(&el_rate, &el_mean, &missing, &missing, &el_exp,
                                                                  &missing, &missing, &missing, &missing, &el_step,
                                                                  &el_points);
    print_result("PRO.CAP.ELT.AGG(0.5, 100, , , 500, , , , , 100, 8)", ea_run);
    check("PRO.CAP.ELT.AGG mean 50", (ea_run->xltype & 0xFFF) == xltypeMulti && ea_run->val.array.columns == 2 &&
                                         fabs(ea_run->val.array.lparray[1].val.num - 50) < 1e-12);
    free12(ea_run);

    /* PRO.CAP.STABLE.PARETO: 50 claims a year, a Pareto tail of index 1.6
     * and scale 3, a mean severity of 12: the stable limit's S1 location
     * is the compound's mean, 600 (fourth row, second column). */
    static XLOPER12 sp_freq, sp_alpha, sp_theta, sp_mean;
    sp_freq.xltype = sp_alpha.xltype = sp_theta.xltype = sp_mean.xltype = xltypeNum;
    sp_freq.val.num = 50;
    sp_alpha.val.num = 1.6;
    sp_theta.val.num = 3;
    sp_mean.val.num = 12;
    XLOPER12 *sp_run = ((Fn4)GetProcAddress(xll, "pro_cap_stable_pareto"))(&sp_freq, &sp_alpha, &sp_theta, &sp_mean);
    print_result("PRO.CAP.STABLE.PARETO(50, 1.6, 3, 12)", sp_run);
    check("PRO.CAP.STABLE.PARETO location 600", (sp_run->xltype & 0xFFF) == xltypeMulti &&
                                                  sp_run->val.array.columns == 2 &&
                                                  fabs(sp_run->val.array.lparray[3 * 2 + 1].val.num - 600) < 1e-9);
    free12(sp_run);

    /* PRO.CAP.ALLOCATE: two lines over four simulations, totals 3, 5, 7, 9;
     * TVaR 50% of 8 by Euler gives the first line 2.5. */
    static XLOPER12 al_c[8], al_draws, al_fam, al_par;
    static const double al_x[8] = {1, 2, 4, 1, 2, 5, 3, 6};
    static wchar_t s_tvar[] = L"\x04" L"tvar";
    for (int k = 0; k < 8; k++) {
        al_c[k].xltype = xltypeNum;
        al_c[k].val.num = al_x[k];
    }
    al_draws.xltype = xltypeMulti;
    al_draws.val.array.lparray = al_c;
    al_draws.val.array.rows = 4;
    al_draws.val.array.columns = 2;
    al_fam.xltype = xltypeStr;
    al_fam.val.str = s_tvar;
    al_par.xltype = xltypeNum;
    al_par.val.num = 0.5;
    XLOPER12 *al_run = ((Fn5)GetProcAddress(xll, "pro_cap_allocate"))(&al_draws, &al_fam, &al_par, &missing, &missing);
    print_result("PRO.CAP.ALLOCATE({1,2;4,1;2,5;3,6}, \"tvar\", 0.5)", al_run);
    check("PRO.CAP.ALLOCATE Euler TVaR 50% gives line 1 2.5", (al_run->xltype & 0xFFF) == xltypeMulti &&
                                                           al_run->val.array.rows == 5 &&
                                                           al_run->val.array.lparray[1 * 5 + 2].val.num == 2.5);
    free12(al_run);

    /* Simulated-year tower and counterparty Panel (#1223, decision 69):
     * 4 annual gross losses {8, 22, 45, 60} through Primary (15 xs 10) and
     * Excess (25 xs 25, 80% share), chained straight into PRO.CAP.PANEL.APPLY
     * and PRO.CAP.PANEL.REINSURERS with Re A (PD=1, rec=0.4, coll=5) and
     * Re B (PD=0, rec=0.5). In year 3 (gross 45), Primary cedes 15 and Excess
     * cedes 16; Re A exposure is 0.6*15 + 0.5*16 = 17, 12 after collateral,
     * credit loss 7.2, net after default 14 + 7.2 = 21.2. */
    check("tower and panel exports present",
          GetProcAddress(xll, "pro_cap_tower_apply") != NULL &&
              GetProcAddress(xll, "pro_cap_tower_sim") != NULL &&
              GetProcAddress(xll, "pro_cap_tower_investor") != NULL &&
              GetProcAddress(xll, "pro_cap_panel_apply") != NULL &&
              GetProcAddress(xll, "pro_cap_panel_reinsurers") != NULL);
    static wchar_t tp_name[] = L"\x04" L"name", tp_share[] = L"\x05" L"share",
                   tp_primary[] = L"\x07" L"Primary", tp_excess[] = L"\x06" L"Excess",
                   tp_prob[] = L"\x0B" L"probability", tp_rec[] = L"\x08" L"recovery",
                   tp_coll[] = L"\x0A" L"collateral", tp_rea[] = L"\x04" L"Re A", tp_reb[] = L"\x04" L"Re B",
                   tp_reinsurer[] = L"\x09" L"reinsurer", tp_layer[] = L"\x05" L"layer", tp_line[] = L"\x04" L"line",
                   tp_years[] = L"\x05" L"years", tp_exp[] = L"\x0B" L"exponential";
    XLOPER12 tp_lc[4], tp_losses, tp_layc[12], tp_layers;
    static const double tp_lv[4] = {8, 22, 45, 60};
    for (int k = 0; k < 4; k++) {
        tp_lc[k].xltype = xltypeNum;
        tp_lc[k].val.num = tp_lv[k];
    }
    tp_losses.xltype = xltypeMulti;
    tp_losses.val.array.lparray = tp_lc;
    tp_losses.val.array.rows = 4;
    tp_losses.val.array.columns = 1;
    wchar_t *tp_lh[4] = {tp_name, s_limit, s_att, tp_share};
    for (int c = 0; c < 4; c++) {
        tp_layc[c].xltype = xltypeStr;
        tp_layc[c].val.str = tp_lh[c];
    }
    tp_layc[4].xltype = xltypeStr; tp_layc[4].val.str = tp_primary;
    tp_layc[5].xltype = xltypeNum; tp_layc[5].val.num = 15;
    tp_layc[6].xltype = xltypeNum; tp_layc[6].val.num = 10;
    tp_layc[7].xltype = xltypeNum; tp_layc[7].val.num = 1.0;
    tp_layc[8].xltype = xltypeStr; tp_layc[8].val.str = tp_excess;
    tp_layc[9].xltype = xltypeNum; tp_layc[9].val.num = 25;
    tp_layc[10].xltype = xltypeNum; tp_layc[10].val.num = 25;
    tp_layc[11].xltype = xltypeNum; tp_layc[11].val.num = 0.8;
    tp_layers.xltype = xltypeMulti;
    tp_layers.val.array.lparray = tp_layc;
    tp_layers.val.array.rows = 3;
    tp_layers.val.array.columns = 4;

    XLOPER12 *tp_tower = ((Fn10)GetProcAddress(xll, "pro_cap_tower_apply"))(
        &tp_losses, &tp_layers, &missing, &missing, &missing, &missing, &missing, &missing, &missing, &missing);
    print_result("PRO.CAP.TOWER.APPLY({8;22;45;60}, layers)", tp_tower);
    check("PRO.CAP.TOWER.APPLY 5x5 and year 3 net 14",
          (tp_tower->xltype & 0xFFF) == xltypeMulti && tp_tower->val.array.rows == 5 &&
              tp_tower->val.array.columns == 5 && fabs(tp_tower->val.array.lparray[3 * 5 + 4].val.num - 14.0) < 1e-12);

    XLOPER12 tp_gross = {.xltype = xltypeNum};
    tp_gross.val.num = 100;
    XLOPER12 *tp_investor = ((Fn6)GetProcAddress(xll, "pro_cap_tower_investor"))(
        tp_tower, &tp_layers, &tp_gross, &missing, &missing, &missing);
    check("PRO.CAP.TOWER.INVESTOR keeps premium 100 and year 3 net loss 14",
          (tp_investor->xltype & 0xFFF) == xltypeMulti && tp_investor->val.array.rows == 5 &&
              tp_investor->val.array.columns == 3 && tp_investor->val.array.lparray[10].val.num == 100 &&
              fabs(tp_investor->val.array.lparray[11].val.num - 14.0) < 1e-12);
    free12(tp_investor);

    XLOPER12 tp_recells[12], tp_re, tp_linecells[15], tp_lines, tp_seed, tp_out;
    wchar_t *tp_rh[4] = {tp_name, tp_prob, tp_rec, tp_coll};
    for (int c = 0; c < 4; c++) {
        tp_recells[c].xltype = xltypeStr;
        tp_recells[c].val.str = tp_rh[c];
    }
    tp_recells[4].xltype = xltypeStr; tp_recells[4].val.str = tp_rea;
    tp_recells[5].xltype = xltypeNum; tp_recells[5].val.num = 1.0;
    tp_recells[6].xltype = xltypeNum; tp_recells[6].val.num = 0.4;
    tp_recells[7].xltype = xltypeNum; tp_recells[7].val.num = 5.0;
    tp_recells[8].xltype = xltypeStr; tp_recells[8].val.str = tp_reb;
    tp_recells[9].xltype = xltypeNum; tp_recells[9].val.num = 0.0;
    tp_recells[10].xltype = xltypeNum; tp_recells[10].val.num = 0.5;
    tp_recells[11].xltype = xltypeNum; tp_recells[11].val.num = 0.0;
    tp_re.xltype = xltypeMulti;
    tp_re.val.array.lparray = tp_recells;
    tp_re.val.array.rows = 3;
    tp_re.val.array.columns = 4;

    wchar_t *tp_linh[3] = {tp_reinsurer, tp_layer, tp_line};
    for (int c = 0; c < 3; c++) {
        tp_linecells[c].xltype = xltypeStr;
        tp_linecells[c].val.str = tp_linh[c];
    }
    wchar_t *tp_lr[4] = {tp_rea, tp_reb, tp_rea, tp_reb};
    wchar_t *tp_ll[4] = {tp_primary, tp_primary, tp_excess, tp_excess};
    static const double tp_ls[4] = {0.6, 0.4, 0.5, 0.5};
    for (int k = 0; k < 4; k++) {
        tp_linecells[(k + 1) * 3 + 0].xltype = xltypeStr; tp_linecells[(k + 1) * 3 + 0].val.str = tp_lr[k];
        tp_linecells[(k + 1) * 3 + 1].xltype = xltypeStr; tp_linecells[(k + 1) * 3 + 1].val.str = tp_ll[k];
        tp_linecells[(k + 1) * 3 + 2].xltype = xltypeNum; tp_linecells[(k + 1) * 3 + 2].val.num = tp_ls[k];
    }
    tp_lines.xltype = xltypeMulti;
    tp_lines.val.array.lparray = tp_linecells;
    tp_lines.val.array.rows = 5;
    tp_lines.val.array.columns = 3;
    tp_seed.xltype = xltypeNum; tp_seed.val.num = 7.0;
    tp_out.xltype = xltypeStr; tp_out.val.str = tp_years;

    XLOPER12 *tp_panel = ((Fn10)GetProcAddress(xll, "pro_cap_panel_apply"))(
        tp_tower, &tp_re, &tp_lines, &tp_seed, &tp_out, &missing, &missing, &missing, &missing, &missing);
    print_result("PRO.CAP.PANEL.APPLY(tower, reinsurers, lines, 7, \"years\")", tp_panel);
    check("PRO.CAP.PANEL.APPLY year 3 net after default 21.2",
          (tp_panel->xltype & 0xFFF) == xltypeMulti && tp_panel->val.array.rows == 5 &&
              tp_panel->val.array.columns == 10 &&
              fabs(tp_panel->val.array.lparray[3 * 10 + 9].val.num - 21.2) < 1e-12);
    free12(tp_panel);

    XLOPER12 *tp_byre = ((Fn10)GetProcAddress(xll, "pro_cap_panel_reinsurers"))(
        tp_tower, &tp_re, &tp_lines, &tp_seed, &tp_out, &missing, &missing, &missing, &missing, &missing);
    print_result("PRO.CAP.PANEL.REINSURERS(tower, reinsurers, lines, 7, \"years\")", tp_byre);
    check("PRO.CAP.PANEL.REINSURERS year 3 Re A credit loss 7.2 and exposure 12",
          (tp_byre->xltype & 0xFFF) == xltypeMulti && tp_byre->val.array.rows == 5 &&
              tp_byre->val.array.columns == 7 &&
              fabs(tp_byre->val.array.lparray[3 * 7 + 1].val.num - 7.2) < 1e-12 &&
              fabs(tp_byre->val.array.lparray[3 * 7 + 3].val.num - 12.0) < 1e-12 &&
              tp_byre->val.array.lparray[3 * 7 + 5].val.num == 1.0);
    free12(tp_byre);
    free12(tp_tower);

    /* PRO.CAP.TOWER.SIM asynchronously through xlAsyncReturn: 25 years of
     * Poisson(2) + Exponential(12) on the same two-layer tower, seed 42. */
    XLOPER12 ts_cm, ts_fam, ts_p1, ts_sims, ts_seed;
    ts_cm.xltype = xltypeNum; ts_cm.val.num = 2.0;
    ts_fam.xltype = xltypeStr; ts_fam.val.str = tp_exp;
    ts_p1.xltype = xltypeNum; ts_p1.val.num = 12.0;
    ts_sims.xltype = xltypeNum; ts_sims.val.num = 25.0;
    ts_seed.xltype = xltypeNum; ts_seed.val.num = 42.0;
    ((AFn12)GetProcAddress(xll, "pro_cap_tower_sim"))(
        &ts_cm, &missing, &ts_fam, &ts_p1, &missing, &missing, &tp_layers, &ts_sims, &ts_seed, &tp_out, &missing,
        &missing, new_handle());
    XLOPER12 *ts_res = await_async();
    check("PRO.CAP.TOWER.SIM async 26x5 spill table",
          ts_res && ts_res->xltype == xltypeMulti && ts_res->val.array.rows == 26 &&
              ts_res->val.array.columns == 5);
    if (ts_res) free_copy(ts_res);

    printf(failures ? "\n%d FAILED\n" : "\nall checks passed\n", failures);
    return failures ? 1 : 0;
}
