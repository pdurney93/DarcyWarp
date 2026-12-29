// SPDX-License-Identifier: AGPL-3.0-only
// Addressing is independent of the V-cycle permutation. Each step stores
// five DIS planes, CSR offsets and per-entry (c, level, bed, kind), followed
// by the prescribed heads. All CSR offsets are checked integers at load.
struct Boundary {
    double ghb;
    double drain;
    double river;
    double tangent;
    double gross;
};
Boundary boundary(int start,int row,double h) {
    double c=d[start+3*p.n+row];
    double ghb=c*(h-d[start+4*p.n+row]);
    Boundary value=Boundary(ghb,0.0LF,0.0LF,c,abs(ghb));
    int offsets=start+5*p.n;
    int first=int(d[offsets+row]);
    int end=int(d[offsets+row+1]);
    for(int k=first;k<end;k++) {
        int entry=offsets+p.n+1+4*k;
        c=d[entry];
        double level=d[entry+1];
        double bottom=d[entry+2];
        if (d[entry+3]==0.0LF) {
            if (h>level) {
                double q=c*(h-level);
                value.drain+=q;
                value.tangent+=c;
                value.gross+=abs(q);
            }
        } else {
            double q=c*(max(h,bottom)-level);
            value.river+=q;
            if (h>bottom) value.tangent+=c;
            value.gross+=abs(q);
        }
    }
    return value;
}
